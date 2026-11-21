# distutils: language = c++
# cython: language_level=3
# cython: auto_pickle=False
#
# Nothing here pickles: the buffer owners (_ColumnSpan, _Owned32/64,
# _OwnedBox32/64) hold raw pointers or C arrays of std::vector that the
# generated pickle copied as bytes -- a _ColumnSpan's dumps read a char*
# as a C string (a crash), an _OwnedBox32's loads memcpy'd into vectors.
#
# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""Cython bindings for the deep integer engine.

Scoped to what the tree currently builds: opening a layout and inspecting its
hierarchy. Layer reads land here once the in-cell merge exists.
"""
from libc.stdint cimport (int32_t, int64_t, uint8_t, uint16_t, uint32_t,
                          uint64_t)
from libcpp cimport bool as cpp_bool
from libcpp cimport bool as cppbool
from libcpp.memory cimport unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport pair
from libcpp.vector cimport vector

import numpy as _np
import weakref as _weakref

from davinci.writer.notes import DEFAULT as NOTES_DEFAULT


cdef extern from "common/settings.hpp" namespace "davinci::common":
    void set_temp_dir(string path)
    void set_finding_policy(int finding, int how)


cdef extern from "malloc.h":
    int malloc_trim(size_t pad)
    int mallopt(int param, int value)
    int M_TRIM_THRESHOLD
    int M_MMAP_THRESHOLD


# THE HEAP'S TWO THRESHOLDS, fixed once when the engine is imported. TRIM: free
# memory at the top of a heap beyond it goes back to the OS when a block is
# freed -- glibc otherwise raises it as large blocks come and go (up to 64 MiB)
# and malloc_trim never returns the top of a worker thread's heap, so memory a
# threaded pass freed stayed resident in every worker's heap. MMAP: a block this
# large or larger is its own mapping. Fixing the trim threshold also stops glibc
# raising its mmap threshold, which would stay at 128 KiB (every larger block a
# fresh mapping and its page faults: 9-23 % wall on three decks), so the mmap
# threshold is fixed too, at the size glibc's adjustment reaches. Measured
# (OpenTestChip_R1 --antenna_only, caravel_core, housekeeping, Arlet6502,
# SRAMBlocksTest_filled merge, Fjw_04): peaks 4-14 % lower or equal, walls equal.
DEFAULT_MALLOC_TRIM_THRESHOLD = 4 << 20
DEFAULT_MALLOC_MMAP_THRESHOLD = 32 << 20


def malloc_threshold(value, default):
    """A heap threshold to apply for an environment value, or 0 for none.

    Parameters
    ----------
    value : str or None
        The variable as the environment gives it: unset (None) or empty for
        `default`, ``0`` to leave the C library's own threshold alone,
        otherwise a byte count.
    default : int
        Bytes when the variable says nothing usable.

    Returns
    -------
    int
        Bytes; 0 means "do not set it". A value that is not a whole number
        of bytes in 1 .. 2**31 - 1 gives `default`.
    """
    if value is None or not str(value).strip():
        return default
    try:
        n = int(str(value).strip())
    except ValueError:
        return default
    if n == 0:
        return 0
    if n < 0 or n > 2 ** 31 - 1:
        return default
    return n


def _apply_malloc_thresholds():
    """Fix the heap's trim and mmap thresholds from the environment (see above).

    Returns
    -------
    tuple of int
        ``(trim, mmap)`` bytes set, each 0 when it was left to the C library
        (``DAVINCI_MALLOC_TRIM_THRESHOLD`` / ``DAVINCI_MALLOC_MMAP_THRESHOLD``
        = 0, or the C library refused the value).
    """
    import os

    trim = malloc_threshold(os.environ.get("DAVINCI_MALLOC_TRIM_THRESHOLD"), DEFAULT_MALLOC_TRIM_THRESHOLD)
    mmap = malloc_threshold(os.environ.get("DAVINCI_MALLOC_MMAP_THRESHOLD"), DEFAULT_MALLOC_MMAP_THRESHOLD)
    if mmap and mallopt(M_MMAP_THRESHOLD, mmap) != 1:
        mmap = 0
    if trim and mallopt(M_TRIM_THRESHOLD, trim) != 1:
        trim = 0
    return trim, mmap


# What import set, (trim, mmap) bytes (0: left to the C library), for a run's record.
MALLOC_THRESHOLDS = _apply_malloc_thresholds()


cdef extern from "common/log.hpp" namespace "davinci::log":
    void log_info "davinci::log::info" (const string& message)


def log_message(str message):
    """Write one diagnostic through the engine's run logger.

    Parameters
    ----------
    message : str
        One line, emitted at INFO level to stderr.
    """
    log_info(message.encode("utf-8"))


cdef extern from "hierarchy/hierarchy_ids.hpp" namespace "davinci::hierarchy":
    ctypedef uint32_t CellId
    cdef uint32_t kInvalidHierarchyId

    cdef enum LayerType "davinci::hierarchy::LayerType":
        LayerType_Polygon "davinci::hierarchy::LayerType::Polygon"
        LayerType_Edge "davinci::hierarchy::LayerType::Edge"
        LayerType_EdgePair "davinci::hierarchy::LayerType::EdgePair"
        LayerType_Text "davinci::hierarchy::LayerType::Text"


cdef extern from "io/layout_probe.hpp" namespace "davinci::io":
    cdef enum LayoutFormat "davinci::io::LayoutFormat":
        LayoutFormat_Gds "davinci::io::LayoutFormat::Gds"
        LayoutFormat_Oasis "davinci::io::LayoutFormat::Oasis"
        LayoutFormat_Unknown "davinci::io::LayoutFormat::Unknown"

    LayoutFormat detect_layout_format(const string& path) except +
    const char* layout_format_name(LayoutFormat f)
    LayoutFormat layout_format_from_name(const string& path)

    cdef cppclass LayerTally:
        uint32_t key
        uint64_t polygons
        uint64_t points
        uint64_t estimated_points
        int64_t x0
        int64_t y0
        int64_t x1
        int64_t y1
        double shape_box_area

    cdef cppclass LabelTally:
        uint32_t key
        uint64_t texts


cdef extern from "io/layout_probe_classify.hpp" namespace "davinci::io":
    cdef cppclass ClassifierThresholds:
        double r_min
        double r_hier
        double r_strong
        uint64_t f_small_points
        uint64_t f_small_polygons
        uint64_t m_flat_bytes
        double top_share_eps
        cpp_bool reuse_on_polygons
        double bytes_per_point
        double bytes_per_polygon

    cdef cppclass LayerCountsRow:
        uint64_t stored_polygons
        uint64_t stored_points
        uint64_t flat_polygons
        uint64_t flat_points
        uint64_t single_flat_polygons

    cdef enum LayerForm "davinci::io::LayerForm":
        LayerForm_Flat "davinci::io::LayerForm::Flat"
    cdef enum LayerFormReason "davinci::io::LayerFormReason":
        LayerFormReason_Preconditions "davinci::io::LayerFormReason::Preconditions"

    const char* layer_form_name(LayerForm form)
    const char* layer_form_reason_name(LayerFormReason reason)

    cdef cppclass LayerFormDecision:
        LayerForm form
        LayerFormReason reason
        double reuse
        double top_share
        double flat_bytes

    vector[LayerFormDecision] classify_layers_c "davinci::io::classify_layers"(
        const vector[LayerCountsRow]& layers,
        const ClassifierThresholds& thresholds,
        cpp_bool hierarchy_usable) except +


cdef extern from "io/lyrdb_dump.hpp" namespace "davinci::io":
    cdef cppclass LyrdbFormatProbeResult:
        int64_t elapsed_ns
        uint64_t bytes

    LyrdbFormatProbeResult c_lyrdb_format_probe \
        "davinci::io::lyrdb_format_probe" (int threads, size_t items) except +
    int lyrdb_runtime_thread_cap() noexcept
    size_t kLyrdbMinChunk

    cdef enum OutputKind "davinci::io::OutputKind":
        OutputKind_Polygon "davinci::io::OutputKind::Polygon"
        OutputKind_Edge "davinci::io::OutputKind::Edge"
        OutputKind_EdgePair "davinci::io::OutputKind::EdgePair"

    cdef cppclass ItemNotes:
        const char* text
        const uint64_t* note_off
        const uint64_t* item_off
        const uint8_t* kind

    cdef cppclass LyrdbReport:
        LyrdbReport(string path, string title, int threads) except +
        size_t add_output(uint32_t layer_key, const LayoutDatabase& db,
                          const string& category, OutputKind kind,
                          const string& description, const uint64_t* rows,
                          size_t row_count, cppbool use_rows,
                          const ItemNotes& notes) except +
        size_t add_output_arrays(const LayoutDatabase& db,
                                 const string& category,
                                 const string& description,
                                 const uint32_t* poly_cell,
                                 const uint64_t* ring_off,
                                 const uint64_t* vert_off,
                                 const void* xs, const void* ys,
                                 cppbool wide, size_t n_poly,
                                 const ItemNotes& notes) except +
        size_t add_output_edges(const LayoutDatabase& db,
                                const string& category,
                                const string& description,
                                const uint32_t* edge_cell,
                                const void* x1, const void* y1,
                                const void* x2, const void* y2,
                                cppbool wide, size_t n_edge,
                                const ItemNotes& notes) except +
        size_t add_output_edge_pairs(const LayoutDatabase& db,
                                     const string& category,
                                     const string& description,
                                     const uint32_t* pair_cell,
                                     const void* ax1, const void* ay1,
                                     const void* ax2, const void* ay2,
                                     const void* bx1, const void* by1,
                                     const void* bx2, const void* by2,
                                     const uint8_t* symmetric,
                                     cppbool wide, size_t n_pair,
                                     const ItemNotes& notes) except +
        size_t save(const LayoutDatabase& db, cpp_bool hierarchical,
                    CellId top_cell) except +
        size_t item_count()
        size_t layer_count()
        cpp_bool saved()
        int threads()
        void set_threads(int threads) except +


cdef extern from "io/oasis_writer.hpp" namespace "davinci::io":
    cdef cppclass OasisWriter:
        OasisWriter(string path, string cell_name, int64_t unit,
                    int threads) except +
        void add_layer(uint32_t layer, uint32_t datatype,
                       const int32_t* x, const int32_t* y,
                       const int64_t* sizes, size_t polygon_count) except +
        void add_layer(uint32_t layer, uint32_t datatype,
                       const int64_t* x, const int64_t* y,
                       const int64_t* sizes, size_t polygon_count) except +
        size_t close() except +


cdef extern from "hierarchy/registries.hpp" namespace "davinci::hierarchy":
    cdef cppclass CellTransform:
        double magnification
        double angle_degrees
        cpp_bool x_reflection
    cdef cppclass CellTransRecord:
        uint32_t cell_trans_id
        uint32_t cell


cdef extern from "hierarchy/registries.hpp" namespace "davinci::hierarchy":
    cdef cppclass CellTransRegistry:
        size_t size()
        const vector[CellTransRecord]& records()
        const vector[double]& mag_column()
        const vector[double]& angle_column()
        const vector[uint8_t]& mirror_column()
        CellTransform transform_of(uint32_t id) except +


cdef extern from "common/coord_width.hpp" namespace "davinci::common":
    cdef cppclass CoordWidth:
        pass
    const char* coord_width_name(CoordWidth w)

    # One coordinate column, held at the run's width. Exactly one of v32/v64
    # carries the rows -- which one is the run-wide choice, not a per-column
    # one, so the dtype handed to numpy comes from the database's width.
    cdef cppclass CoordColumn:
        vector[int32_t] v32
        vector[int64_t] v64
        size_t size()


cdef extern from "hierarchy/edge_array.hpp" namespace "davinci::hierarchy":
    cdef cppclass EdgeArray:
        size_t size()
        vector[uint32_t] cell_trans_id
        CoordColumn x1
        CoordColumn y1
        CoordColumn x2
        CoordColumn y2
    cdef cppclass PolygonArray:
        size_t size()
        vector[uint32_t] cell_trans_id
        vector[uint64_t] vertex_start
        vector[uint32_t] vertex_count
    cdef cppclass RingVertexArray:
        size_t size()
        CoordColumn x
        CoordColumn y
    cdef cppclass TextArrayC "davinci::hierarchy::TextArray":
        size_t size()
        vector[uint32_t] cell_trans_id
        vector[string] text
        CoordColumn x
        CoordColumn y
    cdef cppclass EdgePairArrayC "davinci::hierarchy::EdgePairArray":
        size_t size()
        vector[uint32_t] cell_trans_id
        CoordColumn ax1
        CoordColumn ay1
        CoordColumn ax2
        CoordColumn ay2
        CoordColumn bx1
        CoordColumn by1
        CoordColumn bx2
        CoordColumn by2
    cdef cppclass PolygonContent:
        PolygonArray polygons
        RingVertexArray verts
    cdef cppclass EdgeContent:
        EdgeArray edges
    cdef cppclass EdgePairContent:
        EdgePairArrayC pairs
    cdef cppclass TextContent:
        TextArrayC texts
    cdef cppclass LayerTables:
        uint32_t lay_id
        LayerType type
        uint64_t cells_with_content
        PolygonContent& polygon() except +
        EdgeContent& edge() except +
        EdgePairContent& edge_pair() except +
        TextContent& text() except +
        size_t size()
    cdef cppclass InstanceArray:
        size_t size()
        vector[uint64_t] instance_id
        vector[uint32_t] ref_cell_trans_id
        vector[uint32_t] parent_cell_trans_id
        CoordColumn x
        CoordColumn y
    cdef cppclass TextArray:
        size_t size()
    cdef cppclass ArrayInstanceArray:
        size_t size()
        uint64_t placement_count()
        vector[uint64_t] instance_id
        vector[uint32_t] ref_cell_trans_id
        vector[uint32_t] parent_cell_trans_id
        vector[uint32_t] columns
        vector[uint32_t] rows
        CoordColumn x
        CoordColumn y
        CoordColumn col_step_x
        CoordColumn col_step_y
        CoordColumn row_step_x
        CoordColumn row_step_y


cdef extern from "hierarchy/layer_reader.hpp" namespace "davinci::hierarchy":
    # Reads append into THAT LAYER'S tables and hand back what they hold.
    # These are plain aggregates, so Cython can stack-declare them -- which is
    # why the heap-allocating *_alloc entry points are gone.
    LayerRead read_layer(const LayoutDatabase& db, uint32_t key) except +
    LabelRead read_labels(const LayoutDatabase& db, uint32_t key) except +
    vector[uint32_t] label_layer_keys(const LayoutDatabase& db) except +
    vector[uint32_t] geometry_layer_keys(const LayoutDatabase& db) except +


cdef extern from "hierarchy/layout_database.hpp" namespace "davinci::hierarchy":
    cdef cppclass LayerReadCost:
        uint64_t bytes_held
        uint64_t points_to_decode
        uint64_t span_bytes_to_walk
        uint64_t cells

    cdef cppclass LayerRead:
        uint32_t lay_id
        uint64_t polygon_count
        uint64_t edge_count
        uint64_t cells_with_geometry

    cdef cppclass LabelRead:
        uint32_t lay_id
        uint64_t text_count
        uint64_t cells_with_labels

    cdef cppclass CppBBox "davinci::common::BBox":
        int64_t min_x
        int64_t min_y
        int64_t max_x
        int64_t max_y

    cdef cppclass CellRecord:
        CellId id
        string name
        size_t local_element_count
        uint64_t local_vertex_count
        # THE PLACED extent of this cell's whole subtree, unioned at open.
        CppBBox total_bbox
        vector[LayerTally] local_layer_tallies
        vector[LabelTally] local_label_tallies
        uint64_t placement_rows
        uint64_t placement_sites

    cdef cppclass LayerCountTotals:
        vector[uint32_t] keys
        vector[uint64_t] stored_polygons
        vector[uint64_t] stored_points
        vector[uint64_t] flat_polygons
        vector[uint64_t] flat_points
        vector[uint64_t] estimated_flat_points
        vector[uint64_t] single_flat_polygons
        vector[uint64_t] cells
        cpp_bool overflow

    cdef cppclass ReadLayerTotals:
        uint64_t stored_polygons
        uint64_t stored_points
        uint64_t flat_polygons
        uint64_t flat_points

    cdef cppclass LayoutDatabase:
        # Move-only: a database owns the design's geometry, so these factories
        # hand back a pointer rather than a copy.
        @staticmethod
        LayoutDatabase* probe_oasis_alloc(const string& path) except +
        @staticmethod
        LayoutDatabase* probe_file_alloc(const string& path) except +
        int64_t dbu()
        int64_t max_abs_coord()
        CoordWidth coord_width()
        const vector[CellRecord]& cells()
        const vector[CellId]& top_cells()
        LayerCountTotals layer_count_totals(const uint64_t* multiplicity,
                                            size_t count) except +
        ReadLayerTotals read_layer_totals(const PlacementTreeC&, uint32_t) except +
        LayerReadCost read_cost(uint32_t layer_key,
                                const vector[uint8_t]* scope) except +
        CellId find_cell(const string& name)
        void set_read_scope(vector[uint8_t] scope)
        cpp_bool forget_layer(uint32_t layer_key, LayerType type)
        unique_ptr[LayerTables] detach_layer(uint32_t layer_key,
                                             LayerType type)
        GeometryStore& geometry()

    cdef cppclass LayerRegistry:
        uint32_t intern(uint16_t layer, uint16_t datatype, LayerType type)
        uint32_t find(uint16_t layer, uint16_t datatype, LayerType type)

    cdef cppclass DesignRegistry:
        InstanceArray instances
        ArrayInstanceArray arrays
        CellTransRegistry variants
        vector[uint32_t] edge_parent_ct
        vector[uint32_t] edge_ref_ct
    cdef cppclass GeometryStore:
        LayerRegistry layers
        DesignRegistry design
        const LayerTables* find_layer(uint32_t lay_id)


cdef extern from "hierarchy/layer_reader.hpp" namespace "davinci::hierarchy":
    # Declared after CppBBox and LayoutDatabase, which it names.
    vector[CppBBox] cell_geometry_boxes(const LayoutDatabase& db) except +


def trim_memory():
    """Hand freed heap back to the OS.

    FREEING IS NOT RETURNING: glibc keeps freed blocks in its arenas, so a
    destructor alone does not shrink the process. This is the same
    malloc_trim GeometryStore::forget runs after dropping a layer, exposed
    so python-side free points (the constructor's transients, a dropped
    merge) can return what they released.
    """
    return bool(malloc_trim(0))


def apply_settings(temp_dir="", findings=None):
    """Mirror davinci.settings into the native engine.

    Parameters
    ----------
    temp_dir : str, optional
        Directory for intermediate spill files.
    findings : sequence of int, optional
        One policy per ``common::Finding``, in enum order:
        zero_width_path, degenerate_ring, collinear_ring, malformed_xy.
        0 ignore, 1 warn, 2 error.

    Notes
    -----
    INTEGERS, not names. The python side owns the vocabulary and
    validates it; by the time a value reaches here it is an ordinal, so
    the binding has no second copy of the mapping to keep in step.
    """
    cdef int i
    set_temp_dir((temp_dir or "").encode("utf-8"))
    if findings is not None:
        for i in range(len(findings)):
            set_finding_policy(i, int(findings[i]))


# ------------------------------------------------------------ array views
#
# Every column below is handed to numpy as a VIEW of the engine's buffer. No
# copy is taken -- that is the entire point of storing geometry as
# struct-of-arrays, and it is why the `_kernel` extension can read the same
# memory through a typed memoryview without another copy.
#
# A VIEW HOLDS THE MEMORY IT VIEWS. Each array's `base` chain reaches the
# EngineMemory that owns the layout database, so a bare view -- `layer.x`
# kept after its Layer and its Layout are gone -- keeps the database alive
# and reads the values it was taken with. Before, the Layout deleted the
# database in its own deallocation and such a view read whatever the heap
# put there next.
#
# The variant table (cell_trans_columns) is the one table handed out as
# COPIES: its vectors reallocate as later reads intern variants, which no
# owner can prevent, so a view of them would outlive its block.
#
# A LAYER'S COLUMNS HOLD THAT LAYER'S TABLES TOO. A release asked for by name
# (Layout._forget) drops one layer's tables while the database lives on, so
# holding the database is not enough there: those columns are held by a
# LayerMemory, one per layer, which holds the EngineMemory in turn. The
# release invalidates the Layer objects the layout handed out -- a use of the
# tables through a Layer raises -- and, if a column view of the layer is
# still alive anywhere, MOVES the tables to that view's LayerMemory instead
# of freeing them: the view keeps reading the values it was taken with, and
# the tables are freed with the last view.


cdef class EngineMemory:
    """The layout database a Layout reads into, owned apart from the Layout.

    The Layout holds one, and so does every zero-copy column view it hands
    out (through the view's ``base``); the database is deleted when the
    LAST of them goes.

    APART FROM THE LAYOUT ON PURPOSE. The Layout's reference store and
    placement cache hold column views, so a view holding the Layout itself
    would close a reference cycle, and a dropped Layout would keep its
    database until the cyclic collector ran -- on a large design, gigabytes
    held for no one. This object refers to nothing, so the last holder
    frees the database at once, as the Layout used to.

    Memory: one small object per Layout.
    """

    cdef LayoutDatabase* _db

    def __dealloc__(self):
        if self._db is not NULL:
            del self._db
            self._db = NULL


cdef class LayerMemory:
    """One layer's tables, as the column views of that layer hold them.

    Every zero-copy column of a read layer (vertices, ring sizes, variants,
    label positions) holds this instead of the EngineMemory directly; it
    holds the EngineMemory, so the database outlives it as before.

    WHILE THE LAYER IS IN THE DATABASE this owns nothing of its own. When
    the layout releases the layer by name and this object is still alive --
    some column view of the layer is held somewhere -- the layer's tables
    are detached from the database and handed here (``_adopt``): the views
    keep their values, a re-read of the layer builds new tables, and the
    detached ones are freed when the last view goes.

    Memory: one small object per read layer; a held view keeps its
    layer's whole tables (every column of that layer), never another
    layer's.
    """

    cdef readonly EngineMemory memory
    cdef LayerTables* _released
    cdef object __weakref__

    def __dealloc__(self):
        if self._released is not NULL:
            del self._released
            self._released = NULL
            # The same hand-back the immediate release makes
            # (GeometryStore::forget): freed blocks stay in glibc's arenas
            # otherwise, and the process does not shrink.
            malloc_trim(0)

    cdef void _adopt(self, LayerTables* tables):
        """Take ownership of detached tables, freed in ``__dealloc__``.

        ``tables`` comes from ``unique_ptr.release()``; null is a no-op.
        """
        if tables is NULL:
            return
        if self._released is not NULL:
            del self._released
        self._released = tables

    @property
    def holds_tables(self):
        """Whether released tables are kept here for a view still alive.

        Returns
        -------
        bool
            True after the layout released this layer while a view of it
            was held; False while the layer is in the database.
        """
        return self._released is not NULL


cdef class _ColumnSpan:
    """One engine column exported zero-copy to numpy, holding its owner.

    A buffer exporter: ``numpy.asarray(span)`` views ``data`` directly,
    and the array's ``base`` (a memoryview whose ``obj`` is this span)
    keeps the span, and so ``owner``, alive for as long as the array or
    any array or tensor made from it lives.

    Memory: one small object per column handed out, as the Cython array
    it replaces; nothing per value.
    """

    cdef readonly object owner
    cdef char* data
    cdef Py_ssize_t length[1]
    cdef Py_ssize_t itemsize[1]
    cdef bytes code

    def __getbuffer__(self, Py_buffer* view, int flags):
        # One contiguous, writable, one-dimensional run of `length` items.
        view.buf = self.data
        view.obj = self
        view.len = self.length[0] * self.itemsize[0]
        view.readonly = 0
        view.itemsize = self.itemsize[0]
        view.format = self.code
        view.ndim = 1
        view.shape = self.length
        view.strides = self.itemsize
        view.suboffsets = NULL
        view.internal = NULL

    def __releasebuffer__(self, Py_buffer* view):
        pass


cdef object _span(object owner, const void* data, size_t n,
                  Py_ssize_t itemsize, bytes code, dtype):
    """``n`` items at ``data`` as a numpy array whose base holds ``owner``.

    Parameters
    ----------
    owner : object
        What keeps ``data`` alive: the Layout's EngineMemory, or None
        where the caller copies the array at once.
    data : const void*
        The first item.
    n : size_t
        The item count.
    itemsize : Py_ssize_t
        Bytes per item.
    code : bytes
        The item's buffer format code ("I", "q", "d", ...).
    dtype : numpy.dtype
        The same type, for the empty array.

    Returns
    -------
    numpy.ndarray
        A zero-copy view; an empty array of ``dtype`` when ``n`` is 0
        (an empty vector may hold no buffer at all).
    """
    if n == 0:
        return _np.empty(0, dtype=dtype)
    cdef _ColumnSpan span = _ColumnSpan.__new__(_ColumnSpan)
    span.owner = owner
    span.data = <char*>data
    span.length[0] = <Py_ssize_t>n
    span.itemsize[0] = itemsize
    span.code = code
    return _np.asarray(span)


cdef object _view_u32(const vector[uint32_t]& v, object owner):
    """One uint32 column, zero-copy, held by ``owner`` (see `_span`)."""
    return _span(owner, v.data(), v.size(), 4, b"I", _np.uint32)


cdef object _view_u8(const vector[uint8_t]& v, object owner):
    """One uint8 column, zero-copy, held by ``owner`` (see `_span`)."""
    return _span(owner, v.data(), v.size(), 1, b"B", _np.uint8)


cdef object _view_u64(const vector[uint64_t]& v, object owner):
    """One uint64 column, zero-copy, held by ``owner`` (see `_span`)."""
    return _span(owner, v.data(), v.size(), 8, b"Q", _np.uint64)


cdef object _copy_i64(const vector[int64_t]& v):
    """One int64 column, copied (the vector may not outlive the call)."""
    return _np.array(_span(None, v.data(), v.size(), 8, b"q", _np.int64))


cdef object _copy_f32(const vector[float]& v):
    """One float32 column, copied."""
    return _np.array(_span(None, v.data(), v.size(), 4, b"f", _np.float32))


cdef object _view_f64(const vector[double]& col, object owner):
    """One float64 column, zero-copy, held by ``owner`` (see `_span`).

    The transform columns -- magnification and angle -- are the only
    floats the reader hands out, and `cell_trans_columns` copies them
    (their vectors reallocate as the variant registry grows). Neither is a coordinate, so neither
    follows the run's width and neither needs the narrow/wide branch
    `_view_coord` exists for.
    """
    return _span(owner, col.data(), col.size(), 8, b"d", _np.float64)


cdef object _view_coord(const CoordColumn& col, bint narrow, object owner):
    """One coordinate column, at the run's width, held by ``owner``.

    `narrow` comes from the DATABASE, not from the column: the width is a
    run-wide choice and an empty column carries no evidence of its own.
    """
    if narrow:
        return _span(owner, col.v32.data(), col.size(), 4, b"i", _np.int32)
    return _span(owner, col.v64.data(), col.size(), 8, b"q", _np.int64)


cdef extern from "io/stream_reader.hpp" namespace "davinci::io":
    cdef enum ImageModeC "davinci::io::ImageMode":
        ImageMode_Stream "davinci::io::ImageMode::Stream"
        ImageMode_Map "davinci::io::ImageMode::Map"
        ImageMode_Copy "davinci::io::ImageMode::Copy"
    void set_image_mode_c "davinci::io::set_image_mode"(ImageModeC mode)
    ImageModeC image_mode_c "davinci::io::image_mode"()
    ImageModeC choose_image_mode_c "davinci::io::choose_image_mode"(
        uint64_t file_bytes, cpp_bool compressed, uint64_t free_bytes)


cdef extern from "io/gzip_utils.hpp" namespace "davinci::io":
    cpp_bool has_gzip_magic_c "davinci::io::has_gzip_magic"(const string& path) except +


_IMAGE_MODES = {"stream": ImageMode_Stream, "map": ImageMode_Map, "copy": ImageMode_Copy}


def set_image_mode(str mode):
    """How later opens hold a GDS layout's bytes: "stream", "map" or "copy".

    "stream": the probe streams the file and the reader maps it afterwards
    (a .gz inflated by both) -- the behaviour before the layout image.
    "map": the file is mapped (a .gz inflated once) and the probe walks the
    mapping. "copy": as "map", the plain file read whole into owned memory.
    Process-wide; the answers are the same in every mode.
    """
    if mode not in _IMAGE_MODES:
        raise ValueError(f"image mode {mode!r}: one of {sorted(_IMAGE_MODES)}")
    cdef int value = _IMAGE_MODES[mode]
    set_image_mode_c(<ImageModeC>value)


def choose_image_mode(path, free_bytes):
    """The image mode one open of ``path`` should use, from the run's budget.

    Parameters
    ----------
    path : str
        The layout file.
    free_bytes : int
        What the run can still hold resident: its memory ceiling less its
        reserve and the plan's predicted peak.

    Returns
    -------
    str
        "map" for a compressed file (inflated whole either way, so inflating
        once wins) or a plain file whose mapping fits ``free_bytes``;
        "stream" otherwise. Never "copy" (a switch only). The default open
        mode stays "stream" until a caller sets this choice.
    """
    import os
    if free_bytes < 0:
        raise ValueError("choose_image_mode: free_bytes must be >= 0")
    cdef string encoded = os.fsencode(path)
    cdef uint64_t size = os.path.getsize(path)
    cdef cpp_bool compressed = has_gzip_magic_c(encoded)
    cdef int got = <int>choose_image_mode_c(size, compressed, <uint64_t>free_bytes)
    for name, value in _IMAGE_MODES.items():
        if <int>value == got:
            return name
    return "stream"


def image_mode():
    """The image mode later opens use (see set_image_mode)."""
    cdef int m = <int>image_mode_c()
    for name, value in _IMAGE_MODES.items():
        if <int>value == m:
            return name
    return "stream"


_CLASSIFIER_FIELDS = ("r_min", "r_hier", "r_strong", "f_small_points",
                      "f_small_polygons", "m_flat_bytes", "top_share_eps",
                      "reuse_on_polygons", "bytes_per_point",
                      "bytes_per_polygon")


def classify_layers(totals, thresholds, hierarchy_usable=True):
    """Each layer's form -- flat, hier or undetermined -- from counts alone.

    Parameters
    ----------
    totals : dict
        ``Layout.layer_totals(...)``: ``keys``, ``stored_polygons``,
        ``stored_points``, ``flat_polygons``, ``flat_points``,
        ``single_flat_polygons``.
    thresholds : dict
        The per-run thresholds (``r_min``, ``r_hier``, ``r_strong``,
        ``f_small_points``, ``f_small_polygons``, ``m_flat_bytes``,
        ``top_share_eps``, ``reuse_on_polygons``, ``bytes_per_point``,
        ``bytes_per_polygon``); a missing key keeps the C++ default, an
        unknown key raises ValueError.
    hierarchy_usable : bool
        False when the placements cannot be taken hierarchically (several
        tops, a non-orthogonal placement); every layer is then flat.

    Returns
    -------
    dict
        Per layer, in ``totals`` order: ``keys``, ``form`` (list of
        "flat" / "hier" / "undetermined"), ``reason`` (list of str),
        ``reuse``, ``top_share``, ``flat_bytes`` (float64 arrays).
        Abutment is not decided here: a "hier" layer is still audited.
    """
    unknown = set(thresholds) - set(_CLASSIFIER_FIELDS)
    if unknown:
        raise ValueError(f"classify_layers: unknown thresholds {sorted(unknown)}")
    cdef ClassifierThresholds t
    if "r_min" in thresholds: t.r_min = float(thresholds["r_min"])
    if "r_hier" in thresholds: t.r_hier = float(thresholds["r_hier"])
    if "r_strong" in thresholds: t.r_strong = float(thresholds["r_strong"])
    if "f_small_points" in thresholds:
        t.f_small_points = int(thresholds["f_small_points"])
    if "f_small_polygons" in thresholds:
        t.f_small_polygons = int(thresholds["f_small_polygons"])
    if "m_flat_bytes" in thresholds:
        t.m_flat_bytes = int(thresholds["m_flat_bytes"])
    if "top_share_eps" in thresholds:
        t.top_share_eps = float(thresholds["top_share_eps"])
    if "reuse_on_polygons" in thresholds:
        t.reuse_on_polygons = bool(thresholds["reuse_on_polygons"])
    if "bytes_per_point" in thresholds:
        t.bytes_per_point = float(thresholds["bytes_per_point"])
    if "bytes_per_polygon" in thresholds:
        t.bytes_per_polygon = float(thresholds["bytes_per_polygon"])

    keys = _np.asarray(totals["keys"], dtype=_np.uint32)
    columns = [_np.asarray(totals[name], dtype=_np.uint64) for name in (
        "stored_polygons", "stored_points", "flat_polygons", "flat_points",
        "single_flat_polygons")]
    cdef size_t n = keys.shape[0], i
    for column in columns:
        if column.shape[0] != n:
            raise ValueError("classify_layers: totals columns differ in length")
    cdef vector[LayerCountsRow] rows
    rows.resize(n)
    for i in range(n):
        rows[i].stored_polygons = columns[0][i]
        rows[i].stored_points = columns[1][i]
        rows[i].flat_polygons = columns[2][i]
        rows[i].flat_points = columns[3][i]
        rows[i].single_flat_polygons = columns[4][i]
    cdef vector[LayerFormDecision] out = classify_layers_c(
        rows, t, bool(hierarchy_usable))
    reuse = _np.empty(n, dtype=_np.float64)
    share = _np.empty(n, dtype=_np.float64)
    flat_bytes = _np.empty(n, dtype=_np.float64)
    forms = []
    reasons = []
    for i in range(n):
        forms.append(layer_form_name(out[i].form).decode("ascii"))
        reasons.append(layer_form_reason_name(out[i].reason).decode("ascii"))
        reuse[i] = out[i].reuse
        share[i] = out[i].top_share
        flat_bytes[i] = out[i].flat_bytes
    return {"keys": keys.copy(), "form": forms, "reason": reasons,
            "reuse": reuse, "top_share": share, "flat_bytes": flat_bytes}


cdef class Layout:
    """An open layout. Reading it logs what was found -- see the run log."""

    cdef LayoutDatabase* _db
    cdef str _path
    # A PlacementTree refers back to its layout weakly (no cycle through the
    # tree cache below).
    cdef object __weakref__
    # (layer, datatype) -> the Layer handed out for it. Held so forget_layer
    # can invalidate views into memory it is about to release.
    cdef dict _live
    # (layer, datatype, lay_type) -> weak references to the OTHER layers
    # that copied the handed-out Layer's views (the C++ route's adopted
    # read), invalidated with it (`_invalidate_with`).
    cdef dict _dependents
    # lay_id -> weak reference to that layer's LayerMemory, the owner its
    # column views hold. Weak: a layer with no view alive has none, and its
    # release frees the tables at once.
    cdef dict _layer_memory
    # THE REFERENCE REGISTRY. Columns and ids, so a reference layer can
    # name rows of a layer that owns them and reach the vertices through
    # this layout. It holds COLUMNS, not Layer objects -- see
    # davinci/store.py for why that is not a cycle.
    cdef object _store
    # WHICH TOP THE OPEN SETTLED ON, as cell ids. None until
    # davinci.layout.Layout decides -- see chosen_top_cells below.
    cdef object _chosen_top_cells
    # THE LAYOUT'S PLACEMENT TREE and the flatten plan built from it, kept
    # by davinci.placement: both are facts about the layout, built once and
    # shared by every layer of it rather than once per layer.
    cdef public object _tree_cache
    # THE OWNER OF `_db` (EngineMemory): this Layout and every column view
    # it handed out hold it, and the last of them deletes the database.
    # `_db` here is a borrowed pointer, valid while this Layout lives.
    cdef readonly EngineMemory memory

    def __cinit__(self, path):
        cdef string encoded = str(path).encode("utf-8")
        from davinci.store import LayerStore
        self._path = str(path)
        self._live = {}
        self._dependents = {}
        self._layer_memory = {}
        self._store = LayerStore()
        self._chosen_top_cells = None
        self._tree_cache = None
        # THE MAGIC DECIDES, NOT THE NAME. A corpus contains GDS files named
        # .oas -- eight real tapeout submissions here -- and dispatching on
        # the extension refuses a file every other tool reads. The name is a
        # hint; the first bytes are the fact. Both are reported when they
        # disagree, because a file that lies about itself is worth knowing
        # about even when it can still be read.
        cdef LayoutFormat found = detect_layout_format(encoded)
        cdef LayoutFormat claimed = layout_format_from_name(encoded)
        if found != claimed and claimed != LayoutFormat_Unknown:
            log_info((
                f"format: {self._path} is named like "
                f"{layout_format_name(claimed).decode()} but its magic says "
                f"{layout_format_name(found).decode()}"
                + ("; reading it as what it is"
                   if found != LayoutFormat_Unknown else "")
            ).encode("utf-8"))
        if found == LayoutFormat_Unknown:
            raise RuntimeError(
                f"{self._path}: not a layout this reader recognises -- its "
                f"first bytes are neither a GDS HEADER record nor the OASIS "
                f"magic"
                + (f", and the name claims "
                   f"{layout_format_name(claimed).decode()}"
                   if claimed != LayoutFormat_Unknown else ""))
        if found == LayoutFormat_Oasis:
            self._db = LayoutDatabase.probe_oasis_alloc(encoded)
        else:
            # Opening PROBES the file -- see LayoutDatabase::probe_file.
            self._db = LayoutDatabase.probe_file_alloc(encoded)
        # THE DATABASE BELONGS TO `memory`, not to this object: every view
        # handed out holds it too, so the last of them frees it.
        self.memory = EngineMemory.__new__(EngineMemory)
        self.memory._db = self._db
        # The open itself now carries the hierarchy: the probe collects every
        # instance/AREF record as it passes it, and the C++ side uniquifies
        # the (cell, transform) combinations into cell_trans and lays the
        # rows into the instance tables before this constructor returns --
        # for BOTH modes, both formats. There is no second walk to trigger
        # here and no setting to consult.

    @property
    def path(self):
        """The path this layout was opened from."""
        return self._path

    @property
    def store(self):
        """The reference registry: ids in, columns out.

        A reference layer resolves through THIS layout's store, and an
        id means nothing outside it -- which is why the store lives on
        the layout rather than being global.
        """
        return self._store

    @property
    def dbu(self):
        """Database units per micron, an integer (1000 on a nanometre grid)."""
        return self._db.dbu()

    @property
    def coord_width(self):
        """"int32" or "int64" -- ONE choice for the whole run, every column."""
        return coord_width_name(self._db.coord_width()).decode("ascii")

    @property
    def max_abs_coord(self):
        """Widest |x-or-y| the file holds -- sanctioned open product 1,
        the number the dynamic width was decided from."""
        return self._db.max_abs_coord()

    @property
    def cell_count(self):
        """How many cells the file defines."""
        return self._db.cells().size()

    @property
    def top_cell(self):
        """The name of the file's first top cell, or None when it has none."""
        cdef const vector[CellId]* tops = &self._db.top_cells()
        if tops.size() == 0:
            return None
        return self._db.cells()[tops.at(0)].name.decode("utf-8")

    @property
    def top_cells(self):
        """The names of every top cell of the file; ``top_cell`` is the first."""
        cdef const vector[CellId]* tops = &self._db.top_cells()
        return [self._db.cells()[tops.at(i)].name.decode("utf-8")
                for i in range(tops.size())]

    @property
    def chosen_top_cells(self):
        """The cell ids the open settled on as THIS run's top, or None.

        Returns
        -------
        list of int or None
            One id ordinarily; several only when the chosen name is
            carried by duplicate cells. None when nothing has decided,
            which is every direct use of this class.

        Notes
        -----
        WRITTEN BY `davinci.layout.Layout`, READ BY THE FLATTEN PLAN.
        `top_cells` above is the FILE's answer -- every cell nothing
        references -- and a testbench layout has 37 of them, one per
        rule sub-case. Which of those the run is about is a decision
        the caller made at `Layout(path, top_cell="NAME")`, and the
        plan cannot re-derive it from the graph: nothing in the file
        distinguishes the chosen top from its 36 siblings.

        IT LIVES HERE because a Layer reaches its layout as this
        object, not as the python wrapper -- so this is the only place
        every consumer of the plan can see.
        """
        return self._chosen_top_cells

    @chosen_top_cells.setter
    def chosen_top_cells(self, value):
        """Record the settled top.

        Parameters
        ----------
        value : sequence of int or None
            Cell ids, or None to say nothing has been decided.

        Raises
        ------
        ValueError
            If a cell id is not one of this layout's cells.
        """
        # A NEW TOP IS A NEW TREE: levels, reach and counts all hang off it.
        self._tree_cache = None
        if value is None:
            self._chosen_top_cells = None
            return
        ids = [int(v) for v in value]
        n = self._db.cells().size()
        for cid in ids:  # loop-ok: fixed
            if cid < 0 or cid >= n:
                raise ValueError(
                    f"chosen top cell id {cid} is not a cell of this "
                    f"layout ({n} cells)")
        self._chosen_top_cells = ids

    def set_read_scope(self, reach):
        """Decode only the cells ``reach`` flags in every later polygon read.

        Parameters
        ----------
        reach : array-like of bool or None
            One flag per cell id (``cell_count`` of them): True for a cell
            the chosen top reaches. None decodes every cell again.

        Raises
        ------
        ValueError
            If ``reach`` does not hold one flag per cell.

        Notes
        -----
        WRITTEN BY `davinci.layout.Layout` when the chosen top does not
        reach every cell, before the first read. A polygon read then
        decodes the reached cells alone, and the extent's per-cell boxes
        bound them alone; label reads still decode every cell. A layer
        read earlier keeps what it decoded. Memory: one byte a cell.
        """
        cdef vector[uint8_t] scope
        if reach is not None:
            flags = _np.ascontiguousarray(reach, dtype=bool)
            if flags.ndim != 1 or flags.shape[0] != self._db.cells().size():
                raise ValueError(
                    f"read scope: {flags.size} flags for "
                    f"{self._db.cells().size()} cells")
            scope = flags.view(_np.uint8).tolist()
        self._db.set_read_scope(scope)

    @property
    def cells(self):
        """The design's cell table -- see davinci.cells.Cells.

        Separate from a layer read on purpose: which cells exist, and which
        carry geometry, is a fact about the DESIGN. A layer's arrays are a
        fact about that layer.
        """
        from davinci.cells import Cells
        cdef size_t n = self._db.cells().size()
        cdef size_t i
        names = [self._db.cells()[i].name.decode("utf-8") for i in range(n)]
        local_polys = _np.empty(n, dtype=_np.uint64)
        local_verts = _np.empty(n, dtype=_np.uint64)
        for i in range(n):
            local_polys[i] = self._db.cells()[i].local_element_count
            local_verts[i] = self._db.cells()[i].local_vertex_count
        return Cells(self, names, local_polys, local_verts)

    def _cells_with_geometry(self, int layer, int datatype=0):
        """Cells carrying geometry on that layer. Updated by the layer read;
        zero for a layer never read, and zero again once it is forgotten."""
        cdef GeometryStore* store = &self._db.geometry()
        cdef uint32_t lay_id = store.layers.find(
            <uint16_t>layer, <uint16_t>datatype, LayerType_Polygon)
        if lay_id == kInvalidHierarchyId:
            return 0
        cdef const LayerTables* tables = store.find_layer(lay_id)
        if tables == NULL:
            return 0
        return tables.cells_with_content

    def _cells_with_labels(self, int layer, int texttype=0):
        """Cells carrying labels on that text layer. Updated by the label
        read, the same way."""
        cdef GeometryStore* store = &self._db.geometry()
        cdef uint32_t lay_id = store.layers.find(
            <uint16_t>layer, <uint16_t>texttype, LayerType_Text)
        if lay_id == kInvalidHierarchyId:
            return 0
        cdef const LayerTables* tables = store.find_layer(lay_id)
        if tables == NULL:
            return 0
        return tables.cells_with_content

    def totals(self):
        """(polygons, edges) counted across every cell's local geometry."""
        cdef uint64_t polygons = 0
        cdef uint64_t edges = 0
        cdef size_t i
        for i in range(self._db.cells().size()):
            polygons += self._db.cells()[i].local_element_count
            edges += self._db.cells()[i].local_vertex_count
        return polygons, edges

    def probe_counts(self):
        """The open's counts per cell and layer, as a layer read will hold them.

        Taken by the probe at open, before any layer is read and without
        building a shape: per cell and per layer key, the polygons a read
        keeps and their points (repeated and closing points dropped, rings
        under three points or of zero area refused, OASIS repetitions
        multiplied by their copies, never expanded). Exact for closed
        shapes; the outline points of stroked paths and of OASIS trapezoids
        and circles are estimated, and ``estimated_points`` says how many.
        Counts are LOCAL: a cell placed many times counts once.

        Returns
        -------
        dict of numpy.ndarray
            CSR by cell id: ``cell_offsets`` (uint64, cells + 1), ``keys``
            (uint32, ``layer << 16 | datatype``), ``polygons``, ``points``,
            ``estimated_points`` (uint64); the same for labels:
            ``label_offsets``, ``label_keys``, ``texts``; and per cell
            ``placements`` (placement rows, an array one row) and ``sites``
            (child images those rows place one level down). All copies.
            O(cells + pairs).
        """
        cdef const vector[CellRecord]* cells = &self._db.cells()
        cdef size_t n = cells.size()
        cdef size_t i, j, nnz = 0, nlab = 0
        for i in range(n):
            nnz += cells[0][i].local_layer_tallies.size()
            nlab += cells[0][i].local_label_tallies.size()
        offsets = _np.empty(n + 1, dtype=_np.uint64)
        keys = _np.empty(nnz, dtype=_np.uint32)
        polygons = _np.empty(nnz, dtype=_np.uint64)
        points = _np.empty(nnz, dtype=_np.uint64)
        estimated = _np.empty(nnz, dtype=_np.uint64)
        label_offsets = _np.empty(n + 1, dtype=_np.uint64)
        label_keys = _np.empty(nlab, dtype=_np.uint32)
        texts = _np.empty(nlab, dtype=_np.uint64)
        placements = _np.empty(n, dtype=_np.uint64)
        sites = _np.empty(n, dtype=_np.uint64)
        boxes = _np.empty((nnz, 4), dtype=_np.int64)
        box_area = _np.empty(nnz, dtype=_np.float64)
        cdef int64_t[:, ::1] bx = boxes
        cdef double[::1] ba = box_area
        cdef uint64_t[::1] off = offsets
        cdef uint32_t[::1] k = keys
        cdef uint64_t[::1] pg = polygons
        cdef uint64_t[::1] pt = points
        cdef uint64_t[::1] es = estimated
        cdef uint64_t[::1] loff = label_offsets
        cdef uint32_t[::1] lk = label_keys
        cdef uint64_t[::1] tx = texts
        cdef uint64_t[::1] pl = placements
        cdef uint64_t[::1] st = sites
        cdef size_t row = 0, lrow = 0
        cdef const CellRecord* cell
        for i in range(n):
            cell = &cells[0][i]
            off[i] = row
            loff[i] = lrow
            for j in range(cell.local_layer_tallies.size()):
                k[row] = cell.local_layer_tallies[j].key
                pg[row] = cell.local_layer_tallies[j].polygons
                pt[row] = cell.local_layer_tallies[j].points
                es[row] = cell.local_layer_tallies[j].estimated_points
                bx[row, 0] = cell.local_layer_tallies[j].x0
                bx[row, 1] = cell.local_layer_tallies[j].y0
                bx[row, 2] = cell.local_layer_tallies[j].x1
                bx[row, 3] = cell.local_layer_tallies[j].y1
                ba[row] = cell.local_layer_tallies[j].shape_box_area
                row += 1
            for j in range(cell.local_label_tallies.size()):
                lk[lrow] = cell.local_label_tallies[j].key
                tx[lrow] = cell.local_label_tallies[j].texts
                lrow += 1
            pl[i] = cell.placement_rows
            st[i] = cell.placement_sites
        off[n] = row
        loff[n] = lrow
        return {
            "cell_offsets": offsets, "keys": keys, "polygons": polygons,
            "points": points, "estimated_points": estimated,
            "label_offsets": label_offsets, "label_keys": label_keys,
            "texts": texts, "placements": placements, "sites": sites,
            "box": boxes, "shape_box_area": box_area,
        }

    def layer_totals(self, multiplicity):
        """Per-layer totals of the probe's counts under one multiplicity.

        Parameters
        ----------
        multiplicity : numpy.ndarray
            Flat appearances of each cell under the chosen top, one integer per cell
            (``PlacementTree.multiplicity()``); 0 for a cell outside it.

        Returns
        -------
        dict
            Sorted by key: ``keys`` (uint32), ``stored_polygons``,
            ``stored_points`` (each cell once), ``flat_polygons``,
            ``flat_points`` (count x multiplicity, summed exactly -- nothing
            is expanded), ``estimated_flat_points`` (the estimated part of
            ``flat_points``), ``single_flat_polygons`` (the part of
            ``flat_polygons`` in cells placed once), ``cells`` (cells
            carrying the key), all uint64; and ``overflow`` (bool), set when
            a flat sum passed 2**63 - 1 and the sums wrapped.

        Raises
        ------
        ValueError
            When the multiplicity has a negative entry or the wrong length.
        """
        m = _np.ascontiguousarray(multiplicity)
        if m.ndim != 1 or (m.size and m.min() < 0):
            raise ValueError("layer totals: multiplicity must be one "
                             "non-negative count per cell")
        m = m.astype(_np.uint64, copy=False)
        cdef uint64_t[::1] mv = m
        cdef LayerCountTotals t
        cdef const uint64_t* data = &mv[0] if mv.shape[0] > 0 else NULL
        try:
            t = self._db.layer_count_totals(data, <size_t>mv.shape[0])
        except Exception as exc:  # the C++ length check
            raise ValueError(str(exc)) from None
        return {
            # Copied while `t` lives: the views below borrow its vectors.
            "keys": _np.array(_view_u32(t.keys, None), dtype=_np.uint32),
            "stored_polygons": _np.array(_view_u64(t.stored_polygons, None)),
            "stored_points": _np.array(_view_u64(t.stored_points, None)),
            "flat_polygons": _np.array(_view_u64(t.flat_polygons, None)),
            "flat_points": _np.array(_view_u64(t.flat_points, None)),
            "estimated_flat_points": _np.array(
                _view_u64(t.estimated_flat_points, None)),
            "single_flat_polygons": _np.array(
                _view_u64(t.single_flat_polygons, None)),
            "cells": _np.array(_view_u64(t.cells, None)),
            "overflow": bool(t.overflow),
        }

    def read_cost(self, int layer, int datatype=0):
        """Return table bytes and decode work for a polygon read.

        The dictionary holds ``bytes_held`` (8/16 bytes per point at the
        current int32/int64 width, plus 16 per polygon),
        ``points_to_decode``, ``span_bytes_to_walk`` and ``cells``. The
        last two count the reader's candidate cells, including cells with
        no recorded layer keys. The active read scope applies.

        Counts come from the probe's local tallies, once per cell, without
        accessing the source or reading a layer. Estimated point counts
        remain estimates. Costs describe a fresh read even if this layer
        is already held. Invalid layer/datatype values raise ValueError;
        counts beyond uint64 raise OverflowError.
        """
        if not 0 <= layer <= 65535 or not 0 <= datatype <= 65535:
            raise ValueError("read cost: layer and datatype must be in 0..65535")
        cdef uint32_t key = (<uint32_t>layer << 16) | <uint32_t>datatype
        cdef LayerReadCost cost = self._db.read_cost(key, NULL)
        return {
            "bytes_held": cost.bytes_held,
            "points_to_decode": cost.points_to_decode,
            "span_bytes_to_walk": cost.span_bytes_to_walk,
            "cells": cost.cells,
        }

    def read_layer(self, int layer, int datatype=0):
        """Read one layer and return it as a Layer.

        Parameters
        ----------
        layer : int
            The GDS layer number.
        datatype : int, optional
            The datatype; 0 when omitted.

        Returns
        -------
        Layer
            A polygon layer over the rows just decoded.

        Raises
        ------
        RuntimeError
            When this layer was already read: a second handle onto the
            same arrays would be invalidated by forgetting the first. The
            layer the first read returned is still valid (``forget()``
            does not release a read); reuse it.

        Notes
        -----
        Unlike opening the file, this is NOT lazy -- asking for a layer
        decodes it. The rows go into THIS LAYER'S OWN edge and polygon
        tables, and no other layer's.

        Returns a Layer, NOT counts. A count is the length of a column and
        can be had at any time from `layer.size`; returning counts from the
        read made it report on itself, and made numbers that describe the
        whole layer look like "what this call just added".

        Cells are not returned either. Which cells carry geometry is a fact
        about the DESIGN, not about a layer's arrays -- it lives in
        `layout.cells`, which this read updates.

        Every layer read from a layout is lay_type "polygon".

        THE READ IS ALSO WHAT REGISTERS THE LAYER as something a
        reference can point at: it takes a registry id from this
        layout's store and keeps it.
        """
        # A READ IS A READ (user directive 2026-08-20): decoding a layer
        # populates that layer's tables and nothing else.
        from davinci.arrays import PolygonArray
        from davinci.layer import Layer

        cdef uint32_t key = (<uint32_t>layer << 16) | (<uint32_t>datatype)
        cdef bint was_narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        cdef LayerRead done = read_layer(self._db[0], key)
        if was_narrow:
            self._after_promotion()

        cdef GeometryStore* store = &self._db.geometry()
        cdef const LayerTables* tables = store.find_layer(done.lay_id)
        if tables == NULL:
            raise RuntimeError(
                f"layer {layer}/{datatype} read but has no tables")

        cdef bint narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        cdef const PolygonContent* content = &(<LayerTables*>tables).polygon()
        owner = self._layer_owner(done.lay_id)

        # RAGGED VERTICES, the one annotation every polygon layer uses --
        # read from a file or produced by a flatten. `sizes` cuts the
        # vertex stream into rings; there is no edge table, because an
        # edge is vertex i to vertex i+1 of the same ring and building
        # that on demand is a shift rather than a table three times the
        # size.
        polys = PolygonArray(
            _view_u32(content.polygons.cell_trans_id, owner),
            _view_u32(content.polygons.vertex_count, owner),
        )
        obj = Layer.from_vertices(
            layer, datatype,
            _view_coord(content.verts.x, narrow, owner),
            _view_coord(content.verts.y, narrow, owner),
            _view_u32(content.polygons.vertex_count, owner),
            polygon_array=polys, layout=self)
        obj._register(self._store, True)
        self._track(layer, datatype, "polygon", obj)
        return obj

    cdef _after_promotion(self):
        """Rebind what this layout holds at int32, if the last read widened.

        A read that meets a coordinate past the narrow bound widens every
        table of the run to int64 (``LayoutDatabase::promote``), keeping
        the int32 buffers it replaces so that every view made before it
        stays right. What THIS object holds is brought to the new width
        here, once, so a later command sees one width:

        * every read polygon layer's store record is rebound to int64
          views of its widened tables -- no copy; the Layer handles over
          it take those views on their next use
          (``Layer._at_run_width``), and a generated layer widens there;
        * the placement tree and flatten plan cache is dropped, so the
          next plan is built from the widened placement tables.

        Called after every read that started narrow; does nothing unless
        the read promoted -- one width test per read otherwise. Cost of
        a promotion: O(read layers) views, no geometry copied.
        """
        cdef GeometryStore* store
        cdef uint32_t lay_id
        cdef const LayerTables* tables
        cdef const PolygonContent* content
        if coord_width_name(self._db.coord_width()) == b"int32":
            return
        self._tree_cache = None
        store = &self._db.geometry()
        for record in self._store.originals("polygon"):  # loop-ok: reads
            lay_id = store.layers.find(
                <uint16_t>record.layer, <uint16_t>record.datatype,
                LayerType_Polygon)
            if lay_id == kInvalidHierarchyId:
                continue
            tables = store.find_layer(lay_id)
            if tables == NULL:
                continue
            content = &(<LayerTables*>tables).polygon()
            owner = self._layer_owner(lay_id)
            record.x = _view_coord(content.verts.x, False, owner)
            record.y = _view_coord(content.verts.y, False, owner)

    cdef LayerMemory _layer_owner(self, uint32_t lay_id):
        """The LayerMemory the column views of layer ``lay_id`` hold.

        Parameters
        ----------
        lay_id : uint32_t
            The layer's id in the database's layer registry.

        Returns
        -------
        LayerMemory
            The live one if any view of the layer still holds it, else a
            new one, remembered weakly. O(1).
        """
        ref = self._layer_memory.get(lay_id)
        cdef LayerMemory owner = None if ref is None else ref()
        if owner is None:
            owner = LayerMemory.__new__(LayerMemory)
            owner.memory = self.memory
            self._layer_memory[lay_id] = _weakref.ref(owner)
        return owner

    cdef _track(self, int layer, int datatype, str lay_type, obj):
        """Remember a handle WEAKLY so forget can invalidate it.

        Weak on purpose: the Layer holds a strong reference back to this
        layout, so a strong map here would be a reference cycle -- every
        Layer ever handed out would stay alive until a collection ran, which
        is the opposite of what forget is for. A dropped Layer dies at once
        and simply falls out of this map.
        """
        self._live[(layer, datatype, lay_type)] = _weakref.ref(obj)

    def _invalidate_with(self, int layer, int datatype, str lay_type, obj,
                         own_id=None):
        """Have ``_forget`` of this layer invalidate ``obj`` too.

        For a layer that COPIED the views of the handle this layout handed
        out -- the C++ route's adopted read (``davinci.cpproute``) holds the
        same column views under its own slots. Forgetting released the
        memory under them while the copy stayed valid and went on reading
        it. Weak, like ``_track``.

        ``own_id`` is the registry id of a record ``obj`` registered over
        those same views -- a generated owner such as the flatten of rows
        already flat. ``_forget`` drops that record too, so a reference
        into ``obj`` raises as one into the read does, instead of reading
        the released memory through the record.

        PRUNED ON EVERY APPEND: an entry whose layer has died and whose own
        record is gone has nothing left to invalidate or drop, so it goes.
        One entry for a dead layer whose record a reference still claims
        stays -- the release must still drop that record. Without this a
        flatten of a read left ~150 B here per call for the layout's life.
        O(live entries of this layer) per append.
        """
        key = (layer, datatype, lay_type)
        kept = [(ref, kept_id)
                for ref, kept_id in self._dependents.get(key, ())
                if ref() is not None
                or (kept_id is not None and self._store.is_live(kept_id))]
        kept.append((_weakref.ref(obj), own_id))
        self._dependents[key] = kept

    def _dependent_count(self, int layer, int datatype, str lay_type):
        """How many entries ``_invalidate_with`` holds for one layer.

        Returns
        -------
        int
            Live and pending entries for ``(layer, datatype, lay_type)``.
            A diagnostic: what the release of that layer has to visit.
        """
        return len(self._dependents.get((layer, datatype, lay_type), ()))

    def _forget(self, int layer, int datatype, str lay_type):
        """Release one layer. THE ENGINE'S PRIMITIVE, not a public call.

        Invalidates EVERY handle for this layer, not just the caller's: two
        reads hand out two Layers over the same buffer, and one forgetting
        must not leave the other reading released memory.

        `Layer.forget()` no longer reaches here (ruling of 2026-08-26): a
        layer that owns rows may be named by any number of reference
        layers, so the public call refuses rather than releasing memory
        behind their backs. This stays because the capability is real and
        the release path is what returns pages to the OS -- and it drops
        the store's record first, so no reference is left holding a
        window onto memory the allocator has taken back.

        A BARE VIEW IS NOT A HANDLE, and cannot be invalidated: an array
        taken from ``layer.x`` before the release still points at the
        tables. So when one is alive the tables are not freed but moved to
        the LayerMemory the view holds, and go with the last view; the
        pages come back then rather than now. Returns True when the layer
        held tables, whichever way they went.
        """
        cdef LayerType want
        if lay_type == "polygon":
            want = LayerType_Polygon
        elif lay_type == "edge":
            want = LayerType_Edge
        elif lay_type == "edge_pair":
            want = LayerType_EdgePair
        elif lay_type == "text":
            want = LayerType_Text
        else:
            raise ValueError(f"unknown lay_type {lay_type!r}")

        ref = self._live.pop((layer, datatype, lay_type), None)
        if ref is not None:
            stale = ref()
            if stale is not None:
                stale._invalidate()
        for ref, own_id in self._dependents.pop((layer, datatype, lay_type),
                                                ()):
            if own_id is not None:
                self._store.drop_generated(own_id)
            stale = ref()
            if stale is not None:
                stale._invalidate()
        self._store.drop(layer, datatype, lay_type)

        cdef uint32_t key = (<uint32_t>layer << 16) | (<uint32_t>datatype)
        cdef uint32_t lay_id = self._db.geometry().layers.find(
            <uint16_t>layer, <uint16_t>datatype, want)
        ref = self._layer_memory.pop(lay_id, None)
        cdef LayerMemory holder = None if ref is None else ref()
        cdef LayerTables* tables = NULL
        if holder is not None:
            # A COLUMN VIEW OF THIS LAYER IS STILL ALIVE -- a bare `layer.x`
            # kept by a caller, or a handle that copied the columns. Its
            # memory must not be freed under it: the tables leave the
            # database (a re-read builds new ones) and go to the owner the
            # views hold, freed with the last of them.
            tables = self._db.detach_layer(key, want).release()
            holder._adopt(tables)
            return tables is not NULL
        # No view is alive: the engine drops the tables and malloc_trim
        # returns the pages. There is deliberately NO gc.collect() here
        # (removed 2026-09-16): it walked the whole interpreter heap on every
        # release and freed nothing the drop had not already freed --
        # measured on a 1.64 M-polygon layer, RSS after release identical
        # with and without it -- while being 99% of the cost of releasing a
        # small layer.
        return self._db.forget_layer(key, want)

    def instance_columns(self):
        """The single-placement table, as zero-copy views.

        One row per SREF record, as the file states it, emitted at open.
        Levels are stored nowhere: a consumer that needs them derives them
        from the tables (Layout.hier_depth, or a longest-path levelization
        where the schedule needs it).
        """
        cdef GeometryStore* store = &self._db.geometry()
        cdef bint narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        return {
            "instance_id": _view_u64(store.design.instances.instance_id,
                                     self.memory),
            "ref_cell_trans_id":
                _view_u32(store.design.instances.ref_cell_trans_id,
                          self.memory),
            "parent_cell_trans_id":
                _view_u32(store.design.instances.parent_cell_trans_id,
                          self.memory),
            "x": _view_coord(store.design.instances.x, narrow, self.memory),
            "y": _view_coord(store.design.instances.y, narrow, self.memory),
        }

    def array_instance_columns(self):
        """The AREF lattice table, as zero-copy views, UNEXPANDED.

        One row stands for columns*rows placements of one variant.
        """
        cdef GeometryStore* store = &self._db.geometry()
        cdef bint narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        return {
            "instance_id": _view_u64(store.design.arrays.instance_id,
                                     self.memory),
            "ref_cell_trans_id":
                _view_u32(store.design.arrays.ref_cell_trans_id, self.memory),
            "parent_cell_trans_id":
                _view_u32(store.design.arrays.parent_cell_trans_id,
                          self.memory),
            "columns": _view_u32(store.design.arrays.columns, self.memory),
            "rows": _view_u32(store.design.arrays.rows, self.memory),
            "x": _view_coord(store.design.arrays.x, narrow, self.memory),
            "y": _view_coord(store.design.arrays.y, narrow, self.memory),
            # THE LATTICE VECTORS. Without them a row states how MANY
            # placements it stands for and never where they are, so an
            # unexpanded AREF cannot be placed at all -- and the AREFs are the
            # via fill arrays, ~10 M vias on a GF180 shuttle. Stored already;
            # this only hands out the same zero-copy view as every column
            # above.
            "col_step_x": _view_coord(store.design.arrays.col_step_x, narrow,
                                      self.memory),
            "col_step_y": _view_coord(store.design.arrays.col_step_y, narrow,
                                      self.memory),
            "row_step_x": _view_coord(store.design.arrays.row_step_x, narrow,
                                      self.memory),
            "row_step_y": _view_coord(store.design.arrays.row_step_y, narrow,
                                      self.memory),
        }

    def variant_edges(self):
        """The deduplicated variant edge list, zero-copy: one
        (parent_cell_trans_id, ref_cell_trans_id) pair per DISTINCT
        relation, a free by-product of the open's emission loop. basilisk:
        8.38M rows -> ~600 entries. The cell graph is built from THIS --
        the row tables are never touched for it.
        """
        cdef GeometryStore* store = &self._db.geometry()
        return {
            "parent_cell_trans_id": _view_u32(store.design.edge_parent_ct,
                                              self.memory),
            "ref_cell_trans_id": _view_u32(store.design.edge_ref_ct,
                                           self.memory),
        }

    def cell_trans_columns(self):
        """The VARIANT table: per cell-transform variant, its linear part.

        A variant is (cell, LINEAR transform) -- magnification, rotation,
        mirroring -- with translation left on the placement, which is what
        keeps a cell placed a million times to one variant.

        THE UNIQUIFIED LIST, built at open: every (cell, transform)
        combination the file's instance/AREF records actually use, plus the
        identity variant of every cell that places or carries something.
        The instance tables store origins RAW, in the parent cell's own
        frame; composing those offsets down the tree therefore requires each
        variant's linear part -- without it a rotated or mirrored parent
        places its children along the wrong axes, and the geometry lands
        somewhere else entirely while the placement COUNT stays exactly
        right, which is the worst way for it to be wrong.

        mag and angle are FLOAT64, IN THEIR OWN UNITS -- a doubling is
        2.0 and a quarter turn is 90.0; mirror is boolean; cell is
        uint32.

        ALL FOUR ARE COPIES, unlike every other column the reader hands
        out. The registry GROWS with every layer read (a read interns
        the identity variant of each cell it finds content in), and its
        vectors reallocate as they grow, so a view taken before a read
        would go on reading the block the vector freed -- the database
        is alive, but the old block is not, and the view's owner cannot
        help. A copy keeps the contract every other column holds: an
        array reads the values it was taken with. It costs 17 bytes per
        variant (8 + 8 + 1, plus the 4 of `cell` it always cost), and a
        design has hundreds to thousands of variants.

        THERE IS NO `scale` KEY and no scaling. Both were stored as
        value x dbu until 2026-08-22, which bought nothing: neither is a
        coordinate under R9's species rule, both are authorised floats
        under R5, and the scaling only added a quantization and a unit
        nobody could read. Every angle a layout is built from -- the
        quarter turns and the eighth turns -- is exact in binary
        floating point, and so is 1.0, so the orthogonal classification
        and the composition of orthogonal transforms stay exact.
        """
        cdef GeometryStore* store = &self._db.geometry()
        cdef vector[CellTransRecord] recs = store.design.variants.records()
        cdef size_t i
        cdef size_t n = recs.size()
        cell = _np.empty(n, dtype=_np.uint32)
        for i in range(n):
            cell[i] = recs[i].cell
        # Each view is copied at once, while its vector is still the one
        # it views; no owner is needed for a view that does not outlive
        # this call.
        return {"cell": cell,
                "mag": _view_f64(store.design.variants.mag_column(),
                                 None).copy(),
                "angle": _view_f64(store.design.variants.angle_column(),
                                   None).copy(),
                "mirror": _view_u8(store.design.variants.mirror_column(),
                                   None).astype(_np.bool_)}

    def read_labels(self, int layer, int texttype=0):
        """Read one TEXT layer and return it as a Layer of lay_type "text".

        Parameters
        ----------
        layer : int
            The GDS layer number.
        texttype : int, optional
            The text type; 0 when omitted.

        Returns
        -------
        Layer
            A ``text`` layer over the labels just decoded.

        Notes
        -----
        A TEXT LAYER IS ITS OWN LAYER. 63/0 read here and 63/0 read by
        read_layer are two layers with two ids and two sets of tables --
        forgetting one leaves the other alone.

        Coordinates come back as zero-copy views like any other layer. The
        strings cannot: they live in a C++ vector of std::string, so
        `layer.text_array.text` builds a Python list on first access and
        caches it. Read only x/y and nothing is copied.
        """
        from davinci.arrays import TextArray
        from davinci.layer import Layer

        cdef uint32_t key = (<uint32_t>layer << 16) | (<uint32_t>texttype)
        cdef bint was_narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        cdef LabelRead done = read_labels(self._db[0], key)
        if was_narrow:
            self._after_promotion()

        cdef GeometryStore* store = &self._db.geometry()
        cdef const LayerTables* tables = store.find_layer(done.lay_id)
        if tables == NULL:
            raise RuntimeError(
                f"text layer {layer}/{texttype} read but has no tables")

        cdef bint narrow = (
            coord_width_name(self._db.coord_width()) == b"int32")
        cdef const TextContent* content = &(<LayerTables*>tables).text()
        cdef size_t n = content.texts.size()
        owner = self._layer_owner(done.lay_id)

        # Bound to the CURRENT rows, and holding their owner: a release of
        # the layer while the closure lives moves the tables to that owner
        # (they do not move in memory), so the pointer stays good. Layer's
        # own validity check refuses the use through a forgotten Layer.
        def _strings(size_t count = n, holder = owner):
            cdef const TextContent* c = &(<LayerTables*>tables).text()
            return [c.texts.text[i].decode("utf-8", "replace")
                    for i in range(count)]

        texts = TextArray(
            _view_u32(content.texts.cell_trans_id, owner),
            _view_coord(content.texts.x, narrow, owner),
            _view_coord(content.texts.y, narrow, owner),
            _strings,
        )
        obj = Layer("text", layer, texttype, text_array=texts, layout=self)
        # REGISTERED, like every other read. `texts()` answers with a
        # REFERENCE over the labels that matched, and a reference
        # resolves through this layout's store -- a label layer outside
        # it cannot be named.
        obj._register(self._store, True)
        self._track(layer, texttype, "text", obj)
        return obj

    def placed_extent(self, tops=None):
        """The placed bounding box of whole cells, in dbu.

        Parameters
        ----------
        tops : sequence of int, optional
            Cell ids to union. Defaults to the layout's top cells.

        Returns
        -------
        tuple or None
            ``(min_x, min_y, max_x, max_y)`` in dbu, or None when
            nothing bounded was found.

        Notes
        -----
        FREE AT OPEN. Every cell's `total_bbox` is the PLACED extent of
        its own subtree, unioned as the file is read, so this reads four
        integers per top rather than touching geometry -- and it is the
        only way to bound a layout WITHOUT naming the layers, which is
        what a chip extent is.

        Upstream KLayout spells this `extent`, and a deck's chip-area
        rules are written against it: `CHIP = extent.sized(0.0)`. With
        no equivalent here, `_chip_extent()` could only union the layers
        the deck happened to NAME, so a die boundary sitting on an
        unnamed annotation layer was missed and every density ratio came
        out inflated (reported from the GF180 deck, 2026-09-03).
        """
        cdef const vector[CellId]* chosen
        cdef vector[CellId] wanted
        cdef size_t i
        cdef int64_t lo_x, lo_y, hi_x, hi_y
        cdef cpp_bool any_seen = False
        if tops is None:
            chosen = &self._db.top_cells()
        else:
            for t in tops:
                wanted.push_back(<CellId>int(t))
            chosen = &wanted
        for i in range(chosen[0].size()):
            box = self._db.cells()[chosen[0][i]].total_bbox
            if box.min_x > box.max_x or box.min_y > box.max_y:
                continue  # an unbounded cell carries the empty sentinel
            if not any_seen:
                lo_x, lo_y, hi_x, hi_y = box.min_x, box.min_y, box.max_x, box.max_y
                any_seen = True
            else:
                if box.min_x < lo_x: lo_x = box.min_x
                if box.min_y < lo_y: lo_y = box.min_y
                if box.max_x > hi_x: hi_x = box.max_x
                if box.max_y > hi_y: hi_y = box.max_y
        if not any_seen:
            return None
        return (lo_x, lo_y, hi_x, hi_y)

    def cell_geometry_boxes(self):
        """Every cell's own box over all its layers and texts, in dbu.

        Returns
        -------
        tuple of numpy.ndarray
            ``(has, x_ll, y_ll, x_ur, y_ur)``, one entry per cell id:
            ``has`` (bool) says whether the cell carries any polygon,
            path or box on any geometry layer or any text on any label
            layer; the four int64 columns are its LOCAL box (its own
            frame, placements not included, each text as its point),
            zero where ``has`` is False.

        Notes
        -----
        NO LAYER IS READ. Each cell's span is decoded once for all its
        geometry layers and every ring is bounded and dropped as it is
        decoded, then its texts likewise
        (``hierarchy::cell_geometry_boxes``): nothing is stored, no
        variant is interned, and the rings and texts bounded are exactly
        the rows a layer read and a label read would store. O(file)
        decode; the answer is 33 bytes per cell.
        """
        cdef vector[CppBBox] boxes = cell_geometry_boxes(self._db[0])
        cdef size_t n = boxes.size()
        cdef size_t i
        has = _np.zeros(n, dtype=bool)
        cols = _np.zeros((4, n), dtype=_np.int64)
        cdef int64_t[:, ::1] c = cols
        for i in range(n):
            if boxes[i].min_x > boxes[i].max_x or boxes[i].min_y > boxes[i].max_y:
                continue  # the empty sentinel: no geometry in this cell
            has[i] = True
            c[0, i] = boxes[i].min_x
            c[1, i] = boxes[i].min_y
            c[2, i] = boxes[i].max_x
            c[3, i] = boxes[i].max_y
        return has, cols[0], cols[1], cols[2], cols[3]

    @property
    def layers(self):
        """GEOMETRY layers the file carries, as (layer, datatype) pairs."""
        cdef vector[uint32_t] keys = geometry_layer_keys(self._db[0])
        return [(keys[i] >> 16, keys[i] & 0xFFFF) for i in range(keys.size())]

    @property
    def label_layers(self):
        """TEXT layers the file carries, as (layer, texttype) pairs."""
        cdef vector[uint32_t] keys = label_layer_keys(self._db[0])
        return [(keys[i] >> 16, keys[i] & 0xFFFF) for i in range(keys.size())]

    def __repr__(self):
        return f"<davinci.Layout {self._path!r} cells={self.cell_count}>"


def _host_column(column):
    """Return one tensor/array column as contiguous host memory.

    Parameters
    ----------
    column : array-like
        One integer carrier column.

    Returns
    -------
    numpy.ndarray
        A one-dimensional, contiguous view or copy at unchanged width.
    """
    if hasattr(column, "detach"):
        column = column.detach().cpu()
    return _np.ascontiguousarray(_np.asarray(column))


def _report_rows(rows, size):
    """Validate an optional strictly increasing report-row selection.

    Parameters
    ----------
    rows : array-like or None
        Positions within the presented layer.
    size : int
        Number of presented rows.

    Returns
    -------
    numpy.ndarray or None
        Contiguous int64 indices, or None for every row.
    """
    from davinci._port_p8_cmds import report_rows

    return report_rows(rows, size)


def _uint32_ids(column, where):
    """Validate and narrow one non-coordinate id column to uint32.

    Parameters
    ----------
    column : array-like
        Integer ids.
    where : str
        Name used in a refusal.

    Returns
    -------
    numpy.ndarray
        Contiguous uint32 ids.
    """
    from davinci._kernel import facade_column

    raw = _host_column(column)
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise TypeError(f"{where} must be a one-dimensional integer column")
    return facade_column(raw, "uint32")



def _generated_edge_report_arrays(layer, rows):
    """Resolve a generated/implicit edge layer to report-ready columns.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Owning edge layer or edge reference.
    rows : array-like or None
        Optional positions within that layer.

    Returns
    -------
    tuple of numpy.ndarray
        Real cell ids followed by x1, y1, x2, y2.
    """
    from davinci._port_p8_cmds import edge_report_arrays

    return edge_report_arrays(layer, rows)


def _generated_edge_pair_report_arrays(layer, rows):
    """Resolve a generated edge-pair layer to report-ready columns.

    Parameters
    ----------
    layer : davinci.layer.Layer
        An owning edge-pair layer, or a reference onto one.
    rows : array-like or None
        Optional positions within that layer.

    Returns
    -------
    tuple of numpy.ndarray
        Cell ids, the eight endpoint columns, and the symmetric flags.

    Notes
    -----
    EVERY PAIR IS ATTRIBUTED TO THE TOP CELL. An edge pair carries no
    cell of its own -- its two edges may come from different polygons
    and it can outlive both -- and the command surface is FLAT: a check
    runs on rows that are already the flat projection, in the top
    cell's frame, so the top cell is the honest owner of every marker.
    A layout with more than one top refuses at open, so there is one.
    """
    from davinci._port_p8_cmds import pair_report_arrays

    return pair_report_arrays(layer, rows)


def _top_cell_index(layout):
    """The top cell's index in the layout's cell table.

    Parameters
    ----------
    layout : davinci.layout.Layout
        The layout the report is declared against.

    Returns
    -------
    int
        The index every generated pair, and every edge taken from one,
        is attributed to.

    Raises
    ------
    RuntimeError
        If the layout has no settled top cell.

    Notes
    -----
    THE CHOSEN TOP WINS. `davinci.layout.Layout(path, top_cell=...)`
    records its decision on the core object as `chosen_top_cells`, and
    that is the cell the run is about. `top_cell` below is the FILE's
    first top -- the only answer a single-top layout has, and on a
    forty-top testbench file the wrong one for thirty-nine of forty
    runs: every flat marker was attributed to cell 0 and KLayout looked
    for them there.
    """
    chosen = getattr(layout, "chosen_top_cells", None)
    if chosen:
        return int(chosen[0])
    names = layout.cells.names
    top = layout.top_cell
    if top is None or top not in names:
        raise RuntimeError("generated edge pairs need a settled top cell to "
                           "be attributed to")
    return names.index(top)


def _packed_notes(notes, count):
    """Notes for an array output, in the writer's flat form.

    Parameters
    ----------
    notes : object
        None, a `PackedNotes`, or one sequence of str per item.
    count : int
        How many items the output writes.

    Returns
    -------
    PackedNotes or None
        Packed, or None for no text.

    Raises
    ------
    ValueError
        If the notes describe a different number of items.
    """
    if notes is None:
        return None
    from davinci.writer.notes import PackedNotes, pack_lists
    packed = notes if isinstance(notes, PackedNotes) else pack_lists(notes)
    if packed.count != int(count):
        raise ValueError(f"notes describe {packed.count} items, but "
                         f"{int(count)} are written")
    return packed


def _output_notes(layer, rows, notes, layout, arrays=None):
    """Resolve `add_output`'s `notes=` for one layer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver.
    rows : array-like or None
        The caller's subset, positions within `layer`.
    notes : object
        The argument as given -- see `davinci.writer.notes`.
    layout : Layout
        The report's layout, for its dbu.
    arrays : tuple, optional
        The polygon report arrays, for the default density block.

    Returns
    -------
    PackedNotes or None
        What the writer takes.
    """
    from davinci.writer.notes import output_notes
    return output_notes(layer, rows, notes, int(layout.dbu), arrays)


def _refuse_notes(notes, what):
    """Refuse explicit notes on rows that are projected before writing.

    Parameters
    ----------
    notes : object
        The `notes=` argument.
    what : str
        What the receiver is, for the message.

    Raises
    ------
    TypeError
        If notes were given: a projected row becomes one marker per
        placement, and a note cannot say which of them it belongs to.
    """
    if notes is not None and notes is not NOTES_DEFAULT:
        raise TypeError(f"notes need rows in the top frame; {what} is "
                        f"projected through its placements before it is "
                        f"written, and its rows do not map to markers one "
                        f"to one")


def _deep_report_source(layer, rows):
    """A deep-generated receiver's rows, projected flat for a report.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The receiver -- an owner or a reference.
    rows : array-like or None
        The caller's subset, applied BEFORE the projection so the
        markers written are exactly the rows asked for.

    Returns
    -------
    davinci.layer.Layer or None
        A hand-built FLAT owner over the projected rows, or None when
        the receiver's rows are not deep-generated and the ordinary
        array path may read them as they stand.

    Notes
    -----
    THE PROJECTION IS THE ENGINE'S OWN FLATTEN, driven by the rows'
    stored attribution: each selected row rides every placement path
    of its variant's cell, exactly as a read layer's rows would. The
    result is flat by construction, so the array path downstream
    writes real design coordinates.

    The projection is made from host columns
    (:func:`_host_deep_report_source`): plain numpy arrays, the same rows
    in the same order.
    """
    from davinci._port_p8_cmds import deep_report_source

    return deep_report_source(layer, rows)


def _deep_edge_report_source(layer, rows):
    """Hand deep edge report preparation to the native facade."""
    from davinci._port_p8_cmds import deep_edge_report_source

    return deep_edge_report_source(layer, rows)



def _in_identity_frames(layer, variants):
    """Whether every row sits in its own cell's identity frame.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A deep-generated owner, for its layout's plan.
    variants : array-like
        The rows' ``cell_trans_id`` column.

    Returns
    -------
    bool
        True when each row's variant is the identity variant of the
        variant's cell -- coordinates that ARE the cell's own.

    Notes
    -----
    The columns are the host plan's (``placement.host_plan``: the same
    identity per cell), plain numpy arrays.
    """
    from davinci._port_p8_cmds import identity_frames

    return identity_frames(layer, variants)


def _owns_generated(layer):
    """Whether this layer's rows come from a command, not from the file.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer, owner or reference.

    Returns
    -------
    bool
        True when the ULTIMATE owner registered with
        ``is_original=False``.

    Notes
    -----
    THE ULTIMATE OWNER, NOT THE RECEIVER. A reference onto a generated
    layer owns nothing itself, and asking it would say "original"
    -- so the question goes to whatever record it resolves through.

    AN UNREGISTERED OWNER IS GENERATED. Only a read registers as
    original, so a layer with no record -- a hand-built owner, or one
    over no layout at all -- cannot be the database's layer under its
    numbers; answering "original" for it sent the report to the
    layout database, which wrote EVERY stored polygon of layer 22/0
    as the answer to a rule whose answer was empty (GF180 NAT.11 on
    comp.gds: 445 items for an empty merged reference).
    """
    if layer.layout is None:
        return True
    base_id = layer._ref_base_id if layer.is_ref else layer.lay_id
    if base_id is None:
        return True
    return not layer.layout.store.base(base_id).is_original



def _generated_polygon_report_arrays(layer, rows):
    """Resolve a generated owning polygon layer to report-ready columns.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer whose rows a command produced, or a reference
        onto one.
    rows : array-like or None
        Optional positions within that layer.

    Returns
    -------
    tuple of numpy.ndarray
        ``(cell_ids, ring_off, vert_off, xs, ys)``.

    Notes
    -----
    THE REPORT PATH THAT `add_output` CANNOT TAKE. Its polygon arm
    addresses the LAYOUT DATABASE by ``(layer << 16) | datatype``, so a
    computed layer sharing its source's key wrote the SOURCE's geometry
    -- ten input polygons for every one of group 4's answers, silently.
    A generated layer owns its tensors and is not in that table at all,
    which is why it goes through the array path instead, exactly as a
    generated EDGE layer already did.

    ONE RING PER POLYGON, because that is the convention every polygon
    layer in this package is stored in: a hole is a cut line back out
    to its outer boundary, not a second ring. The array path's
    ``ring_off`` is therefore the identity, and the covered area is the
    same either way.
    """
    from davinci._port_p8_cmds import polygon_report_arrays

    return polygon_report_arrays(layer, rows)


def _flat_generated_rows(layer):
    """Whether a generated polygon layer's rows are the flat projection.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A generated polygon owner, or a reference onto one.

    Returns
    -------
    bool
        True when the rows were generated FLAT (in the top frame):
        the owner's record, or the hand-built owner itself, says its
        rows are not deep. Deep rows reach the array path only after
        `_deep_report_source` projected them, attributed to the top's
        identity variant, so they never take this branch.
    """
    if layer.layout is None:
        return True
    if getattr(layer, "_deep_rows", False):
        return False
    base_id = layer._ref_base_id if layer.is_ref else layer.lay_id
    if base_id is None:
        return True
    rec = layer.layout.store.base(base_id)
    return not getattr(rec, "deep_rows", False)


cdef class Report:
    """ONE .lyrdb for a whole run, built a layer at a time.

        report = davinci.report("out.lyrdb", layout, title="metal stack")
        for l, d in stack:
            layer = layout.read_layer(l, d)
            report.add_output(layer)    # serialised NOW, kind detected
        report.save()

    A REPORT IS DECLARED AGAINST A LAYOUT, and every later call reads it off
    the report. add_output and save used to take the layout again on every
    call, which meant three chances per loop to hand them a different one --
    and a report whose items come from one layout and whose <cells> block
    comes from another is not wrong in any way the file can show. Naming the
    layout once removes the question. A layer that came from a DIFFERENT
    layout is now refused, which the old signature could not detect.

    A report holds a CATEGORY per layer, which is the format's own shape for
    a multi-layer run. The writer this replaced took one layer and opened the
    file with "wb", so writing a stack to one path left only the last layer
    in it.

    EAGERLY SERIALISED. add_output formats that output's items and writes them
    to a side file immediately, keeping only counters and the list of cells
    that contributed -- so the layer can be forgotten the moment it has been
    added, and peak memory is one layer rather than the whole stack.

    save() writes the header, one category per layer, the <cells> block with
    the <references> that make the report HIERARCHICAL, and stitches the
    items in. The cells block cannot come earlier: it is the union of every
    layer's cells plus the transitive closure of their parents, and that is
    not known until the last layer has been added.
    """

    cdef LyrdbReport* _report
    cdef Layout _layout
    cdef object _path
    cdef object _title
    cdef object _calibration
    cdef int _user_threads

    def __cinit__(self, path, Layout layout not None, title=None, threads=0):
        cdef string out = str(path).encode("utf-8")
        cdef string desc = str(title or path).encode("utf-8")
        if int(threads) < 0:
            raise ValueError(
                "report threads must be zero or a positive integer")
        # THE WIDTH IS CHOSEN WHEN A WRITE CAN USE IT. An output of at most
        # kLyrdbMinChunk items is formatted by one thread at any width, so
        # the calibration -- a module import and a cache lookup, a
        # measurement on a new machine -- waits for the first larger
        # output, or for `threads` / `calibration` to be read. A report of
        # small outputs never pays it.
        self._calibration = None
        self._user_threads = int(threads)
        self._report = new LyrdbReport(out, desc, 1)
        # A STRONG reference. The report writes the layout's cells and scene
        # at save(), so the layout must outlive it; holding it here is what
        # makes that true instead of hoped for.
        self._layout = layout
        self._path = str(path)
        self._title = title

    def __dealloc__(self):
        if self._report is not NULL:
            del self._report
            self._report = NULL

    cdef object _calibrated(self):
        """The formatter calibration, made on first need and kept."""
        if self._calibration is None:
            from davinci.writer.lyrdb_calibration import calibrate
            self._calibration = calibrate(
                self._path, self._user_threads, lyrdb_runtime_thread_cap())
            self._report.set_threads(int(self._calibration["threads"]))
        return self._calibration

    cdef _width_for(self, size_t items):
        """Choose the width before a write of `items` that can use one."""
        if items > kLyrdbMinChunk:
            self._calibrated()

    @property
    def layout(self):
        """The layout this report was declared against."""
        return self._layout

    def add_output(self, layer not None, category=None,
                   description=None, rows=None, notes=NOTES_DEFAULT):
        """Write one output into the report. Returns the item count.

        Parameters
        ----------
        layer : Layer
            The layer to write: polygons, edges, edge pairs or a reference
            into one. It must be live and from this report's layout.
        category : str, optional
            The report category; ``layer_<layer>_<datatype>`` when omitted.
        description : str, optional
            The category's description.
        rows : sequence of int, optional
            Strictly ascending row indices: write only those rows.
        notes : optional
            Text values written after each item (below); ``None`` writes
            none.

        Returns
        -------
        int
            How many items were written.

        Notes
        -----
        `notes` are TEXT VALUES written after each item's geometry --
        see `davinci.writer.notes` for the forms. Left at the default a
        density result writes the block its windows carry; `None`
        writes no text at all.

        ONE ENTRY POINT FOR EVERY LAYER TYPE. Hand it a Layer; it reads
        `lay_type` off that layer and formats accordingly -- polygons become
        polygon items, edges become edge items. You do not name a kind, so
        you cannot name the wrong one for the output you are holding.

        The LAYOUT comes from the report, not from this call. A layer that
        came from a different layout is refused: its cell ids index that
        layout's tables, so writing it here would name whichever cells happen
        to sit at those ids in this one -- a report that loads cleanly and
        attributes every marker to the wrong cell.

        Every kind takes the same fast path: the array is cut into ranges,
        formatted in parallel, and written back in index order so the file is
        identical whatever the thread count.

        The layer must still be LIVE. Adding a forgotten layer raises
        rather than quietly decoding it a second time.

        A REFERENCE LAYER WRITES ITSELF AS A SUBSET OF ITS OWNER, and
        needs no new machinery to do it: `rows=` already takes strictly
        ascending indices into a layer's arrays, and a reference's index
        IS that argument -- sorted and unique by construction. So a
        computed selection rides the same parallel path as a whole
        layer, and the only thing the ref arm does is unwrap the kind
        and compose a caller's own `rows` through the index.
        """
        cdef OutputKind kind
        cdef Layout layout = self._layout
        cdef ItemNotes notes_c
        cdef const uint8_t[::1] ntext
        cdef const uint64_t[::1] noff
        cdef const uint64_t[::1] ioff
        cdef const uint8_t[::1] nkind
        lay_type = getattr(layer, "lay_type", None)
        if lay_type is None:
            raise TypeError(
                "add_output takes a davinci.Layer (it reads lay_type off it), "
                f"got {type(layer).__name__}")
        if not getattr(layer, "valid", True):
            raise RuntimeError(
                f"layer {layer.layer}/{layer.datatype} has been forgotten -- "
                "add it to the report before forgetting it")
        # `is`, not ==: two Layout objects over the same PATH are two reads
        # with two sets of cell ids, and only identity says the ids agree.
        if layer.layout is not None and layer.layout is not layout:
            raise ValueError(
                f"layer {layer.layer}/{layer.datatype} was read from a "
                f"different layout than this report was declared against "
                f"({layer.layout.path!r} vs {layout.path!r}) -- its cell ids "
                f"do not mean anything in this one")
        base_type = lay_type[:-4] if lay_type.endswith("_ref") else lay_type
        # A DEEP EDGE LAYER is projected FIRST, the twin of the deep
        # polygon arm below: its rows sit in cell frames, and the array
        # path writes coordinates as given, so it is expanded per
        # placement into a flat top-cell edge layer before any arm sees
        # it. A flat or generated edge layer projects to None and falls
        # straight through.
        if base_type == "edge":
            _proj = _deep_edge_report_source(layer, rows)
            if _proj is not None:
                _refuse_notes(notes, "a deep edge layer")
                layer, rows = _proj, None
                lay_type = layer.lay_type
                base_type = (lay_type[:-4] if lay_type.endswith("_ref")
                             else lay_type)
        # A GENERATED EDGE LAYER goes through the array path. One that
        # carries its owner's id -- every layer `from_edge_array` built,
        # and every reference onto one -- is resolved by that id; one
        # that does not is resolved by its numbers, which must then name
        # a live polygon layer.
        if (base_type == "edge" and
                (layer.edge_owner_id is not None or
                 layout.store.id_of(layer.layer, layer.datatype,
                                    "polygon") is not None)):
            arrays = _generated_edge_report_arrays(layer, rows)
            return self.add_output_edge_arrays(
                category or f"layer_{layer.layer}_{layer.datatype}",
                description, *arrays,
                notes=_output_notes(layer, rows, notes, layout))
        # A GENERATED EDGE-PAIR LAYER goes through the array path, like a
        # generated edge or polygon layer: nothing but a two-edge check
        # produces one, it owns its columns, and the layout database has
        # no table for it under this layer's numbers.
        if base_type == "edge_pair":
            arrays = _generated_edge_pair_report_arrays(layer, rows)
            return self.add_output_edge_pair_arrays(
                category or f"layer_{layer.layer}_{layer.datatype}",
                description, *arrays,
                notes=_output_notes(layer, rows, notes, layout))
        # A GENERATED POLYGON LAYER goes through the array path too --
        # and, like the two arms above it, is asked on the BASE type and
        # answered BEFORE the reference is unwrapped. A reference onto
        # one already resolves its own rows: `row_vertices` on a
        # reference returns the REFERENCE's rows, not its owner's. So
        # folding `index_ref` into `rows` first applies the index TWICE,
        # and the second application either raises "rows must lie inside
        # the layer" -- IHP `Sdiod.d`, one row selected from ten at owner
        # position 368 -- or, when every index happens to fall inside the
        # shorter array, silently reports the WRONG polygons.
        if base_type == "polygon" and _owns_generated(layer):
            # DEEP-GENERATED ROWS ARE IN THEIR CELLS' OWN FRAMES, so
            # the array path -- which writes coordinates as given --
            # would place every marker where its cell is drawn, not
            # where it is placed. Project first: the flatten composes
            # each row through its placements, and the projected rows
            # go down the same array path. A reference resolves its
            # rows and its owner's attribution into a hand-built deep
            # layer before the same projection.
            deep = _deep_report_source(layer, rows)
            if deep is not None:
                _refuse_notes(notes, "a deep-generated polygon layer")
                # `notes` stays: None or DEFAULT, and DEFAULT reads the
                # projected rows' own properties, which the projection
                # carried per image.
                layer, rows = deep, None
            arrays = _generated_polygon_report_arrays(layer, rows)
            # THE DEFAULT BLOCK IS BUILT HERE, from the props the rows
            # carry and the boxes the arrays just laid out, so the text
            # beside a window is the window's own measurement.
            return self.add_output_arrays(
                category or f"layer_{layer.layer}_{layer.datatype}",
                description, *arrays,
                notes=_output_notes(layer, rows, notes, layout, arrays))
        # THE REF ARM. Unwrap to the base kind, and fold the reference's
        # index into `rows`: a caller's own rows are positions WITHIN the
        # reference, so they compose through it rather than replacing it.
        # `index_ref` is sorted and unique by construction, and indexing
        # an ascending array at ascending positions stays ascending, so
        # what reaches the subset path below is already legal. It is the
        # LAYOUT DATABASE path's index -- the arms above resolve their
        # own rows and must not see it.
        # THE NOTES ARE RESOLVED FIRST, against the rows as the caller
        # sees them: positions within this layer, reference or not.
        if lay_type.removesuffix("_ref") not in ("polygon", "edge",
                                                  "edge_pair", "text"):
            raise ValueError(f"unknown lay_type {lay_type!r}")
        packed = _output_notes(layer, rows, notes, layout)
        if lay_type.endswith("_ref"):
            from davinci._kernel import facade_column

            idx = facade_column(layer.index_ref, "uint64")
            chosen = _report_rows(rows, idx.size)
            rows = idx if chosen is None else facade_column(idx, "uint64", chosen)
            lay_type = lay_type[:-4]
        if lay_type == "polygon":
            kind = OutputKind_Polygon
        elif lay_type == "edge":
            kind = OutputKind_Edge
        elif lay_type == "edge_pair":
            kind = OutputKind_EdgePair
        elif lay_type == "text":
            # The .lyrdb format has no text item. Writing a box at the
            # label's origin, or a degenerate polygon, would put a shape in
            # the report that the design does not contain -- so this refuses
            # rather than inventing one. The layer is still readable.
            raise TypeError(
                f"layer {layer.layer}/{layer.datatype} is a text layer and "
                "cannot be written to a .lyrdb -- the format has no text "
                "item, and a label is not a shape")
        else:
            raise ValueError(f"unknown lay_type {lay_type!r}")

        cdef int l = layer.layer
        cdef int d = layer.datatype
        cdef uint32_t key = (<uint32_t>l << 16) | (<uint32_t>d)
        cdef string cat = str(
            category or f"layer_{l}_{d}").encode("utf-8")
        # `description` is the rule MESSAGE beside the category name.
        # `rows` selects a SUBSET: strictly ascending indices into this
        # layer's arrays -- a computed selection rides the same parallel
        # path as a whole layer. An empty selection declares the category
        # with zero items, so an empty result prints rather than vanishing.
        cdef string desc = str(description or "").encode("utf-8")
        cdef const uint64_t[::1] rowview
        cdef const uint64_t* rowptr = NULL
        cdef size_t nrows = 0
        cdef cppbool use_rows = False
        if rows is not None:
            arr = _np.ascontiguousarray(rows, dtype=_np.uint64)
            if arr.ndim != 1:
                raise ValueError("rows must be a 1-D index array")
            use_rows = True
            nrows = <size_t>arr.shape[0]
            if nrows:
                rowview = arr
                rowptr = &rowview[0]
        if packed is not None:
            ntext = packed.text
            noff = packed.note_off
            ioff = packed.item_off
            if ntext.shape[0]:
                notes_c.text = <const char*>&ntext[0]
            notes_c.note_off = &noff[0]
            notes_c.item_off = &ioff[0]
            if packed.kind is not None and packed.kind.shape[0]:
                nkind = packed.kind
                notes_c.kind = &nkind[0]
        self._width_for(nrows if use_rows else <size_t>-1)
        return self._report.add_output(key, layout._db[0], cat, kind,
                                       desc, rowptr, nrows, use_rows,
                                       notes_c)

    def add_output_arrays(self, category, description, cell_ids,
                          ring_off, vert_off, xs, ys, notes=None):
        """Write COMPUTED polygon geometry into the report.

        Ragged rings (hull first, then holes), each polygon attributed to
        a real cell of this report's layout.

        Parameters
        ----------
        category : str
            The report category.
        description : str or None
            The category's description.
        cell_ids : numpy.ndarray
            The cell of each polygon (uint32).
        ring_off : numpy.ndarray
            ``n_poly + 1`` offsets of each polygon's rings (uint64).
        vert_off : numpy.ndarray
            ``n_rings + 1`` offsets of each ring's vertices (uint64).
        xs, ys : numpy.ndarray
            The vertices, both int32 or both int64, at the run width.
        notes : sequence of sequence of str, optional
            One sequence of text values per polygon, written after its
            geometry; None writes none.

        Returns
        -------
        int
            How many items were written.

        Raises
        ------
        TypeError
            When ``xs`` and ``ys`` are not both int32 or both int64.
        ValueError
            When the offsets do not match the polygon count.
        """
        cdef Layout layout = self._layout
        cdef ItemNotes notes_c
        cdef const uint8_t[::1] ntext
        cdef const uint64_t[::1] noff
        cdef const uint64_t[::1] ioff
        cdef const uint8_t[::1] nkind
        cells = _np.ascontiguousarray(cell_ids, dtype=_np.uint32)
        roff = _np.ascontiguousarray(ring_off, dtype=_np.uint64)
        voff = _np.ascontiguousarray(vert_off, dtype=_np.uint64)
        xa = _np.ascontiguousarray(xs)
        ya = _np.ascontiguousarray(ys)
        if xa.dtype == _np.int32 and ya.dtype == _np.int32:
            wide = False
        elif xa.dtype == _np.int64 and ya.dtype == _np.int64:
            wide = True
        else:
            raise TypeError("xs/ys must both be int32 or both int64")
        cdef size_t n_poly = <size_t>cells.shape[0]
        if roff.shape[0] != n_poly + 1:
            raise ValueError("ring_off must have n_poly + 1 entries")
        cdef const uint32_t[::1] cv = cells
        cdef const uint64_t[::1] rv = roff
        cdef const uint64_t[::1] vv = voff
        cdef const int32_t[::1] x32
        cdef const int32_t[::1] y32
        cdef const int64_t[::1] x64
        cdef const int64_t[::1] y64
        cdef const void* xp
        cdef const void* yp
        if wide:
            x64 = xa
            y64 = ya
            xp = <const void*>&x64[0] if x64.shape[0] else NULL
            yp = <const void*>&y64[0] if y64.shape[0] else NULL
        else:
            x32 = xa
            y32 = ya
            xp = <const void*>&x32[0] if x32.shape[0] else NULL
            yp = <const void*>&y32[0] if y32.shape[0] else NULL
        cdef string cat = str(category).encode("utf-8")
        cdef string desc = str(description or "").encode("utf-8")
        packed = _packed_notes(notes, n_poly)
        if packed is not None:
            ntext = packed.text
            noff = packed.note_off
            ioff = packed.item_off
            if ntext.shape[0]:
                notes_c.text = <const char*>&ntext[0]
            notes_c.note_off = &noff[0]
            notes_c.item_off = &ioff[0]
            if packed.kind is not None and packed.kind.shape[0]:
                nkind = packed.kind
                notes_c.kind = &nkind[0]
        self._width_for(n_poly)
        return self._report.add_output_arrays(
            layout._db[0], cat, desc,
            &cv[0] if n_poly else NULL, &rv[0], &vv[0],
            xp, yp, wide, n_poly, notes_c)

    def add_output_edge_arrays(self, category, description, cell_ids,
                               x1, y1, x2, y2, notes=None):
        """Write generated edge SoA columns attributed to real cells.

        Parameters
        ----------
        category, description : str
            Report category fields.
        cell_ids : array-like
            Real uint32-compatible CellIds, one per edge.
        x1, y1, x2, y2 : array-like
            Endpoints at one shared dynamic int32 or int64 width.
        notes : sequence or None, optional
            One sequence of str per edge, written as text values
            after the geometry.

        Returns
        -------
        int
            Number of edge items written.
        """
        cdef Layout layout = self._layout
        cdef ItemNotes notes_c
        cdef const uint8_t[::1] ntext
        cdef const uint64_t[::1] noff
        cdef const uint64_t[::1] ioff
        cdef const uint8_t[::1] nkind
        cells = _uint32_ids(cell_ids, "edge cell ids")
        xa, ya = _host_column(x1), _host_column(y1)
        xb, yb = _host_column(x2), _host_column(y2)
        count_py = cells.shape[0]
        if (xa.ndim != 1 or ya.ndim != 1 or
                xb.ndim != 1 or yb.ndim != 1 or
                xa.shape[0] != count_py or ya.shape[0] != count_py or
                xb.shape[0] != count_py or yb.shape[0] != count_py):
            raise ValueError("edge report columns must be equal one-dimensional arrays")
        narrow = (xa.dtype == _np.int32 and ya.dtype == _np.int32 and
                  xb.dtype == _np.int32 and yb.dtype == _np.int32)
        wide_run = (xa.dtype == _np.int64 and ya.dtype == _np.int64 and
                    xb.dtype == _np.int64 and yb.dtype == _np.int64)
        if narrow:
            wide = False
        elif wide_run:
            wide = True
        else:
            raise TypeError("edge coordinates must share int32 or int64 width")
        cdef const uint32_t[::1] cv = cells
        cdef const int32_t[::1] a32, b32, c32, d32
        cdef const int64_t[::1] a64, b64, c64, d64
        cdef const void *ap, *bp, *cp, *dp
        if wide:
            a64, b64, c64, d64 = xa, ya, xb, yb
            ap = <const void*>&a64[0] if a64.shape[0] else NULL
            bp = <const void*>&b64[0] if b64.shape[0] else NULL
            cp = <const void*>&c64[0] if c64.shape[0] else NULL
            dp = <const void*>&d64[0] if d64.shape[0] else NULL
        else:
            a32, b32, c32, d32 = xa, ya, xb, yb
            ap = <const void*>&a32[0] if a32.shape[0] else NULL
            bp = <const void*>&b32[0] if b32.shape[0] else NULL
            cp = <const void*>&c32[0] if c32.shape[0] else NULL
            dp = <const void*>&d32[0] if d32.shape[0] else NULL
        cdef string cat = str(category).encode("utf-8")
        cdef string desc = str(description or "").encode("utf-8")
        cdef size_t count = <size_t>cells.shape[0]
        packed = _packed_notes(notes, count)
        if packed is not None:
            ntext = packed.text
            noff = packed.note_off
            ioff = packed.item_off
            if ntext.shape[0]:
                notes_c.text = <const char*>&ntext[0]
            notes_c.note_off = &noff[0]
            notes_c.item_off = &ioff[0]
            if packed.kind is not None and packed.kind.shape[0]:
                nkind = packed.kind
                notes_c.kind = &nkind[0]
        self._width_for(count)
        return self._report.add_output_edges(
            layout._db[0], cat, desc, &cv[0] if count else NULL,
            ap, bp, cp, dp, wide, count, notes_c)

    def add_output_edge_pair_arrays(self, category, description, cell_ids,
                                    ax1, ay1, ax2, ay2, bx1, by1, bx2, by2,
                                    symmetric=None, notes=None):
        """Write generated edge-pair SoA columns attributed to real cells.

        Parameters
        ----------
        category, description : str
            Report category fields.
        cell_ids : array-like
            Real uint32-compatible CellIds, one per pair.
        ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 : array-like
            The two edges' endpoints at one shared int32 or int64 width.
        symmetric : array-like or None, optional
            One flag per pair; None means every pair is asymmetric.
        notes : sequence or None, optional
            One sequence of str per pair, written as text values after
            the geometry.

        Returns
        -------
        int
            Number of edge-pair items written.

        Notes
        -----
        THE FORMAT IS THE REFERENCE'S: a symmetric pair is written
        ``edge-pair: (lesser)|(greater)`` and an asymmetric one
        ``(first)/(second)``, so a report compares against KLayout's
        text with no normalising step between.
        """
        cdef Layout layout = self._layout
        cdef ItemNotes notes_c
        cdef const uint8_t[::1] ntext
        cdef const uint64_t[::1] noff
        cdef const uint64_t[::1] ioff
        cdef const uint8_t[::1] nkind
        cells = _uint32_ids(cell_ids, "edge-pair cell ids")
        cols = [_host_column(c) for c in (ax1, ay1, ax2, ay2,
                                          bx1, by1, bx2, by2)]
        count_py = cells.shape[0]
        for c in cols:
            if c.ndim != 1 or c.shape[0] != count_py:
                raise ValueError("edge-pair report columns must be equal "
                                 "one-dimensional arrays")
        if all(c.dtype == _np.int32 for c in cols):
            wide = False
        elif all(c.dtype == _np.int64 for c in cols):
            wide = True
        else:
            raise TypeError("edge-pair coordinates must share int32 or "
                            "int64 width")
        if symmetric is None:
            sym = _np.zeros(count_py, dtype=_np.uint8)
        else:
            sym = _np.ascontiguousarray(_host_column(symmetric) != 0,
                                        dtype=_np.uint8)
            if sym.ndim != 1 or sym.shape[0] != count_py:
                raise ValueError("edge-pair symmetric flags must be one per pair")
        cdef const uint32_t[::1] cv = cells
        cdef const uint8_t[::1] sv = sym
        cdef const int32_t[::1] n0, n1, n2, n3, n4, n5, n6, n7
        cdef const int64_t[::1] w0, w1, w2, w3, w4, w5, w6, w7
        cdef const void* ptr[8]
        cdef size_t k
        if wide:
            w0, w1, w2, w3 = cols[0], cols[1], cols[2], cols[3]
            w4, w5, w6, w7 = cols[4], cols[5], cols[6], cols[7]
            ptr[0] = <const void*>&w0[0] if w0.shape[0] else NULL
            ptr[1] = <const void*>&w1[0] if w1.shape[0] else NULL
            ptr[2] = <const void*>&w2[0] if w2.shape[0] else NULL
            ptr[3] = <const void*>&w3[0] if w3.shape[0] else NULL
            ptr[4] = <const void*>&w4[0] if w4.shape[0] else NULL
            ptr[5] = <const void*>&w5[0] if w5.shape[0] else NULL
            ptr[6] = <const void*>&w6[0] if w6.shape[0] else NULL
            ptr[7] = <const void*>&w7[0] if w7.shape[0] else NULL
        else:
            n0, n1, n2, n3 = cols[0], cols[1], cols[2], cols[3]
            n4, n5, n6, n7 = cols[4], cols[5], cols[6], cols[7]
            ptr[0] = <const void*>&n0[0] if n0.shape[0] else NULL
            ptr[1] = <const void*>&n1[0] if n1.shape[0] else NULL
            ptr[2] = <const void*>&n2[0] if n2.shape[0] else NULL
            ptr[3] = <const void*>&n3[0] if n3.shape[0] else NULL
            ptr[4] = <const void*>&n4[0] if n4.shape[0] else NULL
            ptr[5] = <const void*>&n5[0] if n5.shape[0] else NULL
            ptr[6] = <const void*>&n6[0] if n6.shape[0] else NULL
            ptr[7] = <const void*>&n7[0] if n7.shape[0] else NULL
        cdef string cat = str(category).encode("utf-8")
        cdef string desc = str(description or "").encode("utf-8")
        cdef size_t count = <size_t>cells.shape[0]
        packed = _packed_notes(notes, count)
        if packed is not None:
            ntext = packed.text
            noff = packed.note_off
            ioff = packed.item_off
            if ntext.shape[0]:
                notes_c.text = <const char*>&ntext[0]
            notes_c.note_off = &noff[0]
            notes_c.item_off = &ioff[0]
            if packed.kind is not None and packed.kind.shape[0]:
                nkind = packed.kind
                notes_c.kind = &nkind[0]
        self._width_for(count)
        return self._report.add_output_edge_pairs(
            layout._db[0], cat, desc, &cv[0] if count else NULL,
            ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7],
            &sv[0] if count else NULL, wide, count, notes_c)

    def save(self, hierarchical=True):
        """Write the report and close it. Returns the total item count.

        Parameters
        ----------
        hierarchical : bool, optional
            Write the design's placements in the ``<references>`` block
            (the default); False writes the cells without placements.

        Returns
        -------
        int
            The total item count.

        Notes
        -----
        The layout is the one the report was declared against, so the cells
        block cannot come from a different layout than the items did.

        With hierarchical=True (the default) the <references> block comes
        straight from the design's own tables -- the deduplicated variant
        edge list and the as-is placements the open emitted. False emits
        the cells with no placements, which is what a report without a
        hierarchy can honestly claim -- it is not a flattening, it is an
        admission.

        THE TOP CELL WRITTEN IS THE CHOSEN ONE. `davinci.layout.Layout(
        path, top_cell=...)` records its decision on the core layout,
        and a report about that cell says so in <top-cell>; the file's
        first top is written only when nothing chose.
        """
        cdef Layout layout = self._layout
        cdef CellId top = <CellId>kInvalidHierarchyId
        chosen = layout.chosen_top_cells
        if chosen:
            top = <CellId>int(chosen[0])
        return self._report.save(layout._db[0], hierarchical, top)

    @property
    def item_count(self):
        """Items written so far, every category together."""
        return self._report.item_count()

    @property
    def layer_count(self):
        """Categories written so far."""
        return self._report.layer_count()

    @property
    def saved(self):
        """Whether ``save()`` has written and closed the report."""
        return self._report.saved()

    @property
    def threads(self):
        """Selected adaptive native formatter width (chosen on first read)."""
        self._calibrated()
        return self._report.threads()

    @property
    def calibration(self):
        """A copy of the adaptive formatter calibration record."""
        return dict(self._calibrated())

    def __repr__(self):
        return (f"<davinci.Report {self._path!r} layers={self.layer_count} "
                f"items={self.item_count} saved={self.saved}>")


def report(path, layout, title=None, threads=0):
    """Open a .lyrdb report against a layout. See Report."""
    return Report(path, layout, title, threads)


def lyrdb_format_probe(threads, items=32768):
    """Time a bounded stream through the native LYRDB item formatter."""
    cdef LyrdbFormatProbeResult result = c_lyrdb_format_probe(
        int(threads), <size_t>int(items))
    return int(result.elapsed_ns), int(result.bytes)


def write_oasis_native(path, cell_name, unit, layers, threads=0):
    """The C++ OASIS polygon writer (io/oasis_writer.cpp): multi-threaded
    chunk encoding, ordered megabyte-scale bulk writes, records
    self-contained so chunks encode independently.

    `layers` yields (layer, datatype, x, y, sizes) with x/y CONTIGUOUS
    numpy arrays at the run width -- int32 or int64, NO widening copy --
    and sizes int64. davinci.writer.write_oasis wraps this, making each
    column a contiguous numpy view; call that, not this.
    """
    cdef OasisWriter* w = new OasisWriter(
        str(path).encode("utf-8"), str(cell_name).encode("utf-8"),
        <int64_t>int(unit), <int>int(threads))
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int64_t[::1] sz
    cdef size_t n
    try:
        for layer, datatype, x, y, sizes in layers:
            sz = sizes
            n = <size_t>sz.shape[0]
            if n == 0:
                continue
            if x.dtype == _np.int32:
                x32 = x
                y32 = y
                w.add_layer(<uint32_t>int(layer), <uint32_t>int(datatype),
                            &x32[0], &y32[0], &sz[0], n)
            else:
                x64 = x
                y64 = y
                w.add_layer(<uint32_t>int(layer), <uint32_t>int(datatype),
                            &x64[0], &y64[0], &sz[0], n)
        return w.close()
    finally:
        del w


# ------------------------------------------------------------ the lift walk
#
# The hierarchy BOOKKEEPING of the lift (release 1.2.0's hier/lift.py),
# compiled (hierarchy/lift_walk.hpp): the subtree-box fold and the descent.
# Columns come in as numpy views, no copy, and go back the same way: a
# fixed-size answer into arrays made here, and an answer whose size is only
# known at the end as a numpy view over a vector its OWNER holds. The buffer
# protocol keeps the owner alive as long as any view exists, so nothing is
# copied in either direction.

cdef extern from "hierarchy/lift_walk.hpp" namespace "davinci::hierarchy::liftwalk":
    cdef cppclass Placements[T]:
        const int64_t* parent
        const int64_t* child
        const int64_t* cls
        const T* dx
        const T* dy
        const int64_t* plevel
        size_t n
        int64_t n_cells
        int64_t depth
    cdef cppclass Boxes[T]:
        const T* x0
        const T* y0
        const T* x1
        const T* y1
        const int64_t* cell
        size_t n
    void fold_both[T](const Placements[T]& h, const Boxes[T]& a,
                      const Boxes[T]& b, T** out_box,
                      uint8_t* out_has) except +
    void descend[T](const Placements[T]& h, const Boxes[T]& rows,
                    const int64_t* reach_sel, const Boxes[T]& reach,
                    const Boxes[T]& q, const int64_t* q_skip,
                    vector[int64_t]& qid, vector[int64_t]& row,
                    vector[int64_t]& cls, vector[T]& dx,
                    vector[T]& dy) except +


cdef class _Owned64:
    """An int64 column a walk fills; numpy views it, and the view keeps it."""
    cdef vector[int64_t] v
    cdef Py_ssize_t shape[1]
    cdef Py_ssize_t strides[1]

    def __getbuffer__(self, Py_buffer* buf, int flags):
        self.shape[0] = <Py_ssize_t>self.v.size()
        self.strides[0] = <Py_ssize_t>sizeof(int64_t)
        buf.buf = <void*>self.v.data()
        buf.obj = self
        buf.len = self.shape[0] * self.strides[0]
        buf.readonly = 0
        buf.itemsize = self.strides[0]
        buf.format = b"q"
        buf.ndim = 1
        buf.shape = self.shape
        buf.strides = self.strides
        buf.suboffsets = NULL
        buf.internal = NULL

    def __releasebuffer__(self, Py_buffer* buf):
        pass

    def array(self):
        """The column as a numpy view (a fresh empty array when empty)."""
        if self.v.size() == 0:
            return _np.empty(0, dtype=_np.int64)
        return _np.asarray(self)


cdef class _Owned32:
    """An int32 column a walk fills; numpy views it, and the view keeps it."""
    cdef vector[int32_t] v
    cdef Py_ssize_t shape[1]
    cdef Py_ssize_t strides[1]

    def __getbuffer__(self, Py_buffer* buf, int flags):
        self.shape[0] = <Py_ssize_t>self.v.size()
        self.strides[0] = <Py_ssize_t>sizeof(int32_t)
        buf.buf = <void*>self.v.data()
        buf.obj = self
        buf.len = self.shape[0] * self.strides[0]
        buf.readonly = 0
        buf.itemsize = self.strides[0]
        buf.format = b"i"
        buf.ndim = 1
        buf.shape = self.shape
        buf.strides = self.strides
        buf.suboffsets = NULL
        buf.internal = NULL

    def __releasebuffer__(self, Py_buffer* buf):
        pass

    def array(self):
        """The column as a numpy view (a fresh empty array when empty)."""
        if self.v.size() == 0:
            return _np.empty(0, dtype=_np.int32)
        return _np.asarray(self)


cdef const int64_t* _p64(const int64_t[::1] mv) noexcept:
    return &mv[0] if mv.shape[0] else NULL


cdef const int32_t* _p32(const int32_t[::1] mv) noexcept:
    return &mv[0] if mv.shape[0] else NULL


def lift_fold(h, a_box, a_cell, b_box, b_cell):
    """Per cell, two item sets' boxes over its subtree (the fold of both sets).

    `h` is the placement table as numpy views (parent, child, c, dx, dy,
    plevel, n_cells, depth); `a_box`/`b_box` four columns each at the run
    width, `a_cell`/`b_cell` int64. Returns four arrays of 2 * n_cells (set
    A first) and a bool array `has`; the boxes where `has` is False are
    sentinels.
    """
    cdef int64_t n = <int64_t>int(h["n_cells"])
    wide = a_box[0].dtype == _np.int64
    dt = _np.int64 if wide else _np.int32
    out = [_np.empty(2 * n, dtype=dt) for _ in range(4)]
    has = _np.zeros(2 * n, dtype=_np.bool_)
    cdef uint8_t[::1] hv = has.view(_np.uint8)
    cdef const int64_t[::1] hp = h["parent"]
    cdef const int64_t[::1] hc = h["child"]
    cdef const int64_t[::1] hcls = h["c"]
    cdef const int64_t[::1] hlv = h["plevel"]
    cdef const int64_t[::1] ac = a_cell
    cdef const int64_t[::1] bc = b_cell
    cdef Placements[int32_t] h32
    cdef Placements[int64_t] h64
    cdef Boxes[int32_t] a32, b32
    cdef Boxes[int64_t] a64, b64
    cdef int32_t* o32[4]
    cdef int64_t* o64[4]
    cdef int32_t[::1] w32
    cdef int64_t[::1] w64
    cdef const int32_t[::1] c32
    cdef const int64_t[::1] c64
    cdef int k
    if wide:
        h64.parent = _p64(hp); h64.child = _p64(hc); h64.cls = _p64(hcls)
        h64.plevel = _p64(hlv); h64.n = <size_t>hp.shape[0]
        h64.n_cells = n; h64.depth = <int64_t>int(h["depth"])
        c64 = h["dx"]; h64.dx = _p64(c64)
        c64 = h["dy"]; h64.dy = _p64(c64)
        c64 = a_box[0]; a64.x0 = _p64(c64)
        c64 = a_box[1]; a64.y0 = _p64(c64)
        c64 = a_box[2]; a64.x1 = _p64(c64)
        c64 = a_box[3]; a64.y1 = _p64(c64)
        a64.cell = _p64(ac); a64.n = <size_t>ac.shape[0]
        c64 = b_box[0]; b64.x0 = _p64(c64)
        c64 = b_box[1]; b64.y0 = _p64(c64)
        c64 = b_box[2]; b64.x1 = _p64(c64)
        c64 = b_box[3]; b64.y1 = _p64(c64)
        b64.cell = _p64(bc); b64.n = <size_t>bc.shape[0]
        for k in range(4):
            w64 = out[k]
            o64[k] = &w64[0] if n else NULL
        fold_both[int64_t](h64, a64, b64, o64, &hv[0] if n else NULL)
    else:
        h32.parent = _p64(hp); h32.child = _p64(hc); h32.cls = _p64(hcls)
        h32.plevel = _p64(hlv); h32.n = <size_t>hp.shape[0]
        h32.n_cells = n; h32.depth = <int64_t>int(h["depth"])
        c32 = h["dx"]; h32.dx = _p32(c32)
        c32 = h["dy"]; h32.dy = _p32(c32)
        c32 = a_box[0]; a32.x0 = _p32(c32)
        c32 = a_box[1]; a32.y0 = _p32(c32)
        c32 = a_box[2]; a32.x1 = _p32(c32)
        c32 = a_box[3]; a32.y1 = _p32(c32)
        a32.cell = _p64(ac); a32.n = <size_t>ac.shape[0]
        c32 = b_box[0]; b32.x0 = _p32(c32)
        c32 = b_box[1]; b32.y0 = _p32(c32)
        c32 = b_box[2]; b32.x1 = _p32(c32)
        c32 = b_box[3]; b32.y1 = _p32(c32)
        b32.cell = _p64(bc); b32.n = <size_t>bc.shape[0]
        for k in range(4):
            w32 = out[k]
            o32[k] = &w32[0] if n else NULL
        fold_both[int32_t](h32, a32, b32, o32, &hv[0] if n else NULL)
    return out, has


def lift_descend(h, rows_box, rows_cell, reach_sel, reach_box, q_box, q_cell,
                 q_skip):
    """Every intruder row under each query whose placed box overlaps it
    (the descent). Arguments as `lift_fold` takes them, plus the
    reaching placements (`reach_sel`, int64) with their subtree boxes in
    the parent (`reach_box`) and the queries (`q_box`, `q_cell`, `q_skip`).
    Returns (qid, row, c, dx, dy): int64, int64, int64 and two columns at
    the run width, as views over columns this call's owners hold.
    """
    wide = rows_box[0].dtype == _np.int64
    cdef const int64_t[::1] hp = h["parent"]
    cdef const int64_t[::1] hc = h["child"]
    cdef const int64_t[::1] hcls = h["c"]
    cdef const int64_t[::1] hlv = h["plevel"]
    cdef const int64_t[::1] rc = rows_cell
    cdef const int64_t[::1] rs = reach_sel
    cdef const int64_t[::1] qc = q_cell
    cdef const int64_t[::1] qs = q_skip
    cdef Placements[int32_t] h32
    cdef Placements[int64_t] h64
    cdef Boxes[int32_t] r32, e32, q32
    cdef Boxes[int64_t] r64, e64, q64
    cdef const int32_t[::1] c32
    cdef const int64_t[::1] c64
    cdef _Owned64 qid = _Owned64()
    cdef _Owned64 row = _Owned64()
    cdef _Owned64 cls = _Owned64()
    cdef _Owned64 dx64 = _Owned64()
    cdef _Owned64 dy64 = _Owned64()
    cdef _Owned32 dx32 = _Owned32()
    cdef _Owned32 dy32 = _Owned32()
    if wide:
        h64.parent = _p64(hp); h64.child = _p64(hc); h64.cls = _p64(hcls)
        h64.plevel = _p64(hlv); h64.n = <size_t>hp.shape[0]
        h64.n_cells = <int64_t>int(h["n_cells"]); h64.depth = <int64_t>int(h["depth"])
        c64 = h["dx"]; h64.dx = _p64(c64)
        c64 = h["dy"]; h64.dy = _p64(c64)
        c64 = rows_box[0]; r64.x0 = _p64(c64)
        c64 = rows_box[1]; r64.y0 = _p64(c64)
        c64 = rows_box[2]; r64.x1 = _p64(c64)
        c64 = rows_box[3]; r64.y1 = _p64(c64)
        r64.cell = _p64(rc); r64.n = <size_t>rc.shape[0]
        c64 = reach_box[0]; e64.x0 = _p64(c64)
        c64 = reach_box[1]; e64.y0 = _p64(c64)
        c64 = reach_box[2]; e64.x1 = _p64(c64)
        c64 = reach_box[3]; e64.y1 = _p64(c64)
        e64.cell = NULL; e64.n = <size_t>rs.shape[0]
        c64 = q_box[0]; q64.x0 = _p64(c64)
        c64 = q_box[1]; q64.y0 = _p64(c64)
        c64 = q_box[2]; q64.x1 = _p64(c64)
        c64 = q_box[3]; q64.y1 = _p64(c64)
        q64.cell = _p64(qc); q64.n = <size_t>qc.shape[0]
        descend[int64_t](h64, r64, _p64(rs), e64, q64, _p64(qs),
                         qid.v, row.v, cls.v, dx64.v, dy64.v)
        return qid.array(), row.array(), cls.array(), dx64.array(), dy64.array()
    h32.parent = _p64(hp); h32.child = _p64(hc); h32.cls = _p64(hcls)
    h32.plevel = _p64(hlv); h32.n = <size_t>hp.shape[0]
    h32.n_cells = <int64_t>int(h["n_cells"]); h32.depth = <int64_t>int(h["depth"])
    c32 = h["dx"]; h32.dx = _p32(c32)
    c32 = h["dy"]; h32.dy = _p32(c32)
    c32 = rows_box[0]; r32.x0 = _p32(c32)
    c32 = rows_box[1]; r32.y0 = _p32(c32)
    c32 = rows_box[2]; r32.x1 = _p32(c32)
    c32 = rows_box[3]; r32.y1 = _p32(c32)
    r32.cell = _p64(rc); r32.n = <size_t>rc.shape[0]
    c32 = reach_box[0]; e32.x0 = _p32(c32)
    c32 = reach_box[1]; e32.y0 = _p32(c32)
    c32 = reach_box[2]; e32.x1 = _p32(c32)
    c32 = reach_box[3]; e32.y1 = _p32(c32)
    e32.cell = NULL; e32.n = <size_t>rs.shape[0]
    c32 = q_box[0]; q32.x0 = _p32(c32)
    c32 = q_box[1]; q32.y0 = _p32(c32)
    c32 = q_box[2]; q32.x1 = _p32(c32)
    c32 = q_box[3]; q32.y1 = _p32(c32)
    q32.cell = _p64(qc); q32.n = <size_t>qc.shape[0]
    descend[int32_t](h32, r32, _p64(rs), e32, q32, _p64(qs),
                     qid.v, row.v, cls.v, dx32.v, dy32.v)
    return qid.array(), row.array(), cls.array(), dx32.array(), dy32.array()


cdef extern from "hierarchy/lift_walk.hpp" namespace "davinci::hierarchy::liftwalk":
    void outside_hits[T](const int64_t* qe, const int64_t* hit_qid,
                         const int64_t* hit_row, const int64_t* hit_cls,
                         const T* hit_dx, const T* hit_dy, size_t n_hits,
                         const Boxes[T]& rows, vector[int64_t]& e,
                         vector[int64_t]& row, vector[int64_t]& cls,
                         vector[T]& dx, vector[T]& dy,
                         vector[T]* box) except +
    void contexts[T](const Placements[T]& h, const int64_t* level,
                     const int64_t* out_e, const int64_t* out_row,
                     const int64_t* out_cls, const T* out_dx, const T* out_dy,
                     const Boxes[T]& out_box, size_t n_out, const int64_t* qe,
                     const Boxes[T]& qbox, size_t n_q, int64_t n_rows,
                     vector[int64_t]& cell, vector[int64_t]& row,
                     vector[int64_t]& cls, vector[T]& dx, vector[T]& dy,
                     vector[T]* box) except +
    void touched[T](const T* x, const T* y, const int64_t* sizes,
                    const int64_t* cell, size_t n_rings, const Boxes[T]& cx,
                    int64_t n_cells, uint8_t* out) except +


cdef class _OwnedBox64:
    """Four int64 columns a walk fills: a box table, viewed column by column."""
    cdef vector[int64_t] v[4]
    cdef object cols

    def __cinit__(self):
        self.cols = None

    def arrays(self):
        """The four columns as numpy views over this object's vectors."""
        out = []
        cdef int k
        cdef _Owned64 col
        for k in range(4):
            col = _Owned64()
            col.v.swap(self.v[k])
            out.append(col.array())
        return out


cdef class _OwnedBox32:
    """Four int32 columns a walk fills: a box table, viewed column by column."""
    cdef vector[int32_t] v[4]

    def arrays(self):
        """The four columns as numpy views over this object's vectors."""
        out = []
        cdef int k
        cdef _Owned32 col
        for k in range(4):
            col = _Owned32()
            col.v.swap(self.v[k])
            out.append(col.array())
        return out


cdef void _boxes64(Boxes[int64_t]* b, cols, cells) except *:
    cdef const int64_t[::1] c
    c = cols[0]; b.x0 = _p64(c)
    c = cols[1]; b.y0 = _p64(c)
    c = cols[2]; b.x1 = _p64(c)
    c = cols[3]; b.y1 = _p64(c)
    b.n = <size_t>len(cols[0])
    if cells is not None:
        c = cells; b.cell = _p64(c)
    else:
        b.cell = NULL


cdef void _boxes32(Boxes[int32_t]* b, cols, cells) except *:
    cdef const int32_t[::1] c
    cdef const int64_t[::1] cc
    c = cols[0]; b.x0 = _p32(c)
    c = cols[1]; b.y0 = _p32(c)
    c = cols[2]; b.x1 = _p32(c)
    c = cols[3]; b.y1 = _p32(c)
    b.n = <size_t>len(cols[0])
    if cells is not None:
        cc = cells; b.cell = _p64(cc)
    else:
        b.cell = NULL


cdef void _placements64(Placements[int64_t]* h, hn) except *:
    cdef const int64_t[::1] c
    c = hn["parent"]; h.parent = _p64(c); h.n = <size_t>c.shape[0]
    c = hn["child"]; h.child = _p64(c)
    c = hn["c"]; h.cls = _p64(c)
    c = hn["plevel"]; h.plevel = _p64(c)
    c = hn["dx"]; h.dx = _p64(c)
    c = hn["dy"]; h.dy = _p64(c)
    h.n_cells = <int64_t>int(hn["n_cells"])
    h.depth = <int64_t>int(hn["depth"])


cdef void _placements32(Placements[int32_t]* h, hn) except *:
    cdef const int64_t[::1] c
    cdef const int32_t[::1] d
    c = hn["parent"]; h.parent = _p64(c); h.n = <size_t>c.shape[0]
    c = hn["child"]; h.child = _p64(c)
    c = hn["c"]; h.cls = _p64(c)
    c = hn["plevel"]; h.plevel = _p64(c)
    d = hn["dx"]; h.dx = _p32(d)
    d = hn["dy"]; h.dy = _p32(d)
    h.n_cells = <int64_t>int(hn["n_cells"])
    h.depth = <int64_t>int(hn["depth"])


def lift_outside(qe, hit_qid, hit_row, hit_c, hit_dx, hit_dy, rows_box):
    """The placement questions' hits once per (placement, row, transform)
    (the outside hits): `qe` int64 per query, the hits as a descent
    returned them, `rows_box` the intruder rows' four box columns. Returns
    (e, row, c, dx, dy, [x0, y0, x1, y1]) as views over owned columns, in
    ascending ((e * n_rows + row) * 8 + c, dx, dy) order (lift_walk.hpp)."""
    wide = rows_box[0].dtype == _np.int64
    cdef const int64_t[::1] q = qe
    cdef const int64_t[::1] hq = hit_qid
    cdef const int64_t[::1] hr = hit_row
    cdef const int64_t[::1] hc = hit_c
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef Boxes[int64_t] r64
    cdef Boxes[int32_t] r32
    cdef _Owned64 e = _Owned64()
    cdef _Owned64 row = _Owned64()
    cdef _Owned64 cls = _Owned64()
    cdef _Owned64 dx64 = _Owned64()
    cdef _Owned64 dy64 = _Owned64()
    cdef _Owned32 dx32 = _Owned32()
    cdef _Owned32 dy32 = _Owned32()
    cdef _OwnedBox64 b64 = _OwnedBox64()
    cdef _OwnedBox32 b32 = _OwnedBox32()
    if wide:
        x64 = hit_dx; y64 = hit_dy
        _boxes64(&r64, rows_box, None)
        outside_hits[int64_t](_p64(q), _p64(hq), _p64(hr), _p64(hc), _p64(x64),
                              _p64(y64), <size_t>hq.shape[0], r64, e.v, row.v,
                              cls.v, dx64.v, dy64.v, &b64.v[0])
        return e.array(), row.array(), cls.array(), dx64.array(), dy64.array(), b64.arrays()
    x32 = hit_dx; y32 = hit_dy
    _boxes32(&r32, rows_box, None)
    outside_hits[int32_t](_p64(q), _p64(hq), _p64(hr), _p64(hc), _p32(x32),
                          _p32(y32), <size_t>hq.shape[0], r32, e.v, row.v,
                          cls.v, dx32.v, dy32.v, &b32.v[0])
    return e.array(), row.array(), cls.array(), dx32.array(), dy32.array(), b32.arrays()


def lift_contexts(h, level, out_e, out_row, out_c, out_dx, out_dy, out_box,
                  qe, qbox, n_rows):
    """Every cell's context region (the contexts): the outside hits
    (`out_*`, as lift_outside returned them) carried down through the
    placement questions (`qe`, `qbox`). `level` is int64 per cell, `n_rows`
    the intruder row count. Returns (cell, row, c, dx, dy, [x0, y0, x1, y1])
    as views over owned columns."""
    wide = out_box[0].dtype == _np.int64
    cdef const int64_t[::1] lv = level
    cdef const int64_t[::1] oe = out_e
    cdef const int64_t[::1] orow = out_row
    cdef const int64_t[::1] oc = out_c
    cdef const int64_t[::1] q = qe
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef Placements[int64_t] h64
    cdef Placements[int32_t] h32
    cdef Boxes[int64_t] ob64, qb64
    cdef Boxes[int32_t] ob32, qb32
    cdef _Owned64 cell = _Owned64()
    cdef _Owned64 row = _Owned64()
    cdef _Owned64 cls = _Owned64()
    cdef _Owned64 dx64 = _Owned64()
    cdef _Owned64 dy64 = _Owned64()
    cdef _Owned32 dx32 = _Owned32()
    cdef _Owned32 dy32 = _Owned32()
    cdef _OwnedBox64 b64 = _OwnedBox64()
    cdef _OwnedBox32 b32 = _OwnedBox32()
    if wide:
        _placements64(&h64, h)
        x64 = out_dx; y64 = out_dy
        _boxes64(&ob64, out_box, None)
        _boxes64(&qb64, qbox, None)
        contexts[int64_t](h64, _p64(lv), _p64(oe), _p64(orow), _p64(oc), _p64(x64),
                          _p64(y64), ob64, <size_t>oe.shape[0], _p64(q), qb64,
                          <size_t>q.shape[0], <int64_t>int(n_rows), cell.v, row.v,
                          cls.v, dx64.v, dy64.v, &b64.v[0])
        return cell.array(), row.array(), cls.array(), dx64.array(), dy64.array(), b64.arrays()
    _placements32(&h32, h)
    x32 = out_dx; y32 = out_dy
    _boxes32(&ob32, out_box, None)
    _boxes32(&qb32, qbox, None)
    contexts[int32_t](h32, _p64(lv), _p64(oe), _p64(orow), _p64(oc), _p32(x32),
                      _p32(y32), ob32, <size_t>oe.shape[0], _p64(q), qb32,
                      <size_t>q.shape[0], <int64_t>int(n_rows), cell.v, row.v,
                      cls.v, dx32.v, dy32.v, &b32.v[0])
    return cell.array(), row.array(), cls.array(), dx32.array(), dy32.array(), b32.arrays()


def lift_touched(x, y, sizes, cell, cx_cell, cx_box, n_cells):
    """Which rings the context region of their cell reaches
    (the touched test): `x`, `y` the rings' vertices at the run width,
    `sizes` int64 per ring, `cell` int64 per ring, the region as
    (`cx_cell`, `cx_box`). Returns a bool array per ring."""
    wide = x.dtype == _np.int64
    cdef const int64_t[::1] sz = sizes
    cdef const int64_t[::1] cl = cell
    cdef const int64_t[::1] x64
    cdef const int64_t[::1] y64
    cdef const int32_t[::1] x32
    cdef const int32_t[::1] y32
    cdef Boxes[int64_t] c64
    cdef Boxes[int32_t] c32
    out = _np.zeros(int(sz.shape[0]), dtype=_np.bool_)
    cdef uint8_t[::1] ov = out.view(_np.uint8)
    cdef uint8_t* op = &ov[0] if ov.shape[0] else NULL
    if wide:
        x64 = x; y64 = y
        _boxes64(&c64, cx_box, cx_cell)
        touched[int64_t](_p64(x64), _p64(y64), _p64(sz), _p64(cl),
                         <size_t>sz.shape[0], c64, <int64_t>int(n_cells), op)
        return out
    x32 = x; y32 = y
    _boxes32(&c32, cx_box, cx_cell)
    touched[int32_t](_p32(x32), _p32(y32), _p64(sz), _p64(cl),
                     <size_t>sz.shape[0], c32, <int64_t>int(n_cells), op)
    return out


# ---------------------------------------------------------- placement tree
#
# The layout's cell graph in C++ (hierarchy/placement_tree.hpp): levels, the
# settled top, reach, multiplicity, carries, and the native flatten. The tree
# VIEWS the open's placement tables, so the Layout it was built from must
# outlive it -- the wrapper holds that Layout. Graph answers come back as
# small numpy copies (they are per cell, not per placement); the flatten
# writes into numpy arrays allocated here, through their data pointers.

cdef extern from "hierarchy/placement_tree.hpp" namespace "davinci::hierarchy" nogil:
    cdef cppclass LinearPart:
        double angle_degrees
        double magnification
        cpp_bool mirror
    void linear_entries_columns(const double* angle_degrees,
                                const double* magnification,
                                const uint8_t* mirror, size_t count,
                                double* a, double* b, double* c,
                                double* d) nogil


def linear_entries(angle, mag, mirror):
    """The float64 matrix entries of non-orthogonal linear parts.

    Parameters
    ----------
    angle : array-like
        float64 angle per row, in degrees counter-clockwise.
    mag : array-like
        float64 magnification per row.
    mirror : array-like
        Whether each row mirrors about x first (bool or 0 / 1).

    Returns
    -------
    tuple of numpy.ndarray
        ``(a, b, c, d)``, float64, one value per row: ``x' = a x + b y``,
        ``y' = c x + d y`` before the single rounding.

    Raises
    ------
    ValueError
        For columns of unequal length.

    Notes
    -----
    THE ONE DEFINITION of these entries (the core's ``linear_entries``):
    the placement tree holds the same numbers, and the variant matrices
    built for the host and for a device take theirs from here, so a rotated
    vertex rounds alike on every path. O(rows); 32 B per row returned.
    """
    cdef const double[::1] av = _np.ascontiguousarray(angle, dtype=_np.float64)
    cdef const double[::1] mv = _np.ascontiguousarray(mag, dtype=_np.float64)
    cdef const uint8_t[::1] rv = _np.ascontiguousarray(mirror, dtype=_np.uint8)
    cdef size_t n = av.shape[0]
    if <size_t>mv.shape[0] != n or <size_t>rv.shape[0] != n:
        raise ValueError("linear_entries: angle, mag and mirror differ in length")
    out = _np.empty((4, n), dtype=_np.float64)
    cdef double[:, ::1] ov = out
    if n:
        with nogil:
            linear_entries_columns(&av[0], &mv[0], &rv[0], n, &ov[0, 0],
                                   &ov[1, 0], &ov[2, 0], &ov[3, 0])
    return out[0], out[1], out[2], out[3]


cdef extern from "io/layout_probe_profile.hpp" namespace "davinci::hierarchy":
    cdef cppclass HierProfileOptions:
        vector[int64_t] reaches
        double fill_min
        double large_share
        int64_t sprawl_extent
        uint32_t pseudo_array_min
        uint32_t grid_tiles
        uint32_t max_pairs

    cdef cppclass HierProfile:
        vector[uint32_t] keys
        size_t reach_count
        vector[int64_t] reaches
        size_t depth
        vector[uint64_t] mult_profile
        vector[uint64_t] unit_profile
        vector[uint64_t] depth_profile
        vector[uint64_t] array_flat_polygons
        vector[uint64_t] iso_flat_polygons
        vector[uint64_t] unit_saving
        vector[uint64_t] lc_offsets
        vector[uint32_t] lc_cell
        vector[uint64_t] lc_sub_polygons
        vector[int64_t] lc_sub_box
        vector[int64_t] lc_gap
        vector[uint8_t] lc_class
        vector[float] lc_fill
        vector[float] lc_chip_share
        vector[int64_t] cell_box
        int64_t chip_box[4]
        vector[uint32_t] pseudo_parent
        vector[uint32_t] pseudo_child
        vector[uint32_t] pseudo_nx
        vector[uint32_t] pseudo_ny
        vector[int64_t] pseudo_pitch_x
        vector[int64_t] pseudo_pitch_y
        cpp_bool pairs_complete
        vector[uint32_t] pair_a
        vector[uint32_t] pair_b
        vector[uint64_t] pair_cells
        vector[uint64_t] pair_occurrences
        uint64_t rows_visited
        uint64_t box_pairs_tested
        uint64_t grids
        uint64_t grid_bytes
        uint64_t grid_shapes


    cdef cppclass NeighbourProfileCache:
        NeighbourProfileCache() except +
        HierProfile get(const LayoutDatabase&, const ProfileTreeView&,
                        vector[uint32_t], HierProfileOptions, double&) except + nogil


cdef extern from "hierarchy/placement_tree.hpp" namespace "davinci::hierarchy" nogil:
    cdef cppclass PlacementTreeC "davinci::hierarchy::PlacementTree":
        PlacementTreeC(const LayoutDatabase& db, int64_t chosen_top) except +
        cpp_bool matches_store()
        uint32_t cell_count()
        uint32_t top_cell()
        const vector[uint16_t]& levels()
        uint16_t max_level()
        const vector[uint8_t]& reached()
        cpp_bool all_reached()
        const vector[uint64_t]& multiplicity()
        cpp_bool multiplicity_overflowed()
        const vector[uint32_t]& live_edge_parent()
        const vector[uint32_t]& live_edge_child()
        const vector[uint32_t]& live_single_rows()
        const vector[uint32_t]& live_lattice_rows()
        vector[uint8_t] carries(const uint8_t* content) except +
        void variant_boxes[W](W** box, uint8_t* has, W** matrix,
                              const int64_t* identity_of_cell,
                              const int64_t* cell_of,
                              size_t variant_count) except +
        vector[LinearPart] nonorthogonal_parts() except +
        uint64_t closure_misses()
        cpp_bool row_variants_are_identity(const uint32_t*, size_t) except +
        const vector[uint64_t]& frame_ptr()
        const vector[uint32_t]& frame_ids()
        const vector[LinearPart]& frame_parts()
        const vector[uint8_t]& cell_frames()
        uint8_t frames_of_variants(const uint32_t* variants,
                                   size_t count) except +
    cdef cppclass LayerRings[T]:
        const T* x
        const T* y
        const int64_t* start
        const int64_t* size
        const uint32_t* owner_variant
        const uint8_t* hole
        size_t ring_count
        size_t vertex_count
        cpp_bool edge_rows
    cdef cppclass CoordBox:
        int64_t x0
        int64_t y0
        int64_t x1
        int64_t y1
    cdef cppclass WindowSet:
        WindowSet(const CoordBox* boxes, size_t count) except +
    cdef cppclass LayerExpansion[T]:
        LayerExpansion(const PlacementTreeC& tree, const LayerRings[T]& rings,
                       const WindowSet* windows, int threads) except +
        uint64_t ring_total()
        uint64_t vertex_total()
        uint64_t unwindowed_ring_total()
        double extent_bound()
        void fill(T* out_x, T* out_y, int64_t* out_size,
                  int64_t* out_source, int threads)
        void move_each_image(int64_t vx, int64_t vy) except +
    vector[uint8_t] cells_resolved_in_own_frame[T](
        const PlacementTreeC& tree, const LayerRings[T]& rings) except +


cdef extern from "hierarchy/deep_scalar.hpp" namespace "davinci::hierarchy":
    cdef enum class ScalarOperation(uint8_t):
        Bbox
        IsEmpty
        Area
        Perimeter
    cdef cppclass DeepScalarResult:
        CoordBox box
        int64_t value
        string integer_text
        cpp_bool empty
    DeepScalarResult reduce_deep_scalar[T](const PlacementTreeC&, const LayerRings[T]&,
                                           ScalarOperation) except +


cdef extern from "hierarchy/deep_scalar.hpp" namespace "davinci::hierarchy" nogil:
    vector[int64_t] c_scalar_row_measures "davinci::hierarchy::scalar_row_measures"[T](
        const T*, const T*, size_t, const int64_t*, const int64_t*, size_t, ScalarOperation) except +
    DeepScalarResult c_scalar_weighted_sum "davinci::hierarchy::scalar_weighted_sum"(
        const vector[int64_t]&, const vector[uint32_t]&, const vector[double]&, const vector[uint64_t]&, cpp_bool) except +


def native_ring_measures(x, y, starts, sizes):
    """Batch doubled areas through the existing checked native row kernel."""
    xa, ya = _np.ascontiguousarray(x), _np.ascontiguousarray(y)
    if xa.ndim != 1 or ya.ndim != 1 or xa.size != ya.size or xa.dtype != ya.dtype:
        raise ValueError("row-measure coordinate columns differ")
    cdef const int64_t[::1] ss = _np.ascontiguousarray(starts, dtype=_np.int64)
    cdef const int64_t[::1] nn = _np.ascontiguousarray(sizes, dtype=_np.int64)
    if ss.shape[0] != nn.shape[0]:
        raise ValueError("row-measure windows differ in length")
    cdef size_t rows = nn.shape[0], vertices = xa.size
    cdef const int64_t* sp = &ss[0] if rows else NULL
    cdef const int64_t* nptr = &nn[0] if rows else NULL
    cdef const int32_t[::1] xx32, yy32
    cdef const int64_t[::1] xx64, yy64
    cdef const int32_t* xp32 = NULL
    cdef const int32_t* yp32 = NULL
    cdef const int64_t* xp64 = NULL
    cdef const int64_t* yp64 = NULL
    cdef vector[int64_t] answer
    if xa.dtype == _np.int32:
        xx32, yy32 = xa, ya
        if vertices:
            xp32, yp32 = &xx32[0], &yy32[0]
        with nogil:
            answer = c_scalar_row_measures[int32_t](xp32, yp32, vertices, sp, nptr, rows, ScalarOperation.Area)
    elif xa.dtype == _np.int64:
        xx64, yy64 = xa, ya
        if vertices:
            xp64, yp64 = &xx64[0], &yy64[0]
        with nogil:
            answer = c_scalar_row_measures[int64_t](xp64, yp64, vertices, sp, nptr, rows, ScalarOperation.Area)
    else:
        raise TypeError("row measures need int32 or int64 coordinates")
    return _copy_i64(answer)


def native_weighted_total(measures, cells, weights):
    """Use the existing exact/fractional native scalar reduction."""
    cdef const int64_t[::1] mm = _np.ascontiguousarray(measures, dtype=_np.int64)
    cdef const uint32_t[::1] cc = _np.ascontiguousarray(cells, dtype=_np.uint32)
    cdef const double[::1] ww = _np.ascontiguousarray(weights, dtype=_np.float64)
    if mm.shape[0] != cc.shape[0]:
        raise ValueError("weighted rows differ in length")
    cdef vector[int64_t] values
    cdef vector[uint32_t] owners
    cdef vector[double] factors
    cdef vector[uint64_t] odd
    cdef Py_ssize_t i
    for i in range(mm.shape[0]):
        if cc[i] >= ww.shape[0]:
            raise ValueError("weighted cell outside plan")
        values.push_back(mm[i])
        owners.push_back(cc[i])
    for i in range(ww.shape[0]):
        factors.push_back(ww[i])
    cdef DeepScalarResult answer
    with nogil:
        answer = c_scalar_weighted_sum(values, owners, factors, odd, False)
    return int(answer.integer_text.decode("ascii")) if not answer.integer_text.empty() else int(answer.value)


cdef WindowSet* _window_set(boxes) except NULL:
    """Closed boxes as a new ``WindowSet`` (the caller deletes it).

    ``boxes`` is anything numpy reads as ``(k, 4)`` integers ``x0, y0, x1,
    y1`` (k may be 0); a box past int64 raises OverflowError, any other shape
    ValueError. The set copies the boxes (32 B each) and indexes them.
    """
    arr = _np.ascontiguousarray(_np.asarray(boxes, dtype=_np.int64).reshape(-1, 4))
    cdef const int64_t[:, ::1] view = arr
    cdef size_t count = <size_t>arr.shape[0]
    cdef const CoordBox* first = NULL
    if count:
        # CoordBox is four int64 in this order: a row of the array is one
        first = <const CoordBox*>&view[0, 0]
    return new WindowSet(first, count)


cdef object _u32_as_i64(const vector[uint32_t]& v):
    """A uint32 column as a fresh int64 array (the plan's index type)."""
    return _view_u32(v, None).astype(_np.int64)


def _check_projection(double extent, uint64_t rings, uint64_t vertices,
                      int coordinate_bytes, dict limits):
    """Refuse a projection the route cannot hold exactly, before allocating.

    Parameters
    ----------
    extent : float
        ``LayerExpansion::extent_bound()``: a bound on every coordinate and
        intermediate value the flatten forms.
    rings, vertices : int
        The planned answer's size (already checked to fit 63 bits).
    coordinate_bytes : int
        4 on an int32 run, 8 on an int64 one.
    limits : dict
        ``coordinate`` (the largest magnitude the width holds) and
        ``budget`` (bytes the answer may take; -1 for no limit).

    Raises
    ------
    OverflowError
        When the bound -- grown by a relative 2**-40 and two dbu for its own
        float rounding -- passes the coordinate limit, or is not a number.
    MemoryError
        When the answer's bytes pass the budget.

    Notes
    -----
    THE CORE HAS ALREADY REFUSED a bound past the run's width (every
    flatten, ``LayerExpansion``'s constructor); the limit here is the
    caller's own and may be tighter -- the C++ route's +-2**60 on an int64
    run. ``limits`` without ``coordinate`` checks the budget alone.

    THE BYTES ARE PYTHON INTEGERS: two coordinate columns and one int64
    size per ring, a product that cannot wrap here.
    """
    coordinate = limits.get("coordinate")
    if coordinate is not None and \
            not extent * (1.0 + 2.0 ** -40) + 2.0 <= coordinate:
        raise OverflowError(
            f"project: the flat projection may reach |coordinate| "
            f"{extent:.6g}, past the run width's {coordinate:.6g}")
    needed = 2 * int(vertices) * coordinate_bytes \
        + 8 * int(rings) * limits.get("ring_columns", 1)
    if 0 <= limits["budget"] < needed:
        raise MemoryError(
            f"flatten: the flat projection takes {needed} bytes, over the "
            f"budget of {limits['budget']}")


def _ring_columns(x, y, start, size, owner_variant, what):
    """One layer's ring columns in the types the core reads, lengths checked.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, start, size, owner_variant)``: x and y contiguous at one
        width, int64 start and size, uint32 owners -- views where the
        caller's columns already are that.

    Raises
    ------
    ValueError
        For x and y of two lengths, or start / size / owners not one per
        ring.

    Notes
    -----
    ONLY THE LENGTHS HERE. Each ring's window (start, size) and owner are
    checked in the core, ring by ring and without forming start + size,
    which wraps in int64 for a crafted pair near 2**62: the check here
    once did exactly that, passed, and the walk read 2**62 elements past
    the columns (review finding B1).
    """
    x = _np.ascontiguousarray(x)
    y = _np.ascontiguousarray(y, dtype=x.dtype)
    start = _np.ascontiguousarray(start, dtype=_np.int64)
    size = _np.ascontiguousarray(size, dtype=_np.int64)
    owner_variant = _np.ascontiguousarray(owner_variant, dtype=_np.uint32)
    n = size.shape[0]
    if start.shape[0] != n or owner_variant.shape[0] != n:
        raise ValueError(f"{what}: start, size and owner need one entry "
                         f"per ring")
    if y.shape[0] != x.shape[0]:
        raise ValueError(f"{what}: x and y hold {x.shape[0]} and "
                         f"{y.shape[0]} vertices")
    return x, y, start, size, owner_variant


def _thread_count(int threads):
    """The thread count a fill runs with: at least 1, at most the cores.

    Notes
    -----
    OpenMP takes the request as given, so ``threads=10**6`` asked for a
    million threads; the machine's cores are the most a fill can use.
    """
    import os

    return max(1, min(threads, os.cpu_count() or 1))


cdef extern from "io/layout_probe_tree_view.hpp" namespace "davinci::hierarchy":
    cdef cppclass ProfileTreeView:
        pass

    cdef cppclass PlacementTreeProfileView(ProfileTreeView):
        PlacementTreeProfileView(const PlacementTreeC& tree,
                                 const LayoutDatabase& database)

    HierProfile hierarchy_profile(const LayoutDatabase& database,
                                  const ProfileTreeView& tree,
                                  HierProfileOptions options) except + nogil
    HierProfile neighbour_checks_c "davinci::hierarchy::neighbour_checks"(
                                 const LayoutDatabase& database,
                                 const ProfileTreeView& tree,
                                 const vector[uint32_t]& layer_keys,
                                 HierProfileOptions options) except + nogil


# --- route select ---
cdef extern from "io/route_select.hpp" namespace "davinci::io":
    cdef cppclass RouteCounts:
        uint64_t flat
        uint64_t hier
        uint64_t profiles
        uint64_t neighbours
        uint64_t fallback_unknown_key

    cdef cppclass RouteSelector:
        RouteSelector() except +
        cpp_bool gate(const LayoutDatabase& database, const ProfileTreeView& tree,
                      uint32_t key, uint64_t stored, uint64_t flat,
                      const string& mode, const string& seed,
                      uint64_t budget_bytes, cpp_bool has_key) except +
        RouteCounts counts()


# Copy retained arrays and preserve whether co-occurrence counts are complete.
cdef object _profile_dict(const HierProfile& p, bint neighbours):
    """A HierProfile as NumPy copies (see PlacementTree.hier_profile)."""
    cdef size_t L = p.keys.size()
    cdef size_t D = p.depth + 1
    out = {
        "keys": _np.array(_view_u32(p.keys, None), dtype=_np.uint32),
        "reaches": _copy_i64(p.reaches),
        "depth": int(p.depth),
        "mult_profile": _np.array(_view_u64(p.mult_profile, None)).reshape(L, 6),
        "unit_profile": _np.array(_view_u64(p.unit_profile, None)).reshape(L, 4),
        "depth_profile": _np.array(_view_u64(p.depth_profile, None)).reshape(L, D),
        "array_flat_polygons": _np.array(_view_u64(p.array_flat_polygons, None)),
        "lc_offsets": _np.array(_view_u64(p.lc_offsets, None)),
        "lc_cell": _np.array(_view_u32(p.lc_cell, None), dtype=_np.uint32),
        "lc_sub_polygons": _np.array(_view_u64(p.lc_sub_polygons, None)),
        "lc_sub_box": _copy_i64(p.lc_sub_box).reshape(-1, 4),
        "lc_class": _np.array(_view_u8(p.lc_class, None), dtype=_np.uint8),
        "lc_fill": _copy_f32(p.lc_fill),
        "lc_chip_share": _copy_f32(p.lc_chip_share),
        "chip_box": [int(p.chip_box[0]), int(p.chip_box[1]),
                     int(p.chip_box[2]), int(p.chip_box[3])],
        "rows_visited": int(p.rows_visited),
    }
    if neighbours:
        R = p.reach_count
        out["iso_flat_polygons"] = _np.array(
            _view_u64(p.iso_flat_polygons, None)).reshape(L, R)
        out["unit_saving"] = _np.array(_view_u64(p.unit_saving, None)).reshape(L, R)
        out["lc_gap"] = _copy_i64(p.lc_gap)
        out["box_pairs_tested"] = int(p.box_pairs_tested)
        out["grids"] = int(p.grids)
        out["grid_bytes"] = int(p.grid_bytes)
        out["grid_shapes"] = int(p.grid_shapes)
    else:
        out["cell_box"] = _copy_i64(p.cell_box).reshape(-1, 4)
        out["pseudo_parent"] = _np.array(_view_u32(p.pseudo_parent, None), dtype=_np.uint32)
        out["pseudo_child"] = _np.array(_view_u32(p.pseudo_child, None), dtype=_np.uint32)
        out["pseudo_nx"] = _np.array(_view_u32(p.pseudo_nx, None), dtype=_np.uint32)
        out["pseudo_ny"] = _np.array(_view_u32(p.pseudo_ny, None), dtype=_np.uint32)
        out["pseudo_pitch_x"] = _copy_i64(p.pseudo_pitch_x)
        out["pseudo_pitch_y"] = _copy_i64(p.pseudo_pitch_y)
        out["pairs_complete"] = bool(p.pairs_complete)
        out["pair_a"] = _np.array(_view_u32(p.pair_a, None), dtype=_np.uint32)
        out["pair_b"] = _np.array(_view_u32(p.pair_b, None), dtype=_np.uint32)
        out["pair_cells"] = _np.array(_view_u64(p.pair_cells, None))
        out["pair_occurrences"] = _np.array(_view_u64(p.pair_occurrences, None))
    return out


cdef object _neighbour_dict(const HierProfile& p, double seconds):
    """Export detached profile columns at the public array boundary."""
    cdef size_t L = p.keys.size(), R = p.reach_count
    # The historical empty result exposes float64 for these four columns.
    return {
        "keys": _np.array(_view_u32(p.keys, None), dtype=_np.uint32),
        "reaches": _copy_i64(p.reaches),
        "iso_flat_polygons": _np.array(_view_u64(p.iso_flat_polygons, None)).reshape(L, R),
        "unit_saving": _np.array(_view_u64(p.unit_saving, None)).reshape(L, R),
        "lc_offsets": _np.array(_view_u64(p.lc_offsets, None)),
        "lc_cell": _np.array(_view_u32(p.lc_cell, None), dtype=_np.uint32) if L else _np.empty(0),
        "lc_gap": _copy_i64(p.lc_gap) if L else _np.empty(0),
        "lc_class": _np.array(_view_u8(p.lc_class, None), dtype=_np.uint8) if L else _np.empty(0),
        "lc_sub_polygons": _np.array(_view_u64(p.lc_sub_polygons, None)) if L else _np.empty(0),
        "rows_visited": int(p.rows_visited), "box_pairs_tested": int(p.box_pairs_tested),
        "grids": int(p.grids), "grid_bytes": int(p.grid_bytes),
        "grid_shapes": int(p.grid_shapes), "seconds": seconds,
    }


cdef extern from "hierarchy/row_frames.hpp" namespace "davinci::hierarchy":
    cdef cppclass FrameWindow:
        string lo_num, lo_den, hi_num, hi_den
        cpp_bool inclusive, negate
    cdef enum class FrameMeasure(int32_t):
        Area
        Perimeter
        Width
        Height
        Minimum
        Maximum
        AreaRatio
        Aspect
        RelativeHeight
    cdef cppclass FrameRows[T]:
        cpp_bool generated
        vector[int64_t] positions
        vector[T] x, y
        vector[int64_t] sizes
        vector[uint32_t] owners
    FrameRows[T] filter_frame_rows[T](const PlacementTreeC&, const LayerRings[T]&,
                                      FrameMeasure, const FrameWindow&, uint32_t, uint64_t) except +

    pair[FrameRows[T], FrameRows[T]] partition_frame_checks[T](
        const PlacementTreeC&, const LayerRings[T]&, const LayerRings[T]&,
        int64_t, cpp_bool, uint64_t) except +


cdef class PlacementTree:
    """The cell graph of one open layout, in C++ (placement_tree.hpp).

    Parameters
    ----------
    layout : Layout
        The open layout; the tree views its placement tables.
    chosen_top : int, optional
        The cell the open settled on as the run's top, or -1 to let the
        graph decide.

    Raises
    ------
    RuntimeError
        On a cyclic or over-deep hierarchy, or a missing or ambiguous top
        -- the messages release 1.2.0's Python flatten raised.

    Notes
    -----
    THE LAYOUT IS HELD WEAKLY. The layout keeps its tree in a cache
    (``_tree_cache``), so a strong reference back made a cycle only the
    cyclic collector could free -- the whole store outlived its last
    ``del``. Every call that reads the store first takes the layout back
    (:meth:`_held`) and holds it for the call, and refuses once it is gone.
    """

    cdef PlacementTreeC* _tree
    # --- route select ---
    # Native cache lifetime equals this layout/tree pair's lifetime.
    cdef RouteSelector* _route_selector
    cdef object _layout_ref
    # (layer key, reaches, options) -> that layer's neighbour checks, kept
    # for the tree's life (the tree is rebuilt when the layout changes).
    cdef NeighbourProfileCache* _neighbour_cache

    def __cinit__(self, Layout layout, int64_t chosen_top=-1):
        import weakref

        self._layout_ref = weakref.ref(layout)
        self._tree = new PlacementTreeC(layout._db[0], chosen_top)
        self._neighbour_cache = new NeighbourProfileCache()

    def __dealloc__(self):
        # --- route select ---
        if self._route_selector is not NULL:
            del self._route_selector
        if self._neighbour_cache is not NULL:
            del self._neighbour_cache
        if self._tree is not NULL:
            del self._tree

    cdef Layout _held(self):
        # The layout this tree views, alive for as long as the caller holds
        # the result; RuntimeError once it has been freed.
        layout = self._layout_ref()
        if layout is None:
            raise RuntimeError("placement tree: its layout has been closed")
        return layout

    @property
    def matches_store(self):
        """False once the run's coordinate width moved under the tree."""
        held = self._held()
        return bool(self._tree.matches_store())

    @property
    def cell_count(self):
        """How many cells the layout holds."""
        return int(self._tree.cell_count())

    @property
    def top(self):
        """The settled top cell."""
        return int(self._tree.top_cell())

    @property
    def max_level(self):
        """The deepest level any reached cell sits at (the top is 0)."""
        return int(self._tree.max_level())

    @property
    def all_reached(self):
        """Whether the top reaches every cell."""
        return bool(self._tree.all_reached())

    @property
    def closure_misses(self):
        """Non-orthogonal parts a walk met outside the closure (0)."""
        return int(self._tree.closure_misses())

    def levels(self):
        """int64 longest-path level per cell, over the live edges."""
        cdef const vector[uint16_t]* lv = &self._tree.levels()
        cdef size_t n = lv.size()
        out = _np.empty(n, dtype=_np.int64)
        cdef int64_t[::1] o = out
        cdef size_t i
        for i in range(n):
            o[i] = lv[0][i]
        return out

    def reached(self):
        """bool per cell: whether the top reaches it."""
        return _view_u8(self._tree.reached(), None).astype(_np.bool_)

    def multiplicity(self):
        """int64 flat count per cell; the top is one."""
        return _view_u64(self._tree.multiplicity(),
                         None).view(_np.int64).copy()

    def read_layer_totals(self, uint32_t key):
        """Return four scalar probe totals without exporting any cell column."""
        cdef Layout layout = self._held()
        cdef ReadLayerTotals totals = layout._db.read_layer_totals(self._tree[0], key)
        return (totals.stored_polygons, totals.stored_points,
                totals.flat_polygons, totals.flat_points)

    # --- route select ---
    def route_gate(self, layer_key, uint64_t stored, uint64_t flat,
                   mode, seed="0", uint64_t budget_bytes=0):
        """Pass scalar gate inputs to the native selector; return bool.

        None denotes a derived read without a key; native probe fallback uses
        constants. Fuzz hashes key zero for such reads.
        Constants/fuzz cost O(1)/O(seed); probe builds once per tree, then
        costs O(layer class rows). No profile columns cross this boundary.
        """
        cdef Layout layout = self._held()
        cdef cpp_bool has_key = layer_key is not None
        cdef uint32_t key = layer_key if has_key else 0
        cdef string mode_c = str(mode).encode("ascii")
        cdef string seed_c = str(seed).encode("ascii")
        if self._tree.multiplicity_overflowed():
            raise ValueError("overflowed multiplicities cannot be costed")
        if self._route_selector is NULL:
            self._route_selector = new RouteSelector()
        cdef PlacementTreeProfileView* view = new PlacementTreeProfileView(
            self._tree[0], layout._db[0])
        try:
            return bool(self._route_selector.gate(layout._db[0], view[0],
                key, stored, flat, mode_c, seed_c, budget_bytes, has_key))
        finally:
            del view

    def route_counts(self):
        """Export native decision/cache/fallback counters as small integers; O(1)."""
        cdef RouteCounts counts
        if self._route_selector is NULL:
            return {"flat": 0, "hier": 0, "profiles": 0, "neighbours": 0,
                    "fallback_unknown_key": 0}
        counts = self._route_selector.counts()
        return {"flat": int(counts.flat), "hier": int(counts.hier),
                "profiles": int(counts.profiles), "neighbours": int(counts.neighbours),
                "fallback_unknown_key": int(counts.fallback_unknown_key)}

    # Bound pair output and expose partial results explicitly to callers.
    def hier_profile(self, double fill_min, double large_share,
                     int64_t sprawl_extent=0, int pseudo_array_min=4,
                     int64_t max_pairs=65536):
        """PROBE-ONLY per-layer hierarchicalness: no neighbour geometry.

        From the open's per-(cell, layer) counts and boxes and this tree --
        nothing is read. ``fill_min`` (fill ratio under which a large box
        sprawls), ``large_share`` (a box is large from this share of the
        chip box's larger side) or ``sprawl_extent`` (dbu, when > 0) and
        ``pseudo_array_min`` (singles of one child from which a regular grid
        counts as an array) are the planner's inputs.

        Returns
        -------
        dict
            Per layer (``keys`` sorted): ``mult_profile`` (L x 6, flat
            polygons by their cell's multiplicity: 1, 2-9, 10-99, 100-999,
            1e3-1e4, >= 1e4), ``unit_profile`` (L x 4, by own polygons per
            cell: 1, 2-9, 10-99, >= 100), ``depth_profile`` (L x depth + 1),
            ``array_flat_polygons`` (L); per (layer, cell), CSR BY LAYER over
            ``lc_offsets``: ``lc_cell``, ``lc_sub_polygons``, ``lc_sub_box``
            (n x 4), ``lc_class`` (0 compact, 1 array, 2 sprawling, 3
            children only), ``lc_fill``, ``lc_chip_share``; ``cell_box``
            (cells x 4), ``chip_box``, ``depth``; pseudo-arrays
            (``pseudo_parent``, ``pseudo_child``, ``pseudo_nx``,
            ``pseudo_ny``, ``pseudo_pitch_x``, ``pseudo_pitch_y``); layer
            co-occurrence (``pair_a``, ``pair_b``, ``pair_cells``,
            ``pair_occurrences``); ``pairs_complete``; ``rows_visited``; ``seconds``.
            At most ``max_pairs`` distinct pairs are retained. If
            ``pairs_complete`` is false, pair rows and counts are a partial
            prefix and must not be treated as complete co-occurrence totals.
        """
        import time
        cdef Layout layout = self._held()
        cdef HierProfileOptions options
        options.fill_min = fill_min
        options.large_share = large_share
        options.sprawl_extent = sprawl_extent
        options.pseudo_array_min = <uint32_t>pseudo_array_min
        if max_pairs < 0 or max_pairs > 4294967295:
            raise ValueError("max_pairs must fit uint32")
        options.max_pairs = <uint32_t>max_pairs
        cdef HierProfile p
        cdef PlacementTreeProfileView* view = new PlacementTreeProfileView(
            self._tree[0], layout._db[0])
        t0 = time.perf_counter()
        try:
            with nogil:
                p = hierarchy_profile(layout._db[0], view[0], options)
        finally:
            del view
        seconds = time.perf_counter() - t0
        out = _profile_dict(p, False)
        out["seconds"] = seconds
        return out

    def neighbour_checks(self, layer_keys, reaches_dbu, double fill_min,
                         double large_share, int64_t sprawl_extent=0,
                         int grid_tiles=16384):
        """PROBE + NEIGHBOUR GEOMETRY CHECKS for the asked layers, on demand.

        For each layer: occupancy grids of its sprawling (cell, layer) pairs
        (their shapes' boxes walked once more), every placement's gap to its
        neighbours, the isolation curve at ``reaches_dbu`` and the unit
        saving. Cached per (layer, reaches, options) on this tree: a second
        call for the same layer costs nothing.

        Returns
        -------
        dict
            ``keys``, ``reaches``; ``iso_flat_polygons`` and ``unit_saving``
            (L x R); per (layer, cell), CSR by layer: ``lc_offsets``,
            ``lc_cell``, ``lc_gap`` (dbu; < 0 overlap; 2**63 - 1 beyond the
            largest reach), with the probe-only ``lc_*`` columns of those
            layers; cost: ``rows_visited``, ``box_pairs_tested``, ``grids``,
            ``grid_bytes``, ``grid_shapes``, ``seconds`` (0 for layers served
            from the cache, counted per call).
        """
        cdef Layout layout = self._held()
        cdef HierProfileOptions options
        # Scalar argument parsing preserves the accepted integer spellings.
        cdef vector[uint32_t] keys_c = (int(value) for value in layer_keys)
        options.reaches = (int(value) for value in reaches_dbu)
        options.fill_min = fill_min
        options.large_share = large_share
        options.sprawl_extent = sprawl_extent
        options.grid_tiles = <uint32_t>grid_tiles
        cdef HierProfile p
        cdef PlacementTreeProfileView* view = new PlacementTreeProfileView(self._tree[0], layout._db[0])
        cdef double seconds = 0
        try:
            with nogil:
                p = self._neighbour_cache.get(layout._db[0], view[0], keys_c, options, seconds)
        finally:
            del view
        return _neighbour_dict(p, seconds)


    def multiplicity_columns(self):
        """The repetition facts the planner reads, in one call.

        Returns
        -------
        dict
            ``multiplicity`` (int64 per cell, flat appearances under the
            top, 0 outside it; exact, from the placement counts, never by
            expanding), ``overflow`` (bool: a count passed 2**63 - 1 and
            wrapped -- not a size then), ``level`` (int64 per cell, the
            longest placement path from the top) and ``depth`` (int, the
            deepest level). Copies. O(cells).
        """
        return {
            "multiplicity": self.multiplicity(),
            "overflow": bool(self._tree.multiplicity_overflowed()),
            "level": self.levels(),
            "depth": int(self._tree.max_level()),
        }

    def cell_frames(self):
        """How each cell's occurrences are placed, as bits.

        Returns
        -------
        numpy.ndarray
            uint8 per cell, a copy: 1 when some occurrence is placed under
            the identity, 2 under a rotation or mirror by quarter turns, 4
            under any other angle or a magnification; 0 for a cell the top
            does not reach.
        """
        return _view_u8(self._tree.cell_frames(), None).copy()

    def frames_of_variants(self, variants):
        """The frames the rows stored under ``variants`` are placed in.

        Parameters
        ----------
        variants : array-like
            Variant ids (cell_trans_id), one per row or deduplicated.

        Returns
        -------
        int
            The OR of :meth:`cell_frames`' bits over the variants' cells
            and of each variant's own transform: 1 identity, 2 quarter
            turns or mirror, 4 any other angle or a magnification; 0 when
            no variant's cell is reached from the top.

        Raises
        ------
        IndexError
            For a variant id the layout's registry does not hold.

        Notes
        -----
        O(variants) in C++; nothing is allocated past the id column's
        uint32 copy (none when it is uint32 and contiguous already).
        """
        # THE LAYOUT IS HELD for the whole call: the C++ side reads the
        # layout's variant registry, and the tree keeps the layout weakly
        # (RuntimeError once it was closed, as every other walk says).
        cdef Layout layout = self._held()
        cdef const uint32_t[::1] v = _np.ascontiguousarray(variants,
                                                           dtype=_np.uint32)
        if v.shape[0] == 0:
            return 0
        return int(self._tree.frames_of_variants(&v[0], <size_t>v.shape[0]))

    def frame_classes(self):
        """The occurrence class CSR, including orthogonal axis classes.

        Returns
        -------
        tuple
            Copies of cell pointers, class ids and (angle, mag, mirror)
            columns. O(cells + pairs + classes), 4 B per cell/class pair.
        """
        cdef const vector[LinearPart]* parts = &self._tree.frame_parts()
        return (_view_u64(self._tree.frame_ptr(), None).copy(),
                _view_u32(self._tree.frame_ids(), None).copy(),
                [(parts[0][k].angle_degrees, parts[0][k].magnification,
                  bool(parts[0][k].mirror)) for k in range(parts[0].size())])

    def frame_filter(self, x, y, start, size, owner_variant, measure, window,
                     uint32_t top_variant):
        """Apply one flat-space measurement window by occurrence class.

        Parameters
        ----------
        x, y, start, size, owner_variant
            The receiver's own rows, as project takes them.
        measure : str
            Area, perimeter, a bbox extent or one of the three ratios.
        window : tuple
            (lo, hi, inclusive, negate), exact integer or Fraction bounds.
        top_variant : int
            Identity variant of the settled top.

        Returns
        -------
        dict
            Reference positions, or generated x/y/sizes/owners. All row
            processing, verdict reduction and restricted walking is native.
        """
        held = self._held()
        x, y, start, size, owner_variant = _ring_columns(
            x, y, start, size, owner_variant, "frame_filter")
        names = {"area": 0, "perimeter": 1, "bbox_width": 2,
                 "bbox_height": 3, "bbox_min": 4, "bbox_max": 5,
                 "area_ratio": 6, "aspect": 7, "relative_height": 8}
        cdef int code = names[measure]
        cdef FrameWindow win
        lo, hi, inclusive, negate = window
        if lo is not None:
            win.lo_num = str(lo.numerator).encode()
            win.lo_den = str(lo.denominator).encode()
        if hi is not None:
            win.hi_num = str(hi.numerator).encode()
            win.hi_den = str(hi.denominator).encode()
        win.inclusive = inclusive
        win.negate = negate
        if x.dtype == _np.int32:
            return self._frame32(x, y, start, size, owner_variant, code, win,
                                 top_variant)
        if x.dtype == _np.int64:
            return self._frame64(x, y, start, size, owner_variant, code, win,
                                 top_variant)
        raise TypeError("frame_filter: coordinates must be int32 or int64")

    cdef object _frame32(self, const int32_t[::1] x, const int32_t[::1] y,
                              const int64_t[::1] start, const int64_t[::1] size,
                              const uint32_t[::1] owner, int measure,
                              FrameWindow window, uint32_t top_variant):
        # Bind checked contiguous columns; native code owns all row work.
        cdef LayerRings[int32_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        from davinci.placement import _memory_box_bytes

        cdef uint64_t budget = _memory_box_bytes()
        cdef FrameRows[int32_t] got
        if not self._tree.row_variants_are_identity(rings.owner_variant, rings.ring_count):
            return None
        got = filter_frame_rows[int32_t](self._tree[0], rings,
                                         <FrameMeasure>measure, window, top_variant, budget)
        return {"pruned": bool(self._tree.nonorthogonal_parts().size()),
                "generated": bool(got.generated),
                "positions": _copy_i64(got.positions),
                "x": _np.array(_span(None, got.x.data(), got.x.size(), 4,
                                      b"i", _np.int32)),
                "y": _np.array(_span(None, got.y.data(), got.y.size(), 4,
                                      b"i", _np.int32)),
                "sizes": _copy_i64(got.sizes),
                "owners": _view_u32(got.owners, None).copy()}

    cdef object _frame64(self, const int64_t[::1] x, const int64_t[::1] y,
                              const int64_t[::1] start, const int64_t[::1] size,
                              const uint32_t[::1] owner, int measure,
                              FrameWindow window, uint32_t top_variant):
        # Bind checked contiguous columns; native code owns all row work.
        cdef LayerRings[int64_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        from davinci.placement import _memory_box_bytes

        cdef uint64_t budget = _memory_box_bytes()
        cdef FrameRows[int64_t] got
        if not self._tree.row_variants_are_identity(rings.owner_variant, rings.ring_count):
            return None
        got = filter_frame_rows[int64_t](self._tree[0], rings,
                                         <FrameMeasure>measure, window, top_variant, budget)
        return {"pruned": bool(self._tree.nonorthogonal_parts().size()),
                "generated": bool(got.generated),
                "positions": _copy_i64(got.positions),
                "x": _np.array(_span(None, got.x.data(), got.x.size(), 8,
                                      b"q", _np.int64)),
                "y": _np.array(_span(None, got.y.data(), got.y.size(), 8,
                                      b"q", _np.int64)),
                "sizes": _copy_i64(got.sizes),
                "owners": _view_u32(got.owners, None).copy()}

    def check_partition(self, first, second, int64_t distance, bint square=False):
        """Return a native local patch and regular positions for both operands.

        Parameters
        ----------
        first, second : tuple
            Host x, y, starts, sizes, identity variants; second may be None.
        distance : int
            Check distance in database units.
        square : bool
            Whether reach must cover the rotated square metric.

        Returns
        -------
        tuple or None
            Two patch dictionaries, or None for unsupported own variants.
        """
        held = self._held()
        first = _ring_columns(*first, "check_partition")
        if second is None:
            second = tuple(c[:0] for c in first)
        else:
            second = _ring_columns(*second, "check_partition")
        if first[0].dtype != second[0].dtype:
            raise TypeError("check_partition: operands need one coordinate width")
        if first[0].dtype == _np.int32:
            return self._checks32(first[0], first[1], first[2], first[3], first[4],
                                  second[0], second[1], second[2], second[3], second[4], distance, square)
        if first[0].dtype == _np.int64:
            return self._checks64(first[0], first[1], first[2], first[3], first[4],
                                  second[0], second[1], second[2], second[3], second[4], distance, square)
        raise TypeError("check_partition: coordinates must be int32 or int64")

    cdef object _checks32(self, const int32_t[::1] ax, const int32_t[::1] ay,
                               const int64_t[::1] ast, const int64_t[::1] az,
                               const uint32_t[::1] ao, const int32_t[::1] bx,
                               const int32_t[::1] by, const int64_t[::1] bst,
                               const int64_t[::1] bz, const uint32_t[::1] bo,
                               int64_t distance, bint square):
        # Checked contiguous columns; all seeds, walks and row work are native.
        cdef LayerRings[int32_t] a, b
        a.x = &ax[0] if ax.shape[0] else NULL
        a.y = &ay[0] if ay.shape[0] else NULL
        a.start = &ast[0] if ast.shape[0] else NULL
        a.size = &az[0] if az.shape[0] else NULL
        a.owner_variant = &ao[0] if ao.shape[0] else NULL
        a.ring_count = az.shape[0]
        a.vertex_count = ax.shape[0]
        b.x = &bx[0] if bx.shape[0] else NULL
        b.y = &by[0] if by.shape[0] else NULL
        b.start = &bst[0] if bst.shape[0] else NULL
        b.size = &bz[0] if bz.shape[0] else NULL
        b.owner_variant = &bo[0] if bo.shape[0] else NULL
        b.ring_count = bz.shape[0]
        b.vertex_count = bx.shape[0]
        if not self._tree.row_variants_are_identity(a.owner_variant, a.ring_count) or not self._tree.row_variants_are_identity(b.owner_variant, b.ring_count):
            return None
        from davinci.placement import _memory_box_bytes

        cdef uint64_t budget = _memory_box_bytes()
        cdef pair[FrameRows[int32_t], FrameRows[int32_t]] got = partition_frame_checks[int32_t](self._tree[0], a, b, distance, square, budget)
        return self._check_view32(got.first), self._check_view32(got.second)

    cdef object _check_view32(self, FrameRows[int32_t]& got):
        # Copy the native answer once at the interface; no retained engine data.
        return {"generated": bool(got.generated), "positions": _copy_i64(got.positions),
                "x": _np.array(_span(None, got.x.data(), got.x.size(), 4, b"i", _np.int32)),
                "y": _np.array(_span(None, got.y.data(), got.y.size(), 4, b"i", _np.int32)),
                "sizes": _copy_i64(got.sizes)}

    cdef object _checks64(self, const int64_t[::1] ax, const int64_t[::1] ay,
                               const int64_t[::1] ast, const int64_t[::1] az,
                               const uint32_t[::1] ao, const int64_t[::1] bx,
                               const int64_t[::1] by, const int64_t[::1] bst,
                               const int64_t[::1] bz, const uint32_t[::1] bo,
                               int64_t distance, bint square):
        # Checked contiguous columns; all seeds, walks and row work are native.
        cdef LayerRings[int64_t] a, b
        a.x = &ax[0] if ax.shape[0] else NULL
        a.y = &ay[0] if ay.shape[0] else NULL
        a.start = &ast[0] if ast.shape[0] else NULL
        a.size = &az[0] if az.shape[0] else NULL
        a.owner_variant = &ao[0] if ao.shape[0] else NULL
        a.ring_count = az.shape[0]
        a.vertex_count = ax.shape[0]
        b.x = &bx[0] if bx.shape[0] else NULL
        b.y = &by[0] if by.shape[0] else NULL
        b.start = &bst[0] if bst.shape[0] else NULL
        b.size = &bz[0] if bz.shape[0] else NULL
        b.owner_variant = &bo[0] if bo.shape[0] else NULL
        b.ring_count = bz.shape[0]
        b.vertex_count = bx.shape[0]
        if not self._tree.row_variants_are_identity(a.owner_variant, a.ring_count) or not self._tree.row_variants_are_identity(b.owner_variant, b.ring_count):
            return None
        from davinci.placement import _memory_box_bytes

        cdef uint64_t budget = _memory_box_bytes()
        cdef pair[FrameRows[int64_t], FrameRows[int64_t]] got = partition_frame_checks[int64_t](self._tree[0], a, b, distance, square, budget)
        return self._check_view64(got.first), self._check_view64(got.second)

    cdef object _check_view64(self, FrameRows[int64_t]& got):
        # Copy the native answer once at the interface; no retained engine data.
        return {"generated": bool(got.generated), "positions": _copy_i64(got.positions),
                "x": _np.array(_span(None, got.x.data(), got.x.size(), 8, b"q", _np.int64)),
                "y": _np.array(_span(None, got.y.data(), got.y.size(), 8, b"q", _np.int64)),
                "sizes": _copy_i64(got.sizes)}

    def own_frame_cells(self, x, y, start, size, owner_variant):
        """The cells a merged read resolves in their own frame.

        Parameters
        ----------
        x, y, start, size, owner_variant
            One layer's rings, as :meth:`expand` takes them.

        Returns
        -------
        numpy.ndarray
            bool per cell: the cell is not the top, holds a ring of these
            with a sloped edge, and occurs only under the identity,
            rotations and mirrors by quarter turns (under no other angle
            or magnification). O(rings + the vertices of the rings in
            placed cells).

        Raises
        ------
        ValueError
            For columns of unequal length, or a ring whose window leaves
            the columns.
        RuntimeError
            For a ring naming no variant.
        """
        held = self._held()
        x, y, start, size, owner_variant = _ring_columns(
            x, y, start, size, owner_variant, "own_frame_cells")
        if x.dtype == _np.int64:
            return self._own_frame64(x, y, start, size, owner_variant)
        if x.dtype == _np.int32:
            return self._own_frame32(x, y, start, size, owner_variant)
        raise TypeError(f"own_frame_cells: coordinates must be int32 or "
                        f"int64, not {x.dtype}")

    cdef object _own_frame32(self, const int32_t[::1] x, const int32_t[::1] y,
                             const int64_t[::1] start, const int64_t[::1] size,
                             const uint32_t[::1] owner):
        # own_frame_cells() at an int32 run: the rings by pointer.
        cdef LayerRings[int32_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef vector[uint8_t] got = cells_resolved_in_own_frame[int32_t](
            self._tree[0], rings)
        return _view_u8(got, None).astype(_np.bool_)

    cdef object _own_frame64(self, const int64_t[::1] x, const int64_t[::1] y,
                             const int64_t[::1] start, const int64_t[::1] size,
                             const uint32_t[::1] owner):
        # own_frame_cells() at an int64 run: as _own_frame32.
        cdef LayerRings[int64_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef vector[uint8_t] got = cells_resolved_in_own_frame[int64_t](
            self._tree[0], rings)
        return _view_u8(got, None).astype(_np.bool_)

    def scalar_reduce(self, x, y, start, size, owner_variant, operation):
        """Reduce valid identity-owned rows to a scalar/box, without tensors.

        Inputs are host columns at the tree's width and one of four operation
        names. Returns None/four coordinates for bbox, bool for emptiness, or
        an integer for area/perimeter. C++ validates owners/windows first.
        O(vertices + cells + placements log placements) for quarter-turn
        sums; boxes use the existing level sweep. Skewed frames walk rows.
        Memory: 16 B/cell, 12 B/row for sums, variant tables for boxes, largest
        row and the existing expansion index for skewed frames. Columns are
        passed by pointer; conversion can copy a noncontiguous input column.
        """
        held = self._held()
        x, y, start, size, owner_variant = _ring_columns(
            x, y, start, size, owner_variant, "scalar_reduce")
        cdef ScalarOperation op
        if operation == "bbox":
            op = ScalarOperation.Bbox
        elif operation == "is_empty":
            op = ScalarOperation.IsEmpty
        elif operation == "area":
            op = ScalarOperation.Area
        elif operation == "perimeter":
            op = ScalarOperation.Perimeter
        else:
            raise ValueError("scalar_reduce: unknown operation")
        if x.dtype == _np.int32:
            return self._scalar32(x, y, start, size, owner_variant, op)
        if x.dtype == _np.int64:
            return self._scalar64(x, y, start, size, owner_variant, op)
        raise TypeError("scalar_reduce: coordinates must be int32 or int64")

    cdef object _scalar32(self, const int32_t[::1] x, const int32_t[::1] y,
                           const int64_t[::1] start, const int64_t[::1] size,
                           const uint32_t[::1] owner, ScalarOperation operation):
        # Validated int32 host columns -> one native scalar; no row copies.
        # Preconditions/work/memory are scalar_reduce's; only the carrier is boxed.
        cdef LayerRings[int32_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef DeepScalarResult got = reduce_deep_scalar[int32_t](self._tree[0], rings, operation)
        if operation == ScalarOperation.Bbox:
            return None if got.box.x0 > got.box.x1 else (got.box.x0, got.box.y0, got.box.x1, got.box.y1)
        if operation == ScalarOperation.IsEmpty:
            return bool(got.empty)
        return int(<bytes>got.integer_text) if not got.integer_text.empty() else int(got.value)

    cdef object _scalar64(self, const int64_t[::1] x, const int64_t[::1] y,
                           const int64_t[::1] start, const int64_t[::1] size,
                           const uint32_t[::1] owner, ScalarOperation operation):
        # Validated int64 host columns -> one native scalar; no row copies.
        # Preconditions/work/memory are scalar_reduce's; only the carrier is boxed.
        cdef LayerRings[int64_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef DeepScalarResult got = reduce_deep_scalar[int64_t](self._tree[0], rings, operation)
        if operation == ScalarOperation.Bbox:
            return None if got.box.x0 > got.box.x1 else (got.box.x0, got.box.y0, got.box.x1, got.box.y1)
        if operation == ScalarOperation.IsEmpty:
            return bool(got.empty)
        return int(<bytes>got.integer_text) if not got.integer_text.empty() else int(got.value)

    def live_edges(self):
        """The dedup variant edges whose parent the top reaches, as cells.

        Returns
        -------
        tuple of numpy.ndarray
            int64 ``(parent, child)``, in the open's edge-list order.
        """
        return (_u32_as_i64(self._tree.live_edge_parent()),
                _u32_as_i64(self._tree.live_edge_child()))

    def live_rows(self):
        """The placement rows whose parent the top reaches.

        Returns
        -------
        tuple or None
            int64 ``(single rows, lattice rows)``, ascending; None when
            every row is live.
        """
        if self._tree.all_reached():
            return None
        return (_u32_as_i64(self._tree.live_single_rows()),
                _u32_as_i64(self._tree.live_lattice_rows()))

    def carries(self, content):
        """Which cells carry a layer anywhere below them.

        Parameters
        ----------
        content : numpy.ndarray
            bool per cell: does the cell own content of the layer.

        Returns
        -------
        numpy.ndarray
            bool per cell.
        """
        flags = _np.ascontiguousarray(content, dtype=_np.uint8)
        if flags.shape[0] != self._tree.cell_count():
            raise ValueError("carries: one flag per cell expected")
        cdef const uint8_t[::1] f = flags
        cdef vector[uint8_t] got = self._tree.carries(
            &f[0] if f.shape[0] else NULL)
        return _np.asarray(<uint8_t[:got.size()]>got.data()).astype(
            _np.bool_) if got.size() else _np.zeros(0, dtype=_np.bool_)

    def variant_boxes(self, box, has, matrix, identity_of_cell, cell_of):
        """Every variant's box with everything beneath it, in place.

        Parameters
        ----------
        box : list of numpy.ndarray
            Four writable columns (x0, y0, x1, y1), int64 or float64 -- the
            layer's local boxes per variant on entry, the deep boxes on
            return.
        has : numpy.ndarray
            Writable uint8 per variant: does the box mean anything.
        matrix : list of numpy.ndarray
            The dense (a, b, c, d) per variant, in the boxes' dtype.
        identity_of_cell, cell_of : numpy.ndarray
            int64 identity variant per cell (-1: none) and cell per
            variant; ``cell_of`` sets how many variants are walked.
        """
        held = self._held()
        cdef const int64_t[::1] ident = _np.ascontiguousarray(
            identity_of_cell, dtype=_np.int64)
        cdef const int64_t[::1] owner = _np.ascontiguousarray(
            cell_of, dtype=_np.int64)
        cdef uint8_t[::1] hv = has
        cdef size_t n = owner.shape[0]
        cdef int k
        # The LENGTHS here; every index VALUE the sweep dereferences (a cell
        # per variant, an identity variant per cell, both ends of a row) is
        # checked in the core before it is used.
        if ident.shape[0] != self._tree.cell_count() or hv.shape[0] < n \
                or any(c.shape[0] < n for c in box) \
                or any(m.shape[0] < n for m in matrix):
            raise ValueError("variant_boxes: columns shorter than the "
                             "variant count")
        cdef int64_t[::1] i64
        cdef double[::1] f64
        cdef int64_t* ib[4]
        cdef int64_t* im[4]
        cdef double* fb[4]
        cdef double* fm[4]
        if n == 0:
            return
        if box[0].dtype == _np.int64:
            for k in range(4):
                i64 = box[k]
                ib[k] = &i64[0]
                i64 = matrix[k]
                im[k] = &i64[0]
            self._tree.variant_boxes[int64_t](ib, &hv[0], im, &ident[0],
                                              &owner[0], n)
            return
        for k in range(4):
            f64 = box[k]
            fb[k] = &f64[0]
            f64 = matrix[k]
            fm[k] = &f64[0]
        self._tree.variant_boxes[double](fb, &hv[0], fm, &ident[0],
                                         &owner[0], n)

    def nonorthogonal_parts(self):
        """The distinct non-orthogonal linear parts the top composes.

        Returns
        -------
        dict
            float64 ``angle`` and ``mag``, bool ``mirror``, one row per part
            -- the columns :func:`linear_entries` takes; the tree holds
            those entries for each part.
        """
        cdef vector[LinearPart] parts = self._tree.nonorthogonal_parts()
        cdef size_t n = parts.size()
        cdef size_t i
        angle = _np.empty(n, dtype=_np.float64)
        mag = _np.empty(n, dtype=_np.float64)
        mirror = _np.empty(n, dtype=_np.bool_)
        for i in range(n):
            angle[i] = parts[i].angle_degrees
            mag[i] = parts[i].magnification
            mirror[i] = parts[i].mirror
        return {"angle": angle, "mag": mag, "mirror": mirror}

    def expand(self, x, y, start, size, owner_variant, bint with_source=False,
               int threads=1, window=None, budget=None, bint host=False,
               bint edge_rows=False, move=None):
        """The flat projection of one layer's rings.

        Parameters
        ----------
        x, y : numpy.ndarray
            The layer's vertex columns at the run width (int32 or int64).
        start, size : numpy.ndarray
            int64 first vertex and vertex count per ring.
        owner_variant : numpy.ndarray
            uint32 cell_trans_id per ring.
        with_source : bool, optional
            Also return the stored ring each flat ring came from.
        edge_rows : bool, optional
            Each row has two endpoints; mirrored images swap them.
        move : tuple of int, optional
            ``(dx, dy)`` in dbu, top frame: move every copy as a deep move
            does -- the vector taken into each copy's cell frame and
            rounded half away from zero there, then placed
            (``LayerExpansion::move_each_image``). Not with ``window``.
        threads : int, optional
            Threads to fill with (the run's one thread setting), clamped to
            the machine's cores.
        window : tuple of int, optional
            ``(x0, y0, x1, y1)``, a closed box: keep only the flat rings
            whose box touches it, in the same order. The walk drops every
            occurrence that cannot reach it. An inverted window (x0 > x1 or
            y0 > y1) is empty and keeps nothing.
        budget : int, optional
            Bytes the answer may take; a larger projection is refused
            before anything is allocated.
        host : bool, optional
            Accepted for the callers' one spelling; the answer is always
            NumPy columns.

        Returns
        -------
        tuple of numpy.ndarray
            ``(sizes, x, y)`` -- int64 vertex count per flat ring and the
            flat vertices, every ring clockwise -- plus int64 sources with
            ``with_source``, allocated here at their exact size and filled
            in place by the core.

        Raises
        ------
        ValueError
            For columns of unequal lengths, a ring whose vertices lie
            outside x / y, or a ring owner that is no variant (checked in
            the core, before a ring is read).
        OverflowError
            When the projection's size does not fit 63 bits, or its
            coordinates could leave the run's width (it would wrap).
        MemoryError
            When the answer would take more than ``budget`` bytes.
        """
        cdef WindowSet* wp = NULL
        held = self._held()
        x, y, start, size, owner_variant = _ring_columns(
            x, y, start, size, owner_variant, "expand")
        if window is not None:
            wp = _window_set([[int(v) for v in window]])
        limits = None if budget is None else {
            "budget": int(budget), "ring_columns": 2 if with_source else 1}
        try:
            if x.dtype == _np.int64:
                return self._expand64(x, y, start, size, owner_variant,
                                      with_source, _thread_count(threads), wp,
                                      limits, host, NULL, edge_rows, move)
            if x.dtype == _np.int32:
                return self._expand32(x, y, start, size, owner_variant,
                                      with_source, _thread_count(threads), wp,
                                      limits, host, NULL, edge_rows, move)
        finally:
            del wp
        raise TypeError(f"expand: coordinates must be int32 or int64, "
                        f"not {x.dtype}")

    def project(self, x, y, start, size, owner_variant, int threads=1,
                budget=None, hole=None, windows=None):
        """One layer's flat projection for the C++ route, checked first.

        Parameters
        ----------
        x, y, start, size, owner_variant
            As :meth:`expand`.
        threads : int, optional
            Threads to fill with.
        budget : int, optional
            Bytes the answer may take; a larger projection is refused
            before anything is allocated.
        hole : numpy.ndarray, optional
            One uint8 per ring: nonzero marks a hole given as a ring of its
            own after its hull, written counter-clockwise.
        windows : array_like, optional
            ``(k, 4)`` int64 closed boxes ``x0, y0, x1, y1`` in the top's
            frame: keep only the flat rings whose box touches one of them --
            a hole when its hull is kept -- in the same order, the walk
            dropping every occurrence that cannot reach one. No box keeps
            nothing.

        Returns
        -------
        tuple
            ``(sizes, x, y)``: int64 vertex count per flat ring and the flat
            vertices at the run's width, every ring clockwise but the holes
            ``hole`` marks, in :meth:`expand`'s order -- plain numpy
            arrays. With ``windows``, ``(sizes, x, y, rings)``: the kept
            rings and how many the whole projection holds (counted, not
            written).

        Raises
        ------
        OverflowError
            When the projection could reach a coordinate the run's width
            cannot hold (past +-(2**31 - 1) on an int32 run, past +-2**60,
            the geometry core's range, on an int64 one), or its size does not
            fit 63 bits: the flatten would wrap, so nothing is written.
        MemoryError
            When the answer would take more than ``budget`` bytes.

        Notes
        -----
        WHAT THE ROUTE READS AS ITS FLATTEN: the rings are
        written once, at their final width, already clockwise; the route's
        merge reads these very buffers (``_kernel.Region.from_spans``).
        The bound is ``LayerExpansion::extent_bound`` -- float64, over the
        cells that carry the layer -- with a margin for its own rounding.

        THE WINDOWED FORM is the full answer filtered (the same rings, in
        the same order), at the cost of what it keeps plus a box test per
        occurrence walked: a seal ring's band boxes read the rings along
        the die's edge, not the die. Memory: 32 B per stored ring and per
        cell for the boxes, 4 B per stored ring for the holes' hulls, the
        windows' index (``WindowSet``), then the kept rings.
        """
        held = self._held()
        x, y, start, size, owner_variant = _ring_columns(
            x, y, start, size, owner_variant, "project")
        cdef const uint8_t[::1] hole_view
        cdef const uint8_t* hole_ptr = NULL
        cdef WindowSet* wp = NULL
        if hole is not None:
            hole = _np.ascontiguousarray(hole, dtype=_np.uint8)
            if hole.shape[0] != size.shape[0]:
                raise ValueError("project: one hole mark per ring")
            if hole.shape[0]:
                hole_view = hole
                hole_ptr = &hole_view[0]
        limits = {"budget": -1 if budget is None else int(budget)}
        if windows is not None:
            wp = _window_set(windows)
        try:
            if x.dtype == _np.int64:
                limits["coordinate"] = float(1 << 60)
                return self._expand64(x, y, start, size, owner_variant, False,
                                      _thread_count(threads), wp, limits,
                                      True, hole_ptr)
            if x.dtype == _np.int32:
                limits["coordinate"] = float((1 << 31) - 1)
                return self._expand32(x, y, start, size, owner_variant, False,
                                      _thread_count(threads), wp, limits,
                                      True, hole_ptr)
        finally:
            del wp
        raise TypeError(f"project: coordinates must be int32 or int64, "
                        f"not {x.dtype}")

    cdef object _expand32(self, const int32_t[::1] x, const int32_t[::1] y,
                          const int64_t[::1] start, const int64_t[::1] size,
                          const uint32_t[::1] owner, bint with_source,
                          int threads, const WindowSet* windows, dict limits,
                          bint as_numpy, const uint8_t* hole=NULL,
                          bint edge_rows=False, object move=None):
        # expand() / project() at an int32 run: plan (and count, windowed)
        # -- the core checks every ring and refuses what would wrap -- then,
        # past _check_projection's budget, allocate the answer (NumPy
        # columns) at its exact size and fill it in place, then release the
        # plan.
        #
        # THE FILL KEEPS THE GIL. Its OpenMP workers still run in parallel,
        # but no other Python thread can read a layer meanwhile: a read
        # interns variants and may promote the run's width, and either one
        # reallocates columns the walk is reading (a use-after-free, found by
        # review under ASan with a second reading thread).
        cdef LayerRings[int32_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.hole = hole
        rings.edge_rows = edge_rows
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef LayerExpansion[int32_t]* ex = NULL
        with nogil:
            ex = new LayerExpansion[int32_t](self._tree[0], rings, windows, threads)
        if move is not None:
            try:
                ex.move_each_image(int(move[0]), int(move[1]))
            except BaseException:
                del ex
                raise
        cdef int32_t[::1] vx
        cdef int32_t[::1] vy
        cdef int64_t[::1] vs
        cdef int64_t[::1] vsrc
        cdef int32_t* px = NULL
        cdef int32_t* py = NULL
        cdef int64_t* ps = NULL
        cdef int64_t* psrc = NULL
        try:
            if limits is not None:
                _check_projection(ex.extent_bound(), ex.ring_total(),
                                  ex.vertex_total(), 4, limits)
            out_x = _np.empty(int(ex.vertex_total()), dtype=_np.int32)
            out_y = _np.empty(int(ex.vertex_total()), dtype=_np.int32)
            out_s = _np.empty(int(ex.ring_total()), dtype=_np.int64)
            if out_x.shape[0]:
                vx = out_x
                vy = out_y
                px = &vx[0]
                py = &vy[0]
            out_src = (_np.empty(int(ex.ring_total()), dtype=_np.int64)
                       if with_source else None)
            if out_s.shape[0]:
                vs = out_s
                ps = &vs[0]
                if with_source:
                    vsrc = out_src
                    psrc = &vsrc[0]
            with nogil:
                ex.fill(px, py, ps, psrc, threads)
            if with_source:
                return (out_s, out_x, out_y, out_src)
            if windows != NULL and limits is not None \
                    and "coordinate" in limits:
                # project()'s windowed form also says how many rings
                # the whole projection holds
                return (out_s, out_x, out_y, int(ex.unwindowed_ring_total()))
            return (out_s, out_x, out_y)
        finally:
            del ex

    cdef object _expand64(self, const int64_t[::1] x, const int64_t[::1] y,
                          const int64_t[::1] start, const int64_t[::1] size,
                          const uint32_t[::1] owner, bint with_source,
                          int threads, const WindowSet* windows, dict limits,
                          bint as_numpy, const uint8_t* hole=NULL,
                          bint edge_rows=False, object move=None):
        # expand() / project() at an int64 run: the int32 body above, at 64
        # bits (the fill keeps the GIL there too).
        cdef LayerRings[int64_t] rings
        rings.x = &x[0] if x.shape[0] else NULL
        rings.y = &y[0] if y.shape[0] else NULL
        rings.start = &start[0] if start.shape[0] else NULL
        rings.size = &size[0] if size.shape[0] else NULL
        rings.owner_variant = &owner[0] if owner.shape[0] else NULL
        rings.hole = hole
        rings.edge_rows = edge_rows
        rings.ring_count = <size_t>size.shape[0]
        rings.vertex_count = <size_t>x.shape[0]
        cdef LayerExpansion[int64_t]* ex = NULL
        with nogil:
            ex = new LayerExpansion[int64_t](self._tree[0], rings, windows, threads)
        if move is not None:
            try:
                ex.move_each_image(int(move[0]), int(move[1]))
            except BaseException:
                del ex
                raise
        cdef int64_t[::1] vx
        cdef int64_t[::1] vy
        cdef int64_t[::1] vs
        cdef int64_t[::1] vsrc
        cdef int64_t* px = NULL
        cdef int64_t* py = NULL
        cdef int64_t* ps = NULL
        cdef int64_t* psrc = NULL
        try:
            if limits is not None:
                _check_projection(ex.extent_bound(), ex.ring_total(),
                                  ex.vertex_total(), 8, limits)
            out_x = _np.empty(int(ex.vertex_total()), dtype=_np.int64)
            out_y = _np.empty(int(ex.vertex_total()), dtype=_np.int64)
            out_s = _np.empty(int(ex.ring_total()), dtype=_np.int64)
            if out_x.shape[0]:
                vx = out_x
                vy = out_y
                px = &vx[0]
                py = &vy[0]
            out_src = (_np.empty(int(ex.ring_total()), dtype=_np.int64)
                       if with_source else None)
            if out_s.shape[0]:
                vs = out_s
                ps = &vs[0]
                if with_source:
                    vsrc = out_src
                    psrc = &vsrc[0]
            with nogil:
                ex.fill(px, py, ps, psrc, threads)
            if with_source:
                return (out_s, out_x, out_y, out_src)
            if windows != NULL and limits is not None \
                    and "coordinate" in limits:
                # project()'s windowed form also says how many rings
                # the whole projection holds
                return (out_s, out_x, out_y, int(ex.unwindowed_ring_total()))
            return (out_s, out_x, out_y)
        finally:
            del ex
