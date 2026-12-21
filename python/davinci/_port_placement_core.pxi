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

from ._kernel cimport PlacementSnapshot, placement_view_v1

cdef extern from "../kernel/port/layout/placement_snapshot.hpp" namespace "davinci::port::layout":
    int64_t chosen_top(const LayoutDatabase&) except +
    TypedSpan cell_ids(const CellTransRegistry&) except +
    TypedSpan placement_counts "davinci::port::layout::counts"(const PlacementTreeC&) except +
    vector[TypedSpan] variant_snapshot(const CellTransRegistry&) except +
    PlacementSnapshot snapshot(OpenedLayout&, const PlacementTreeC&) except +


def _placement_chosen(core):
    """Read the retained top selection, including edits to its public list."""
    if type(core) is Layout and (<Layout>core)._exported_top_cells is None:
        return chosen_top((<Layout>core)._db[0])
    chosen = getattr(core, "chosen_top_cells", None)
    if not chosen:
        return -1
    if len(chosen) != 1:
        raise RuntimeError(f"flatten: the chosen top names {len(chosen)} cells, "
                           "and duplicate names cannot root one flatten")
    return int(chosen[0])


def _placement_tree(core):
    """Reuse the public tree handle while top and coordinate width match."""
    top = _placement_chosen(core)
    cache = core._tree_cache
    if cache is not None and cache["top"] == top and cache["tree"].matches_store:
        return cache["tree"]
    tree = PlacementTree(core, top)
    core._tree_cache = {"tree": tree, "top": top}
    return tree


def _placement_cells(Layout core not None):
    return numpy_column_v1(None, cell_ids(core._db.geometry().design.variants))


def _placement_source(core):
    """Get the native column source for a core or its ordinary public facade."""
    if type(core) is Layout:
        return core
    from davinci.layout import Layout as PublicLayout
    if type(core) is PublicLayout:
        attributes = vars(core)
        source = attributes.get("core")
        if type(source) is Layout:
            for name in ("cell_trans_columns", "cell_count", "instance_columns", "array_instance_columns"):
                if name in attributes or name in PublicLayout.__dict__:
                    return None
            return source


def _placement_counts(core, bint native=False):
    """Look up the tree before admitting its layout's variant columns."""
    _placement_tree(core)
    cache = core._tree_cache
    cells = cache.get("host_cell_of")
    cdef Layout source = _placement_source(core)
    size = (source._db.geometry().design.variants.size() if source is not None
            else int(core.cell_trans_columns()["cell"].shape[0]))
    if isinstance(cells, _PinnedColumn) and (not native or (<_PinnedColumn>cells)._exported is not None):
        cells = cells.export()
    if cells is None or (len(cells) if isinstance(cells, _PinnedColumn) else cells.shape[0]) < size:
        cells = cache["host_cell_of"] = (_placement_cells(source) if source is not None
                                        else _np.asarray(core.cell_trans_columns()["cell"]).astype(_np.int64))
    counts = cache.get("host_multiplicity")
    if counts is None:
        tree = cache["tree"]
        counts = cache["host_multiplicity"] = (
            numpy_column_v1(None, placement_counts((<PlacementTree>tree)._tree[0])) if type(tree) is PlacementTree
            else _np.asarray(tree.multiplicity()).astype(_np.int64, copy=False))
    if native:
        if isinstance(counts, _PinnedColumn) and (<_PinnedColumn>counts)._exported is not None:
            counts = counts.export()
        return cells, counts
    return (cells.export() if isinstance(cells, _PinnedColumn) else cells,
            counts.export() if isinstance(counts, _PinnedColumn) else counts)


def _placement_variants(Layout core not None):
    cdef vector[TypedSpan] cols = variant_snapshot(core._db.geometry().design.variants)
    return {name: pinned_column_v1(None, cols[i]) for i, name in enumerate(("cell", "angle", "mag", "mirror"))}


def _placement_plan(core, bint host):
    tree = _placement_tree(core)
    cdef Layout source = _placement_source(core)
    if source is None or type(tree) is not PlacementTree:
        if host:
            from davinci.placement import _foreign_host_plan
            return _foreign_host_plan(core, tree)
        from davinci._port_p8_cmds import _foreign_native_plan
        return _foreign_native_plan(core, tree)
    if host:
        cache = core._tree_cache
        size = source._db.geometry().design.variants.size()
        if cache.get("host_plan") is not None and cache.get("host_plan_key") == size:
            return _placement_export(cache["host_plan"])
    cdef PlacementSnapshot columns = snapshot(source.memory._owner.get()[0], (<PlacementTree>tree)._tree[0])
    result = placement_view_v1(columns, tree, host)
    if host:
        cache["host_plan"], cache["host_plan_key"] = result, size
    return result.export()


def _placement_export(cached):
    from davinci._kernel import _PlacementPlan
    return cached.export() if isinstance(cached, _PlacementPlan) else cached


cdef extern from "../kernel/port/layout/placement_projection.hpp" namespace "davinci::port::layout":
    cppclass RingColumns:
        RingColumns(const vector[TypedSpan]&, const string&) except +
        cppbool wide()
        TypedSpan frame_cells(const PlacementTreeC&) except +
    cppclass Projection:
        Projection(const PlacementTreeC&, const RingColumns&, const WindowSet*, int) except +
        uint64_t rows()
        uint64_t vertices()
        uint64_t total()
        double extent()
        void fill(void*, void*, int64_t*, int64_t*, int) except +

cdef vector[TypedSpan] _placement_fields(tuple columns) except *:
    cdef vector[TypedSpan] fields
    cdef _PinnedColumn pin
    for pin in columns:
        if pin is None:
            raise ValueError("missing placement column")
        fields.push_back(pin.span)
    return fields

def _placement_chosen_frames(PlacementTree tree not None, tuple columns):
    """Select the cells for the single batched merge."""
    held = tree._held()
    cdef RingColumns* rings = new RingColumns(_placement_fields(columns), b"own_frame_cells")
    try:
        return pinned_column_v1(None, rings.frame_cells(tree._tree[0]))
    finally:
        del rings

def _placement_refuse_schema(PlacementTree tree not None, str what, lengths, str dtype, rank, windows):
    """Report malformed public buffers using the normal ring and window admission order."""
    held = tree._held()
    _ring_lengths(what, lengths[0], lengths[1], lengths[2], lengths[3], lengths[4])
    cdef WindowSet* window_set = NULL
    if windows is not None:
        window_set = _window_set(windows if what == "project" else [[int(v) for v in windows]])
        del window_set
    if dtype not in ("int32", "int64"):
        raise TypeError(f"{what}: coordinates must be int32 or int64, not {dtype}")
    raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {rank})")

def _placement_projection(PlacementTree tree not None, tuple columns, bint route, bint with_source,
                          int threads, windows, budget, bint native=False):
    """Fill the final consumer buffers directly from the admitted ring spans."""
    held = tree._held()
    cdef RingColumns* rings = new RingColumns(_placement_fields(columns), b"project" if route else b"expand")
    cdef WindowSet* window_set = NULL
    cdef Projection* projection = NULL
    cdef int64_t* source = NULL
    cdef int64_t[::1] size_view, source_view
    cdef unsigned char[::1] x_bytes, y_bytes
    cdef void* px = NULL
    cdef void* py = NULL
    try:
        if windows is not None:
            window_set = _window_set(windows if route else [[int(v) for v in windows]])
        threads = _thread_count(threads)
        projection = new Projection(tree._tree[0], rings[0], window_set, threads)
        width = 8 if rings.wide() else 4
        limits = {"budget": int(budget), "ring_columns": 2 if with_source else 1}
        if route:
            limits["coordinate"] = float(1 << 60) if rings.wide() else float((1 << 31) - 1)
        _check_projection(projection.extent(), projection.rows(), projection.vertices(), width, limits)
        dtype = _np.int64 if rings.wide() else _np.int32
        if native:
            x = p3_projection_buffer_v1(projection.vertices(), rings.wide())
            y = p3_projection_buffer_v1(projection.vertices(), rings.wide())
            sizes = p3_projection_buffer_v1(projection.rows(), True)
        else:
            x = _np.empty(projection.vertices(), dtype=dtype)
            y = _np.empty(projection.vertices(), dtype=dtype)
            sizes = _np.empty(projection.rows(), dtype=_np.int64)
        size_view = sizes
        if projection.vertices():
            x_bytes, y_bytes = memoryview(x).cast("B"), memoryview(y).cast("B")
            px, py = &x_bytes[0], &y_bytes[0]
        if with_source:
            sources = _np.empty(projection.rows(), dtype=_np.int64)
            source_view = sources
            source = &source_view[0] if source_view.shape[0] else NULL
        if not tree._tree.matches_store():
            raise RuntimeError("flatten: the run's coordinate width changed since the placement tree was built")
        projection.fill(px, py, &size_view[0] if size_view.shape[0] else NULL, source, threads)
        if with_source:
            return sizes, x, y, sources
        if route:
            result = (sizes, x, y, len(columns) == 6)
            return result if windows is None else result + (projection.total(),)
        return sizes, x, y
    finally:
        del projection
        del window_set
        del rings
