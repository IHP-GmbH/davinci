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
# Moved from _kernel.pyx: the hierarchical columns, the two-layer index, the merge audit and the merge.

#: The turns a corner window can name exactly, in the kernel's bit order.
_EXACT_TURN_BITS = (-180.0, -135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0)


def corner_marks_per_frame(uint32_t layer_key, x, y, sizes, frame, angles, int64_t half=1):
    """The deep ``corners``' markers, frame by frame (``bridge/corner_marks.hpp``).

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y : numpy.ndarray
        The resolved rings' vertices, int32 or int64 (one width), read in place.
    sizes : numpy.ndarray
        int64 vertices per ring; they must add up to ``len(x)``.
    frame : numpy.ndarray
        int64 frame per ring; rings that meet are in one frame already.
    angles : sequence of float
        The wanted turns, each one of the nine with a rational tangent
        (``compute.shapes.exact_turns``).
    half : int, optional
        Half a marker's side, in dbu: 0 .. 2**40 (a marker's corners are the
        vertex +- half, which must neither invert the box nor overflow).

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_frame, 0)``: each frame's merged markers as a
        product ring stream (int64), frames ascending; all empty for no rings.

    Raises
    ------
    ValueError
        For an angle without a rational tangent, a `half` outside 0 .. 2**40,
        columns of two lengths, or sizes that do not tile the vertices (x
        empty with rings, or vertices with no rings, included).
    TypeError
        For columns that are not int32 / int64 or of two widths.
    """
    if half < 0 or half > (1 << 40):
        raise ValueError(f"corner_marks_per_frame: half {half} is outside 0 .. 2**40")
    cdef uint32_t wanted = 0
    for a in angles:                                   # loop-ok: nine at most
        if float(a) not in _EXACT_TURN_BITS:
            raise ValueError(f"corner_marks_per_frame: {a} is not an exact turn")
        wanted |= <uint32_t>(1 << _EXACT_TURN_BITS.index(float(a)))
    cdef _HierColumn xs, ys, ss, fs
    xs, ys, ss, fs = _hier_ring_operands(x, y, sizes, frame, True)
    if xs.dtype != ys.dtype or xs.dtype not in (np.int32, np.int64):
        raise TypeError("corner_marks_per_frame: x and y must be int32 or int64, one width")
    if xs.axis_zero() != ys.axis_zero() or fs.rows != ss.axis_zero():
        raise ValueError("corner_marks_per_frame: columns of two lengths")
    if not ss.tiles(xs, ys):
        raise ValueError("corner_marks_per_frame: the sizes do not tile the vertices")
    if not ss.rows or (not xs.count and xs.ndim == ys.ndim == ss.ndim == fs.ndim == 1):
        return _gather_frames_empty()
    ss.check()
    fs.check()
    xs.check()
    ys.check()
    cdef bint narrow = xs.dtype == np.int32
    cdef vector[CRingStream] answers
    cdef vector[int64_t] frames
    with nogil:
        h_corners(layer_key, xs.native, ys.native, narrow, ss.native, ss.rows, xs.rows,
                  fs.native, wanted, half, answers, frames)
    return _gather_frames(answers, frames)


def _gather_frames_empty():
    """An empty per-frame answer, as :func:`_gather_frames` shapes one.

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_frame, 0)``, every column empty int64.
    """
    cdef vector[CRingStream] answers
    cdef vector[int64_t] frames
    return _gather_frames(answers, frames)


def extend_edges(x1, y1, x2, y2, int64_t before, int64_t after, int64_t outside,
                 int64_t inside, int threads=0):
    """Every edge extruded into a quadrilateral (``bridge/edge_extend.hpp``).

    Parameters
    ----------
    x1, y1, x2, y2 : numpy.ndarray
        Edge endpoints, int32 or int64, one width.
    before, after, outside, inside : int
        The four distances in dbu (``extended``'s b, e, o, i).
    threads : int, optional
        0 = OpenMP's default.

    Returns
    -------
    tuple or None
        ``(x, y)``: four vertices an edge at the input's width, in release
        1.2.0's corner order (``compute.shapes.extend_rings``); None when a
        value leaves the width (the run cannot hold the answer).

    Notes
    -----
    Memory: the answer. Parallel over edges.
    """
    cdef _HierColumn a, b, c, d
    a, b, c, d = _hier_endpoints(x1, y1, x2, y2)
    if a.dtype not in (np.int32, np.int64) or not (a.dtype == b.dtype == c.dtype == d.dtype):
        raise TypeError("extend_edges: endpoints must be int32 or int64, one width")
    if a.axis_zero():
        a.check(True)
        b.check(True)
        c.check(True)
        d.check(True)
        if min(b.rows, c.rows, d.rows) < a.rows:
            raise IndexError("Out of bounds on buffer access (axis 0)")
    cdef HCoordinates out
    cdef bint narrow = a.dtype == np.int32
    cdef cppbool ok
    with nogil:
        ok = h_extend(a.native, b.native, c.native, d.native, narrow, a.rows,
                      before, after, outside, inside, threads, out)
    return _hier_xy(out, narrow) if ok else None


def tidy_rings(x, y, sizes, bint compress=True, bint orient=True, int threads=0, *, bint _native=False):
    """A generated ring stream as a layer stores it (``bridge/ring_tidy.hpp``).

    Parameters
    ----------
    x, y : numpy.ndarray
        The vertices, int32 or int64 (one width for both).
    sizes : array
        Vertices per ring.
    compress : bool, optional
        Drop straight joints (``compute.booleans.compress_collinear``).
    orient : bool, optional
        Wind every ring clockwise (``compute.booleans.orient_negative``).
    threads : int, optional
        0 = OpenMP's default.

    Returns
    -------
    tuple
        ``(x, y, sizes)``: numpy at the input width, int64 sizes -- the
        rings release 1.2.0's Python carrier stored, vertex for vertex.

    Notes
    -----
    Memory: the answer and one byte a vertex. Parallel over rings.
    """
    cdef _HierColumn xs, ys, ss
    xs, ys, ss, _ = _hier_ring_operands(x, y, sizes, None, False)
    if xs.dtype != ys.dtype or xs.dtype not in (np.int32, np.int64):
        raise TypeError("tidy_rings: x and y must be int32 or int64, one width")
    if not ss.tiles(xs, ys):
        raise ValueError("tidy_rings: the sizes must add up to the vertices")
    ss.check(True)
    xs.check(True)
    ys.check(True)
    cdef bint narrow = xs.dtype == np.int32
    cdef HCoordinates out
    with nogil:
        h_tidy(xs.native, ys.native, narrow, ss.native, ss.rows, compress, orient, threads, out)
    if _native:
        return _layer_tidy_result(out, narrow)
    return (*_hier_xy(out, narrow), _take64(out.sizes))


cdef const int64_t* _i64_ptr(object arr, list keep, int64_t* dummy) except? NULL:
    """A contiguous int64 copy (or view) of ``arr``, kept alive by ``keep``."""
    cdef _HierColumn column = _hier_column(arr, _h_int64)
    column.check(True)
    keep.append(column)
    return column.native.words() if column.rows else dummy


cdef const uint8_t* _u8_ptr(object arr, list keep, uint8_t* dummy) except? NULL:
    """A contiguous uint8 copy (or view) of ``arr``, kept alive by ``keep``."""
    cdef _HierColumn column = _hier_column(arr, _h_byte)
    column.check(True)
    keep.append(column)
    return <const uint8_t*>column.native.data if column.rows else dummy


def resolve_rows(dict plan, dict rows, first, second, lattice, int threads=0, *, int owned_width=0):
    """The deep resolve of a stored layer (``hier/resolve.hpp``).

    Parameters
    ----------
    plan : dict
        ``placement.host_plan``'s columns plus ``vq`` / ``vm`` (uint8 quarter
        turn and mirror per variant): ``n_cells``, ``top``, ``level``,
        ``e_parent``, ``e_child``, the ``s_*`` and ``a_*`` placement columns.
    rows : dict
        ``x``, ``y``, ``sizes``, ``starts`` (first vertex per row), ``cell``.
    first, second : array
        The halo map's pairs.
    lattice : array
        ``(k, 3)`` lattice rows ``(p, q, cell)``.
    threads : int, optional
        For the materialise; 0 = OpenMP's default.
    owned_width : int, optional
        Zero returns int64 arrays. Four or eight returns native columns with
        coordinates of that byte width and read-only int64 ring metadata.

    Returns
    -------
    tuple or None
        ``(x, y, sizes, frame, pid)`` in release 1.2.0's resolved-operand
        order. A four-byte request returns None when a coordinate exceeds int32.

    Raises
    ------
    RuntimeError
        Where the resolve cannot settle (a frame a member cannot climb to).
    ValueError
        A pair or lattice row naming a row the layer does not have.

    Notes
    -----
    Computed at int64; the caller narrows to the run's width. Memory: int64
    copies of narrower columns, the copies during the lift (48 B each), then
    the answer.
    """
    if owned_width not in (0, 4, 8):
        raise ValueError("resolve_rows: owned_width must be 0, 4 or 8")
    return _resolve_command(plan, rows, first, second, lattice, threads, owned_width)


def bent_merge(uint32_t layer_key, x, y, sizes, cell, parent, child, angle, magnification, mirror, dx, dy,
               int64_t cell_count, instance=None, *, _FrameResolver _frame=None):
    """One layer's deep merge under bending placements, cluster by cluster (``hier/bent_merge.hpp``).

    Parameters
    ----------
    layer_key : int
        ``layer << 16 | datatype``.
    x, y, sizes, cell : numpy.ndarray
        The rows, each in its cell's own frame: a product ring stream (int64
        vertices, int64 vertices per ring) and the int64 cell of each ring.
    parent, child : numpy.ndarray
        int64, one per placement (an array's members expanded), every
        parent's placements in the order they are read.
    angle, magnification : numpy.ndarray
        float64: each placement's own linear part (not composed).
    mirror : numpy.ndarray
        Truthy where the placement mirrors about the x axis first.
    dx, dy : numpy.ndarray
        int64 displacements in the parent's frame.
    cell_count : int
        One more than the largest cell id.
    instance : numpy.ndarray, optional
        int64, per placement row the placement record it was expanded from
        (an array's members share one value). None: every row is its own
        record. Only the contact of two members of one array reads it.

    Returns
    -------
    tuple
        ``((x, y, sizes), ring_cell, stats)``: the roots' polygons as a
        product ring stream (int64, one clockwise ring per polygon, holes
        keyholed), the cell whose frame each ring is in (ascending), and the
        pass's counts as a dict.
    """
    cdef _HierColumn vx = _hier_vector(x, _h_int64)
    cdef _HierColumn vy = _hier_vector(y, _h_int64)
    cdef _HierColumn vs = _hier_vector(sizes, _h_int64)
    cdef _HierColumn vc = _hier_vector(cell, _h_int64)
    cdef _HierColumn pp = _hier_vector(parent, _h_int64)
    cdef _HierColumn pc = _hier_vector(child, _h_int64)
    cdef _HierColumn pa = _hier_vector(angle, _h_real)
    cdef _HierColumn pm = _hier_vector(magnification, _h_real)
    cdef _HierColumn pr = _hier_vector(mirror, _h_mirror)
    cdef _HierColumn px = _hier_vector(dx, _h_int64)
    cdef _HierColumn py = _hier_vector(dy, _h_int64)
    if vx.rows != vy.rows or vs.rows != vc.rows:
        raise ValueError("bent merge: the row columns differ in length")
    cdef int64_t n = pp.rows
    if not (pc.rows == pa.rows == pm.rows == pr.rows == px.rows == py.rows == n):
        raise ValueError("bent merge: the placement columns differ in length")
    cdef bint late_counts = instance is not None and vs.borrowed and _hier_may_call_python(instance)
    if not late_counts:
        vs.freeze_words()
    if not vs.tiles(vx, vy):
        raise ValueError("bent merge: the ring sizes do not tile the vertices")
    cdef CBentPlacements pl
    cdef _HierColumn pi
    pl.instance = NULL
    if instance is not None:
        pi = _hier_vector(instance, _h_int64)
        if pi.rows != n:
            raise ValueError("bent merge: the instance column differs in length")
        if n:
            pl.instance = pi.native.words()
    if late_counts:
        # An instance converter can edit an aliased count column after its
        # first check. Take the worker's snapshot of the final counts.
        vs.freeze_words()
        if not vs.tiles(vx, vy):
            raise ValueError("bent merge: the ring sizes do not tile the vertices")
    cdef int64_t zero = 0
    cdef CBentRows rows
    rows.x = vx.native.words() if vx.rows else &zero
    rows.y = vy.native.words() if vy.rows else &zero
    rows.sizes = vs.native.words()
    rows.cell = vc.native.words()
    rows.rings = vs.rows
    pl.parent = pp.native.words()
    pl.child = pc.native.words()
    pl.angle = <const double*>pa.native.data
    pl.magnification = <const double*>pm.native.data
    pl.mirror = <const uint8_t*>pr.native.data
    pl.dx = px.native.words()
    pl.dy = py.native.words()
    pl.count = n
    cdef CRingStream out
    cdef vector[int64_t] out_cell
    cdef CBentMergeStats stats
    with nogil:
        c_bent_merge(rows, pl, cell_count, layer_key, out, out_cell, stats)
    if _frame is not None:
        return _frame.bent_result(out, out_cell, stats, x)
    counts = {"cells": stats.cells, "items": stats.items, "passed": stats.passed, "formed": stats.formed,
              "lifted": stats.lifted, "pairs_tested": stats.pairs_tested, "contacts": stats.contacts,
              "shape_pairs": stats.shape_pairs, "roots": stats.roots, "candidates": stats.candidates,
              "edge_pairs": stats.edge_pairs, "edge_visits": stats.edge_visits}
    return (_p5_take(out.x), _p5_take(out.y), _p5_take(out.sizes)), _p5_take(out_cell), counts


def _image_contexts(on):
    """Answer a stored row's images once per local context; FOR TESTS AND A/B RUNS ONLY.

    Relating a layer's placed images to a merged region, or to a partner's
    placed images (``HierIndex.relate_images``) answers the own rows of an
    occurrence the region's edges enter from the edges near them, read in
    the cell's frame (and, for placed images, the winding level at one
    point there): occurrences seeing the same there reuse one answer
    (``hier/image_relation.hpp``). False tests every image again; the
    answers are the same either way.

    Parameters
    ----------
    on : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_image_contexts(bool(on))


def _image_context_counts():
    """What the per-context answers have done in this process, for reports and tests.

    Returns
    -------
    dict
        ``keyed`` occurrences whose own rows were keyed by their local
        edges, ``reused`` those answered from a kept key, ``clear`` those
        answered whole because no edge was near their rows, ``answers``
        the own answers reused, ``keys`` the distinct keys kept; all
        counted since the process started.
    """
    cdef int64_t got[5]
    c_image_context_counts(got)
    return dict(keyed=got[0], reused=got[1], clear=got[2], answers=got[3], keys=got[4])


def _streamed_interacting_abandoned():
    """How many streamed counts were abandoned past their work budget in this process (tests, reports).

    Returns
    -------
    int
        The count since the process started; the prepared relation answered
        each of them (:func:`_streamed_interacting`).
    """
    return c_streamed_interacting_abandoned()


def _streamed_interacting_calls():
    """How many counted selections were answered streamed in this process (tests, reports).

    Returns
    -------
    int
        The count since the process started (:func:`_streamed_interacting`).
    """
    return c_streamed_interacting_count()


def _streamed_interacting(on):
    """Count a large argument streamed in a counted ``interacting``; FOR TESTS AND A/B RUNS ONLY.

    ``Region.interacting`` / its negation with a count window other than
    ``[1, unlimited]``, against an argument of at least 65,536 rings and 8
    times the receiver's, indexes only the receiver and visits each argument
    polygon once (``filtering/polygon_relation.hpp``). False answers through
    the prepared relation of both layers; the answers are the same either way.

    Parameters
    ----------
    on : bool
        The new setting.

    Returns
    -------
    bool
        The setting in force before this call.
    """
    return c_set_streamed_interacting(bool(on))


cdef const int64_t* _i64p(object arr) except? NULL:
    """The data pointer of a contiguous int64 array, NULL when empty.

    Parameters
    ----------
    arr : numpy.ndarray
        C-contiguous int64; the caller keeps it alive while the pointer is
        used.
    """
    cdef int64_t[::1] view = arr
    if view.shape[0] == 0:
        return NULL
    return &view[0]


cdef CRowsView _rows_view(dict rows, list keep) except *:
    """A row view over ``x``, ``y`` (int32 or int64), ``sizes``, ``cell``.

    Parameters
    ----------
    rows : dict
        The four columns; ``sizes`` and ``cell`` are read as int64.
    keep : list
        Receives the column owners the view points into, which the
        caller holds until the C++ side has copied what it keeps.

    Raises
    ------
    TypeError
        If ``x`` and ``y`` are not both int32 or both int64.
    ValueError
        If the columns' lengths disagree.
    """
    pending = _hier_pending_word(rows["cell"])
    sizes = rows["sizes"]
    n = _hier_len(sizes) if isinstance(sizes, _PinnedColumn) else np.shape(sizes)[0]
    if n != _hier_rows_of(pending):
        raise ValueError("hier rows: one cell per row")
    cdef CRowsView rv = _ring_view(rows["x"], rows["y"], rows["sizes"], keep)
    cdef _HierColumn cell = _hier_finish_word(pending)
    if cell.rows < rv.n:
        raise ValueError("hier rows: one cell per row")
    keep.append(cell)
    rv.cell = cell.native.words() if cell.rows else NULL
    return rv


cdef CRowsView _ring_view(object xs, object ys, object ring_sizes, list keep) except *:
    """A view over a ring stream: ``x``, ``y`` (int32 or int64, never widened), ``sizes``.

    Parameters
    ----------
    xs, ys : numpy.ndarray
        The vertices, both int32 or both int64 (viewed as they are when
        contiguous: no copy).
    ring_sizes : numpy.ndarray
        Vertices per ring, read as int64.
    keep : list
        Receives the column owners the view points into, which the
        caller holds while the C++ side reads them.

    Returns
    -------
    CRowsView
        The view, with no cell column.

    Raises
    ------
    TypeError
        If ``x`` and ``y`` are not both int32 or both int64.
    ValueError
        If the vertex counts do not match ``x`` and ``y``.
    """
    return _hier_ring_view(xs, ys, ring_sizes, keep)


cdef CHierarchyView _hierarchy_view(dict hier, list keep) except *:
    """A placement view over the columns of ``hier``.

    Parameters
    ----------
    hier : dict
        ``cell_count``, ``tops`` and the placement columns, int64:
        ``s_parent s_child s_code s_x s_y`` (SREFs) and ``a_parent a_child
        a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry`` (AREF lattices).
    keep : list
        Receives the column owners the view points into, which the
        caller holds while the C++ side reads them.

    Raises
    ------
    ValueError
        If a placement column's length is not its table's (``s_parent``'s
        for the SREF columns, ``a_parent``'s for the AREF ones).
    """
    return _hier_placement_fields(hier, keep)
