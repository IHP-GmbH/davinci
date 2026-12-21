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

from cpython.buffer cimport PyBUF_FORMAT, PyBUF_C_CONTIGUOUS, PyBuffer_Release, PyObject_GetBuffer


cdef extern from "hierarchy/lift_columns.hpp" namespace "davinci::hierarchy::liftwalk":
    cppclass WalkPlacements:
        const int64_t* parent
        const int64_t* child
        const int64_t* cls
        const int64_t* plevel
        const void* dx
        const void* dy
        size_t n
        int64_t cells, depth
    cppclass WalkBoxes:
        const void* sides[4]
        const int64_t* cell
        size_t n
    cppclass WalkHits:
        TypedSpan group, row, cls, dx, dy

    void fold_columns(cpp_bool, const WalkPlacements&, const WalkBoxes&, const WalkBoxes&,
                      void**, uint8_t*) except +
    WalkHits descend_columns(cpp_bool, const WalkPlacements&, const WalkBoxes&, const int64_t*,
                             const WalkBoxes&, const WalkBoxes&, const int64_t*) except +


cdef bint _walk_wide(object value) except *:
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span.kind() == ColumnKind.Int64
    return value.dtype == _np.int64


cdef class _WalkBuffers:
    # Descent has the largest schema: six placement columns, four ID columns
    # and three four-sided boxes. Keep every acquisition until the walk returns.
    cdef Py_buffer buffers[22]
    cdef size_t used
    cdef list other

    def __cinit__(self):
        self.other = []

    def __dealloc__(self):
        for k in range(self.used):
            PyBuffer_Release(&self.buffers[k])


ctypedef fused _WalkInteger:
    int32_t
    int64_t


cdef const _WalkInteger* _walk_pointer(object value, _WalkBuffers held, _WalkInteger tag,
                                       size_t* length=NULL) except? NULL:
    cdef const _WalkInteger[::1] buf
    cdef _PinnedColumn pin
    cdef CheckedView view
    if isinstance(value, _PinnedColumn):
        pin = value
        kind = ColumnKind.Int64 if _WalkInteger is int64_t else ColumnKind.Int32
        view = pin.span.view(kind, sizeof(_WalkInteger), 0, pin.span.length())
        if view.length > 1 and view.stride != 1:
            raise ValueError("ndarray is not C-contiguous")
        held.other.append(pin)
        if length != NULL:
            length[0] = view.length
        return <const _WalkInteger*>view.data
    cdef Py_buffer* raw
    # The usual NumPy input needs only a buffer lease. Use Cython's typed
    # admission for other exporters and for its exact dtype/rank diagnostics.
    if type(value) is _np.ndarray and held.used < sizeof(held.buffers) // sizeof(Py_buffer):
        raw = &held.buffers[held.used]
        PyObject_GetBuffer(value, raw, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS)
        if (raw.ndim == 1 and raw.itemsize == sizeof(_WalkInteger)
                and raw.format[1] == 0 and (raw.format[0] == b'i' or raw.format[0] == b'l' or raw.format[0] == b'q')
                and <size_t>raw.buf % sizeof(_WalkInteger) == 0):
            held.used += 1
            if length != NULL:
                length[0] = raw.shape[0]
            return <const _WalkInteger*>raw.buf
        PyBuffer_Release(raw)
    buf = value
    if buf.shape[0] and <size_t>&buf[0] % sizeof(_WalkInteger):
        buf = _np.require(buf, requirements=["C", "A"])
    held.other.append(buf)
    if length != NULL:
        length[0] = buf.shape[0]
    return &buf[0] if buf.shape[0] else NULL


cdef const void* _walk_coord(value, _WalkBuffers held, bint wide) except? NULL:
    if wide:
        return _walk_pointer(value, held, <int64_t>0)
    return _walk_pointer(value, held, <int32_t>0)


cdef WalkPlacements _walk_edges(h, _WalkBuffers held):
    cdef WalkPlacements table
    table.parent = _walk_pointer(h["parent"], held, <int64_t>0, &table.n)
    table.child = _walk_pointer(h["child"], held, <int64_t>0)
    table.cls = _walk_pointer(h["c"], held, <int64_t>0)
    table.plevel = _walk_pointer(h["plevel"], held, <int64_t>0)
    return table


cdef void _walk_displacements(WalkPlacements& table, h, _WalkBuffers held, bint wide) except *:
    table.dx = _walk_coord(h["dx"], held, wide)
    table.dy = _walk_coord(h["dy"], held, wide)


cdef void _walk_sides(WalkBoxes& box, cols, _WalkBuffers held, bint wide) except *:
    for k in range(4):
        box.sides[k] = _walk_coord(cols[k], held, wide)


cdef object _walk_export(const TypedSpan& span):
    if span.length() == 0:
        return _np.empty(0, dtype=_export_types[<int>span.kind()])
    return _export_tree_column(span)


cdef tuple _walk_hit_arrays(WalkHits& hits):
    return (_walk_export(hits.group), _walk_export(hits.row),
            _walk_export(hits.cls), _walk_export(hits.dx), _walk_export(hits.dy))


cdef tuple _walk_fold(h, a_box, a_cell, b_box, b_cell):
    cdef int64_t n = int(h["n_cells"])
    cdef bint wide = _walk_wide(a_box[0])
    dt = _np.int64 if wide else _np.int32
    out = [_np.empty(2 * n, dtype=dt) for _ in range(4)]
    has = _np.empty(2 * n, dtype=_np.bool_)
    cdef _WalkBuffers held = _WalkBuffers()
    cdef WalkPlacements table = _walk_edges(h, held)
    cdef WalkBoxes a, b
    a.cell = _walk_pointer(a_cell, held, <int64_t>0, &a.n)
    b.cell = _walk_pointer(b_cell, held, <int64_t>0, &b.n)
    table.cells, table.depth = n, int(h["depth"])
    _walk_displacements(table, h, held, wide)
    _walk_sides(a, a_box, held, wide)
    _walk_sides(b, b_box, held, wide)
    cdef void* sides[4]
    for k in range(4):
        sides[k] = <void*><size_t>out[k].ctypes.data
    fold_columns(wide, table, a, b, sides, <uint8_t*><size_t>has.ctypes.data)
    return out, has


cdef tuple _walk_descend(h, rows_box, rows_cell, reach_sel, reach_box, q_box, q_cell, q_skip):
    cdef bint wide = _walk_wide(rows_box[0])
    cdef _WalkBuffers held = _WalkBuffers()
    cdef WalkPlacements table = _walk_edges(h, held)
    cdef WalkBoxes rows, reach, query
    rows.cell = _walk_pointer(rows_cell, held, <int64_t>0, &rows.n)
    reach.cell = NULL
    cdef const int64_t* selected = _walk_pointer(reach_sel, held, <int64_t>0, &reach.n)
    query.cell = _walk_pointer(q_cell, held, <int64_t>0, &query.n)
    cdef const int64_t* skip = _walk_pointer(q_skip, held, <int64_t>0)
    table.cells = int(h["n_cells"])
    table.depth = int(h["depth"])
    _walk_displacements(table, h, held, wide)
    _walk_sides(rows, rows_box, held, wide)
    _walk_sides(reach, reach_box, held, wide)
    _walk_sides(query, q_box, held, wide)
    cdef WalkHits hits = descend_columns(wide, table, rows, selected, reach, query, skip)
    return _walk_hit_arrays(hits)


cdef extern from "hierarchy/lift_columns.hpp" namespace "davinci::hierarchy::liftwalk":
    cppclass WalkBoxStorage[T]:
        TypedSpan take(size_t) except +
    cppclass WalkHitInput:
        const int64_t* group
        const int64_t* row
        const int64_t* cls
        const void* dx
        const void* dy
        size_t n
    cppclass WalkRegion:
        WalkHits hits
        TypedSpan sides[4]
    cppclass WalkMatrix:
        TypedSpan entries[4]
    WalkRegion outside_columns(cpp_bool, const int64_t*, const WalkHitInput&, const WalkBoxes&) except +
    WalkRegion context_columns(cpp_bool, const WalkPlacements&, const int64_t*, const WalkHitInput&,
                               const WalkBoxes&, const int64_t*, const WalkBoxes&, size_t, int64_t) except +
    void touched_column(cpp_bool, const void*, const void*, const int64_t*, const int64_t*,
                        size_t, const WalkBoxes&, int64_t, uint8_t*) except +
    WalkMatrix matrix_columns(const double*, const double*, const uint8_t*, size_t) except + nogil


cdef class _OwnedBox64:
    """Four independently exportable int64 box columns."""
    cdef WalkBoxStorage[int64_t] storage

    def arrays(self):
        """Transfer the four columns to writable array views."""
        return [_walk_export(self.storage.take(k)) for k in range(4)]


cdef WalkBoxes _walk_boxes(cols, cells, _WalkBuffers held, bint wide):
    cdef WalkBoxes box
    _walk_sides(box, cols, held, wide)
    box.n = len(cols[0])
    box.cell = _walk_pointer(cells, held, <int64_t>0) if cells is not None else NULL
    return box


cdef void _walk_hit_ids(WalkHitInput& hits, group, row, cls, _WalkBuffers held) except *:
    hits.group = _walk_pointer(group, held, <int64_t>0, &hits.n)
    hits.row = _walk_pointer(row, held, <int64_t>0)
    hits.cls = _walk_pointer(cls, held, <int64_t>0)


cdef tuple _walk_region_arrays(WalkRegion& region):
    return _walk_hit_arrays(region.hits) + ([_walk_export(region.sides[k]) for k in range(4)],)


cdef tuple _walk_outside(qe, qid, row, cls, dx, dy, rows):
    cdef bint wide = _walk_wide(rows[0])
    cdef _WalkBuffers held = _WalkBuffers()
    cdef const int64_t* queries = _walk_pointer(qe, held, <int64_t>0)
    cdef WalkHitInput hits
    _walk_hit_ids(hits, qid, row, cls, held)
    hits.dx = _walk_coord(dx, held, wide)
    hits.dy = _walk_coord(dy, held, wide)
    cdef WalkBoxes boxes = _walk_boxes(rows, None, held, wide)
    cdef WalkRegion region = outside_columns(wide, queries, hits, boxes)
    return _walk_region_arrays(region)


cdef tuple _walk_contexts(h, level, e, row, cls, dx, dy, out_box, qe, qbox, n_rows):
    cdef bint wide = _walk_wide(out_box[0])
    cdef _WalkBuffers held = _WalkBuffers()
    cdef const int64_t* levels = _walk_pointer(level, held, <int64_t>0)
    cdef WalkHitInput hits
    _walk_hit_ids(hits, e, row, cls, held)
    cdef size_t n_q
    cdef const int64_t* queries = _walk_pointer(qe, held, <int64_t>0, &n_q)
    cdef WalkPlacements table = _walk_edges(h, held)
    _walk_displacements(table, h, held, wide)
    table.cells = int(h["n_cells"])
    table.depth = int(h["depth"])
    hits.dx = _walk_coord(dx, held, wide)
    hits.dy = _walk_coord(dy, held, wide)
    cdef WalkBoxes outside = _walk_boxes(out_box, None, held, wide)
    cdef WalkBoxes questions = _walk_boxes(qbox, None, held, wide)
    cdef WalkRegion region = context_columns(wide, table, levels, hits, outside, queries,
                                             questions, n_q, int(n_rows))
    return _walk_region_arrays(region)


cdef object _walk_touched(x, y, sizes, cell, cx_cell, cx_box, n_cells):
    cdef bint wide = _walk_wide(x)
    cdef _WalkBuffers held = _WalkBuffers()
    cdef size_t n
    cdef const int64_t* counts = _walk_pointer(sizes, held, <int64_t>0, &n)
    cdef const int64_t* cells = _walk_pointer(cell, held, <int64_t>0)
    out = _np.empty(n, dtype=_np.bool_)
    cdef const void* xs = _walk_coord(x, held, wide)
    cdef const void* ys = _walk_coord(y, held, wide)
    cdef WalkBoxes boxes = _walk_boxes(cx_box, cx_cell, held, wide)
    touched_column(wide, xs, ys, counts, cells, n, boxes, int(n_cells), <uint8_t*><size_t>out.ctypes.data)
    return out


cdef tuple _walk_linear_entries(angle, mag, mirror, bint native):
    cdef const double[::1] av = _aligned_deep_argument(_deep_column(angle, _np.float64))
    cdef const double[::1] mv = _aligned_deep_argument(_deep_column(mag, _np.float64))
    cdef const uint8_t[::1] rv = _deep_column(mirror, _np.uint8)
    cdef size_t n = av.shape[0]
    if <size_t>mv.shape[0] != n or <size_t>rv.shape[0] != n:
        raise ValueError("linear_entries: angle, mag and mirror differ in length")
    cdef WalkMatrix result
    cdef double[:, ::1] output
    if native:
        with nogil:
            result = matrix_columns(&av[0] if n else NULL, &mv[0] if n else NULL, &rv[0] if n else NULL, n)
        return tuple(pinned_column_v1(None, result.entries[k]) for k in range(4))
    out = _np.empty((4, n), dtype=_np.float64)
    output = out
    if n:
        with nogil:
            linear_entries_columns(&av[0], &mv[0], &rv[0], n, &output[0, 0], &output[1, 0],
                                   &output[2, 0], &output[3, 0])
    return out[0], out[1], out[2], out[3]


def _linear_entry_handles(angle, mag, mirror):
    return _walk_linear_entries(angle, mag, mirror, True)
