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
"""Admit scanner arguments and publish detached hierarchy result streams."""

cdef tuple _merge_strange_stream(x, y, sizes, variants, bint native):
    cdef _ComponentInput stream = _component_stream(x, y, sizes, False, False)
    cdef CRingSpan rings = stream.native.layer
    cdef _HierColumn cells
    cdef const int64_t* ids = NULL
    if variants is not None:
        cells = _hier_column(variants, _h_int64)
        if cells.ndim != 1 or cells.rows != <int64_t>rings.rings:
            raise ValueError("strange_polygon_check: one variant per source polygon")
        ids = cells.native.words()
    _component_views(stream, False)
    cdef CStrangePolygons result
    with nogil:
        result = c_strange_polygon_check(<const int64_t*>rings.x, <const int64_t*>rings.y,
                                         rings.sizes, rings.rings, ids)
    return (_audit_words(result.rings.x, native), _audit_words(result.rings.y, native),
            _audit_words(result.rings.sizes, native), _audit_words(result.variants, native))


cdef CRectColumns _rect_columns(object columns, int64_t count, list keep) except *:
    # Convert all supplied arguments before checking the four column shapes.
    fields = [_hier_pending_word(value) for value in columns]
    cdef _HierColumn col
    if len(fields) != 4:
        raise ValueError("rectangle filter: four equal length columns required")
    for field in fields:  # loop-ok: four coordinate arguments
        if isinstance(field, _HierColumn):
            col = field
            valid = col.ndim == 1 and col.rows == count
        else:
            valid = field.ndim == 1 and len(field) == count
        if not valid:
            raise ValueError("rectangle filter: four equal length columns required")
    cdef const int64_t* words[4]
    cdef size_t k
    for k in range(4):  # loop-ok: four coordinate arguments
        col = _hier_finish_word(fields[k])
        keep.append(col)
        words[k] = col.native.words() if count else NULL
    cdef CRectColumns rect
    rect.x1, rect.y1, rect.x2, rect.y2 = words[0], words[1], words[2], words[3]
    return rect


cdef object _merge_rect_keep(first, wide, owner, layer, unsigned int modes,
                             rows, edge_frames, marker_frames, bint native):
    if owner is None or layer is None:
        raise ValueError("rectangle filter: owner and layer columns required")
    cdef int64_t n = len(first[0]), e = len(wide[0])
    cdef list keep = []
    cdef CRectColumns f = _rect_columns(first, n, keep)
    cdef CRectColumns w = _rect_columns(wide, e, keep)
    cdef const int64_t* metadata[5]
    cdef _HierColumn col
    cdef int k
    for k, (value, count) in enumerate(((owner, e), (layer, e), (rows, n),
                                        (edge_frames, e), (marker_frames, n))):
        metadata[k] = NULL
        if value is not None:
            col = _hier_column(value, _h_int64)
            if col.ndim != 1 or col.rows != count:
                raise ValueError("rectangle filter: metadata length mismatch")
            col.check(True)
            keep.append(col)
            if count:
                metadata[k] = col.native.words()
    cdef vector[uint8_t] answer
    with nogil:
        answer = c_rect_keep(f, n, w, e, metadata[0], metadata[1], modes, metadata[2], metadata[3], metadata[4])
    return _p5_result(take_flags(answer), native)
