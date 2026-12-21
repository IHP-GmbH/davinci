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
"""Native hierarchy audit ownership and column exports."""


cdef list _retain_audit_inputs(AuditInputs& inputs, list admissions):
    # Native readers keep their checked allocations. Legacy array arguments
    # remain aliased through buffer leases on the calling audit facade.
    cdef list external = []
    cdef _HierColumn column
    for column in admissions:  # loop-ok: fixed hierarchy and row fields
        if column.acquired:
            external.append(column)
        elif column.borrowed:
            inputs.pins.push_back(column.pin)
        elif column.count:
            inputs.take(column.native)
    return external


cdef object _audit_words(vector[int64_t]& values, bint native):
    if native:
        return numpy_column_v1(None, take_result(values))
    return _take64(values)


cdef object _lift_coordinate(vector[int64_t]& values, bint narrow, bint native):
    if not native:
        return _take_coords(values, narrow)
    if not narrow:
        return numpy_column_v1(None, take_result(values))
    cdef cppbool fits = False
    cdef TypedSpan result
    with nogil:
        result = narrow_coordinates(values, fits)
    return pinned_column_v1(None, result) if fits else None


cdef tuple _lift_result(CRingStream& rings, vector[int64_t]& cells, bint narrow, bint native):
    return ((_lift_coordinate(rings.x, narrow, native), _lift_coordinate(rings.y, narrow, native),
             _audit_words(rings.sizes, native)), _audit_words(cells, native))


cdef _HierColumn _audit_rows(rows, str message):
    cdef _HierColumn col = _hier_column(rows, _h_int64)
    if col.ndim != 1:
        raise ValueError(message)
    col.check(not isinstance(rows, _PinnedColumn))
    return col


cdef _HierColumn _audit_boxes(values, bint writable):
    cdef _HierColumn col = _hier_column(values, _h_int64)
    if col.count % 4:
        raise ValueError(f"cannot reshape array of size {col.count} into shape (4)")
    if writable and col.readonly and not isinstance(values, _PinnedColumn):
        raise ValueError("buffer source array is read-only")
    return col


cdef _HierColumn _audit_keep(values, Py_ssize_t count, str message):
    cdef _HierColumn col = _hier_column(values, _h_byte)
    if col.rows != count:
        raise ValueError(message)
    if count:
        col.check(not isinstance(values, _PinnedColumn))
    return col


cdef object _audit_relations(HierMergeAudit audit, ImageRegion region, keep, int threads,
                             bint touching, query_rows, query_boxes, bint contexts, bint native):
    cdef const uint8_t* mask = NULL
    cdef AuditQueries queries
    cdef P8Column ids, boxes
    cdef _HierColumn kc, rc, bc
    cdef list hold = []
    if touching and region.unmerged:
        raise ValueError("relate_images: unmerged rings must be wound, with no touching test")
    if (query_rows is None) != (query_boxes is None):
        raise ValueError("relate_to: query_rows and query_boxes go together")
    if query_rows is not None:
        # A foreign box converter can change an earlier borrowed array's metadata.
        pending = (_hier_pending_word(query_rows) if _hier_may_call_python(query_boxes)
                   else _hier_column(query_rows, _h_int64))
        bc = _audit_boxes(query_boxes, False)
        if bc.count // 4 != _hier_rows_of(pending):
            raise ValueError("relate_to: one box per query")
        if isinstance(pending, _HierColumn):
            rc = pending
            if rc.ndim != 1:
                raise TypeError("expected a one-dimensional numeric column")
            ids.data, ids.size, ids.stride, ids.type = rc.native.data, rc.count, sizeof(int64_t), audit_i64
        else:
            ids = _p8_column(pending, hold)
        boxes.data, boxes.size, boxes.stride, boxes.type = bc.native.data, bc.count, sizeof(int64_t), audit_i64
        with nogil:
            queries.prepare(audit._impl[0], ids, boxes)
    elif keep is not None:
        kc = _audit_keep(keep, audit._impl.stats().rows, "relate_images: one keep value per row")
        if kc.count:
            mask = <const uint8_t*>kc.native.data
    cdef vector[uint8_t] raw
    cdef shared_ptr[P8Buffer] sorted_flags
    try:
        with nogil:
            raw = queries.relate(audit._impl[0], region._impl[0], mask, threads, touching, contexts)
    except (RuntimeError, IndexError) as exc:
        raise ValueError(str(exc)) from exc
    if query_rows is not None:
        with nogil:
            sorted_flags = queries.ordered(raw)
        return _p8_view(sorted_flags, native)
    if native:
        return pinned_column_v1(None, take_result(raw))
    return _geom_bytes(raw)
