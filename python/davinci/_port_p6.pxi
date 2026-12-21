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
# 1.3.0 port area p6: bindings of src/kernel/port/p6/ (empty until the area adds them).


def port_p6_density(Region source, boundary, size, step, origin, count,
                    lo, hi, bint ignore=False, bint inverse=False, int bits=64,
                    other=None, overlap=None, *, bint _properties=False):
    """Scan a native region; return the windows and measurement columns."""
    cdef CP6DensityOptions o
    o.sw, o.sh = size
    o.px, o.py = step
    o.origin = origin is not None
    if o.origin:
        o.ox, o.oy = origin
    o.count = count is not None
    if o.count:
        o.nx, o.ny = count
    o.lo = b'' if lo is None else str(lo).encode()
    o.hi = b'' if hi is None else str(hi).encode()
    o.ignore, o.inverse, o.bits = ignore, inverse, bits
    cdef CPolygonSet* b = NULL
    if boundary is not None:
        b = (<Region>boundary)._impl.get()
    cdef CPolygonSet* a = NULL
    cdef CPolygonSet* s = NULL
    if other is not None:
        a = (<Region>other)._impl.get()
    if overlap is not None:
        s = (<Region>overlap)._impl.get()
    cdef CP6DensityResult result
    with nogil:
        result = p6_density(source._impl.get()[0], b, o, a, s)
    windows = Region.wrap(move(result.windows), source.layer_key)
    if _properties:
        props = P2Props(result.numerator.size())
        _p6_area_property(props, "density_num2", result.numerator)
        _p6_area_property(props, "density_den2", result.denominator)
        return windows, props
    return windows, _copy64(result.numerator), _copy64(result.denominator)


cdef void _p6_area_property(P2Props props, str name, vector[int64_t]& areas) except *:
    cdef P8Column column = _p8_indices(areas.data(), areas.size())
    cdef vector[double] numbers
    cdef vector[string] text
    cdef vector[uint8_t] present
    numbers.resize(areas.size())
    with nogil:
        import_numbers(column, numbers)
    props._replace_column(name, numbers, text, present, False)
    stream_release64(areas)


def port_p6_stats(bint reset=False):
    """Native scan counts, for route verification: [scans, rectilinear copies]."""
    return list(p6_stats(reset))


def port_p6_routed_stats(bint reset=False):
    """Window scans through an installed math router: [routed, device, declined]."""
    return list(p6_routed_stats(reset))


def port_p6_fill(Region source, exclude, box, grown, rs, cs, origin,
                 bint multi=False, bint left=False, int bits=64, remainder_rows=None, initial_box=None):
    """Compute all fill placements and the optional remainder in C++."""
    cdef CP6FillOptions o
    o.x0, o.y0, o.x1, o.y1 = box
    o.mx, o.my = o.x0 - grown[0], o.y0 - grown[1]
    o.rx, o.ry = rs
    o.cx, o.cy = cs
    o.fixed = origin is not None
    if o.fixed:
        o.ox, o.oy = origin
    o.multi, o.left, o.bits = multi, left, bits
    o.initial_box = initial_box is not None
    if o.initial_box:
        o.bx0, o.by0, o.bx1, o.by1 = initial_box
    cdef CPolygonSet* e = NULL
    if exclude is not None:
        e = (<Region>exclude)._impl.get()
    cdef CPolygonSet* rows = NULL
    if remainder_rows is not None:
        rows = (<Region>remainder_rows)._impl.get()
    cdef CP6FillResult result
    with nogil:
        result = p6_fill(source._impl.get()[0], e, o, rows)
    remaining = Region.wrap(move(result.remaining), source.layer_key) if left else None
    return Region.wrap(move(result.placed), source.layer_key), remaining


def port_p6_fill_stats(bint reset=False):
    """Native fill counts, for route verification."""
    return list(p6_fill_stats(reset))


def port_p6_fixed3(numerator, denominator):
    """Format one exact scalar with three decimal places."""
    cdef string n = str(numerator).encode(), d = str(denominator).encode()
    cdef string out
    with nogil:
        out = p6_fixed3(n, d)
    return out.decode()


def port_p6_boxes(arrays, *, bint _native=False):
    """Reduce report polygon bounds in a compiled column pass."""
    cdef list keep = []
    cdef bint plain = (type(arrays) is tuple and len(arrays) == 5 and
                       all(_p4_plain_geometry(value) for value in arrays[1:]))
    cdef CP4Coord r = _p4_geometry_column(arrays[1], keep, plain), v = _p4_geometry_column(arrays[2], keep, plain)
    cdef CP4Coord x = _p4_geometry_column(arrays[3], keep, plain), y = _p4_geometry_column(arrays[4], keep, plain)
    cdef int64_t count = max(0, len(arrays[1]) - 1)
    cdef vector[int64_t] out
    with nogil:
        out = p6_boxes(r, v, x, y, count)
    cdef vector[TypedSpan] fields
    if _native:
        fields = take_box_columns(out)
        return tuple(_p3_handle(field, numpy_dtype=True) for field in fields)
    rows = _p2_pin64(out).export().reshape(4, count)
    return rows[0], rows[1], rows[2], rows[3]


cdef const double* _p6_double_ptr(object column, list keep, double* dummy) except NULL:
    cdef _HierColumn arg = _hier_vector(column, _h_real)
    keep.append(arg)
    return <const double*>arg.native.data if arg.count else dummy


def _port_p6_note_columns(props):
    """Snapshot each property before admitting the writer's boxes and units."""
    names = ("density_num2", "density_den2", "density_lo_ppm", "density_hi_ppm", "density_mode")
    if (type(props) is not P2Props and type(props) is not NumericProps) or not _p8_string_keys(props):
        return tuple([props.column(name) for name in names])
    cdef NumericProps store = props
    cdef Py_ssize_t slot
    cdef vector[double] numbers
    columns = []
    for name in names:
        slot = store._slot(name)
        if slot >= 0 and not store._store.textual(slot) and store._store.numbers[slot].size() == <size_t>store.size:
            numbers.resize(store.size)
            store._store.export_numbers(slot, numbers.data(), numbers.size())
            columns.append(pinned_column_v1(None, take_result(numbers)))
        else:
            columns.append(props.column(name))
    return tuple(columns)


def port_p6_local_notes(columns, boxes, int64_t dbu):
    """Format all local marker notes as the public Unicode grid."""
    return _p6_density_lines(columns, boxes, dbu, False)


def _port_p6_packed_notes(columns, boxes, int64_t dbu, *, bint _native=False):
    """Pack the density formatter's eight UTF-8 lines per item directly."""
    return _p6_density_lines(columns, boxes, dbu, True, _native)


cdef object _p6_density_lines(object columns, object boxes, int64_t dbu, bint packed, bint native=False):
    cdef list keep = []
    cdef double d = 0
    cdef int64_t i = 0
    cdef const double* num = _p6_double_ptr(columns[0], keep, &d)
    cdef const double* den = _p6_double_ptr(columns[1], keep, &d)
    cdef const double* lo = _p6_double_ptr(columns[2], keep, &d)
    cdef const double* hi = _p6_double_ptr(columns[3], keep, &d)
    cdef const double* mode = _p6_double_ptr(columns[4], keep, &d)
    cdef const int64_t* x1 = _i64_ptr(boxes[0], keep, &i)
    cdef const int64_t* y1 = _i64_ptr(boxes[1], keep, &i)
    cdef const int64_t* x2 = _i64_ptr(boxes[2], keep, &i)
    cdef const int64_t* y2 = _i64_ptr(boxes[3], keep, &i)
    cdef int64_t count = len(columns[0])
    if any(len(c) != count for c in (*columns, *boxes)):
        raise ValueError("density note columns have different lengths")
    if count > 1 and any((<_HierColumn>arg).count < count for arg in keep):
        raise ValueError("density note columns have different lengths")
    cdef vector[string] out
    cdef P8Column counts, empty
    cdef int64_t width = 8
    cdef vector[shared_ptr[P8Buffer]] answer
    with nogil:
        out = p6_local_notes(num, den, lo, hi, mode, x1, y1, x2, y2, count, dbu)
        if packed:
            counts.data = &width
            counts.size = count
            counts.stride = 0
            counts.type = 4
            answer = p8_pack(out, counts, empty, False)
    if packed:
        if native:
            return tuple(_p3_handle(buffer_span(field)) for field in answer)
        return _p8_views(answer)
    cdef size_t chars = note_width(out)
    grid = np.empty(out.size(), dtype=f"U{chars}").reshape(count, 8)
    cdef uint32_t[::1] words = grid.view(np.uint32).reshape(-1)
    if <size_t>words.shape[0] // chars != out.size():
        raise ValueError("density note grid has the wrong size")
    if out.size():
        with nogil:
            write_note_grid(out, chars, &words[0])
    return grid


def port_p6_global_notes(bbox, double chip, double layer, double ratio,
                         double limit, bint minimum):
    """Format one global density marker's scalar values."""
    cdef double x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3]
    cdef vector[string] out
    with nogil:
        out = p6_global_notes(x1, y1, x2, y2, chip, layer, ratio, limit, minimum)
    return [s.decode() for s in out]
