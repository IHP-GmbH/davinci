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
"""Admission and export of hierarchical command columns."""


cdef class _HierColumn:
    # A command holds this admission until its worker has finished reading.

    def __dealloc__(self):
        if self.acquired:
            PyBuffer_Release(&self.buffer)

    cdef void freeze_words(self) except *:
        if self.borrowed:
            with nogil:
                self.native.snapshot_words(self.count)
            if self.acquired:
                PyBuffer_Release(&self.buffer)
                self.acquired = False
            self.borrowed = False

    cdef void check(self, bint writable=False) except *:
        cdef Py_buffer checked
        cdef const int64_t[::1] count_words
        if self.changed_count_type is not None:
            count_words = self.changed_count_type
        if self.changed_strides is not None:
            PyObject_GetBuffer(self.changed_strides, &checked,
                               PyBUF_C_CONTIGUOUS | (PyBUF_WRITABLE if writable else 0))
            PyBuffer_Release(&checked)
        if writable and self.readonly:
            raise ValueError("buffer source array is read-only")
        if self.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {self.ndim})")

    cdef int64_t axis_zero(self) except? -1:
        if self.ndim == 0:
            raise IndexError("tuple index out of range")
        return self.rows

    cdef bint tiles(self, _HierColumn x, _HierColumn y) except *:
        cdef int64_t nx = x.axis_zero(), ny = y.axis_zero()
        with nogil:
            return self.native.tiles(self.count, nx, ny)


cdef object _hier_array(object value, _HierKind kind):
    # Preserve dtype-directed conversion of external array-likes, including
    # objects with their own __array__ / __index__ or comparison protocol.
    target = (np.uint8 if kind == _h_byte else np.float64 if kind == _h_real else np.int64)
    if kind in (_h_int64, _h_counts, _h_byte, _h_real) and type(value) is not np.ndarray:
        return np.ascontiguousarray(value, dtype=target)
    raw = np.asarray(value)
    if kind == _h_sizes and raw.dtype.kind not in "iu":
        return _tile_sizes(raw)
    if kind == _h_mirror:
        if raw.dtype.kind not in "biuf" or raw.itemsize > 8:
            return np.ascontiguousarray(raw != 0, dtype=np.uint8)
    elif kind == _h_real:
        if not raw.dtype.isnative or (raw.dtype.kind not in "biu" and raw.dtype not in (np.float32, np.float64)):
            return np.ascontiguousarray(raw, dtype=target)
    elif kind in (_h_int64, _h_counts, _h_byte) and raw.dtype.kind not in "biu" and raw.dtype != np.float64:
        return np.ascontiguousarray(raw, dtype=target)
    return np.ascontiguousarray(raw) if raw.ndim != 1 else raw


cdef _HierColumn _hier_column(object value, _HierKind kind=_h_exact):
    cdef _HierColumn out = _HierColumn.__new__(_HierColumn)
    cdef _PinnedColumn token
    cdef StreamColumn source
    cdef size_t width
    cdef cppbool exceptional
    cdef bint snapshot = kind in (_h_sizes, _h_counts)
    if isinstance(value, _PinnedColumn):
        token = value
        out.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        dtype = _stream_dtypes[<int>out.pin.kind]
        out.rows = out.count = out.pin.length
        out.ndim = 1
        source.data = <const unsigned char*>out.pin.data
        source.stride = out.pin.stride * <ptrdiff_t>out.pin.width
        contiguous = out.count < 2 or out.pin.stride == 1
        readonly = not out.pin.writable
        if kind == _h_sizes and out.count and dtype.kind not in "iu":
            raise TypeError("ring sizes must hold integers")
    else:
        raw = _hier_array(value, kind)
        dtype = raw.dtype
        out.ndim = raw.ndim
        out.rows = raw.shape[0]
        out.count = raw.size
        contiguous = raw.flags.c_contiguous
        readonly = not raw.flags.writeable
        if kind != _h_exact or dtype in (np.int32, np.int64):
            PyObject_GetBuffer(raw, &out.buffer, PyBUF_STRIDES)
            out.acquired = True
            source.data = <const unsigned char*>out.buffer.buf
            source.stride = out.buffer.strides[0] if raw.ndim == 1 else raw.itemsize
    out.dtype = (dtype if kind == _h_exact else np.dtype(np.uint8) if kind in (_h_byte, _h_mirror)
                 else np.dtype(np.float64) if kind == _h_real else np.dtype(np.int64))
    out.readonly = readonly and contiguous and dtype == out.dtype and kind != _h_mirror
    if kind == _h_exact and dtype not in (np.int32, np.int64):
        return out
    source.count = out.count
    source.width = dtype.itemsize
    source.is_unsigned = dtype.kind in "bu"
    source.swapped = not dtype.isnative
    cdef bint floating = dtype.kind == "f", byte_source = dtype == np.uint8
    if dtype.kind == "b" and kind not in (_h_byte, _h_mirror):
        with nogil:
            out.native.boolean_numbers(source, kind == _h_real)
    elif kind == _h_real:
        with nogil:
            out.native.reals(source, floating)
    elif kind == _h_mirror or (kind == _h_byte and dtype.kind == "b"):
        with nogil:
            out.native.bytes(source, True, floating, False)
    elif floating:
        with nogil:
            exceptional = out.native.float_integers(source, kind == _h_byte)
        if exceptional:
            # NumPy supplies platform-specific invalid-cast values and honors
            # the caller's warning and floating-point error settings. A native
            # input uses its already admitted view for this transient export.
            if not out.acquired:
                token = pinned_column_v1(None, token.span)
                token._export_view = out.pin
                token._admitted = True
                raw = token.export()
            converted = np.ascontiguousarray(raw, dtype=out.dtype)
            return _hier_column(converted, kind)
    elif kind == _h_byte:
        with nogil:
            out.native.bytes(source, False, False, byte_source)
    else:
        width = out.dtype.itemsize
        with nogil:
            out.native.integers(source, width, snapshot)
    out.borrowed = out.count and out.native.data == source.data
    if out.acquired and not out.borrowed:
        PyBuffer_Release(&out.buffer)
        out.acquired = False
    return out


cdef _HierColumn _hier_vector(object value, _HierKind kind):
    cdef _HierColumn column = _hier_column(value, kind)
    column.check()
    return column


cdef int64_t _hier_len(object value) except? -1:
    if isinstance(value, _PinnedColumn):
        return (<_PinnedColumn>value).span.length()
    return len(value)


cdef object _hier_export32(vector[int32_t]& values):
    arr = np.empty(values.size(), np.int32)
    cdef int32_t[::1] dest = arr
    if values.size():
        with nogil:
            memcpy(&dest[0], values.data(), values.size() * sizeof(int32_t))
    return arr


cdef tuple _hier_xy(HCoordinates& out, bint narrow):
    if narrow:
        return _hier_export32(out.x32), _hier_export32(out.y32)
    return _take64(out.x64), _take64(out.y64)


cdef bint _hier_may_call_python(object value):
    return (not isinstance(value, _PinnedColumn)
            and (type(value) is not np.ndarray or value.dtype.kind not in "biu"))


cdef object _hier_pending_coordinate(object value):
    if isinstance(value, _PinnedColumn):
        return _hier_column(value)
    return np.ascontiguousarray(value)


cdef _HierColumn _hier_finish_coordinate(object value, bint align):
    if isinstance(value, _HierColumn):
        return <_HierColumn>value
    cdef _HierColumn col = _hier_column(value)
    # A later converter can retype or reshape an earlier contiguous ndarray.
    # Its current metadata governs dtype and buffer admission.
    col.ndim = value.ndim
    if not value.flags.c_contiguous and (value.flags.aligned or not align):
        col.changed_strides = value
    return col


cdef tuple _hier_ring_operands(object x, object y, object sizes, object frame, bint corners):
    cdef _HierKind counts = _h_counts if corners else _h_sizes
    cdef _HierColumn xs, ys, ss, fs
    if (_hier_may_call_python(y) or _hier_may_call_python(sizes)
            or (corners and _hier_may_call_python(frame))):
        x = _hier_pending_coordinate(x)
        y = _hier_pending_coordinate(y)
        if corners and _hier_may_call_python(frame) and not isinstance(sizes, _PinnedColumn):
            # A frame converter sees the original count array only when the
            # preceding contiguous int64 conversion could borrow it.
            sizes = np.ascontiguousarray(sizes, dtype=np.int64)
            fs = _hier_column(frame, _h_int64)
            ss = _hier_column(sizes, counts)
            ss.ndim = sizes.ndim
            if sizes.dtype != np.int64:
                ss.changed_count_type = sizes
            if not sizes.flags.c_contiguous:
                ss.changed_strides = sizes
        else:
            ss = _hier_column(sizes, counts)
            fs = _hier_column(frame, _h_int64) if corners else None
        xs = _hier_finish_coordinate(x, True)
        ys = _hier_finish_coordinate(y, True)
    else:
        xs = _hier_column(x)
        ys = _hier_column(y)
        ss = _hier_column(sizes, counts)
        fs = _hier_column(frame, _h_int64) if corners else None
    return xs, ys, ss, fs


cdef tuple _hier_endpoints(object x1, object y1, object x2, object y2):
    if _hier_may_call_python(y1) or _hier_may_call_python(x2) or _hier_may_call_python(y2):
        x1 = _hier_pending_coordinate(x1)
        y1 = _hier_pending_coordinate(y1)
        x2 = _hier_pending_coordinate(x2)
        y2 = _hier_pending_coordinate(y2)
        return (_hier_finish_coordinate(x1, False), _hier_finish_coordinate(y1, False),
                _hier_finish_coordinate(x2, False), _hier_finish_coordinate(y2, False))
    return _hier_column(x1), _hier_column(y1), _hier_column(x2), _hier_column(y2)


cdef tuple _resolve_command(dict plan, dict rows, first, second, lattice, int threads, int owned_width,
                            bint export=False, bytes coord_format=None):
    cdef list keep = []
    cdef int64_t d64 = 0
    cdef uint8_t d8 = 0
    cdef CResolvePlan64 p
    p.n_cells = int(plan["n_cells"])
    p.top = int(plan["top"])
    p.level = _i64_ptr(plan["level"], keep, &d64)
    p.e_parent = _i64_ptr(plan["e_parent"], keep, &d64)
    p.e_child = _i64_ptr(plan["e_child"], keep, &d64)
    p.n_edges = _hier_len(plan["e_parent"])
    p.vq = _u8_ptr(plan["vq"], keep, &d8)
    p.vm = _u8_ptr(plan["vm"], keep, &d8)
    p.n_single = _hier_len(plan["s_parent"])
    p.s_parent = _i64_ptr(plan["s_parent"], keep, &d64)
    p.s_ref_cell = _i64_ptr(plan["s_ref_cell"], keep, &d64)
    p.s_ref_ct = _i64_ptr(plan["s_ref_ct"], keep, &d64)
    p.s_dx = _i64_ptr(plan["s_dx"], keep, &d64)
    p.s_dy = _i64_ptr(plan["s_dy"], keep, &d64)
    p.n_array = _hier_len(plan["a_parent"])
    p.a_parent = _i64_ptr(plan["a_parent"], keep, &d64)
    p.a_ref_cell = _i64_ptr(plan["a_ref_cell"], keep, &d64)
    p.a_ref_ct = _i64_ptr(plan["a_ref_ct"], keep, &d64)
    p.a_x = _i64_ptr(plan["a_x"], keep, &d64)
    p.a_y = _i64_ptr(plan["a_y"], keep, &d64)
    p.a_cols = _i64_ptr(plan["a_cols"], keep, &d64)
    p.a_rows = _i64_ptr(plan["a_rows"], keep, &d64)
    p.a_csx = _i64_ptr(plan["a_csx"], keep, &d64)
    p.a_csy = _i64_ptr(plan["a_csy"], keep, &d64)
    p.a_rsx = _i64_ptr(plan["a_rsx"], keep, &d64)
    p.a_rsy = _i64_ptr(plan["a_rsy"], keep, &d64)
    cdef CResolveRows64 r
    r.n = _hier_len(rows["sizes"])
    r.x = _i64_ptr(rows["x"], keep, &d64)
    r.y = _i64_ptr(rows["y"], keep, &d64)
    r.sizes = _i64_ptr(rows["sizes"], keep, &d64)
    r.starts = _i64_ptr(rows["starts"], keep, &d64)
    r.cell = _i64_ptr(rows["cell"], keep, &d64)
    cdef _HierColumn lat = _hier_column(lattice, _h_int64)
    cdef int64_t n_pairs = _hier_len(first)
    if _hier_len(second) != n_pairs:
        raise ValueError("resolve_rows: first and second differ in length")
    cdef const int64_t* pf = _i64_ptr(first, keep, &d64)
    cdef const int64_t* ps = _i64_ptr(second, keep, &d64)
    if lat.readonly:
        raise ValueError("buffer source array is read-only")
    cdef const int64_t* pl = lat.native.words()
    cdef int64_t n_lat = lat.count // 3
    cdef CResolveAnswer64 out
    with nogil:
        c_resolve_rows64(p, r, pf, ps, n_pairs, pl, n_lat, threads, out)
    if owned_width:
        return _p2_resolved_inputs(out, owned_width == 4, export, coord_format)
    return (_take64(out.x), _take64(out.y), _take64(out.sizes),
            _take64(out.frame), _take64(out.pid))


cdef _HierColumn _hier_tops(object values):
    if not isinstance(values, _PinnedColumn) and not (type(values) is np.ndarray and values.ndim == 1):
        raw = np.asarray(values, dtype=np.int64)
        if raw.ndim == 0:
            raise TypeError("iteration over a 0-d array")
        if raw.ndim > 1 and raw.shape[0]:
            # int(array) has a version-specific scalar-conversion error for a
            # non-scalar row. The input rows all have the same trailing shape.
            int(raw[0])
        values = raw.reshape(-1)
    return _hier_column(values, _h_int64)


cdef object _hier_pending_word(object value):
    # Keep an aliased int64 array visible to later argument converters. A
    # conversion that already had to copy has its own fixed representation.
    if isinstance(value, _PinnedColumn) or (
            type(value) is np.ndarray and value.dtype.kind in "biu" and
            (value.dtype != np.int64 or not value.flags.c_contiguous)):
        return _hier_column(value, _h_int64)
    return np.ascontiguousarray(value, dtype=np.int64)


cdef _HierColumn _hier_finish_word(object pending):
    cdef _HierColumn column
    cdef int64_t[::1] checked
    if isinstance(pending, _HierColumn):
        column = pending
        column.check(True)
        return column
    if (pending.dtype != np.int64 or pending.ndim != 1 or
            not pending.flags.c_contiguous or not pending.flags.writeable):
        checked = pending
    return _hier_column(pending, _h_int64)


cdef int64_t _hier_rows_of(object pending) except? -1:
    if isinstance(pending, _HierColumn):
        return (<_HierColumn>pending).rows
    return pending.shape[0]


cdef CRowsView _hier_ring_view(xs, ys, ring_sizes, list keep) except *:
    # A size converter can edit either earlier coordinate array. Its dtype
    # check precedes the converter and its buffer check follows the converter.
    if _hier_may_call_python(ys) or _hier_may_call_python(ring_sizes):
        x = _hier_pending_coordinate(xs)
        y = _hier_pending_coordinate(ys)
    else:
        x = _hier_column(xs)
        y = _hier_column(ys)
    xdtype = (<_HierColumn>x).dtype if isinstance(x, _HierColumn) else x.dtype
    ydtype = (<_HierColumn>y).dtype if isinstance(y, _HierColumn) else y.dtype
    if xdtype != ydtype or xdtype not in (np.int32, np.int64):
        raise TypeError("hier rows: x and y must be both int32 or both int64")
    cdef _HierColumn sizes = _hier_column(ring_sizes, _h_counts)
    cdef _HierColumn xv = _hier_finish_coordinate(x, True), yv = _hier_finish_coordinate(y, True)
    if not sizes.tiles(xv, yv):
        raise ValueError("hier rows: the vertex counts do not match x and y")
    sizes.check(True)
    cdef bint wide = xv.dtype == np.int64
    expected = np.int64 if wide else np.int32
    cdef int32_t[::1] checked32
    cdef int64_t[::1] checked64
    if xv.rows and xv.dtype == yv.dtype and xv.dtype in (np.int32, np.int64):
        xv.check(True)
        yv.check(True)
    elif xv.rows:
        for col, arg in ((xv, x), (yv, y)):  # loop-ok: two coordinate arguments
            (<_HierColumn>col).check(True)
            if (<_HierColumn>col).dtype != expected:
                if isinstance(arg, _HierColumn):
                    raise TypeError("hier rows: x and y must be both int32 or both int64")
                if wide:
                    checked64 = arg
                else:
                    checked32 = arg
    keep.extend((xv, yv, sizes))
    return h_ring_view(xv.native, yv.native, wide, sizes.native, sizes.rows, xv.rows)


cdef CHierarchyView _hier_placement_fields(dict hier, list keep) except *:
    cdef list columns = []
    cdef _HierColumn col, tops
    cdef const int64_t* fields[16]
    cdef int64_t expected, cells, count, length, singles, arrays
    cdef int i, ndim
    for i, name in enumerate(_hier_fields):  # loop-ok: fixed placement fields
        field = _hier_pending_word(hier[name])
        columns.append(field)
        if isinstance(field, _HierColumn):
            col = field
            ndim, length, count = col.ndim, col.rows, col.count
        else:
            ndim, length, count = field.ndim, field.shape[0], field.size
        expected = _hier_rows_of(columns[0 if i < 5 else 5])
        if ndim != 1 or length != expected:
            table = "s_parent" if i < 5 else "a_parent"
            raise ValueError(f"hier placements: {name} has {count} values, {table} {expected}")
    cells = int(hier["cell_count"])
    tops = _hier_tops(hier["tops"])
    singles = _hier_rows_of(columns[0])
    arrays = _hier_rows_of(columns[5])
    for i in range(16):  # loop-ok: fixed placement fields
        col = _hier_finish_word(columns[i])
        expected = singles if i < 5 else arrays
        if col.rows < expected:
            table = "s_parent" if i < 5 else "a_parent"
            raise ValueError(f"hier placements: {_hier_fields[i]} has {col.rows} values, {table} {expected}")
        fields[i] = col.native.words() if col.rows else NULL
        keep.append(col)
    with nogil:
        return h_hierarchy_view(cells, tops.native, tops.count, fields, singles, arrays)
