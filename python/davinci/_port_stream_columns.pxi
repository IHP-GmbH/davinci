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
"""Admit external integer arrays and pinned engine columns into ring commands."""


cdef class _StreamInput:
    def __dealloc__(self):
        cdef CheckedView empty
        self.pin = empty
        if self.acquired:
            PyBuffer_Release(&self.buffer)

    @property
    def __array_interface__(self):
        # An explicit array export pins native storage through this base object.
        cdef const void* data = self.column.data if self.column.count else <const void*>&self.buffer
        return {"version": 3, "shape": (self.column.count,), "typestr": self.dtype.str,
                "strides": (self.column.stride,), "data": (<uintptr_t>data, not self.column.writable)}

    cdef object export(self, dtype):
        cdef size_t width = 4 if dtype == np.int32 else 8
        if self.raw is not None and self.raw.ndim != 1:
            return np.ascontiguousarray(self.raw, dtype=dtype)
        if self.dtype.kind not in "iu" or (
                self.dtype == dtype and (self.column.count < 2 or self.column.stride == <ptrdiff_t>width)):
            return np.ascontiguousarray(self.raw if self.raw is not None else self, dtype=dtype)
        out = np.empty(self.column.count, dtype=dtype)
        cdef Py_buffer target
        PyObject_GetBuffer(out, &target, PyBUF_WRITABLE)
        try:
            with nogil:
                self.column.copy_to(width, target.buf)
        finally:
            PyBuffer_Release(&target)
        return out

    cdef void empty_cast(self, dtype) except *:
        # NumPy still issues dtype-specific errors and warnings for empty records and complex arrays.
        if not self.column.count and self.raw is not None and self.dtype.kind not in "iu":
            np.ascontiguousarray(self.raw, dtype=dtype)

    cdef void bind_array(self) except *:
        if self.raw is None:
            return
        self.dtype = self.raw.dtype
        if self.raw.size and self.dtype.kind not in "iu":
            # The integer check preceded another argument's external converter.
            self.retyped = True
            self.column.count = self.raw.size
            return
        # An external argument converter may have reshaped an earlier array.
        # The coordinate window covers every value, while length uses axis zero.
        storage = self.raw if self.raw.ndim == 1 else self.raw.ravel(order="K")
        PyObject_GetBuffer(storage, &self.buffer, PyBUF_STRIDES)
        self.acquired = True
        self.column.data = <const unsigned char*>self.buffer.buf
        self.column.count = self.buffer.shape[0]
        self.column.stride = self.buffer.strides[0]
        self.column.writable = not self.buffer.readonly
        self.column.width = self.dtype.itemsize
        self.column.is_unsigned = self.dtype.kind == "u"
        self.column.swapped = not self.dtype.isnative

    cdef void cast_coordinate(self, dtype) except *:
        if self.retyped:
            self.raw = np.ascontiguousarray(self.raw, dtype=dtype)
            self.retyped = False
            self.bind_array()
        else:
            self.empty_cast(dtype)

    cdef void consumer_view(self, bint spans, bint narrow, bint writable) except *:
        cdef int64_t[::1] write64
        cdef const int32_t[::1] read32
        cdef const int64_t[::1] read64
        if self.raw is not None and self.raw.ndim != 1:
            if not spans:
                write64 = np.ascontiguousarray(self.raw, dtype=np.int64)
            elif narrow:
                read32 = np.ascontiguousarray(self.raw, dtype=np.int32)
            else:
                read64 = np.ascontiguousarray(self.raw, dtype=np.int64)
        elif writable and self.readonly_i64():
            raise ValueError("buffer source array is read-only")

    cdef bint readonly_i64(self):
        return (not self.column.writable and self.dtype == np.int64 and
                (self.column.count < 2 or self.column.stride == sizeof(int64_t)))


cdef _StreamInput _stream_input(str name, object value, bint integers=True, bint defer=False):
    cdef _StreamInput out = _StreamInput.__new__(_StreamInput)
    cdef _PinnedColumn token
    if isinstance(value, _PinnedColumn):
        token = value
        out.token = token
        out.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        out.dtype = _stream_dtypes[<int>out.pin.kind]
        out.column.data = <const unsigned char*>out.pin.data
        out.column.count = out.pin.length
        out.column.stride = out.pin.stride * <ptrdiff_t>out.pin.width
        out.column.writable = out.pin.writable
        if integers and out.column.count and out.dtype.kind not in "iu":
            raise TypeError(f"ring stream: {name} must hold integers, not {out.dtype}")
        out.column.width = out.pin.width
        out.column.is_unsigned = out.dtype.kind == "u"
    else:
        out.raw = _integers(name, value, 1)
        if not defer:
            out.bind_array()
    return out


cdef class _RingInputs:
    pass
    # Each native address remains owned or pinned until the command returns.


cdef void _ring_dimensions(_RingInputs cols, bint spans) except *:
    cdef _StreamInput x = cols.xi, y = cols.yi
    xs = x.column.count if x.raw is None else x.raw.size
    ys = y.column.count if y.raw is None else y.raw.size
    if x.raw is not None:
        x.dtype = x.raw.dtype
    if y.raw is not None:
        y.dtype = y.raw.dtype
    mismatch = xs and ys and x.dtype != y.dtype
    if mismatch and not spans:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    cdef int64_t nx = x.column.count if x.raw is None else x.raw.shape[0]
    cdef int64_t ny = y.column.count if y.raw is None else y.raw.shape[0]
    if nx != ny:
        raise ValueError(f"ring stream: x and y have {nx} and {ny} vertices")
    if mismatch:
        raise TypeError(f"ring stream: x and y share one width, not {cols.xi.dtype} and {cols.yi.dtype}")
    cols.vertices = nx
    cols.rings = cols.si.column.count


cdef _RingInputs _ring_inputs(x, y, sizes, bint keep_width, bint spans, bint early_sizes):
    cdef _RingInputs cols = _RingInputs.__new__(_RingInputs)
    cols.xi = _stream_input("x", x, True, True)
    cols.yi = _stream_input("y", y, True, True)
    cols.si = _stream_input("sizes", sizes)
    if early_sizes:
        cols.si.empty_cast(np.int64)
    _ring_dimensions(cols, spans)
    cols.xi.bind_array()
    cols.yi.bind_array()
    cols.narrow = keep_width and cols.xi.dtype == np.int32 and (spans or cols.yi.dtype == np.int32)
    return cols


cdef void _range_error(Result bounds) except *:
    if bounds.failure == Failure.coordinate:
        name = "x" if bounds.field == Field.x else "y"
        raise ValueError(f"ring stream: a {name} coordinate beyond +-2**60, the geometry core's range")


cdef void _ring_size_error(Result result, size_t n) except *:
    if result.failure == Failure.negative_size:
        raise ValueError("ring stream: a ring size is negative")
    if result.failure == Failure.large_size:
        raise ValueError(f"ring stream: a ring of {result.low} vertices, the columns hold {n}")
    if result.failure == Failure.total:
        total = (int(result.high) << 64) + int(result.low)
        raise ValueError(f"ring stream: sizes add up to {total} vertices, the columns hold {n}")


cdef void _ring_range(_RingInputs cols) except *:
    cdef Result bounds
    cdef _StreamInput source
    cdef Field field
    if cols.xi.retyped or cols.yi.retyped:
        for source, name in ((cols.xi, "x"), (cols.yi, "y")):  # loop-ok: two arguments
            field = Field.x if name == "x" else Field.y
            if source.retyped:
                # A user converter replaced an already-admitted dtype. Its
                # extrema have NumPy's scalar conversion and error semantics.
                if (int(source.raw.min()) < -_COORDINATE_LIMIT or
                        int(source.raw.max()) > _COORDINATE_LIMIT):
                    raise ValueError(f"ring stream: a {name} coordinate beyond +-2**60, the geometry core's range")
            else:
                with nogil:
                    bounds = source.column.range(field)
                _range_error(bounds)
        return
    with nogil:
        bounds = cols.xi.column.range(Field.x)
        if bounds.failure == Failure.none:
            bounds = cols.yi.column.range(Field.y)
    _range_error(bounds)


cdef _RingInputs _admit_stream(x, y, sizes, bint keep_width, bint spans,
                               bint writable, bint early_sizes=False):
    cdef _RingInputs cols = _ring_inputs(x, y, sizes, keep_width, spans, early_sizes)
    cdef size_t width = 4 if cols.narrow else 8
    dtype = np.int32 if cols.narrow else np.int64
    if spans:
        cols.xi.cast_coordinate(dtype)
        cols.yi.cast_coordinate(dtype)
    else:
        _ring_range(cols)
    if not early_sizes:
        cols.si.empty_cast(np.int64)
    cdef Result totals
    with nogil:
        cols.sizes.assign(cols.si.column, 8)
        if not spans:
            totals = cols.sizes.sizes(cols.rings, cols.vertices)
    if not spans:
        _ring_size_error(totals, cols.vertices)
        cols.xi.cast_coordinate(dtype)
        cols.yi.cast_coordinate(dtype)
    cols.xi.consumer_view(spans, cols.narrow, writable)
    cols.yi.consumer_view(spans, cols.narrow, writable)
    if writable and cols.si.readonly_i64():
        raise ValueError("buffer source array is read-only")
    with nogil:
        cols.x.assign(cols.xi.column, width)
        cols.y.assign(cols.yi.column, width)
    return cols


cdef tuple _export_checked_stream(x, y, sizes, keep_width):
    cdef _RingInputs cols = _ring_inputs(x, y, sizes, False, False, False)
    _ring_range(cols)
    ss = cols.si.export(np.int64)
    _stream_exact_sizes(ss, cols.vertices)
    if type(keep_width) is not bool:
        # Truth conversion may run user code that changes an external array
        # after validation. Read its dtype and shape again for the export.
        narrow = bool(keep_width)
        xs, ys = cols.xi.raw, cols.yi.raw
        xd = cols.xi.dtype if xs is None else xs.dtype
        yd = cols.yi.dtype if ys is None else ys.dtype
        dtype = np.int32 if narrow and xd == np.int32 and yd == np.int32 else np.int64
        return (cols.xi.export(dtype) if xs is None else np.ascontiguousarray(xs, dtype=dtype),
                cols.yi.export(dtype) if ys is None else np.ascontiguousarray(ys, dtype=dtype), ss)
    dtype = np.int32 if keep_width and cols.xi.dtype == np.int32 and cols.yi.dtype == np.int32 else np.int64
    return cols.xi.export(dtype), cols.yi.export(dtype), ss


cdef class _PairColumn:
    pass


cdef _PairColumn _pair_column(value):
    cdef _PairColumn col = _PairColumn.__new__(_PairColumn)
    if isinstance(value, _PinnedColumn):
        col.source = _stream_input("coordinate", value, False)
        col.ndim = 1
        col.rows = col.source.column.count
        if col.rows and col.source.dtype.kind == "f":
            raise TypeError("coordinates must hold integers")
    else:
        if not isinstance(value, (np.ndarray, np.generic)) and hasattr(type(value), "__array__"):
            raw = np.ascontiguousarray(value, dtype=np.int64)
        else:
            raw = np.asarray(value)
        if raw.size and raw.dtype.kind == "f":
            raise TypeError("coordinates must hold integers")
        if raw.dtype.kind not in "iu":
            # A sequence's original elements supply the int64 conversion.
            raw = np.ascontiguousarray(value, dtype=np.int64)
        if raw.ndim == 0:
            raw = raw.reshape(1)
        col.ndim = raw.ndim
        col.rows = raw.shape[0]
        # A later column conversion may fail before an earlier shape is refused.
        if raw.ndim == 1 and raw.dtype == np.int64 and raw.flags.c_contiguous:
            col.borrowed = raw
            return col
        col.source = _stream_input("coordinate", raw if raw.ndim == 1 else raw.ravel(order="K"))
    # Widen each column before the next external conversion can mutate it.
    with nogil:
        col.words.assign(col.source.column, 8)
    return col
