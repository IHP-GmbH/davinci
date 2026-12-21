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
"""Read-column admission and ownership at the selection interface."""


cdef class _P3Input:
    pass


cdef inline object _p3_argument(value):
    if isinstance(value, _RecordColumn):
        return (<_RecordColumn>value).read_array()
    return value


cdef _P3Input _p3_input(value, bint coerce=False, bint snapshot=False):
    """Keep a pin or external buffer alive for one native operation."""
    cdef _P3Input out = _P3Input()
    cdef _PinnedColumn token
    cdef vector[int64_t] external
    cdef const int64_t[::1] checked
    value = _p3_argument(value)
    if isinstance(value, _PinnedColumn):
        token = value
        out.pin = token.span.view(token.span.kind(), token.span.width(), 0, token.span.length())
        if out.data.bind_numeric(out.pin, coerce, snapshot):
            return out
        value = token.export()
    if type(value) is range and value.start == 0 and value.step == 1:
        out.data.sequence(len(value))
        return out
    if (type(value) is np.ndarray and value.ndim == 1 and value.dtype.kind in "iu"
            and (coerce or value.dtype.name != "uint64")):
        out.source = _stream_input("column", value)
        # Vector conversions take a snapshot. ascontiguousarray borrowed only
        # a contiguous int64 input; retain that ordering for foreign callbacks.
        snapshot = snapshot or not coerce or value.dtype != np.int64 or not value.flags.c_contiguous
        out.data.bind(out.source.column, snapshot)
        if snapshot:
            out.source = None
    elif coerce:
        raw = np.ascontiguousarray(value, dtype=np.int64)
        checked = raw
        out.source = _stream_input("column", raw)
        out.data.bind(out.source.column, snapshot)
        if snapshot:
            out.source = None
    else:
        # The external iterable's integer conversion protocol determines its
        # exceptions and the first element that fails, including uint64 overflow.
        external = value
        out.data.bind(external)
    return out


cdef object _p3_dtype(ColumnKind kind):
    if kind == ColumnKind.UInt64:
        return np.dtype(np.uint64)
    return _stream_dtypes[<int>kind]


cdef object _p3_original_dtype(value):
    if isinstance(value, _PinnedColumn):
        return np.dtype(_column_format(value))
    return np.asarray(_p3_argument(value)).dtype


# An equivalent long-long target can reuse a gather's int64 temporary.
cdef object _gather_longlong = np.empty(0, np.int64).astype("q", copy=False).dtype


cdef inline object _gather_dtype(dtype):
    return _gather_longlong if dtype.char == "q" else dtype


cdef class _P3Inputs:
    pass


cdef _P3Inputs _p3_inputs(values):
    cdef _P3Inputs out = _P3Inputs()
    cdef _P3Input column
    out.held = []
    for value in values:  # loop-ok: one handle per input column
        column = _p3_input(value)
        out.held.append(column)
        out.views.push_back(column.data.rows)
    return out


cdef object _p3_result(vector[int64_t]& values, bint owned, bint matrix=False):
    if owned:
        return _p3_handle(p3_take_column(values), numpy_dtype=True)
    result = _take64(values)
    return result.reshape(-1, 4) if matrix else result


cdef object _p3_mask(vector[uint8_t]& values, bint owned):
    if owned:
        return _p3_handle(p3_take_flags(values))
    return _copy8(values).view(bool)


cdef class _P3Column(_FormattedColumn):
    """A native command result, also readable by existing buffer consumers."""

    @property
    def size(self):
        return self.count

    @property
    def ndim(self):
        return 1

    @property
    def shape(self):
        return (self.count,)

    @property
    def dtype(self):
        return np.dtype(self.fmt)

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        cdef Py_ssize_t row
        if type(key) is int and self.span.kind() == ColumnKind.Int64 and -self.count <= key < self.count:
            row = key
            if row < 0:
                row += self.count
            _admit_export(self)
            return np.int64((<const int64_t*>self._export_view.data)[row])
        return np.asarray(self)[key]

    def tolist(self):
        return np.asarray(self).tolist()

    def __getbuffer__(self, Py_buffer* out, int flags):
        _admit_export(self)
        out.buf = <void*>self._export_view.data if self.count else <void*>&self.empty
        out.obj = self
        out.len = self.count * self.step
        out.readonly = 0
        out.itemsize = self.step
        out.format = self.fmt
        out.ndim = 1
        out.shape = &self.count
        out.strides = &self.step
        out.suboffsets = NULL
        out.internal = NULL


cdef _P3Column _p3_handle(const TypedSpan& span, bint numpy_dtype=False, bytes fmt=None):
    cdef _P3Column out = _P3Column.__new__(_P3Column)
    out.span = span
    out.count, out.step = span.length(), span.width()
    out.fmt = fmt if fmt is not None else (_numpy_formats if numpy_dtype else _pin_formats)[<int>span.kind()]
    return out


cdef _P3Column _p3_buffer(_PinnedColumn pin):
    cdef _P3Column result = _p3_handle(pin.span, False, _column_format(pin))
    result._owner = pin._owner
    return result


cdef _PinnedColumn p3_projection_buffer_v1(size_t size, cppbool wide):
    return _p3_handle(projection_buffer(size, wide), numpy_dtype=True)


def _p3_marker_pairs(_P3Column first not None, _P3Column second not None, bint wide):
    """Transpose both edge tables into the packed pair owner at the run's width."""
    cdef _P3Input a = _p3_input(first), b = _p3_input(second)
    cdef CP4PairColumns packed
    cdef vector[uint8_t] flags
    with nogil:
        marker_pairs(a.data.rows, b.data.rows, wide, packed, flags)
    return _p4_adopt_pairs(packed, flags, wide)


def _p3_variant_constant(size_t size, int64_t value):
    """Fill the placed polygon variant column in its uint32 storage width."""
    return _p3_handle(variant_constant(size, value))


def _p3_select_index(_P3Column rows not None, int64_t size):
    """Check a native int64 selection and retain its existing allocation."""
    cdef _P3Input col = _p3_input(rows)
    validate_select_index(col.data.rows, size)
    return rows
