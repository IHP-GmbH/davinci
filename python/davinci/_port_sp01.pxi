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
"""Admission and scalar inspection of array facade columns."""

from cpython.memoryview cimport PyMemoryView_GET_BUFFER


cdef tuple _box_fields = ("x_ll", "y_ll", "x_ur", "y_ur", "has")
cdef tuple _box_slots
cdef object _box_type, _box_namespace


def _box_columns(cls):
    global _box_type, _box_slots, _box_namespace
    _storage_columns(None, *cls.__slots__)(cls)
    _box_type = cls
    _box_namespace = cls.__dict__
    _box_slots = tuple(_box_namespace[name] for name in _box_fields)
    return cls


cdef class _ArrayBufferColumn(_RecordColumn):
    """A whole p8 allocation needs an array header only at its public boundary."""

    cdef object header(self):
        if self.exported is not None or self.original is None:
            return self.exported
        return self.original()

    cdef object export(self):
        if self.exported is None:
            self.col.private_header = False
            self.exported = self.header()
            if self.exported is None:
                self.exported = _p8_view(self.buffer)
                self.original = _storage_weakref.ref(self.exported)
                _store_views[id(self.exported)] = self
        return self.exported


cdef _ArrayBufferColumn _array_buffer(shared_ptr[P8Buffer] buffer):
    cdef _ArrayBufferColumn slot = _ArrayBufferColumn.__new__(_ArrayBufferColumn)
    slot.buffer = buffer
    bind_buffer(slot.col[0], buffer)
    return slot


cdef object _array_base(object value):
    """Follow the same public buffer ownership chain as native_column."""
    while True:
        if isinstance(value, memoryview):
            value = value.obj
        elif type(value).__module__ == "numpy" and getattr(value, "base", None) is not None:
            value = value.base
        else:
            return value


def _array_engine_owned(value):
    return type(_array_base(value)).__module__ in _engine_modules


cdef P8Column _array_header(object array, int kind, list keep) except *:
    cdef P8Column column
    column.type = kind
    storage = memoryview(array)
    cdef Py_buffer* buf = PyMemoryView_GET_BUFFER(storage)
    column.data = buf.buf
    column.size = buf.shape[0]
    column.stride = buf.strides[0]
    keep.append(storage)
    return column


cdef P8Column _array_argument(object value, list keep) except *:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype.name not in _P8_TYPES:
        raise TypeError("expected a one-dimensional numeric column")
    # The facade admits the physical bytes at the named native width.
    return _array_header(array, _P8_TYPES[array.dtype.name], keep)


cdef shared_ptr[P8Buffer] _array_copy(object value) except *:
    cdef list keep = []
    cdef P8Column column = _array_argument(value, keep)
    cdef P8Column rows
    with nogil:
        return p8_convert(column, column.type, rows, False)


def _array_public_column(value):
    if value is None or _array_engine_owned(value):
        return value
    return _p8_view(_array_copy(value))


cdef class _ArrayViewHeader:
    """Shape and dtype of an opaque user view over an existing native allocation."""


cdef class _ArrayViewColumn(_RecordColumn):
    cdef object header(self):
        if self.exported is not None:
            return self.exported
        current = self.original()
        return self.info if current is None else current

    cdef object export(self):
        if self.exported is None:
            self.exported = self.original()
            if self.exported is None:
                self.exported = np.asarray(self.info)
                if self.exported.dtype is not self.info.dtype:
                    self.exported = self.exported.view(self.info.dtype)
                self.original = _storage_weakref.ref(self.exported)
                _store_views[id(self.exported)] = self
        return self.exported


cdef _ArrayViewColumn _array_opaque_view(object value, object base):
    # These views bypass numeric conversion at the public constructor. Preserve
    # their exact shape and dtype, including dtypes without a buffer format.
    cdef _ArrayViewColumn slot = _ArrayViewColumn.__new__(_ArrayViewColumn)
    _pin_store_base(slot, base)
    cdef _ArrayViewHeader info = _ArrayViewHeader.__new__(_ArrayViewHeader)
    info.pin, info.owner = slot.handle, slot.owner
    info.shape, info.dtype = value.shape, value.dtype
    spec = {"version": 3, "shape": info.shape, "strides": value.strides,
            "typestr": info.dtype.str, "data": (value.ctypes.data, not value.flags.writeable)}
    info.__array_interface__ = spec
    slot.info = info
    slot.col.data = <const void*><uintptr_t>spec["data"][0]
    slot.col.writable = value.flags.writeable
    slot.col.width = value.itemsize
    slot.col.count = info.shape[0] if info.shape else 0
    slot.col.stride = value.strides[0] if info.shape else 0
    slot.original = _storage_weakref.ref(value)
    _store_views[id(value)] = slot
    return slot


cdef object _array_alias(object value, object base):
    cdef _PinnedColumn pin
    cdef _P8Owner owner
    cdef _RecordColumn slot
    if type(value) is not np.ndarray:
        return value
    slot = _store_views.get(id(value))
    if slot is not None and slot.original() is value:
        return slot
    if value.ndim != 1 or value.dtype.name not in _P8_TYPES or value.dtype.metadata is not None:
        return _array_opaque_view(value, base)
    if type(base) is _PinnedBuffer:
        pin = (<_PinnedBuffer>base).column_ref()
        if pin is not None and pin._exported is value:
            return pin
    if type(base) is _P8Owner:
        owner = base
        if (value.size == owner._shape and value.dtype == _array_dtypes[owner._buffer.get().type]
                and value.dtype.char.encode("ascii") == _p8_formats[owner._buffer.get().type]
                and value.flags.writeable and value.strides == (owner._stride,)
                and value.ctypes.data == <uintptr_t>owner._buffer.get().data()):
            slot = _array_buffer(owner._buffer)
            slot.original = _storage_weakref.ref(value)
            _store_views[id(value)] = slot
            return slot
    return _store_column(value, base)


cdef object _array_assigned(object value):
    base = _array_base(value)
    if type(base).__module__ in _engine_modules:
        return _array_alias(value, base)
    return value


cdef _PinnedColumn _facade_pin(_PinnedColumn pin):
    # Layer and table constructors published NumPy inputs through facade_column.
    # Keep that format at this boundary without copying the computed column.
    cdef _P3Column result
    if (pin._exported is not None or type(pin) not in (_FormattedColumn, _P3Column)
            or (<_FormattedColumn>pin).fmt == _pin_formats[<int>pin.span.kind()]):
        return pin
    if isinstance(pin, _P3Column):
        result = _p3_handle(pin.span)
        result._owner = pin._owner
        return result
    return pinned_column_v1(pin._owner, pin.span)


cdef object _array_admit(object value):
    cdef _PinnedColumn pin
    cdef _ArrayBufferColumn slot
    if isinstance(value, _PinnedColumn):
        pin = _facade_pin(value)
        pin._export_view = pin.span.view(pin.span.kind(), pin.span.width(), 0, pin.span.length())
        pin._admitted = True
        return pin
    if value is None:
        return None
    base = _array_base(value)
    if type(base).__module__ in _engine_modules:
        return _array_alias(value, base)
    slot = _array_buffer(_array_copy(value))
    slot.col.private_header = True
    return slot


def _bind_array(_StorageTable table, cls, tuple values, tuple groups):
    """Publish each assignment group after its argument conversions succeed."""
    cdef Py_ssize_t index, first = 0, end
    cdef tuple names = cls.__slots__
    cdef list admitted = []
    for count in groups:
        end = first + count
        for index in range(first, end):
            admitted.append(_array_admit(values[index]))
        for index in range(first, end):
            name = names[index]
            field = getattr(cls, name, None)
            if type(table) is cls and type(field) is _TableColumnSlot:
                (<_TableColumnSlot>field).replace(table, admitted[index])
            else:
                # User-defined setters see the public column.
                setattr(table, name, _store_export(admitted[index]))
        first = end


cdef object _array_raw(object table, str name):
    field = getattr(type(table), name, None)
    if type(field) is _TableColumnSlot and "_storage_column_count" in type(table).__dict__:
        return (<_TableColumnSlot>field).raw(table)
    return getattr(table, name)


def _array_dtype(table, name):
    value = _array_raw(table, name)
    header = _store_header(value)
    if header is not None:
        return header.dtype
    cdef int kind
    if isinstance(value, _RecordColumn):
        kind = stored_view((<_RecordColumn>value).col[0]).type
        if kind >= 0:
            return _array_dtypes[kind]
    if isinstance(value, _PinnedColumn):
        return _array_dtypes[_pin_buffer_types[<int>(<_PinnedColumn>value)._export_view.kind]]
    return _store_export(value).dtype


def _bind_edges(_StorageTable table, cls, tuple values, parse_field):
    cdef EdgeField fields[5]
    cdef Py_ssize_t i
    cdef _PinnedColumn pin
    cdef object first_rows = None
    for i in range(5):
        value = values[i]
        if type(value) is np.ndarray:
            if value.ndim != 1:
                raise ValueError(f"EdgeArray {cls.__slots__[i]} must be one-dimensional, got {value.shape}")
            rows = value.shape[0]
            dtype = value.dtype
            fields[i].type = I32 if dtype == _array_dtypes[I32] else I64 if dtype == _array_dtypes[I64] else -1
        elif isinstance(value, _PinnedColumn):
            pin = value
            rows = pin.span.length()
            fields[i].type = _pin_buffer_types[<int>pin.span.kind()]
        else:
            rows, name = parse_field(cls.__slots__[i], value)
            fields[i].type = I32 if name == "int32" else I64 if name == "int64" else -1
        if i == 0:
            first_rows = rows
        fields[i].same_rows = rows == first_rows
    cdef EdgeIssue issue = edge_schema(fields)
    if issue == EdgeIssue.Length:
        raise ValueError("EdgeArray columns must have equal lengths")
    if issue == EdgeIssue.PolygonId:
        raise TypeError("EdgeArray poly_id must be int64")
    if issue == EdgeIssue.Coordinates:
        raise TypeError("EdgeArray coordinates must share int32 or int64")
    table._native_edges = None
    _bind_array(table, cls, values, (1, 2, 2))


cdef P8Column _array_view(object raw, list keep) except *:
    cdef P8Column view
    cdef CheckedView* pin
    header = _store_header(raw)
    if header is None and isinstance(raw, _RecordColumn):
        keep.append(raw)
        return stored_view((<_RecordColumn>raw).col[0])
    if header is None and isinstance(raw, _PinnedColumn):
        keep.append(raw)
        pin = &(<_PinnedColumn>raw)._export_view
        view.data, view.size = pin.data, pin.length
        view.stride = pin.stride * <ptrdiff_t>pin.width
        view.type = _pin_buffer_types[<int>pin.kind]
        return view
    if header is None:
        header = raw
    if type(header) is np.ndarray and header.ndim == 1 and header.dtype.isnative:
        kind = _P8_TYPES.get(header.dtype.name)
        if kind is not None:
            return _array_header(header, kind, keep)
    view.type = -1
    return view


def _array_reduce(table, name, bint unique=False):
    cdef list keep = []
    raw = _array_raw(table, name)
    cdef P8Column view = _array_view(raw, keep)
    if view.type < 0:
        view = _array_argument(_store_export(raw), keep)
    cdef int64_t result
    with nogil:
        result = p8_reduce(view, unique)
    return result


cdef object _box_integer(const BoxScalar& value):
    if value.type == F64:
        return int(value.real)
    if value.type == U64:
        return value.positive
    return value.integer


cdef object _box_result(const BoxRow& result):
    if not result.present:
        return None
    return (_box_integer(result.corners[0]), _box_integer(result.corners[1]),
            _box_integer(result.corners[2]), _box_integer(result.corners[3]))


def _array_box_at(table, index):
    cdef P8Column columns[5]
    cdef BoxRow result
    cdef Py_ssize_t field
    cdef list keep
    cdef int64_t row
    if ((type(index) is int or (isinstance(index, np.integer) and type(index).__module__ == "numpy"
                               and index.dtype.kind in "iu"))
            and -0x8000000000000000 <= int(index) <= 0x7fffffffffffffff
            and type(table) is _box_type and isinstance(table, _StorageTable)):
        row = index
        for field in range(5):
            if _box_namespace.get(_box_fields[field]) is not _box_slots[field]:
                break
        else:
            if (<_StorageTable>table).native and bbox_at((<_StorageTable>table).native.get()[0], row, result):
                return _box_result(result)
            keep = []
            for field in range(5):
                try:
                    raw = (<_TableColumnSlot>_box_slots[field]).raw(table)
                except AttributeError:
                    raw = None
                columns[field] = _array_view(raw, keep)
            if bbox_at(columns, row, result):
                return _box_result(result)
    # Public advanced indices, foreign slot overrides and bounds errors use
    # the original object's indexing and scalar-conversion protocols in order.
    if not bool(table.has[index]):
        return None
    return (int(table.x_ll[index]), int(table.y_ll[index]),
            int(table.x_ur[index]), int(table.y_ur[index]))
