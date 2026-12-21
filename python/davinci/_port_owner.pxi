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
"""Pinned native columns shared with the layout reader."""

from cpython.buffer cimport PyBUF_ANY_CONTIGUOUS, PyBUF_C_CONTIGUOUS, PyBUF_F_CONTIGUOUS, PyBUF_STRIDES
from libc.stdint cimport uintptr_t
import weakref as _column_weakref


cdef _PinnedColumn pinned_column_v1(object owner, const TypedSpan& span):
    cdef _PinnedColumn handle = _PinnedColumn.__new__(_PinnedColumn)
    handle._owner = owner
    handle.span = span
    return handle


cdef void _admit_export(_PinnedColumn column) except *:
    if not column._admitted:
        column._export_view = column.span.view(column.span.kind(), column.span.width(),
                                               0, column.span.length())
        column._admitted = True


cdef class _PinnedColumn:
    """Pin a native column and its producer's lifetime handle."""

    def __dealloc__(self):
        # Release the native pin before LayerMemory returns freed pages.
        self.span = TypedSpan()
        self._export_view = CheckedView()
        self._refresh = None
        self._exported = None

    def export(self):
        """Return the writable array at the public column boundary."""
        cdef _PinnedBuffer buffer
        if self._exported is not None:
            return self._exported
        _admit_export(self)
        if not self._export_view.length and self._export_view.writable:
            self._exported = _p8_view(p8_sequence(
                0, _pin_buffer_types[<int>self._export_view.kind], 0, False), False, _column_format(self))
            return self._exported
        buffer = _PinnedBuffer.__new__(_PinnedBuffer)
        buffer.column_ref = _column_weakref.ref(self)
        buffer.owner = self._owner
        buffer.admitted = self._export_view
        buffer.length = self._export_view.length
        buffer.stride = self._export_view.stride * self._export_view.width
        buffer.format = _column_format(self)
        self._exported = np.asarray(buffer)
        return self._exported

    def __len__(self):
        return self.span.length()

    def _view(self, str kind, int64_t width, int64_t start, int64_t count):
        """Inspect a checked slice; the address belongs to this handle."""
        cdef ColumnKind expected = <ColumnKind><int>_column_kinds[kind]
        cdef CheckedView result
        with nogil:
            result = self.span.view(expected, <size_t>width, start, count)
        return <uintptr_t>result.data, result.length, result.stride, bool(result.writable)

    def _vertex_count(self):
        """Sum a read layer's contiguous ring-size column in its native width."""
        cdef CheckedView sizes
        cdef const uint32_t* data
        cdef uint64_t total = 0
        with nogil:
            sizes = self.span.view(ColumnKind.UInt32, sizeof(uint32_t), 0, self.span.length())
            if sizes.length > 1 and sizes.stride != 1:
                raise ValueError("Buffer not C contiguous.")
            if sizes.length:
                data = <const uint32_t*>sizes.data
                total = _sum_sizes(data, data + sizes.length, <uint64_t>0)
        return total


cdef class _FormattedColumn(_PinnedColumn):
    pass


cdef _FormattedColumn _formatted_column(object owner, const TypedSpan& span, bytes fmt):
    cdef _FormattedColumn result = _FormattedColumn.__new__(_FormattedColumn)
    result._owner = owner
    result.span = span
    result.fmt = fmt
    return result


cdef _PinnedColumn numpy_column_v1(object owner, const TypedSpan& span):
    """Pin a result whose public array uses NumPy's fixed-width dtype spelling."""
    return _formatted_column(owner, span, _numpy_formats[<int>span.kind()])

cdef class _PinnedBuffer:

    def __dealloc__(self):
        self.admitted = CheckedView()

    def __getbuffer__(self, Py_buffer* out, int flags):
        cdef CheckedView* view = &self.admitted
        if self.length > 1 and view.stride != 1:
            if ((flags & PyBUF_STRIDES) != PyBUF_STRIDES or
                    (flags & PyBUF_C_CONTIGUOUS) == PyBUF_C_CONTIGUOUS or
                    (flags & PyBUF_F_CONTIGUOUS) == PyBUF_F_CONTIGUOUS or
                    (flags & PyBUF_ANY_CONTIGUOUS) == PyBUF_ANY_CONTIGUOUS):
                raise BufferError("column is not contiguous")
        if not view.writable and flags & PyBUF_WRITABLE:
            raise BufferError("column is read-only")
        out.buf = <void*>view.data if view.data != NULL else <void*>&self.empty
        out.obj = self
        out.len = self.length * view.width
        out.readonly = not view.writable
        out.itemsize = view.width
        out.format = self.format
        out.ndim = 1
        out.shape = &self.length
        out.strides = &self.stride
        out.suboffsets = NULL
        out.internal = NULL


cdef class _CoordinateOverride:
    # A caller's temporary replacement of an original narrow store column.
    # Promotion still rebinds that store slot to the database's wide buffer.
    pass


def _slot_argument(value):
    """Use a public slot's live array metadata once its owner has exported it."""
    if isinstance(value, _PinnedColumn) and (<_PinnedColumn>value)._exported is not None:
        return (<_PinnedColumn>value)._exported
    return value


cdef class ReadColumnSlot:
    """An array-valued attribute backed by the read's native column handle."""

    def __init__(self, str slot, bint follow_width=False, type keep_type=None):
        self.slot = slot
        self.follow_width = follow_width
        self.keep_type = keep_type

    cdef object raw(self, object instance):
        return object.__getattribute__(instance, self.slot)

    cdef void replace(self, object instance, object value) except *:
        setattr(instance, self.slot, value)

    cdef object current(self, object instance):
        cdef _PinnedColumn source
        value = self.raw(instance)
        if type(value) is _CoordinateOverride:
            source = (<_CoordinateOverride>value).source
            current = source._refresh(source)
            if current is source:
                value = (<_CoordinateOverride>value).value
            else:
                self.replace(instance, current)
                value = current
        elif self.follow_width and isinstance(value, _PinnedColumn):
            if (<_PinnedColumn>value)._refresh is not None and instance.is_original:
                current = (<_PinnedColumn>value)._refresh(value)
                if current is not value:
                    self.replace(instance, current)
                    value = current
        return value

    def __get__(self, instance, owner):
        if instance is None:
            return self
        value = self.current(instance)
        if self.keep_type is not None and isinstance(value, self.keep_type):
            return value
        return _store_export(value)

    def __set__(self, instance, value):
        # A slot copied from another public attribute can carry the complete
        # exported view. Preserve a slice, cast, or caller replacement as-is.
        if type(value) is np.ndarray and type(value.base) is memoryview:
            exporter = value.base.obj
            if type(exporter) is _PinnedBuffer:
                column = (<_PinnedBuffer>exporter).column_ref()
                if column is not None and (<_PinnedColumn>column)._exported is value:
                    value = column
        if isinstance(value, _PinnedColumn):
            _admit_export(<_PinnedColumn>value)
        cdef _CoordinateOverride override
        if self.follow_width:
            try:
                previous = self.raw(instance)
            except AttributeError:
                previous = None
            if type(previous) is _CoordinateOverride:
                previous = (<_CoordinateOverride>previous).source
            if (isinstance(previous, _PinnedColumn) and previous is not value
                    and (<_PinnedColumn>previous)._refresh is not None and instance.is_original
                    and (<_PinnedColumn>previous)._refresh(previous) is previous):
                override = _CoordinateOverride.__new__(_CoordinateOverride)
                override.source, override.value = previous, value
                value = override
        self.replace(instance, value)
