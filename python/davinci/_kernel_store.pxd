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
# What the other modules of davinci._kernel cimport from davinci._kernel_store (generated from its sources' declarations).
from cpython.buffer cimport PyBUF_WRITABLE
from cpython.ref cimport PyObject, Py_XDECREF, Py_XINCREF
from cython cimport view
from cython.operator cimport dereference as deref
from libc.stdint cimport int8_t, int32_t, int64_t, uint8_t, uint32_t, uint64_t
from libc.stdlib cimport free
from libc.string cimport memcpy
from libcpp cimport bool as cppbool
from libcpp.memory cimport shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move, pair
from libcpp.vector cimport vector
from cpython.buffer cimport PyBUF_FORMAT, PyBUF_ND, PyBUF_STRIDES, PyObject_CheckBuffer
from cython cimport boundscheck
from libc.stdint cimport uintptr_t
from cpython.buffer cimport PyBUF_ANY_CONTIGUOUS, PyBUF_C_CONTIGUOUS, PyBUF_F_CONTIGUOUS, PyBUF_STRIDES
from cpython.buffer cimport PyBUF_SIMPLE, PyBUF_STRIDES, PyObject_GetBuffer, PyBuffer_Release
from libc.stddef cimport ptrdiff_t
from cpython.pyport cimport PY_SSIZE_T_MAX
from libc.math cimport NAN
from libc.math cimport isnan
from libcpp.string cimport string as p2_string
from libcpp.algorithm cimport fill as p2_fill_numbers
from cython.operator cimport preincrement
from libcpp.map cimport map
from libcpp.utility cimport pair
from libc.stdint cimport INT64_MAX
from libcpp.map cimport map as cppmap
from libcpp.algorithm cimport count as _p5_count
from cpython.long cimport PyLong_AsLongLongAndOverflow
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from cpython.ref cimport Py_INCREF
from libc.math cimport isfinite
cimport cython
from cpython.version cimport PY_VERSION_HEX
from libcpp.string_view cimport string_view
from libcpp.memory cimport make_shared
from cpython.object cimport PyObject_Call
from cpython.object cimport PyObject, PyObject_IsTrue, PyObject_RichCompareBool, Py_EQ
from cpython.memoryview cimport PyMemoryView_GET_BUFFER
from libcpp.set cimport set as cpp_set
from libcpp.unordered_map cimport unordered_map as cpp_umap
from libcpp.unordered_set cimport unordered_set as cpp_uset
from cpython.sequence cimport PySequence_Fast_ITEMS
from cpython.method cimport PyMethod_Check
from cpython.number cimport PyIndex_Check
from libc.limits cimport INT_MAX, INT_MIN
from cpython.ref cimport Py_REFCNT
from davinci._kernel_extern cimport *
from davinci._kernel cimport (CheckedView, ColumnKind, OwnerToken, PlacementSnapshot, ReadColumnSlot, TextColumn, TypedSpan, _CoordinateOverride, _FormattedColumn, _PinnedBuffer, _PinnedColumn, _admit_export, _formatted_column, numpy_column_v1, pinned_column_v1)
from davinci._kernel_p3 cimport *
from davinci._kernel_p5 cimport *


cdef class _RecordBuffer:
    cdef shared_ptr[StoreColumn] handle
    cdef StoreColumn* col
    cdef readonly object owner
    cdef object column_ref
    cdef bytes fmt
    cdef Py_ssize_t length, step
    cdef char empty


cdef class _RecordColumn:
    cdef shared_ptr[StoreColumn] handle
    cdef StoreColumn* col
    cdef object owner, original, exported
    cdef object __weakref__
    cdef object header(self)
    cdef object read_array(self)
    cdef object export(self)


cdef class _StorageTable:
    cdef shared_ptr[StoredTable] native
    cdef object primary
    cdef void prepare(self, size_t count) except *


cdef class _TableColumnSlot(ReadColumnSlot):
    cdef object member
    cdef size_t index, count
    cdef bint primary, array_facade
    cdef object raw(self, object instance)
    cdef void replace(self, object instance, object value) except *


cdef class _StorageIdentity:
    cdef object _kind
    cdef dict exceptions
    cdef StoreIdentity local_identity
    cdef StoreIdentity* identity
    cdef void exceptional(self, str name, object value, bint required) except *
    cdef void set_number(self, size_t slot, str name, object value) except *
    cdef object number(self, size_t slot, str name)
    cdef void identify(self, object ident, object layer, object datatype, object kind) except *


cdef class _StoredLayerPayload(_StorageIdentity):
    cdef shared_ptr[StoredPayload] handle
    cdef StoredPayload* payload
    cdef object _x, _y, _sizes, _offsets, _variants
    cdef object _polygon_table, _edge_table, _pair_table, _text_table
    cdef object bind_stream(self, Stream field, object value)
    cdef object bind_table(self, TableKind kind, object value)


cdef class _ReservedLayerPayload(_StorageIdentity):
    cdef public object _store
    cdef Reservation reservation


cdef class _StorePins:
    cdef dict objects
    cdef object __weakref__


cdef class _StoreLink:
    cdef object pool_ref


cdef class _RegistrySymbol:
    cdef object name, __weakref__
    cdef int64_t index


cdef class _LayerRegistry:
    cdef shared_ptr[NativeLayerStore] _state
    cdef _StorePins _pins
    cdef object _pool_ref
    cdef object _extra_ids
    cdef uint64_t _serial
    cdef bint _foreign_kinds, _initialized
    cdef void initialize(self) except *
    cdef StorageHandle keep(self, object exported) except *
    cdef _RegistrySymbol extra_id(self, object name, bint create)
    cdef object spelling(self, const string& coords, object kind, int64_t key_hash, bint create)
    cdef shared_ptr[Description] describe(self, tuple values) except *
    cdef void change(self, object integer, int64_t step) except *
    cdef void release_slot(self, object layer, str slot) except *


cdef class _ArrayBufferColumn(_RecordColumn):
    cdef shared_ptr[P8Buffer] buffer
    cdef object header(self)
    cdef object export(self)


cdef class _ArrayViewHeader:
    cdef shared_ptr[StoreColumn] pin
    cdef object owner
    cdef readonly object shape, dtype, __array_interface__


cdef class _ArrayViewColumn(_RecordColumn):
    cdef _ArrayViewHeader info
    cdef object header(self)
    cdef object export(self)


cdef class _SelectedLabelSource:
    cdef Sp03TextTable view
    cdef _PinnedLabels pin
    cdef object base, index
    cdef bint admit(self) except -1


cdef class _LayoutRead:
    cdef unique_ptr[LayoutRead] state
    cdef TypedSpan selected
    cdef PortP5CellGraph graph
    cdef object candidates(self, path, core)
    cdef tuple choose(self, _PinnedColumn ids)


cdef void _pin_store_base(_RecordColumn result, object base) except *
cdef object _store_column(object value, object source=*)
cdef object _store_export(object value)
cdef object _store_header(object value)
cdef shared_ptr[StoreColumn] _storage_handle(object column)
cdef tuple _slot_reduction(object instance, tuple native_fields=*, dict public_slots=*)
cdef shared_ptr[StoredPayload] _storage_payload(_StoredLayerPayload record) except *
cdef void _release_store_link(void* pointer) noexcept
cdef object _store_exported(const StorageHandle& handle)
cdef object _store_record(const StorageHandle& handle)
cdef int _store_truth(const StorageHandle& handle) except -1
cdef string _store_coordinates(object layer, object datatype)
cdef int64_t _issued_index(object value) except? -1
cdef list _storage_table_registry()
cdef _ArrayBufferColumn _array_buffer(shared_ptr[P8Buffer] buffer)
cdef object _array_base(object value)
cdef P8Column _array_header(object array, int kind, list keep) except *
cdef P8Column _array_argument(object value, list keep) except *
cdef shared_ptr[P8Buffer] _array_copy(object value) except *
cdef _ArrayViewColumn _array_opaque_view(object value, object base)
cdef object _array_alias(object value, object base)
cdef object _array_assigned(object value)
cdef _PinnedColumn _facade_pin(_PinnedColumn pin)
cdef object _array_admit(object value)
cdef object _array_raw(object table, str name)
cdef P8Column _array_view(object raw, list keep) except *
cdef object _box_integer(const BoxScalar& value)
cdef object _box_result(const BoxRow& result)
cdef object _lift_work_column(raw, int target, bint native)
cdef P8Column _text_view(raw, list held) except *
cdef object _text_gather(table, name, index)
cdef object _label_take_field(table, name, rows, bint native)
cdef object _sp04_snapshot(value)
cdef object _sp04_wide(_P3Column column)
cdef void _sp04_grow(Sp04Boxes& boxes, x, y, int64_t left, int64_t bottom, int64_t right, int64_t top) except *
cdef void _sp04_sides(Sp04Boxes& boxes) except *
cdef object _gather_read_field(object value, _PinnedColumn rows)
