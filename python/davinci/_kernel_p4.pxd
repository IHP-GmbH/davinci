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
# What the other modules of davinci._kernel cimport from davinci._kernel_p4 (generated from its sources' declarations).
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


cdef class _StreamInput:
    cdef object raw, dtype
    cdef _PinnedColumn token
    cdef CheckedView pin
    cdef Py_buffer buffer
    cdef bint acquired, retyped
    cdef StreamColumn column
    cdef object export(self, dtype)
    cdef void empty_cast(self, dtype) except *
    cdef void bind_array(self) except *
    cdef void cast_coordinate(self, dtype) except *
    cdef void consumer_view(self, bint spans, bint narrow, bint writable) except *
    cdef bint readonly_i64(self)


cdef class _RingInputs:
    cdef _StreamInput xi, yi, si
    cdef StreamBuffer x, y, sizes
    cdef size_t vertices, rings
    cdef bint narrow


cdef class _PairColumn:
    cdef _StreamInput source
    cdef StreamBuffer words
    cdef Py_ssize_t ndim, rows
    cdef object borrowed


cdef class NumericProps:
    cdef CPropertyStore _store
    cdef dict _foreign
    cdef readonly Py_ssize_t size
    cdef bint _publishing
    cdef object _items(self)
    cdef Py_ssize_t _slot(self, name) except? -1
    cdef size_t _required_slot(self, name) except *
    cdef bint _text_key(self, name) except *
    cdef size_t _claim(self, name) except *
    cdef void _replace_column(self, name, vector[double]& numbers, vector[string]& texts, vector[uint8_t]& valid, bint textual) except *
    cdef size_t _allocate_slot(self, name, bint textual) except *
    cdef void _take(self, NumericProps source)
    cdef NumericProps _gather(self, P8Column rows, bint exact)
    cdef NumericProps _join_groups(self, const int64_t* groups, size_t count, Py_ssize_t n_group)


cdef class PairRows:
    cdef CP4PairPayload _coords
    cdef readonly Py_ssize_t size
    cdef readonly object dtype


cdef class _P4NarrowRing:
    cdef vector[int32_t] values


cdef class _P4Words:
    cdef vector[int64_t] words
    cdef vector[int32_t] narrow
    cdef bint is_narrow, exported
    cdef CP4Coord view(self) noexcept


cdef class _P4Placement:
    cdef _P4Words cells, copies, mirrors
    cdef vector[double] angles, magnifications
    cdef list pins
    cdef P4ProjectionPlan plan
    cdef void load(self, dict plan) except *


cdef class _P4EdgeColumns:
    cdef vector[shared_ptr[P8Buffer]] buffers
    cdef readonly Py_ssize_t size
    cdef readonly object dtype


cdef class _P4EdgeRows:
    cdef vector[int64_t] words


cdef class _P4Raw:
    cdef vector[uint8_t] data
    cdef readonly object dtype
    cdef readonly Py_ssize_t size


cdef class _P4RingInputs:
    cdef _P4Words x, y, sizes, owners


cdef StridedColumn _stream_column(Py_buffer* buf) noexcept nogil
cdef Result _stream_column_range(object column, Field field)
cdef Result _stream_range(object xs, object ys)
cdef SizeColumn _stream_sizes(Py_buffer* buf) noexcept nogil
cdef void _stream_exact_sizes(object sizes, int64_t n) except *
cdef bint _stream_tiles(object sizes, int64_t nx, int64_t ny) except *
cdef object _stream_mirrors(object mirrors)
cdef _StreamInput _stream_input(str name, object value, bint integers=*, bint defer=*)
cdef void _ring_dimensions(_RingInputs cols, bint spans) except *
cdef _RingInputs _ring_inputs(x, y, sizes, bint keep_width, bint spans, bint early_sizes)
cdef void _range_error(Result bounds) except *
cdef void _ring_size_error(Result result, size_t n) except *
cdef void _ring_range(_RingInputs cols) except *
cdef _RingInputs _admit_stream(x, y, sizes, bint keep_width, bint spans, bint writable, bint early_sizes=*)
cdef tuple _export_checked_stream(x, y, sizes, keep_width)
cdef _PairColumn _pair_column(value)
cdef object _property_names(NumericProps store)
cdef NumericProps _import_properties(props, size, numeric_only)
cdef object _property_array(NumericProps store, name)
cdef object _property_export(NumericProps store, int mode)
cdef void _put_property(NumericProps store, name, values, present) except *
cdef bint _plain_property_store(NumericProps store)
cdef NumericProps _concatenate_properties(NumericProps left, NumericProps right)
cdef bint _property_key_calls_python(object key) except *
cdef NumericProps _reduce_properties(NumericProps store, const int64_t* groups, size_t count, Py_ssize_t n_group, bint borrowed=*)
cdef PairRows _p4_adopt_pairs(CP4PairColumns& columns, vector[uint8_t]& flags, bint wide)
cdef object _geom_bytes(const vector[uint8_t]& values)
cdef vector[shared_ptr[P8Buffer]] _geom_queries(rows, boxes, own) except *
cdef CP4Options _p4_options(object plan)
cdef CP4Coord _p4_coord(object values) except *
cdef object _p4_raw_coord(vector[int64_t]& values, object dtype)
cdef CP4Column _p4_vm_value(object value)
cdef bint _p4_owned_property(object props, object key, CP4Column& value, bint facade) except *
cdef object _p4_vm_output(const CP4Column& value, bint scalar=*)
cdef int _p4_vm_input(CP4Program& program, object name, object value) except -1
cdef int _p4_vm_node(CP4Program& program, object node, object ctx, set local_names) except -1
cdef bint _p4_plain_geometry(value)
cdef CP4Coord _p4_geometry_column(value, list keep, bint borrow=*) except *
cdef object _p4_take_buffer(object column, const vector[int64_t]& rows)
cdef object _p4_take_property(object column, const vector[int64_t]& rows)
cdef _P4Words _p4_input(values, bint compact=*)
cdef object _p4_export_words(const vector[int64_t]& words)
cdef object _p4_output(vector[int64_t]& words, bint owned)
cdef void _p4_bind_field(P4ProjectionFields& fields, size_t i, object values, list pins) except *
cdef P4ProjectionPlan _p4_projection_plan(dict plan, list pins) except *
cdef object _p4_edge_output(vector[int64_t]& rows, bint owned)
cdef _P4Words _p4_net_input(object values)
cdef _P4Words _p4_owners(object columns)
cdef object _p4_gather_net(object values, const vector[int64_t]& rows, bint owned)
cdef _P4RingInputs _p4_ring_inputs(object columns)
cdef bint _p4_plain_ring_input(object column)
cdef object _p4_filtered_properties(object properties, const vector[int64_t]& rows, bint owned)
