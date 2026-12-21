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
# What the other modules of davinci._kernel cimport from davinci._kernel_p5 (generated from its sources' declarations).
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


cdef class _P5Input:
    cdef GraphInput column
    cdef CheckedView pin
    cdef Py_buffer buffer
    cdef bint acquired


cdef class _P5AntennaTable:
    cdef vector[P5ValueColumn] columns
    cdef list masks


cdef class PortP5CellGraph:
    cdef shared_ptr[P5SparseGraph] _graph
    cdef int64_t _nodes


cdef class _P5WrittenColumn:
    cdef P5Value value


cdef class _P5Buffer:
    cdef object _owner
    cdef void* _data
    cdef Py_ssize_t _shape, _stride
    cdef bytes _format


cdef class PortP5Column:
    cdef _PinnedColumn _token
    cdef object _alias
    cdef object _header(self)
    cdef object _argument(self)


cdef class _P5ColumnTable:
    cdef vector[TypedSpan] spans
    cdef list entries
    cdef bint custom_export
    cdef void append(self, value) except *
    cdef object handle(self, entry)
    cdef object export(self, entry)


cdef class PortP5Columns:
    cdef _P5ColumnTable _table


cdef class PortP5Geometry:
    cdef P5NetGeometry _data
    @staticmethod
    cdef PortP5Geometry wrap(P5NetGeometry value)


cdef class PortP5TextColumn:
    cdef vector[string] _data
    @staticmethod
    cdef PortP5TextColumn wrap(vector[string] values)


cdef _P5Input _p5_array(values, str name=*, bint endpoint=*)
cdef P5View _p5_column(values, list hold) except *
cdef P5View _p5_of(vector[int64_t]& values)
cdef vector[int64_t] _p5_copy(values) except *
cdef object _p5_result(const TypedSpan& span, bint retain)
cdef object _p5_take(vector[int64_t]& values, bint retain=*)
cdef object _p5_take_as(vector[int64_t]& values, dtype, bint retain=*)
cdef object _p5_take_mask(vector[int64_t]& values, bint retain)
cdef object _p5_take_flags(vector[uint8_t]& flags, bint retain=*)
cdef P5Fraction _p5_fraction(value)
cdef P5Operand _p5_operand(spec)
cdef vector[P5Diode] _p5_diodes(specs)
cdef vector[P5ValueColumn] _p5_antenna_columns(ratio, gate, metal, diodes, int64_t dbu, selected) except *
cdef P5View _p5_graph_endpoint(object value, list hold, CheckedView* pin) except *
cdef void _p5_expr(node, P5Expr& out) except *
cdef void _p5_real_pin(_PinnedColumn token, CheckedView& pin, P8Column& source) except *
cdef P5Value _p5_value(value)
cdef object _p5_value_array(const P5Value& value)
cdef vector[string] _p5_names(values) except *
cdef vector[P5NameRule] _p5_name_rules(rules, bint implicit)
cdef object _p5_frame_reals(vector[double]& values, bint native)
cdef object _p5_map_result(P5InteractionMap& out, object width, bint native)
cdef P5Words _p5_words(const int64_t[::1] values) noexcept nogil
cdef bint _p5_within(const int64_t[::1] values, int64_t low, int64_t high)
cdef void _p5_check_net_sizes(const int64_t[::1] sizes, int64_t vertices) except *
cdef bint _p5_int_key(key)
cdef bint _p5_pair_keys(pairs, vector[int64_t]& keys) except *
cdef bint _p5_stack_array(object value, object dtype)
cdef void _p5_concat_input(vector[P8Column]& views, list hold, object column) except *
cdef object _p5_buffer_view(object owner, const void* data, size_t count, Py_ssize_t itemsize, bytes fmt)
cdef object _p5_column_argument(value)
cdef _PinnedColumn _p5_alias_array(arr)
cdef _PinnedColumn _p5_copy_array(arr)
cdef _PinnedColumn _p5_retain_pin(_PinnedColumn token)
cdef tuple _p5_retain_input(values)
cdef object _p5_table_entries(_P5ColumnTable table)
cdef vector[double] _p5_doubles(values) except *
cdef CResolvePlan64 _p5_lift_plan(dict plan, list keep, int64_t* dummy)
