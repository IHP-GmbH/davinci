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
# What the other modules of davinci._kernel cimport from davinci._kernel_p8 (generated from its sources' declarations).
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
from davinci._kernel_p4 cimport *


cdef class _P8Admission:
    cdef CheckedView pin
    cdef _PinnedColumn token
    cdef bint acquired
    cdef Py_buffer external
    cdef shared_ptr[P8Buffer] normalized


cdef class _P8Owner:
    cdef shared_ptr[P8Buffer] _buffer
    cdef Py_ssize_t _shape
    cdef Py_ssize_t _stride
    cdef bytes _format


cdef class _P8FormatRecord:
    cdef P8FormatMeasurements measured
    cdef int64_t items


cdef P8Column _p8_column(object value, list keep) except *
cdef object _p8_view(const shared_ptr[P8Buffer]& value, bint native=*, bytes fmt=*)
cdef tuple _p8_views(const vector[shared_ptr[P8Buffer]]& values, bint native=*)
cdef bint _p8_string_keys(NumericProps store)
cdef bint _p8_direct_notes(object props, object rows)
cdef vector[vector[string]] _p8_note_rows(object per_item) except *
cdef tuple _p8_pack_rows(vector[vector[string]] items, object rows)
cdef vector[shared_ptr[P8Buffer]] _point_box_stream(x, y, int64_t left, int64_t bottom, int64_t right, int64_t top)
cdef P8Column _p8_indices(const int64_t* data, size_t count) noexcept
cdef NumericProps _p8_gather_properties(NumericProps source, P8Column idx, bint exact)
cdef void _p8_copy_numbers(object values, vector[double]& out) except *
cdef string _p8_integer(object value) except *
cdef vector[string] _p8_integers(object values) except *
cdef int _p8_format_probe(void* context, int64_t width, int64_t items, int64_t* elapsed, uint64_t* byte_count) noexcept with gil
cdef void _p8_numeric_argument(object values, CP4Column& out) except *
cdef void _p8_vm_argument(object value, CP4Column& out) except *
cdef CP4Column _p8_expression_value(object value)
cdef object _p8_expression_output(const CP4Column& value)
cdef int _p8_expression_input(CP4Program& program, object name, object value) except -1
cdef int _p8_expression_node(CP4Program& program, object node, object ctx, set local_names) except -1
cdef vector[P8Column] _p8_arrays(dict plan, list keep)
