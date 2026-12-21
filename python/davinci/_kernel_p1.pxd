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
# What the other modules of davinci._kernel cimport from davinci._kernel_p1 (generated from its sources' declarations).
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
from davinci._kernel_base cimport *
from davinci._kernel_hier cimport *
from davinci._kernel_p2 cimport *
from davinci._kernel_p4 cimport *


cdef class _P1Inputs:
    cdef P1InputTable table


cdef class _P1RingInput:
    cdef P1IsolatedStream storage
    cdef _StreamInput x, y


cdef class _ExprLookup:
    cdef object variables
    cdef list strings
    cdef object error


cdef class _ExprProgram:
    cdef vector[P3ExprNode] nodes
    cdef int root
    cdef int64_t unencodable
    cdef list strings


cdef class ShapeColumns:
    cdef object layer
    cdef list columns


cdef object _p1_result(const TypedSpan& span, bint native)
cdef object _p1_column(vector[int64_t]& values, int width, bint native=*)
cdef _StreamInput _p1_integer_input(values)
cdef void _p1_load(vector[int64_t]& out, values) except *
cdef _P1Inputs _p1_input(columns)
cdef vector[double] _p1_doubles(values)
cdef vector[double] _p1_parameters(values)
cdef tuple _p1_output(vector[vector[int64_t]]& data, int width, int kind, bint native=*)
cdef bint _p1_dots(args, const vector[int64_t]& words) except *
cdef _HierColumn _p1_real(values)
cdef void _p1_ring_span(CRingSpan& span, rings, list held) except *
cdef _HierColumn _p1_finish_word(pending)
cdef string _expr_text(object text, list strings, int64_t* source) except *
cdef int _expr_syntax(object node, vector[ExprSyntax]& out, list strings) except -1
cdef int _expr_lookup(void* context, const string& name, ExprVariable& out) noexcept
cdef void _p6_area_property(P2Props props, str name, vector[int64_t]& areas) except *
cdef const double* _p6_double_ptr(object column, list keep, double* dummy) except NULL
cdef object _p6_density_lines(object columns, object boxes, int64_t dbu, bint packed, bint native=*)
cdef object _gen_array(object value)
cdef bint _gen_exact(object arr, object dtype)
cdef tuple _boolean_regions(Region mine, Region theirs, str op)
cdef bint _parted_number(object value)
