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
# What the other modules of davinci._kernel cimport from davinci._kernel_p7 (generated from its sources' declarations).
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
from davinci._kernel_hier cimport *


cdef class _P7CacheBudget:
    cdef P7CacheBudget _budget
    cdef object _wide
    cdef object _bytes(self)
    cdef void _charge(self, object size) except *


cdef class _P7Buffer:
    cdef CheckedView _pin
    cdef char _empty
    cdef void* _data
    cdef Py_ssize_t _shape[1]
    cdef Py_ssize_t _strides[1]
    cdef bytes _format


cdef class P7Rows:
    cdef CP7Rows* _rows
    cdef HierMergeAudit _audit


cdef class P7Zone:
    cdef CP7Zone* _zone


cdef class _P7Table:
    cdef AuditInputs _inputs
    cdef list _external
    cdef P7TableColumns _table


cdef class P7CellCuts:
    cdef CP7CellCuts* _cuts
    cdef bint _wide, _native
    cdef P7RingColumns _queries
    cdef TypedSpan _of_row
    cdef object _query_export, _row_export


cdef class P7TileCursor:
    cdef CP7TileCursor* _cursor
    cdef HierMergeAudit _owner
    cdef bint _native, _partnered
    cdef bint _busy


cdef class _P7FrameInput:
    cdef P7FrameColumns view
    cdef AuditInputs _inputs
    cdef list _external


cdef class P7NearJoin:
    cdef CP7NearJoin* _join
    cdef HierMergeAudit _audit
    cdef CRegionHandle _partner
    cdef uint32_t _key
    cdef bint _busy


cdef class _P7SignedRegions:
    cdef P7SignedParts _parts


cdef int64_t _p7_native_charge(object size)
cdef _P7CacheBudget _p7_sum_cache(entries, int size_column, bint live_only)
cdef _HierColumn _p7_admit(arr, _HierKind kind)
cdef tuple _p7_inputs(first, second, _HierKind kind)
cdef object _p7_i64(object arr)
cdef object _p7_u8(object arr)
cdef object _p7_boxes(object arr)
cdef object _p7_result(const TypedSpan& values, bint native)
cdef object _p7_view(vector[int64_t]& got, bint native=*)
cdef object _p7_mask(vector[uint8_t]& got, bint native=*)
cdef object _p7_coordinates(vector[int64_t]& got, bint wide, bint native=*)
cdef _HierColumn _p7_operand(value, _HierKind kind, list pending=*)
cdef void _p7_finish(list pending) except *
cdef _HierColumn _p7_word(value, list pending=*)
cdef _HierColumn _p7_table_column(value, int width, str error, list pending=*)
cdef _HierColumn _p7_box_column(value, list pending=*)
cdef object _p7_dtype(value)
cdef object _p7_matrix(vector[int64_t]& out, bint native, int64_t width)
cdef tuple _p7_pin_pair(pair[TypedSpan, TypedSpan] spans)
cdef tuple _p7_export_pair(values)
cdef tuple _p7_word_pair(vector[int64_t]& packed, bint native)
cdef bint _p7_separate_relations(rows, pieces, int64_t count)
cdef object _p7_doubles(vector[double]& got, bint native)
cdef _HierColumn _p7_real(value, list pending)
cdef object _p7_pending_field(value)
cdef _HierColumn _p7_finish_field(value, list pending)
cdef list _p7_record_columns(columns, vector[const int64_t*]& pointers, int64_t& n, bint pack)
cdef object _p7_stored_field(value)
cdef void _p7_field_addresses(list fields, const void** pointers, int64_t* lengths) except *
cdef dict _p7_ring_table(const P7RingColumns& columns, bint native)
cdef object _p7_relation_field(value)
cdef _HierColumn _p7_frame_coordinate(value)
cdef object _p7_frame_result(P7FrameResult& out, bint wide, bint resolved, bint native=*)
