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
# What the other modules of davinci._kernel cimport from davinci._kernel_p3 (generated from its sources' declarations).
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
from davinci._kernel_p4 cimport *
from davinci._kernel_p7 cimport *


cdef class _PinnedLabels:
    cdef TextColumn admitted
    cdef const vector[string]* labels
    cdef object owner
    cdef bint ready
    cdef vector[string] normalized
    cdef void prepare(self) except *


cdef class _P3Input:
    cdef P3InputColumn data
    cdef _StreamInput source
    cdef CheckedView pin


cdef class _P3Inputs:
    cdef list held
    cdef vector[P3RowView] views


cdef class _P3Column(_FormattedColumn):
    cdef Py_ssize_t count, step
    cdef char empty


cdef class _CompactMatrix:
    cdef vector[shared_ptr[P8Buffer]] values


cdef class PlacementMatrixSlot:
    pass


cdef class _PlacementPlan:
    cdef unique_ptr[PlacementView] view
    cdef object published, tree
    cdef bint host


cdef class _FramePairInput:
    cdef CP4PairView view
    cdef vector[int64_t] snapshot
    cdef object owner, legacy
    cdef list admissions
    cdef void finish(self) except *


cdef P3Window _p3_window(lo, hi, bint inclusive, bint negate)
cdef object pinned_labels(const vector[string]* labels, object owner)
cdef object pinned_labels_v1(object owner, const TextColumn& words)
cdef _PinnedLabels _pinned_source(array)
cdef object _p3_match(texts, pattern, bint glob, bint negate, array, bint owned)
cdef object _p3_typed_result(vector[int64_t]& values, column, bint owned)
cdef object _p3_gather_admitted(_P3Input source, column, P3RowView rows, bint owned)
cdef object _p3_gather_input(column, P3RowView rows, bint owned)
cdef bint _p3_plain_column(column)
cdef PairRows _p3_pairs(object array, bint plain)
cdef bint _p3_direction_arguments(value)
cdef P3RowView _p3_weight_column(value, list held) except *
cdef void _p3_magnitudes(P3WeightPlan& plan, value, CheckedView& pin, vector[double]& saved) except *
cdef _P3Input _p3_input(value, bint coerce=*, bint snapshot=*)
cdef object _p3_dtype(ColumnKind kind)
cdef object _p3_original_dtype(value)
cdef _P3Inputs _p3_inputs(values)
cdef object _p3_result(vector[int64_t]& values, bint owned, bint matrix=*)
cdef object _p3_mask(vector[uint8_t]& values, bint owned)
cdef _P3Column _p3_handle(const TypedSpan& span, bint numpy_dtype=*, bytes fmt=*)
cdef _P3Column _p3_buffer(_PinnedColumn pin)
cdef _PinnedColumn p3_projection_buffer_v1(size_t size, cppbool wide)
cdef dict _matrix_export(const vector[shared_ptr[P8Buffer]]& values)
cdef tuple _placement_names(bint lattice)
cdef shared_ptr[P8Buffer] _take_field(value, rows, int target, bint host)
cdef shared_ptr[P8Buffer] _take_cells(cell, shared_ptr[P8Buffer] ids, bint host)
cdef object placement_view_v1(PlacementSnapshot& snapshot, object tree, bint host)
cdef dict _export_placement_plan(PlacementView* view, tree, bint host)
cdef object _placement_slot(instance, name, bint public=*)
cdef object _placement_dtype(value)
cdef bint _foreign_dimensions(tuple inputs)
cdef void _refuse_schema(tree, tuple raw, what, windows) except *
cdef _PinnedColumn _ring_pin(value, dtype=*, bint trim=*, _PinnedColumn rows=*)
cdef tuple _projection_pins(x, y, first, sizes, owner)
cdef object _ring_sizes(value)
cdef object _ring_starts(value)
cdef object _reference_column(value, picked, bint as_size)
cdef tuple _stored_inputs(layer, bint references, bint public=*)
cdef _PinnedColumn _placement_cell_map(core)
cdef object _foreign_frame_merge(_P7FrameInput original, _PinnedColumn mask, _PinnedColumn cells, int64_t gap, int64_t limit, tuple raw)
cdef object _frame_dtype(value)
cdef object _frame_result(const TypedSpan& span, bint native)
cdef object _frame_coordinate_width(object source, object dtype)
cdef object _frame_coordinate(vector[int64_t]& words, dtype, bint native)
cdef CResolvePlan64 _frame_plan(dict plan, list keep, int64_t* dummy) except *
cdef const double* _frame_real_data(_HierColumn column) except? NULL
cdef object _copy8(const vector[uint8_t]& values)
cdef CFrameCheckRows _frame_check_rows(object columns, list keep, int64_t* dummy) except *
cdef object _frame_pairs_result(vector[int64_t]& words, dtype, bint symmetric, bint native)
cdef object _frame_pair_owner(array)
cdef object _frame_endpoint(array, name)
cdef object _frame_pair_count(array)
cdef _FramePairInput _frame_pair_input(array, owner, bint snapshot)
cdef object _retained_column(object source, const vector[int64_t]& ids, bint native)
cdef object _copy_double(const vector[double]& values)
