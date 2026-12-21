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
# What the other modules of davinci._kernel cimport from davinci._kernel_hier (generated from its sources' declarations).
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


cdef class _HierColumn:
    cdef HColumn native
    cdef CheckedView pin
    cdef Py_buffer buffer
    cdef bint acquired, readonly, borrowed
    cdef object dtype, changed_strides, changed_count_type
    cdef int ndim
    cdef int64_t rows, count
    cdef void freeze_words(self) except *
    cdef void check(self, bint writable=*) except *
    cdef int64_t axis_zero(self) except? -1
    cdef bint tiles(self, _HierColumn x, _HierColumn y) except *


cdef class HierTwoLayer:
    cdef shared_ptr[HTwoLayerPass] _impl
    cdef bint _column_results


cdef class _AuditColumn:
    cdef object _owner
    cdef const void* _data
    cdef Py_ssize_t _shape[2]
    cdef Py_ssize_t _strides[2]
    cdef int _ndim
    cdef bytes _format
    @staticmethod
    cdef _AuditColumn over(object owner, const void* data, Py_ssize_t rows, Py_ssize_t width, Py_ssize_t itemsize, bytes fmt)


cdef class PlacementTable:
    cdef CSharedPlacements _impl
    cdef object __weakref__


cdef class ImageRegion:
    cdef CEdgeGrid* _impl


cdef class HierMergeAudit:
    cdef shared_ptr[CMergeAudit] _owner
    cdef CMergeAudit* _impl
    cdef list _external
    cdef PlacementTable _placements
    cdef object _column(self, AuditField field, bint native)


cdef class HierMerge:
    cdef CHierMerge* _impl
    cdef uint32_t _layer_key


cdef object _hier_array(object value, _HierKind kind)
cdef _HierColumn _hier_column(object value, _HierKind kind=*)
cdef _HierColumn _hier_vector(object value, _HierKind kind)
cdef int64_t _hier_len(object value) except? -1
cdef object _hier_export32(vector[int32_t]& values)
cdef tuple _hier_xy(HCoordinates& out, bint narrow)
cdef bint _hier_may_call_python(object value)
cdef object _hier_pending_coordinate(object value)
cdef _HierColumn _hier_finish_coordinate(object value, bint align)
cdef tuple _hier_ring_operands(object x, object y, object sizes, object frame, bint corners)
cdef tuple _hier_endpoints(object x1, object y1, object x2, object y2)
cdef tuple _resolve_command(dict plan, dict rows, first, second, lattice, int threads, int owned_width, bint export=*, bytes coord_format=*)
cdef _HierColumn _hier_tops(object values)
cdef object _hier_pending_word(object value)
cdef _HierColumn _hier_finish_word(object pending)
cdef int64_t _hier_rows_of(object pending) except? -1
cdef CRowsView _hier_ring_view(xs, ys, ring_sizes, list keep) except *
cdef CHierarchyView _hier_placement_fields(dict hier, list keep) except *
cdef const int64_t* _i64_ptr(object arr, list keep, int64_t* dummy) except? NULL
cdef const uint8_t* _u8_ptr(object arr, list keep, uint8_t* dummy) except? NULL
cdef const int64_t* _i64p(object arr) except? NULL
cdef CRowsView _rows_view(dict rows, list keep) except *
cdef CRowsView _ring_view(object xs, object ys, object ring_sizes, list keep) except *
cdef CHierarchyView _hierarchy_view(dict hier, list keep) except *
cdef tuple _hier_distance(HTwoLayerPass* handle, bint space, double rule, bint le, str metric, double angle, str zero_distance, bint shielded, bint whole_edges, int64_t min_projection, int64_t max_projection, int64_t lane_budget, int64_t lane_min_edges, unsigned int rect_modes, bint negative, bint native)
cdef list _retain_audit_inputs(AuditInputs& inputs, list admissions)
cdef object _audit_words(vector[int64_t]& values, bint native)
cdef object _lift_coordinate(vector[int64_t]& values, bint narrow, bint native)
cdef tuple _lift_result(CRingStream& rings, vector[int64_t]& cells, bint narrow, bint native)
cdef _HierColumn _audit_rows(rows, str message)
cdef _HierColumn _audit_boxes(values, bint writable)
cdef _HierColumn _audit_keep(values, Py_ssize_t count, str message)
cdef object _audit_relations(HierMergeAudit audit, ImageRegion region, keep, int threads, bint touching, query_rows, query_boxes, bint contexts, bint native)
cdef object _copy_held64(const vector[int64_t]* v)
cdef tuple _merge_strange_stream(x, y, sizes, variants, bint native)
cdef CRectColumns _rect_columns(object columns, int64_t count, list keep) except *
cdef object _merge_rect_keep(first, wide, owner, layer, unsigned int modes, rows, edge_frames, marker_frames, bint native)
