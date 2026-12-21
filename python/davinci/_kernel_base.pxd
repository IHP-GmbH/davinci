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
# What the other modules of davinci._kernel cimport from davinci._kernel_base (generated from its sources' declarations).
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


cdef class MathRouter:
    cdef unique_ptr[CRouter] router
    cdef CResourceBudget budget


cdef class _ComponentInput:
    cdef NetCommandColumns native
    cdef _RingInputs columns


cdef class Edges:
    cdef unique_ptr[CEdgeSet] _impl
    cdef readonly uint32_t layer_key
    @staticmethod
    cdef Edges wrap(unique_ptr[CEdgeSet] ptr, uint32_t layer_key)


cdef class _PredicateRings:
    cdef CPredicateWords x, y, counts
    cdef object pins


cdef class _PredicateArgument:
    cdef CPredicateWords words
    cdef _StreamInput borrowed
    cdef _StreamInput pin
    cdef void freeze(self, bint borrow=*) except *


cdef class Region:
    cdef CRegionHandle _impl
    cdef readonly uint32_t layer_key
    cdef object _counts_result
    @staticmethod
    cdef Region wrap(unique_ptr[CPolygonSet] ptr, uint32_t layer_key, const CFlatBuildCounts* counts=*)
    cdef Region _subset(self, unique_ptr[CPolygonSet] ptr)
    cdef object _distance_result(self, object owned_plan, Region other, str subject_faces, str partner_faces, str pool, int64_t d, bint inclusive, bint different_polygons, str metric, double angle_limit, str zero_distance, int64_t min_projection, int64_t max_projection, bint shielded, bint whole_edges, bint wide, bint split_big_subjects, bint near_edge_pools, int64_t team_min_candidates, str net_match, object subject_nets, object partner_nets, int64_t lane_budget, unsigned int rect_modes, bint negative, bint native=*)


cdef void _lane_warning(const string& message) noexcept with gil
cdef CMachineProfile _profile_from(profile_json) except *
cdef int _warn_if_strips_fell_back(uint64_t clusters_before, uint64_t rings_before, size_t stream_rings) except -1
cdef _RingInputs _net_coordinates(x, y)
cdef _ComponentInput _component_stream(x, y, sizes, bint net, bint keep_width, bint borrow=*)
cdef _StreamInput _component_coordinate_view(_StreamInput col, const void* address, bint narrow, bint writable)
cdef void _component_views(_ComponentInput stream, bint writable) except *
cdef tuple _net_command(streams, pairs, int threads, CNetLaneOptions lane, bint native)
cdef tuple _net_command_source(providers, summaries, pairs, int threads, CNetLaneOptions lane, bint native)
cdef object _component_command(x, y, sizes, comp, int count, bint perimeter, take, int threads, uint64_t band, uint64_t batch, NetMeasureMethod method, bint native)
cdef object _u32_ids(object raw, str message)
cdef object _tile_sizes(object value)
cdef object _coordinate_words(object value)
cdef object _private_column(object column)
cdef object _aligned_column(object values)
cdef tuple _checked_ring_columns(x, y, sizes, bint keep_width=*, bint own=*)
cdef void _fill64(vector[int64_t]& out, values) except *
cdef object _take64(vector[int64_t]& v)
cdef object _take_coords(vector[int64_t]& v, bint narrow)
cdef object _copy64(vector[int64_t]& v)
cdef object _owned_columns(void* block, int64_t rows, bint wide)
cdef object _gather_frames(vector[CRingStream]& answers, vector[int64_t]& frames, bint owned=*, bint narrow=*)
cdef Edges _edges_from_table(uint32_t key, rows)
cdef CCheckOptions _edge_pair_options(str subject, str partner, bint two_layer, int64_t distance, str metric, double angle, str zero, int64_t low, int64_t high, bint whole) except *
cdef CRegionColumns _region_columns(_RingInputs stream) noexcept
cdef _StreamInput _merged_ring_column(value, StreamBuffer& words)
cdef tuple _export_region_rings(CRingStream& out)
cdef void _bind_predicate_input(_StreamInput source) except *
cdef _PredicateRings _predicate_rings(x, y, sizes, bint writable=*, bint borrow=*)
cdef _PredicateArgument _predicate_argument(str name, value)
cdef object _predicate_pairs(ax, ay, sa, bx, by, sb, pa, pb, bint native)
