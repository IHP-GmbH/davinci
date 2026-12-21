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
# What the other modules of davinci._kernel cimport from davinci._kernel_layer (generated from its sources' declarations).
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
from davinci._kernel_p4 cimport *
from davinci._kernel_store cimport *


cdef class _LayerState:
    cdef LayerState native
    cdef dict foreign


cdef class _LayerScalar:
    cdef unsigned field
    cdef str name


cdef class _LayerAlias(_FormattedColumn):
    cdef _RecordColumn record


cdef class _LayerBufferSlot:
    cdef object member


cdef class _LayerRawRows:
    cdef tuple columns, public
    cdef tuple arguments(self)


cdef class _LayerRawSlot(_LayerBufferSlot):
    pass


cdef class _OperandMergedSlot:
    cdef object member


cdef class _RouteRings:
    cdef tuple pins, headers
    cdef object column(self, int i, bint native)
    cdef tuple columns(self, bint native)


cdef bint _layer_import_pairs(PairRows out, object array) except -1
cdef tuple _layer_tidy_result(HCoordinates& out, bint narrow)
cdef int _layer_match_x(const StorageHandle& handle, uintptr_t address) except -1
cdef uintptr_t _layer_width_domain(value) except? 0
cdef P8Column _layer_view(object raw, list held) except *
cdef object _layer_stream(record, str name)
cdef object _layer_record_type()
cdef object _layer_buffer_argument(raw)
cdef object _layer_assigned_buffer(value)
cdef object _layer_input(value)
cdef bint _layer_integer_input(value)
cdef tuple _layer_copied_vertices(x, y, sizes)
cdef tuple _layer_metadata(value)
cdef bint _layer_held_table(table, names, bint pairs)
cdef object _layer_width_slot(layer, name)
cdef bint _layer_promotion_input(value, header)
cdef object _layer_promoted_column(record, str name, mine)
cdef object _layer_sizes(layer)
cdef object _layer_count_argument(layer)
cdef object _layer_int_at(raw, index, bint trim=*)
cdef object _layer_start_at(layer, index)
cdef P8Column _layer_slice(value, key, list held) except *
cdef int _layer_has_rows(void* context) except -1
cdef int _layer_is_original(void* context) except -1
cdef RouteKind _route_kind(kind)
cdef int _route_layer_probe(void* ctx, RouteProbe query) except -1
cdef object _route_raw(layer, str name)
cdef RouteView _route_view(merged, rows) noexcept
cdef int _route_pair_probe(void* ctx, RouteProbe query) except -1
cdef Region _route_merge(uint32_t key, object pieces)
cdef object _route_ring_cache(layer)
cdef object _operand_edge_columns(layer, index, handle, bint reference)
cdef bint _route_i64(value)
cdef int _route_read_probe(void* ctx, RouteProbe query) except -1
cdef bint _route_fits(value, dtype) except -1
cdef int _route_release_probe(void* ctx, RouteProbe query) except -1
