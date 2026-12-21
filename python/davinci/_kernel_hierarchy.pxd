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
# What the other modules of davinci._kernel cimport from davinci._kernel_hierarchy (generated from its sources' declarations).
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
from davinci._kernel_layer cimport *
from davinci._kernel_p7 cimport *
from davinci._kernel_store cimport *


cdef class HierReadLinks:
    cdef HierReadLinkIndex index
    cdef _StorePins pool
    cdef object pool_ref, callback


cdef class HierReadAudit:
    cdef HierReadView view
    cdef readonly HierMergeAudit _impl
    cdef public object native
    cdef _PinnedColumn cell_ids, clean_ids, copies, axis_bits
    cdef public object part_region
    cdef object __weakref__


cdef class _HierBooleanCall:
    cdef object layer, view, other, op, lift, answer


cdef class _HierRowSlot(_LayerBufferSlot):
    pass


cdef class _CacheLimit(_P7CacheBudget):
    cdef bint keep(self, object size, dict module, object name) except *


cdef class _DeadRead:
    cdef _ReadCache _cache
    cdef object _key


cdef class _ReadCache:
    cdef CacheBook _regions
    cdef CacheBook _forgotten
    cdef CacheBook _indexes
    cdef dict _records
    cdef dict _audits
    cdef dict _module
    cdef void _keep_index(self, uint64_t key, object ref) except *
    cdef void _drop_index(self, uint64_t key) except *


cdef class _DeadPart:
    cdef _KeptParts _parts
    cdef object _key


cdef class _KeptParts:
    cdef CacheBook _book
    cdef dict _records


cdef class _CacheSlotHolder:
    cdef public object value


cdef class _CutterBook:
    cdef CacheBook _book
    cdef dict _entries


cdef class PendingPart:
    cdef public object _like
    cdef public object _base
    cdef public object _rows
    cdef public object _built
    cdef public object _audit


cdef _PinnedColumn _hier_index_buffer(_PinnedColumn pin)
cdef int _hier_read_fact(void* context, HierReadFact fact) except -1
cdef int _hier_boolean_call(void* context, HierBooleanStep step) except -1
cdef object _hier_host_argument(value)
cdef bint _hier_borrowed_words(value)
cdef Py_ssize_t _cache_slot_references(object owner, object name) except -1
cdef bint _cache_chained(object link, object layer, object set_slot) except *
cdef void _cache_debit(_P7CacheBudget held, object size) except *
