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
# What the other modules of davinci._kernel cimport from davinci._kernel_machine (generated from its sources' declarations).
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


cdef class _HeapResources:
    cdef CHeapResources _state


cdef class _ProbeContext:
    cdef CProfileCache cache
    cdef dict custom_keys, overrides
    cdef void _admit_custom_keys(self) except *


cdef class _ResourceSnapshot:
    cdef object _export
    cdef dict _sections
    cdef string _document
    cdef void _import(self, text) except *
    cdef object _load(self)
    cdef object _load_section(self, key)


cdef class _ProfileOwner(_ResourceSnapshot):
    cdef shared_ptr[CMachineProfile] _profile
    cdef object _public_json, _cached_json
    cdef shared_ptr[CMachineProfile] _cache_identity, _parsed_input
    cdef size_t _slot
    cdef public object log_line
    cdef object _load(self)
    cdef object _load_section(self, key)


cdef class _BudgetOwner(_ResourceSnapshot):
    cdef CResourceBudget _budget
    cdef shared_ptr[CMachineProfile] _source
    cdef object _public_lines
    cdef object _load(self)
    cdef object _load_section(self, key)


cdef class _CommandCounts:
    cdef CCommandCounts totals
    cdef list names
    cdef dict foreign
    cdef void record(self, object key, cppbool occurred=*) except *
    cdef dict snapshot(self)


cdef class _LanePolicy:
    cdef CLanePolicy state
    cdef _CommandCounts _answered, _fallback
    cdef void _record(self, object where, bint answered) except *


cdef class _OperandReasons:
    cdef CDiagnosticReasons slots
    cdef list pins
    cdef void put(self, uintptr_t key, uintptr_t ref, object pin) except *


cdef class _FlatCommand(_OperandReasons):
    cdef readonly object name, receiver


cdef class _FlatStatistics:
    cdef CDiagnosticStats state
    cdef _OperandReasons admissions
    cdef object other_bytes, other_seconds
    cdef void sync(self) except *


cdef class _RouteCounts:
    cdef _CommandCounts counts
    cdef object foreign
    cdef object custom(self)


cdef class _CommandScope:
    cdef CDiagnosticScope state
    cdef list pins
    cdef dict foreign
    cdef void admit_keys(self) except *
    cdef void publish(self, name, value) except *


cdef const vector[string]* _retained_text(values) except? NULL
cdef vector[string] _text_list(values)
cdef void _router_array_error() except *
cdef bint _graph_may_alias(original, array)
cdef object _graph_view(array, bint snapshot)
cdef object _router_ids(values, bint flatten, cppbool* fits)
cdef const string* _router_pin(backend, string* storage) except? NULL
cdef CWindowSpec _router_window(int64_t rows, int64_t cols, window, step) except *
cdef tuple _router_forms(CRouter* router, const CResourceBudget& budget, lane, allow_cpu_lane, scale)
cdef tuple _router_sort(CRouter* router, keys)
cdef tuple _router_scan(CRouter* router, values)
cdef tuple _router_reduce(CRouter* router, values, kind)
cdef tuple _router_segmented(CRouter* router, row_start, column, x, backend)
cdef tuple _router_components(CRouter* router, vertices, pairs, backend)
cdef tuple _router_window_sum(CRouter* router, grid, window, step)
cdef tuple _router_signs(CRouter* router, segments, points)
cdef tuple _router_argsort(CRouter* router, keys, wide)
cdef tuple _router_gemm(CRouter* router, a, b, backend)
cdef tuple _router_npu_window(grid, window, step)
cdef object _heap_report(CHeapTrim event)
cdef object _resource_file_text(const string& raw)
cdef int _resource_decode_cgroup(const string& membership, string& suffix, cppbool strict) except -1
cdef shared_ptr[CMachineProfile] _parse_profile_argument(source) except *
cdef CProbeOptions _cold_options(accelerators, calibrate, cache_mode, cache_dir, version, testing)
cdef shared_ptr[CMachineProfile] _resolved_input(source) except *
cdef CResourceRequest _resource_request(max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
cdef string _signed_byte_string(value)
cdef object _export_resident(CMemoryReading& reading, bint binary=*)
cdef object _forms_profile_path(profile, cls)
cdef object _lane_operand_edges(object mine, object theirs)
cdef int _lane_self(object plan) except -1
cdef int _space_ready(object ready) except -1
cdef object _space_call(object hp, object call, object budget, object minimum, cppbool offered)
cdef object _pairs_call(object mine, object theirs, object plan, object wide, object budget, cppbool owned)
cdef object _lane_pair_owner(CPairColumns& columns, bint wide, object symmetric)
cdef int _lane_decimal_char(unsigned point) noexcept
cdef object _lane_probe_budget(token)
cdef object _lane_resolved_words(token)
cdef object _foreign_lane_word(token)
cdef object _invoke_route(object method, object args, object kwargs)
cdef int _diagnostic_truth(PyObject* value) except -1
cdef int _diagnostic_equal(PyObject* left, PyObject* right) except -1
cdef int _diagnostic_sync_settings() except -1
