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
# What the other modules of davinci._kernel cimport from davinci._kernel_net (generated from its sources' declarations).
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
from davinci._kernel_p5 cimport *


cdef class _SessionColumns(PortP5Columns):
    cdef shared_ptr[vector[TypedSpan]] table
    cdef vector[TypedSpan]* spans
    cdef object exports


cdef class _ExtractionCache:
    cdef shared_ptr[Extraction] allocation
    cdef Extraction* state
    cdef _SessionColumns label_view
    cdef public object _flat, _spare, _copies, _net_frame, _cpp, _net_remap, _extracted, _previous
    cdef public object _extraction
    cdef public bint _deep


cdef class _StackPairs:
    cdef vector[pair[int64_t, int64_t]] links


cdef class _GlobalMembers:
    cdef cpp_set[int64_t] layers


cdef class _ConnectivitySession:
    cdef ConnectivitySession session
    cdef object core, lock, __weakref__
    cdef public object _layout, _layers, _globals, _texts, _implicit, _explicit
    cdef public object _top_level, _name_prefix
    cdef readonly _ExtractionCache _merged
    cdef void reset_extraction(self) except *


cdef class _ExtractionField:
    cdef str field


cdef class _ConnectRules:
    cdef shared_ptr[vector[P5NameRule]] allocation
    cdef vector[P5NameRule]* rules
    cdef dict deferred
    cdef bint implicit
    cdef vector[P5NameRule] snapshot(self) except *


cdef class _ConnectNetColumn(_PinnedColumn):
    cdef object headers
    cdef Py_ssize_t index


cdef class _ConnectRingReader:
    cdef object flat, spare, stream, labels, remap


cdef class _FrameResolver:
    cdef FrameResolver state
    cdef readonly dict counts
    cdef tuple bent_result(self, CRingStream& out, vector[int64_t]& cells, CBentMergeStats& stats, object source)


cdef class _FrameIndexColumns:
    cdef vector[TypedSpan] pins
    cdef tuple formats
    cdef int64_t cells
    cdef dict published


cdef class _SP10CacheOwner:
    cdef SP10Cache cache


cdef class _SP11Calibration:
    cdef SP11Decision decision


cdef object connectivity_session_v1(const OwnerToken& layout, object netter)
cdef TypedSpan _session_label_span(object value)
cdef object _connect_live(flat, spare)
cdef object _connect_vertices(flat)
cdef object _connect_buffer(value)
cdef object _connect_project(tree, tuple raw, int threads, budget, bint with_source)
cdef object _frame_arg(value)
cdef object _frame_slot(instance, name)
cdef object _frame_variant_slot(array)
cdef P7Variants _frame_info(core) except *
cdef dict _frame_retained_plan(dict answer, CRegularSelection& selection)
cdef object _report_coordinate(layer, name)
cdef tuple _report_rings(layer, bint public_coordinates=*)
cdef object _report_edge_field(array, name, chosen)
cdef tuple _edge_columns(array, chosen)
cdef tuple _implicit_report_edges(base, rows)
cdef object _report_edge_table(layer)
cdef tuple _report_edge_input(layer, rows)
cdef tuple _report_packed_pair(PairRows owner, chosen)
cdef object _report_pair_table(layer)
cdef bint _report_needs_projection(layer, bint edges) except *
cdef object _report_expand(tree, x, y, offsets, sizes, variants, bint edges, bint source)
cdef object _report_project_edges(src)
cdef object _report_project_polygons(src)
cdef _PinnedColumn _report_zip(first, second)
cdef tuple _report_order_edges(x, y, sources)
cdef tuple _sp10_path_arg(path)
cdef SP10File _sp10_stat(path) except *
cdef tuple _sp10_file_tuple(SP10File info)
cdef vector[int] _sp10_cpus() except *
cdef SP10Key _sp10_digest(bytes representation)
cdef object _sp10_identity(path, user, runtime, module, SP10Key* key)
cdef int _sp10_decode(void* context, const string& data, const string& digest, string& width) noexcept with gil
cdef dict _sp11_storage(const SP11Storage& s)
cdef int _sp11_sync(void* context, int fd, string& reason) noexcept with gil
cdef void _sp11_cleanup(const SP11Storage& s) except *
cdef void _sp11_parent_error(int error, parent) except *
cdef dict _sp11_format_export(const P8FormatMeasurements& measured, int64_t items)
cdef object _sp11_export(const shared_ptr[SP10Record]& ptr)
cdef int _sp11_admit_items(void* context, int64_t& items) noexcept with gil
cdef bint _netstack_plain_rows(dense, sources, counts, cbounds, per_copy)
cdef bint _netstack_held(value, bint none_ok)
cdef bint _netstack_ordered(bounds, Py_ssize_t first, Py_ssize_t last, Py_ssize_t size) except *
cdef bint _netstack_plain_relabel(old_labels, old_sources, old_counts, old_cb, dense, new_sources, new_counts, cbounds, covers) except *
