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
# What the other modules of davinci._kernel cimport from davinci._kernel_p2 (generated from its sources' declarations).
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


cdef class _P2RowInput:
    cdef const int64_t[::1] external
    cdef CheckedView pin
    cdef StreamBuffer storage
    cdef P2RowSpan words
    cdef bint borrowed
    cdef size_t length(self) noexcept
    cdef P2RowSpan span(self) except *


cdef class P2Contributors:
    cdef p2_groups groups
    cdef bint component_last


cdef class P2Props(NumericProps):
    pass


cdef class _P2EdgeTable(_FormattedColumn):
    cdef object edges(self, uint32_t key)


cdef class ClipCutters:
    cdef unique_ptr[CClipCutters] _impl


cdef class _P2CutterStream:
    cdef _P2ClipCoordinates coordinates
    cdef vector[int64_t] counts


cdef class PreparedClip:
    cdef unique_ptr[CPreparedEdgeClip] _impl
    cdef uint32_t layer_key
    cdef object _edges


cdef class _P2TypedColumn:
    cdef const int32_t[::1] narrow
    cdef const double[::1] real
    cdef _PinnedColumn owner
    cdef CheckedView admitted
    cdef shared_ptr[P2NumericBuffer] converted
    cdef P2NumericView source
    cdef int target
    cdef size_t width
    cdef const void* data(self) except? NULL


cdef class _P2ClipCoordinates:
    cdef _P2TypedColumn x32, y32
    cdef _P2RowInput x64, y64
    cdef CRingSpan stream
    cdef size_t ny


cdef class _P2Syntax:
    cdef P2ExpressionProgram program
    cdef dict identifiers, scalars
    cdef NumericProps props
    cdef size_t intern(self, name) except *


cdef _PinnedColumn _p2_pin64(vector[int64_t]& values)
cdef _PinnedColumn _p2_pin32u(vector[uint32_t]& values)
cdef object _p2_expand_columns(tree, _PinnedColumn x, _PinnedColumn y, _PinnedColumn start, _PinnedColumn size, _PinnedColumn owner, int threads, budget, bint with_source)
cdef const int64_t[::1] _p2_aligned_view(const int64_t[::1] values)
cdef object _p2_current_column(value)
cdef _P2RowInput _p2_row_input(value, bint flatten=*)
cdef bint _p2_int64_index(value)
cdef P2Props _p2_property_wrap(NumericProps store)
cdef object _p2_window_header(value)
cdef _P2RowInput _p2_edge_input(value)
cdef object _p2_placed_edges(projected, key)
cdef object _p2_coordinate_arg(value)
cdef tuple _p2_window_pins(P2WindowColumns& out)
cdef bint _p2_external_conversion(value)
cdef tuple _p2_narrow_window_pins(x, y, starts, sizes)
cdef bint _p2_native_narrow(value)
cdef object _p2_clip_integer(str name, value)
cdef object _p2_cutter_coordinate(value)
cdef void _p2_clip_span(CRingSpan& span, object rings, list held) except *
cdef _P2TypedColumn _p2_typed_column(value, bint floating)
cdef object _p2_project_custom_rings(core, Region region, int64_t variant)
cdef object _p2_clip_dtype(value)
cdef _P2ClipCoordinates _p2_clip_coordinates(x, y, bint narrow, bint exact)
cdef tuple _p2_resolved_inputs(CResolveAnswer64& result, bint narrow, bint export, bytes coord_format)
cdef bint _p2_immutable_input(value, _P2RowInput column)
cdef object _p2_label_coordinate(value)
cdef object _p2_label_output(vector[int64_t]& values, bint owned)
cdef void _p2_variable_column(P2ExpressionColumn& out, value, Py_ssize_t size) except *
cdef void _p2_variables(_P2Syntax syntax, variables, Py_ssize_t size) except *
cdef int64_t _p2_expression_call(_P2Syntax syntax, node, P2ExpressionNode& parsed) except -1
cdef int64_t _p2_expression_node(_P2Syntax syntax, node) except -1
cdef object _p2_frame_argument(str name, value, bint count)
cdef object _p2_frame_coordinate(value, dtype)
cdef _StreamInput _p2_frame_view(value, bint narrow, bint count)
cdef object _p2_frame_command(uint32_t key, x, y, sizes, frame, int64_t dx, int64_t dy, int32_t mode, bint owned)
