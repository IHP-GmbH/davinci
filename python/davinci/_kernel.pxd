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
from libc.stddef cimport ptrdiff_t
from libc.stdint cimport int64_t
from libcpp cimport bool as cppbool
from libcpp.string cimport string
from libcpp.vector cimport vector


cdef object pinned_labels(const vector[string]* labels, object owner)


# Both extension include roots resolve this one native layout.
cdef extern from "../core/hierarchy/owner_view.hpp" namespace "davinci::hierarchy" nogil:
    enum class ColumnKind:
        Int32
        Int64
        UInt8
        Bool
        UInt32
        Float64
        UInt64
        Int8
        Int16
        UInt16

    cppclass OwnerToken:
        OwnerToken() noexcept

    cppclass TextColumn:
        TextColumn() noexcept
        const vector[string]* data() const

    cppclass CheckedView:
        CheckedView() noexcept
        const void* data
        ColumnKind kind
        size_t width
        size_t length
        ptrdiff_t stride
        cppbool writable

    cppclass TypedSpan:
        TypedSpan() noexcept
        ColumnKind kind() const
        size_t width() const
        size_t length() const
        TypedSpan prefix(size_t) except +
        CheckedView view(ColumnKind, size_t, int64_t, int64_t) except +


cdef class _PinnedColumn:
    cdef object _owner
    cdef TypedSpan span
    cdef CheckedView _export_view
    cdef bint _admitted
    cdef object _exported
    cdef object __weakref__
    cdef object _refresh


# The rest of the pinned-column owner (_port_owner.pxi), for the other modules of davinci._kernel.
cdef class _FormattedColumn(_PinnedColumn):
    cdef bytes fmt


cdef class _PinnedBuffer:
    cdef object column_ref
    cdef readonly object owner
    cdef CheckedView admitted
    cdef Py_ssize_t length, stride
    cdef bytes format
    cdef char empty


cdef class _CoordinateOverride:
    cdef _PinnedColumn source
    cdef object value


cdef class ReadColumnSlot:
    cdef str slot
    cdef bint follow_width
    cdef type keep_type
    cdef object raw(self, object instance)
    cdef void replace(self, object instance, object value) except *
    cdef object current(self, object instance)


cdef void _admit_export(_PinnedColumn column) except *
cdef _FormattedColumn _formatted_column(object owner, const TypedSpan& span, bytes fmt)


# Bump the imported factory symbol for an incompatible native layout.
cdef _PinnedColumn pinned_column_v1(object owner, const TypedSpan& span)
cdef _PinnedColumn numpy_column_v1(object owner, const TypedSpan& span)

cdef object pinned_labels_v1(object owner, const TextColumn& words)

# Unpublished writable result for the native placement worker.
cdef _PinnedColumn p3_projection_buffer_v1(size_t size, cppbool wide)
cdef object connectivity_session_v1(const OwnerToken& layout, object netter)

cdef extern from "../kernel/port/layout/placement_columns.hpp" namespace "davinci::port::layout":
    cppclass PlacementSnapshot:
        int64_t cells, top
        vector[TypedSpan] variants, hierarchy

cdef object placement_view_v1(PlacementSnapshot& snapshot, object tree, bint host)
