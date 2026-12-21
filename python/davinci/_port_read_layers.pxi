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
"""Native layer reads and their Python lifetime observers."""

from ._kernel cimport CheckedView, _PinnedColumn

cdef extern from "hierarchy/read_polygon.hpp" namespace "davinci::hierarchy":
    cppclass ReadPromotion:
        TypedSpan x
        TypedSpan y
        CheckedView x_export
        CheckedView y_export
        cpp_bool wide

    cppclass ReadPolygon:
        uint32_t lay_id
        cpp_bool promoted
        TypedSpan x
        TypedSpan y
        TypedSpan sizes
        TypedSpan variants
        TypedSpan offsets
        shared_ptr[ReadPromotion] promotion

    ReadPolygon read_polygon_columns(LayoutDatabase&, int, int) except +

    cppclass ReleaseRead:
        int layer
        int datatype
        LayerType type
        uint32_t owner_id(const LayoutDatabase&) except +
        cpp_bool release(const LayoutDatabase&, shared_ptr[LayerTables]*) except +


cdef extern from "hierarchy/read_observers.hpp" namespace "davinci::hierarchy::binding":
    list register_dependent(list, object, object, object, object, cpp_bool*, cpp_bool*)
    int invalidate_ref(object) except -1
    int invalidate_dependents(list, object) except -1


cdef class _ReadDeath:
    cdef cpp_bool dirty

    def __call__(self, ref):
        self.dirty = True


cdef class _DependentReads:
    cdef list entries
    cdef _ReadDeath deaths
    cdef cpp_bool pending

    def __cinit__(self):
        self.entries = []
        self.deaths = _ReadDeath()

    cdef void append(self, object store, object obj, object own_id) except *:
        self.entries = register_dependent(self.entries, store, obj, own_id, self.deaths,
                                          &self.deaths.dirty, &self.pending)


cdef class _WidenedRead:
    cdef shared_ptr[ReadPromotion] state
    cdef bint y

    def __call__(self, _PinnedColumn column):
        cdef ReadPromotion* state = self.state.get()
        if not state.wide:
            return column
        cdef _PinnedColumn wide
        if self.y:
            wide = _span_pin(column._owner, state.y)
            wide._export_view = state.y_export
        else:
            wide = _span_pin(column._owner, state.x)
            wide._export_view = state.x_export
        wide._admitted = True
        return wide


cdef _PinnedColumn _read_coordinate(object owner, TypedSpan span,
                                    shared_ptr[ReadPromotion] state, bint y):
    cdef _PinnedColumn column = pinned_column_v1(owner, span)
    cdef _WidenedRead follow
    if state.get() != NULL:
        follow = _WidenedRead.__new__(_WidenedRead)
        follow.state = state
        follow.y = y
        column._refresh = follow
    return column


cdef object _polygon_handle(object layout, object owner, int layer, int datatype,
                            const ReadPolygon& read):
    from davinci.arrays import PolygonArray
    from davinci.layer import Layer

    sizes = pinned_column_v1(owner, read.sizes)
    polygons = PolygonArray(pinned_column_v1(owner, read.variants),
                           pinned_column_v1(owner, read.sizes))
    obj = Layer("polygon", layer, datatype, polygon_array=polygons, layout=layout)
    obj._x = _read_coordinate(owner, read.x, read.promotion, False)
    obj._y = _read_coordinate(owner, read.y, read.promotion, True)
    obj._sizes = sizes
    obj._build_polygon_facts(pinned_column_v1(None, read.offsets))
    return obj
