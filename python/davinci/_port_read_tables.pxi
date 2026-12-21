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
from ._kernel cimport CheckedView, TextColumn, pinned_labels_v1


cdef extern from "hierarchy/read_span.hpp" namespace "davinci::hierarchy":
    enum class DesignTable:
        Instances
        Arrays
        Edges

    cppclass DesignColumns:
        TypedSpan columns[11]

    cppclass ReadLabels:
        uint32_t lay_id
        cpp_bool promoted
        TypedSpan variants, x, y
        TextColumn words

    DesignColumns design_columns(OpenedLayout&, DesignTable) except +
    ReadLabels read_label_columns(LayoutDatabase&, int, int) except +

cdef extern from "hierarchy/read_export.hpp" namespace "davinci::hierarchy":
    object export_layer_keys(const vector[uint32_t]&)


cdef tuple _export_codes = (b"i", b"q", b"B", b"?", b"I", b"d", b"Q", b"b", b"h", b"H")
cdef tuple _export_types = (_np.int32, _np.int64, _np.uint8, _np.bool_, _np.uint32, _np.float64, _np.uint64,
                            _np.int8, _np.int16, _np.uint16)
cdef tuple _instance_fields = ("instance_id", "ref_cell_trans_id", "parent_cell_trans_id", "x", "y")
cdef tuple _array_fields = ("instance_id", "ref_cell_trans_id", "parent_cell_trans_id",
                            "columns", "rows", "x", "y", "col_step_x", "col_step_y",
                            "row_step_x", "row_step_y")
cdef tuple _edge_fields = ("parent_cell_trans_id", "ref_cell_trans_id")


cdef _PinnedColumn _span_pin(owner, const TypedSpan& span):
    # _span used the native buffer code for data and an explicit NumPy dtype for an empty column.
    if not span.length():
        return numpy_column_v1(owner, span)
    return pinned_column_v1(owner, span)


cdef dict _design_fields(OpenedLayout& layout, object memory, DesignTable table, tuple names,
                         bint export_arrays):
    cdef DesignColumns fields = design_columns(layout, table)
    cdef CheckedView view
    cdef size_t i
    cdef int kind
    result = {}
    for i in range(len(names)):
        if export_arrays:
            view = fields.columns[i].view(fields.columns[i].kind(), fields.columns[i].width(),
                                          0, fields.columns[i].length())
            kind = <int>view.kind
            result[names[i]] = _span(memory, view.data, view.length, view.width,
                                     _export_codes[kind], _export_types[kind])
        else:
            result[names[i]] = _span_pin(memory, fields.columns[i])
    return result
