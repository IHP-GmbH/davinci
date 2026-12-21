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
"""Bind contiguous row inputs and export detached native frame columns."""

cdef extern from "hierarchy/frame_commands.hpp" namespace "davinci::hierarchy":
    cppclass FrameInput:
        const void* x
        const void* y
        const int64_t* start
        const int64_t* size
        const uint32_t* owner
        size_t vertices
        size_t rows

    cppclass FrameColumns:
        cpp_bool supported
        cpp_bool pruned
        cpp_bool generated
        TypedSpan positions, x, y, sizes, owners

    FrameColumns filter_frame_input(const PlacementTreeC&, const FrameInput&, cpp_bool,
                                    FrameMeasure, const FrameWindow&, uint32_t, uint64_t) except +

    cpp_bool check_frame_owners(const PlacementTreeC&, const FrameInput&, const FrameInput&) except +
    pair[FrameColumns, FrameColumns] check_frame_inputs(const PlacementTreeC&, const FrameInput&,
                                                        const FrameInput&, cpp_bool, int64_t,
                                                        cpp_bool, uint64_t) except +
    TypedSpan own_frame_column(const PlacementTreeC&, const FrameInput&, cpp_bool) except +

    cppclass TreeMultiplicity:
        TypedSpan count, level
        cpp_bool overflow
        uint16_t depth

    TreeMultiplicity frame_multiplicity(const PlacementTreeC&) except +
    TypedSpan copy_cell_frames(const PlacementTreeC&) except +


cdef FrameInput _frame_input(tuple columns, bint narrow) except *:
    cdef FrameInput rows
    cdef const int32_t[::1] x32, y32
    cdef const int64_t[::1] x64, y64
    if narrow:
        x32, y32 = columns[0], columns[1]
        rows.vertices = x32.shape[0]
        rows.x = &x32[0] if rows.vertices else NULL
        rows.y = &y32[0] if rows.vertices else NULL
    else:
        x64, y64 = columns[0], columns[1]
        rows.vertices = x64.shape[0]
        rows.x = &x64[0] if rows.vertices else NULL
        rows.y = &y64[0] if rows.vertices else NULL
    cdef const int64_t[::1] starts = columns[2]
    cdef const int64_t[::1] sizes = columns[3]
    cdef const uint32_t[::1] owners = columns[4]
    rows.rows = sizes.shape[0]
    rows.start = &starts[0] if rows.rows else NULL
    rows.size = &sizes[0] if rows.rows else NULL
    rows.owner = &owners[0] if rows.rows else NULL
    return rows


cdef object _frame_export(const FrameColumns& result, bint filtered):
    if not result.supported:
        return None
    out = {}
    if filtered:
        out["pruned"] = bool(result.pruned)
    out["generated"] = bool(result.generated)
    out["positions"] = _export_tree_column(result.positions)
    out["x"] = _export_tree_column(result.x)
    out["y"] = _export_tree_column(result.y)
    out["sizes"] = _export_tree_column(result.sizes)
    if filtered:
        out["owners"] = _export_tree_column(result.owners)
    return out


cdef FrameWindow _frame_window(object window) except *:
    cdef FrameWindow result
    lo, hi, inclusive, negate = window
    if lo is not None:
        result.lo_num = str(lo.numerator).encode()
        result.lo_den = str(lo.denominator).encode()
    if hi is not None:
        result.hi_num = str(hi.numerator).encode()
        result.hi_den = str(hi.denominator).encode()
    result.inclusive = inclusive
    result.negate = negate
    return result


cdef dict _frame_measures = {
    "area": 0, "perimeter": 1, "bbox_width": 2, "bbox_height": 3,
    "bbox_min": 4, "bbox_max": 5, "area_ratio": 6, "aspect": 7, "relative_height": 8,
}
