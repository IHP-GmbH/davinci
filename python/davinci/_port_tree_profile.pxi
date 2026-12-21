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

cdef extern from "hierarchy/tree_columns.hpp" namespace "davinci::hierarchy" nogil:
    TypedSpan take_tree_column[T](vector[T]&) except +
    TypedSpan take_profile_column "davinci::hierarchy::take_tree_column"(vector[uint8_t]&) except +
    TypedSpan take_profile_column "davinci::hierarchy::take_tree_column"(vector[uint32_t]&) except +
    TypedSpan take_profile_column "davinci::hierarchy::take_tree_column"(vector[uint64_t]&) except +
    TypedSpan take_profile_column "davinci::hierarchy::take_tree_column"(vector[int64_t]&) except +
    TypedSpan tree_reached_column(const PlacementTreeC&) except +
    TypedSpan tree_levels_column(const PlacementTreeC&) except +
    TypedSpan tree_multiplicity_column(const PlacementTreeC&) except +
    HierProfile tree_profile(const LayoutDatabase&, const PlacementTreeC&,
                             HierProfileOptions&, double&) except +
    HierProfile tree_neighbours(const LayoutDatabase&, const PlacementTreeC&,
                                NeighbourProfileCache&, vector[uint32_t]&,
                                HierProfileOptions&, double&) except +


cdef object _export_tree_column(const TypedSpan& span):
    return _span_pin(None, span).export()


ctypedef fused _ProfileParameter:
    uint32_t
    int64_t


cdef object _integer_parameters(object values):
    return (int(value) for value in values)


cdef vector[_ProfileParameter] _profile_parameters(object values, _ProfileParameter unused):
    # Standard typed columns are already in the requested representation.
    # Other Python iterables retain int() conversion, including its errors.
    cdef const _ProfileParameter[::1] column
    cdef vector[_ProfileParameter] result
    dtype = _np.uint32 if _ProfileParameter is uint32_t else _np.int64
    if isinstance(values, _PinnedColumn):
        values = _deep_column(values)
        if values.dtype != dtype:
            return _integer_parameters(memoryview(values))
    elif not (type(values) is _np.ndarray and values.dtype == dtype and values.ndim == 1
              and values.flags.c_contiguous and values.flags.aligned):
        return _integer_parameters(values)
    column = values
    if column.shape[0]:
        result.assign(&column[0], &column[0] + column.shape[0])
    return result


cdef object _profile_dict(HierProfile& p):
    """Detached public columns (see PlacementTree.hier_profile)."""
    cdef size_t L = p.keys.size()
    cdef size_t D = p.depth + 1
    out = {
        "keys": _export_tree_column(take_profile_column(p.keys)),
        "reaches": _export_tree_column(take_profile_column(p.reaches)),
        "depth": int(p.depth),
        "mult_profile": _export_tree_column(take_profile_column(p.mult_profile)).reshape(L, 6),
        "unit_profile": _export_tree_column(take_profile_column(p.unit_profile)).reshape(L, 4),
        "depth_profile": _export_tree_column(take_profile_column(p.depth_profile)).reshape(L, D),
        "array_flat_polygons": _export_tree_column(take_profile_column(p.array_flat_polygons)),
        "lc_offsets": _export_tree_column(take_profile_column(p.lc_offsets)),
        "lc_cell": _export_tree_column(take_profile_column(p.lc_cell)),
        "lc_sub_polygons": _export_tree_column(take_profile_column(p.lc_sub_polygons)),
        "lc_sub_box": _export_tree_column(take_profile_column(p.lc_sub_box)).reshape(-1, 4),
        "lc_class": _export_tree_column(take_profile_column(p.lc_class)),
        "lc_fill": _copy_f32(p.lc_fill),
        "lc_chip_share": _copy_f32(p.lc_chip_share),
        "chip_box": [int(p.chip_box[0]), int(p.chip_box[1]),
                     int(p.chip_box[2]), int(p.chip_box[3])],
        "rows_visited": int(p.rows_visited),
    }
    out["cell_box"] = _export_tree_column(take_profile_column(p.cell_box)).reshape(-1, 4)
    out["pseudo_parent"] = _export_tree_column(take_profile_column(p.pseudo_parent))
    out["pseudo_child"] = _export_tree_column(take_profile_column(p.pseudo_child))
    out["pseudo_nx"] = _export_tree_column(take_profile_column(p.pseudo_nx))
    out["pseudo_ny"] = _export_tree_column(take_profile_column(p.pseudo_ny))
    out["pseudo_pitch_x"] = _export_tree_column(take_profile_column(p.pseudo_pitch_x))
    out["pseudo_pitch_y"] = _export_tree_column(take_profile_column(p.pseudo_pitch_y))
    out["pairs_complete"] = bool(p.pairs_complete)
    out["pair_a"] = _export_tree_column(take_profile_column(p.pair_a))
    out["pair_b"] = _export_tree_column(take_profile_column(p.pair_b))
    out["pair_cells"] = _export_tree_column(take_profile_column(p.pair_cells))
    out["pair_occurrences"] = _export_tree_column(take_profile_column(p.pair_occurrences))
    return out
