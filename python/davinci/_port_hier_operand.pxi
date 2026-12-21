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
"""Bind a hierarchical pass and export its flat answers."""


cdef tuple _hier_distance(HTwoLayerPass* handle, bint space, double rule, bint le,
                          str metric, double angle, str zero_distance, bint shielded,
                          bint whole_edges, int64_t min_projection, int64_t max_projection,
                          int64_t lane_budget, int64_t lane_min_edges, unsigned int rect_modes, bint negative, bint native):
    cdef CMetric measure = <CMetric><int>_METRICS[metric]
    cdef CZeroDistance zero = <CZeroDistance><int>_ZERO_DISTANCE[zero_distance]
    cdef pair[vector[int64_t], vector[int64_t]] rows
    with nogil:
        handle.distance(space, le, rule, measure, angle, zero, shielded, whole_edges,
                        min_projection, max_projection, lane_budget, lane_min_edges, rect_modes, negative, rows)
    if native:
        return _p3_handle(take_result(rows.first)), _p3_handle(take_result(rows.second))
    return _take64(rows.first).reshape(-1, 4), _take64(rows.second).reshape(-1, 4)
