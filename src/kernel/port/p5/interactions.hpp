/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#pragma once
#include "hier/halo_map.hpp"
#include "port/p5/graph.hpp"
#include "hier/resolve.hpp"
namespace davinci::port::p5 {
struct InteractionMap {
    Column first, second, ptr, mirror, dx, dy;
    std::vector<double> angle, mag;
    Column lp, lq, la, lc, lr, lcell;
    bool refused = false;
};
InteractionMap interaction_map(const hier::HierarchyView& h, const hier::RowsView& rows,
    int64_t top, int64_t halo, int threads, hier::SharedPlacements placements, ColumnView side = {});
// The operand-retained form of the same search. Empty foreign branches do
// not make an otherwise regular operand depend on the reference walk.
InteractionMap retained_interaction_map(const hier::ResolvePlan<int64_t>& plan,
    const hier::RowsView& rows, ColumnView owner, ColumnView cell_of,
    const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, int64_t halo, int threads, ColumnView side,
    bool original_array_ids);
// General placement frames, used only after the regular adapter declines.
InteractionMap general_interaction_map(const hier::ResolvePlan<int64_t>& plan,
    const hier::RowsView& rows, ColumnView owner, ColumnView cell_of,
    const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, int64_t halo, int threads, ColumnView side);
inline bool unit_magnification(const double* values, size_t n) {
    for (size_t i = 0; i < n; ++i) if (values[i] != 1.0) return false;
    return true;
}
Column raise_groups(ColumnView top_cell, ColumnView group_of,
    ColumnView first, ColumnView second, ColumnView cells,
    ColumnView idom, ColumnView depth);
struct GroupGeometry { Rings rings; Column group, variant; bool refused = false; };
// Work counter since load: the union / counted-coverage engine calls
// merge_groups made (one per call that has a group to union, whatever the
// group count) -- for scaling tests.
int64_t group_union_calls();
GroupGeometry merge_groups(ColumnView x, ColumnView y, ColumnView sizes,
    ColumnView pid, ColumnView group_of, ColumnView top_cell,
    ColumnView ident, ColumnView selected, bool has_selection,
    int64_t overlap, int threads, bool narrow = false);
struct GroupLift { Rings rings; Column pid; };
GroupLift lift_groups(const hier::ResolvePlan<int64_t>& plan,
    ColumnView x, ColumnView y, ColumnView sizes, ColumnView variant,
    ColumnView cell_of, const std::vector<double>& angle, const std::vector<double>& mag,
    ColumnView mirror, ColumnView group_of, ColumnView top_cell,
    ColumnView selected, bool has_selection, bool narrow, int threads);
}  // namespace davinci::port::p5
