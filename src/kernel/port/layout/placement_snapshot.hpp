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

#include "hierarchy/placement_tree.hpp"
#include "hierarchy/read_span.hpp"
#include <algorithm>
#include "placement_columns.hpp"

namespace davinci::port::layout {
using hierarchy::CellTransRegistry;
using hierarchy::PlacementTree;

inline int64_t chosen_top(const hierarchy::LayoutDatabase& db) {
    const auto ids = db.chosen_tops();
    if (!ids || ids->empty()) return -1;
    if (ids->size() != 1)
        throw std::runtime_error("flatten: the chosen top names " + std::to_string(ids->size()) +
                                 " cells, and duplicate names cannot root one flatten");
    return ids->front();
}

inline TypedSpan cell_ids(const CellTransRegistry& registry) {
    std::vector<int64_t> ids(registry.size());
    std::ranges::transform(registry.records(), ids.begin(), [](const auto& row) { return row.cell; });
    return own(std::move(ids));
}

inline std::vector<TypedSpan> variant_snapshot(const CellTransRegistry& registry) {
    return {cell_ids(registry), own(registry.angle_column()), own(registry.mag_column()),
            flags(registry.mirror_column())};
}

inline TypedSpan counts(const PlacementTree& tree) {
    return own(cast_column<int64_t>(tree.multiplicity()));
}

inline std::vector<TypedSpan> tree_columns(const PlacementTree& tree) {
    return {own(cast_column<int64_t>(tree.levels())), counts(tree),
            own(cast_column<int64_t>(tree.live_edge_parent())),
            own(cast_column<int64_t>(tree.live_edge_child()))};
}

inline std::vector<TypedSpan> live_rows(const PlacementTree& tree) {
    if (tree.all_reached()) return {};
    return {own(cast_column<int64_t>(tree.live_single_rows())),
            own(cast_column<int64_t>(tree.live_lattice_rows()))};
}

inline PlacementSnapshot snapshot(hierarchy::OpenedLayout& layout, const PlacementTree& tree) {
    PlacementSnapshot result;
    result.cells = tree.cell_count();
    result.top = tree.top_cell();
    result.overflow = tree.multiplicity_overflowed();
    result.variants = variant_snapshot(layout.database().geometry().design.variants);
    result.hierarchy = tree_columns(tree);
    result.selected = live_rows(tree);
    const auto single = hierarchy::design_columns(layout, hierarchy::DesignTable::Instances);
    const auto array = hierarchy::design_columns(layout, hierarchy::DesignTable::Arrays);
    result.single.assign(single.columns + 1, single.columns + 5);
    // The public plan names x, y before the lattice dimensions.
    for (const int i : {1, 2, 5, 6, 3, 4, 7, 8, 9, 10}) result.lattice.push_back(array.columns[i]);
    return result;
}
} // namespace davinci::port::layout
