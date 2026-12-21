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

#include "hierarchy/owner_view.hpp"
#include "io/layout_probe_profile.hpp"

namespace davinci::hierarchy {

class PlacementTree;

// Transfer a finished column to an independent pin. Keeping one exported
// column alive does not keep the rest of a frame or profile resident.
template <class T>
TypedSpan take_tree_column(std::vector<T>& values) {
    struct Storage {
        OwnerGeneration generation{OwnerType::KernelColumn, 0};
        std::vector<T> column;
    };
    auto storage = std::make_shared<Storage>();
    storage->column.swap(values);
    OwnerToken owner(std::shared_ptr<const OwnerGeneration>(storage, &storage->generation));
    return TypedSpan::from_column(std::move(owner), storage->column);
}

TypedSpan tree_levels_column(const PlacementTree& tree);
TypedSpan tree_reached_column(const PlacementTree& tree);
TypedSpan tree_multiplicity_column(const PlacementTree& tree);
HierProfile tree_profile(const LayoutDatabase& db, const PlacementTree& tree,
                         HierProfileOptions& options, double& seconds);
HierProfile tree_neighbours(const LayoutDatabase& db, const PlacementTree& tree,
                            NeighbourProfileCache& cache, std::vector<uint32_t>& keys,
                            HierProfileOptions& options, double& seconds);

}  // namespace davinci::hierarchy
