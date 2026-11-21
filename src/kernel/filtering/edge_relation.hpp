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

#include "geometry/types.hpp"

#include <cstdint>
#include <memory>
#include <limits>
#include <utility>
#include <vector>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::filtering {

enum class EdgeRelationMode : uint8_t { Inside, Outside, Interacting };
enum class EdgeRelationSelection : uint8_t { Matched, Unmatched };

// Edge -> Edge: select whole edges from primary using the requested relation
// against the secondary edge set.
std::unique_ptr<api::EdgeSet> select_by_edge_relation_mode(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationMode mode,
    EdgeRelationSelection selection,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_by_edge_relation_mode(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationMode mode,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);

std::unique_ptr<api::EdgeSet> select_members_by_edge_relation(
    api::EdgeSet& primary,
    api::EdgeSet& secondary,
    EdgeRelationSelection selection
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_members_and_nonmembers_by_edge_relation(
    api::EdgeSet& primary,
    api::EdgeSet& secondary
);

// Edge -> Polygon: select whole edges from primary using the requested relation
// against the secondary polygon set.
std::unique_ptr<api::EdgeSet> select_by_edge_polygon_relation_mode(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    EdgeRelationMode mode,
    EdgeRelationSelection selection,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_by_edge_polygon_relation_mode(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    EdgeRelationMode mode,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);

geometry::LayerPolygons pull_interacting_polygons_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);
std::pair<geometry::LayerPolygons, geometry::LayerPolygons>
split_interacting_polygons_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);
std::vector<uint8_t> compute_interacting_owner_keep_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count = 1,
    int64_t max_count = std::numeric_limits<int64_t>::max()
);

} // namespace davinci::filtering
