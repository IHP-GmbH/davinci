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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace davinci::api {
class PolygonSet;
class EdgeSet;
}

namespace davinci::operations {

struct CornerOptions {
    double min_angle_deg = -180.0;
    double max_angle_deg = 180.0;
    bool absolute = false;
    bool negative = false;
    // When true, the input range is the polygon interior angle in degrees
    // PolygonSet::with_angle to match KLayout Region#with_angle semantics.
    bool interior_angle_mode = false;
    // The polygon with_angle window excludes its upper bound ([min, max)),
    // the corners window includes both ends.
    bool half_open_max = false;
};

// Selected corners of one normalized CCW ring, as (next, corner, previous)
// triples. Uses exactly the same selector as the flat polygon command.
Clipper2Lib::Path64 selected_corner_triplets(const Clipper2Lib::Path64& path,
                                            const CornerOptions& options);

std::unique_ptr<api::PolygonSet> build_corner_boxes(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
);

std::unique_ptr<api::EdgeSet> build_corner_dots(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>> build_corner_edge_pairs(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
);

// The corners a window keeps over a whole layer, as two int64 edge columns of
// four values a corner (x1, y1, x2, y2): row i of `first` runs into corner i,
// row i of `second` leaves it, in the walk's own direction -- which is the
// clockwise direction of the product's polygons, the order KLayout's
// with_angle reports. The same walk, selector and input order as
// build_corner_edge_pairs, at the full coordinate width (no int32 clamp).
// Memory: 64 B a selected corner; nothing per unselected vertex.
std::pair<std::vector<int64_t>, std::vector<int64_t>> build_corner_edge_columns(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
);

} // namespace davinci::operations
