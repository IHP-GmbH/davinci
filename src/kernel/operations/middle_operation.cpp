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

#include "operations/middle_operation.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "common/numeric_utils.hpp"
#include "geometry/topology.hpp"
#include "io/polygon_cache_utils.hpp"

#include <clipper2/clipper.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using davinci::common::clamp_i64_to_i32;
using davinci::geometry::topology::normalize_owner_index;
using davinci::io::visit_polygon_cache_records;

bool should_emit_middle_marker(size_t path_index,
                               int32_t owner_idx,
                               size_t path_count) {
    return normalize_owner_index(owner_idx, path_count, path_index) ==
           static_cast<int32_t>(path_index);
}

bool try_bbox_center(const Clipper2Lib::Point64* points,
                     size_t point_count,
                     int64_t& center_x,
                     int64_t& center_y) {
    if (!points || point_count == 0) {
        return false;
    }

    int64_t min_x = points[0].x;
    int64_t max_x = points[0].x;
    int64_t min_y = points[0].y;
    int64_t max_y = points[0].y;

    for (size_t i = 1; i < point_count; ++i) {
        const auto& p = points[i];
        if (p.x < min_x) min_x = p.x;
        if (p.x > max_x) max_x = p.x;
        if (p.y < min_y) min_y = p.y;
        if (p.y > max_y) max_y = p.y;
    }

    // KLayout's `middle` rounds half-DBU bbox centers upward on each axis.
    center_x = min_x + ((max_x - min_x + 1) / 2);
    center_y = min_y + ((max_y - min_y + 1) / 2);
    return true;
}

template <typename Visitor>
void visit_polygon_middles(const davinci::geometry::LayerPolygons& data,
                           bool is_offloaded,
                           bool is_streaming,
                           size_t streaming_count,
                           const std::string& cache_path,
                           Visitor visitor) {
    const bool has_input =
        (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
    if (!has_input) {
        return;
    }

    if (is_offloaded && !is_streaming) {
        const size_t path_count = streaming_count;
        if (!visit_polygon_cache_records(
                cache_path,
                [&](size_t path_index,
                    const Clipper2Lib::Point64* points,
                    size_t point_count,
                    int32_t,
                    int32_t owner_idx) {
                    if (!should_emit_middle_marker(path_index, owner_idx, path_count)) {
                        return;
                    }
                    int64_t center_x = 0;
                    int64_t center_y = 0;
                    if (try_bbox_center(points, point_count, center_x, center_y)) {
                        visitor(center_x, center_y);
                    }
                })) {
            throw std::runtime_error("middle failed to scan polygon cache");
        }
        return;
    }

    const bool topology_valid = data.has_valid_topology();
    const size_t path_count = data.paths.size();
    for (size_t path_index = 0; path_index < path_count; ++path_index) {
        const int32_t owner_idx = topology_valid ? data.owner_idx[path_index] : -1;
        if (!should_emit_middle_marker(path_index, owner_idx, path_count)) {
            continue;
        }

        int64_t center_x = 0;
        int64_t center_y = 0;
        const auto& path = data.paths[path_index];
        if (try_bbox_center(path.data(), path.size(), center_x, center_y)) {
            visitor(center_x, center_y);
        }
    }
}

} // namespace

namespace davinci::operations {

std::unique_ptr<api::PolygonSet> build_middle_boxes(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path
) {
    auto out = std::make_unique<api::PolygonSet>(data.layer_key);
    out->begin_streaming();

    constexpr size_t kMiddleBatchSize = 4096;
    Clipper2Lib::Paths64 batch_paths;
    batch_paths.reserve(kMiddleBatchSize);

    auto flush_batch = [&]() {
        if (batch_paths.empty()) {
            return;
        }
        out->append_paths(batch_paths, nullptr, nullptr);
        batch_paths.clear();
    };

    visit_polygon_middles(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        [&](int64_t center_x, int64_t center_y) {
            batch_paths.emplace_back();
            auto& box = batch_paths.back();
            box.reserve(4);
            box.push_back(Clipper2Lib::Point64(center_x - 1, center_y - 1));
            box.push_back(Clipper2Lib::Point64(center_x + 1, center_y - 1));
            box.push_back(Clipper2Lib::Point64(center_x + 1, center_y + 1));
            box.push_back(Clipper2Lib::Point64(center_x - 1, center_y + 1));

            if (batch_paths.size() >= kMiddleBatchSize) {
                flush_batch();
            }
        }
    );

    flush_batch();
    out->end_streaming();
    return out;
}

std::unique_ptr<api::EdgeSet> build_middle_dots(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path
) {
    auto out = std::make_unique<api::EdgeSet>(data.layer_key);

    constexpr size_t kMiddleChunkEdges = 262144;
    std::vector<int32_t> coord_buffer;
    coord_buffer.reserve(kMiddleChunkEdges * 4u);

    auto flush_edges = [&]() {
        if (coord_buffer.empty()) {
            return;
        }
        out->append_raw_edges(coord_buffer.data(), coord_buffer.size() / 4u, nullptr);
        coord_buffer.clear();
    };

    visit_polygon_middles(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        [&](int64_t center_x, int64_t center_y) {
            const int32_t x = clamp_i64_to_i32(center_x);
            const int32_t y = clamp_i64_to_i32(center_y);
            coord_buffer.push_back(x);
            coord_buffer.push_back(y);
            coord_buffer.push_back(x);
            coord_buffer.push_back(y);

            if ((coord_buffer.size() / 4u) >= kMiddleChunkEdges) {
                flush_edges();
            }
        }
    );

    flush_edges();
    out->finalize_writes();
    return out;
}

} // namespace davinci::operations
