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

#include "filtering/detail/edge_relation_dispatch.hpp"
#include "filtering/detail/edge_relation_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace davinci::filtering::detail {

struct EdgeSpatialIndex {
    std::vector<Segment64> segments;
    UniformGridGeometry geom;
    CellGrid grid;

    void build(davinci::api::EdgeSet& source, bool keep_points = false) {
        segments.clear();
        grid.clear();
        if (source.size() == 0) return;

        segments.reserve(source.size());
        bool any = false;
        int64_t gmin_x = std::numeric_limits<int64_t>::max();
        int64_t gmin_y = std::numeric_limits<int64_t>::max();
        int64_t gmax_x = std::numeric_limits<int64_t>::min();
        int64_t gmax_y = std::numeric_limits<int64_t>::min();

        stream_each_edge(source, [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, size_t) {
            // Match the relation predicates: zero-length edges are ignored by the interval path.
            if (!keep_points && x1 == x2 && y1 == y2) return;
            const Segment64 seg{
                static_cast<int64_t>(x1), static_cast<int64_t>(y1),
                static_cast<int64_t>(x2), static_cast<int64_t>(y2)};
            segments.push_back(seg);
            const BBox64 sb = segment_bbox(seg);
            gmin_x = std::min(gmin_x, sb.min_x);
            gmin_y = std::min(gmin_y, sb.min_y);
            gmax_x = std::max(gmax_x, sb.max_x);
            gmax_y = std::max(gmax_y, sb.max_y);
            any = true;
        });

        if (!any || segments.empty()) return;
        geom.min_x = gmin_x;
        geom.min_y = gmin_y;
        geom.max_x = gmax_x;
        geom.max_y = gmax_y;

        const int64_t span_x = std::max<int64_t>(1, geom.max_x - geom.min_x);
        const int64_t span_y = std::max<int64_t>(1, geom.max_y - geom.min_y);
        const int64_t total_span = std::max<int64_t>(span_x, span_y);
        // ~sqrt(N) cells along the longest axis keeps per-cell occupancy roughly constant as the layer scales.
        const int target_cells_per_axis = static_cast<int>(
            std::max<size_t>(8u, std::min<size_t>(2048u,
                static_cast<size_t>(std::sqrt(static_cast<double>(segments.size())) * 2.0)))
        );
        geom.cell_size = std::max<int64_t>(1, total_span / target_cells_per_axis);
        geom.nx = std::max<int>(1, static_cast<int>(span_x / geom.cell_size + 1));
        geom.ny = std::max<int>(1, static_cast<int>(span_y / geom.cell_size + 1));

        const size_t cell_count = static_cast<size_t>(geom.nx) * static_cast<size_t>(geom.ny);
        std::vector<uint32_t> counts(cell_count, 0u);

        for (const auto& seg : segments) {
            const BBox64 sb = segment_bbox(seg);
            geom.walk_bbox_cells(sb.min_x, sb.min_y, sb.max_x, sb.max_y,
                [&](size_t cell_idx) { ++counts[cell_idx]; });
        }

        grid.offsets.assign(counts.size() + 1u, 0u);
        uint64_t total = 0;
        for (size_t i = 0; i < counts.size(); ++i) {
            total += counts[i];
            if (total > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("edge relation grid has too many cell entries");
            }
            grid.offsets[i + 1u] = static_cast<uint32_t>(total);
        }
        grid.entries.assign(static_cast<size_t>(total), 0);
        for (size_t i = 0; i < counts.size(); ++i) {
            counts[i] = grid.offsets[i];
        }

        for (int32_t s = 0; s < static_cast<int32_t>(segments.size()); ++s) {
            const BBox64 sb = segment_bbox(segments[static_cast<size_t>(s)]);
            geom.walk_bbox_cells(sb.min_x, sb.min_y, sb.max_x, sb.max_y,
                [&](size_t cell_idx) { grid.entries[counts[cell_idx]++] = s; });
        }
    }

    template <typename Callback>
    void grid_walk(const BBox64& q, Callback&& cb) const {
        if (grid.empty() || !geom.query_intersects(q)) return;
        geom.walk_bbox_cells(q.min_x, q.min_y, q.max_x, q.max_y, std::forward<Callback>(cb));
    }
};

inline void collect_edge_candidates(
    const EdgeSpatialIndex& index,
    const BBox64& q,
    SeenEpoch& seen,
    std::vector<int32_t>& out
) {
    out.clear();
    if (index.grid.empty()) return;
    seen.begin_query();
    index.grid_walk(q, [&](size_t cell) {
        const uint32_t begin = index.grid.offsets[cell];
        const uint32_t end = index.grid.offsets[cell + 1u];
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t candidate = index.grid.entries[i];
            if (candidate < 0) continue;
            const size_t s = static_cast<size_t>(candidate);
            if (s >= index.segments.size()) continue;
            if (!segment_bbox_overlaps(index.segments[s], q)) continue;
            if (!seen.mark(s)) continue;
            out.push_back(candidate);
        }
    });
}

} // namespace davinci::filtering::detail
