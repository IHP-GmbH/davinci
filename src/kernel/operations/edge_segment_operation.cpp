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

#include "operations/edge_segment_operation.hpp"

#include "api/edge_set.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t kSegmentChunkEdges = 262144;

inline int32_t round_to_int32(double value) {
    const long long rounded = std::llround(value);
    if (rounded < static_cast<long long>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    if (rounded > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    return static_cast<int32_t>(rounded);
}

void compute_partial_segment_coords(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    double length_dbu,
    double fraction,
    davinci::operations::SegmentAnchor anchor,
    int32_t& out_x1,
    int32_t& out_y1,
    int32_t& out_x2,
    int32_t& out_y2
) {
    const int64_t dx_i64 = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    const int64_t dy_i64 = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);
    const double dx = static_cast<double>(dx_i64);
    const double dy = static_cast<double>(dy_i64);

    if (anchor == davinci::operations::SegmentAnchor::Center) {
        if (dx_i64 == 0 && dy_i64 == 0) {
            out_x1 = x1;
            out_y1 = y1;
            out_x2 = x1;
            out_y2 = y1;
            return;
        }

        const double edge_len = std::sqrt((dx * dx) + (dy * dy));
        double desired_len = length_dbu;
        if (fraction > 0.0) {
            desired_len = std::max(desired_len, fraction * edge_len);
        }

        const double cx = (static_cast<double>(x1) + static_cast<double>(x2)) * 0.5;
        const double cy = (static_cast<double>(y1) + static_cast<double>(y2)) * 0.5;
        if (desired_len <= 0.0) {
            const int32_t mid_x = round_to_int32(cx);
            const int32_t mid_y = round_to_int32(cy);
            out_x1 = mid_x;
            out_y1 = mid_y;
            out_x2 = mid_x;
            out_y2 = mid_y;
            return;
        }

        const double half_scale = (desired_len * 0.5) / edge_len;
        out_x1 = round_to_int32(cx - (dx * half_scale));
        out_y1 = round_to_int32(cy - (dy * half_scale));
        out_x2 = round_to_int32(cx + (dx * half_scale));
        out_y2 = round_to_int32(cy + (dy * half_scale));
        return;
    }

    const bool anchor_at_start = (anchor == davinci::operations::SegmentAnchor::Start);
    const int32_t anchor_x = anchor_at_start ? x1 : x2;
    const int32_t anchor_y = anchor_at_start ? y1 : y2;

    if (dx_i64 == 0 && dy_i64 == 0) {
        out_x1 = anchor_x;
        out_y1 = anchor_y;
        out_x2 = anchor_x;
        out_y2 = anchor_y;
        return;
    }

    if (length_dbu <= 0.0 && fraction <= 0.0) {
        out_x1 = anchor_x;
        out_y1 = anchor_y;
        out_x2 = anchor_x;
        out_y2 = anchor_y;
        return;
    }

    if (fraction >= 1.0) {
        out_x1 = x1;
        out_y1 = y1;
        out_x2 = x2;
        out_y2 = y2;
        return;
    }

    const double edge_len = std::sqrt((dx * dx) + (dy * dy));
    double desired_len = length_dbu;
    if (fraction > 0.0) {
        desired_len = std::max(desired_len, fraction * edge_len);
    }

    if (desired_len <= 0.0) {
        out_x1 = anchor_x;
        out_y1 = anchor_y;
        out_x2 = anchor_x;
        out_y2 = anchor_y;
        return;
    }

    const double scale = desired_len / edge_len;
    if (anchor_at_start) {
        out_x1 = x1;
        out_y1 = y1;
        out_x2 = round_to_int32(static_cast<double>(x1) + dx * scale);
        out_y2 = round_to_int32(static_cast<double>(y1) + dy * scale);
    } else {
        out_x1 = round_to_int32(static_cast<double>(x2) - dx * scale);
        out_y1 = round_to_int32(static_cast<double>(y2) - dy * scale);
        out_x2 = x2;
        out_y2 = y2;
    }
}

} // namespace

namespace davinci::operations {

std::unique_ptr<api::EdgeSet> build_segment_subset(
    api::EdgeSet& source,
    double length_dbu,
    double fraction,
    SegmentAnchor anchor
) {
    source.finalize_writes();

    auto output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());
    if (source.size() == 0) {
        output->finalize_writes();
        return output;
    }

    std::ifstream edge_in(source.path(), std::ios::binary);
    if (!edge_in) {
        throw std::runtime_error("segment extraction failed to open edge cache for reading");
    }

    const bool has_poly_ids = source.has_poly_ids();
    std::ifstream ids_in;
    if (has_poly_ids) {
        ids_in.open(source.poly_ids_path(), std::ios::binary);
        if (!ids_in) {
            throw std::runtime_error("segment extraction failed to open polygon-id cache for reading");
        }
    }

    std::vector<int32_t> in_coords(kSegmentChunkEdges * 4u, 0);
    std::vector<int32_t> out_coords(kSegmentChunkEdges * 4u, 0);
    std::vector<int32_t> ids;
    if (has_poly_ids) {
        ids.resize(kSegmentChunkEdges, -1);
    }

    const std::streamsize edge_chunk_bytes =
        static_cast<std::streamsize>(in_coords.size() * sizeof(int32_t));
    const std::streamsize edge_bytes_per_record =
        static_cast<std::streamsize>(4u * sizeof(int32_t));
    while (edge_in) {
        edge_in.read(reinterpret_cast<char*>(in_coords.data()), edge_chunk_bytes);
        const std::streamsize read_bytes = edge_in.gcount();
        if (read_bytes <= 0) {
            break;
        }

        if ((read_bytes % edge_bytes_per_record) != 0) {
            throw std::runtime_error("segment extraction encountered truncated edge cache");
        }

        const size_t edges_read = static_cast<size_t>(read_bytes / edge_bytes_per_record);
        if (has_poly_ids) {
            const std::streamsize ids_bytes =
                static_cast<std::streamsize>(edges_read * sizeof(int32_t));
            ids_in.read(reinterpret_cast<char*>(ids.data()), ids_bytes);
            if (ids_in.gcount() != ids_bytes) {
                throw std::runtime_error("segment extraction encountered truncated polygon-id cache");
            }
        }

        for (size_t i = 0; i < edges_read; ++i) {
            const size_t off = i * 4u;
            compute_partial_segment_coords(
                in_coords[off],
                in_coords[off + 1u],
                in_coords[off + 2u],
                in_coords[off + 3u],
                length_dbu,
                fraction,
                anchor,
                out_coords[off],
                out_coords[off + 1u],
                out_coords[off + 2u],
                out_coords[off + 3u]
            );
        }

        output->append_raw_edges(
            out_coords.data(),
            edges_read,
            has_poly_ids ? ids.data() : nullptr
        );
    }

    output->finalize_writes();
    return output;
}

} // namespace davinci::operations
