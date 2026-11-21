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

#include "api/edge_set.hpp"
#include "operations/edge_boolean_operation.hpp"
#include "filtering/detail/edge_relation_dispatch.hpp"
#include "filtering/detail/edge_relation_primitives.hpp"
#include "filtering/detail/edge_spatial_index.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#if defined(__GNUC__) && defined(_GLIBCXX_PARALLEL)
#include <parallel/algorithm>
#define DAVINCI_EDGE_INTERSECTIONS_SORT __gnu_parallel::sort
#else
#define DAVINCI_EDGE_INTERSECTIONS_SORT std::sort
#endif

namespace {

constexpr size_t kEdgeIntersectionsFlushEdges = 262144;

using davinci::filtering::detail::BBox64;
using davinci::filtering::detail::EdgeSpatialIndex;
using davinci::filtering::detail::I128;
using davinci::filtering::detail::Segment64;
using davinci::filtering::detail::SeenEpoch;
using davinci::filtering::detail::collect_edge_candidates;
using davinci::filtering::detail::collinear_overlap_on_dominant_axis;
using davinci::filtering::detail::edge_bbox64;
using davinci::filtering::detail::orient_i64;
using davinci::filtering::detail::stream_each_edge;



inline int32_t round_div_i128_to_i32(I128 q, I128 d, bool lower_ties = false) {
    if (d == 0) {
        throw std::runtime_error("intersections internal error: zero denominator");
    }
    if (d < 0) { q = -q; d = -d; }
    if (lower_ties) {
        I128 whole=q/d, remainder=q%d;
        if (remainder<0) { --whole; remainder+=d; }
        if (2*remainder>d) ++whole;
        if (whole<std::numeric_limits<int32_t>::min() || whole>std::numeric_limits<int32_t>::max())
            throw std::overflow_error("intersection exceeds coordinate width");
        return static_cast<int32_t>(whole);
    }
    const I128 sign = (q < 0) ? -1 : 1;
    const I128 absq = (q < 0) ? -q : q;
    const I128 r = (absq + d / 2) / d;
    const I128 result = sign * r;
    if (result > static_cast<I128>(std::numeric_limits<int32_t>::max()) ||
        result < static_cast<I128>(std::numeric_limits<int32_t>::min())) {
        throw std::runtime_error("intersections produced an out-of-range coordinate");
    }
    return static_cast<int32_t>(result);
}

inline void segment_intersection_point(
    int64_t ax, int64_t ay, int64_t bx, int64_t by,
    int64_t cx, int64_t cy, int64_t dx, int64_t dy,
    int32_t& out_x, int32_t& out_y, bool lower_ties = false
) {
    const I128 rx = static_cast<I128>(bx) - static_cast<I128>(ax);
    const I128 ry = static_cast<I128>(by) - static_cast<I128>(ay);
    const I128 sx = static_cast<I128>(dx) - static_cast<I128>(cx);
    const I128 sy = static_cast<I128>(dy) - static_cast<I128>(cy);
    const I128 denom = rx * sy - ry * sx;
    const I128 qx = static_cast<I128>(cx) - static_cast<I128>(ax);
    const I128 qy = static_cast<I128>(cy) - static_cast<I128>(ay);
    const I128 t_num = qx * sy - qy * sx;
    const I128 px_num = static_cast<I128>(ax) * denom + t_num * rx;
    const I128 py_num = static_cast<I128>(ay) * denom + t_num * ry;
    out_x = round_div_i128_to_i32(px_num, denom, lower_ties);
    out_y = round_div_i128_to_i32(py_num, denom, lower_ties);
}

inline bool point_on_segment_closed(
    int64_t px, int64_t py,
    int64_t ax, int64_t ay, int64_t bx, int64_t by
) {
    if (px < std::min(ax, bx) || px > std::max(ax, bx)) return false;
    if (py < std::min(ay, by) || py > std::max(ay, by)) return false;
    return orient_i64(ax, ay, bx, by, px, py) == 0;
}

} // namespace

namespace davinci::operations::detail {

std::unique_ptr<davinci::api::EdgeSet> compute_intersections(
    davinci::api::EdgeSet& lhs,
    davinci::api::EdgeSet& rhs,
    bool retain_crossings
) {
    auto output = std::make_unique<davinci::api::EdgeSet>(lhs.layer_key(), false, false);
    if (lhs.size() == 0 || rhs.size() == 0) {
        output->finalize_writes();
        return output;
    }

    // Collinear-overlap segments: delegated to the existing And path so we
    // inherit XOR-cancellation, fusion, and sorting behavior.
    auto collinear_part = davinci::operations::boolean_edges(
        lhs, rhs, davinci::operations::EdgeBooleanOp::And);

    EdgeSpatialIndex index;
    index.build(rhs, retain_crossings);

    SeenEpoch seen;
    seen.reset_size(index.segments.size());
    std::vector<int32_t> candidates;

    // Dedupe point candidates by exact coordinate. Same physical intersection
    // discovered by multiple edge-pair tests must be emitted only once.
    auto pack_xy = [](int32_t x, int32_t y) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
                static_cast<uint64_t>(static_cast<uint32_t>(y));
    };
    std::unordered_set<uint64_t> point_keys;

    stream_each_edge(lhs, [&](int32_t ax32, int32_t ay32, int32_t bx32, int32_t by32, size_t) {
        if (!retain_crossings && ax32 == bx32 && ay32 == by32) return;

        const int64_t ax = ax32, ay = ay32, bx = bx32, by = by32;
        const BBox64 q = edge_bbox64(ax32, ay32, bx32, by32);

        collect_edge_candidates(index, q, seen, candidates);
        for (int32_t cand_idx : candidates) {
            const Segment64& seg = index.segments[static_cast<size_t>(cand_idx)];
            const int64_t cx = seg.ax, cy = seg.ay, dx = seg.bx, dy = seg.by;
            if (retain_crossings && ((ax==bx && ay==by) || (cx==dx && cy==dy))) {
                if (ax==bx && ay==by && point_on_segment_closed(ax,ay,cx,cy,dx,dy))
                    point_keys.insert(pack_xy(static_cast<int32_t>(ax),static_cast<int32_t>(ay)));
                else if (cx==dx && cy==dy && point_on_segment_closed(cx,cy,ax,ay,bx,by))
                    point_keys.insert(pack_xy(static_cast<int32_t>(cx),static_cast<int32_t>(cy)));
                continue;
            }
            if (cx == dx && cy == dy) continue;

            const I128 o1 = orient_i64(ax, ay, bx, by, cx, cy);
            const I128 o2 = orient_i64(ax, ay, bx, by, dx, dy);
            if (o1 == 0 && o2 == 0) continue;
            if (retain_crossings) {
                const I128 rx=static_cast<I128>(bx)-ax, ry=static_cast<I128>(by)-ay;
                const I128 sx=static_cast<I128>(dx)-cx, sy=static_cast<I128>(dy)-cy;
                I128 cross=rx*sy-ry*sx;
                if (cross<0) cross=-cross;
                const I128 length=std::min(rx*rx+ry*ry,sx*sx+sy*sy);
                const bool near=length>0 && (cross==0 || cross<=(length-1)/cross);
                const bool shared=(ax==cx && ay==cy)||(ax==dx && ay==dy)||
                                  (bx==cx && by==cy)||(bx==dx && by==dy);
                if (near && shared) continue;
            }
            if ((o1 > 0 && o2 > 0) || (o1 < 0 && o2 < 0)) continue;
            const I128 o3 = orient_i64(cx, cy, dx, dy, ax, ay);
            const I128 o4 = orient_i64(cx, cy, dx, dy, bx, by);
            if ((o3 > 0 && o4 > 0) || (o3 < 0 && o4 < 0)) continue;

            int32_t px = 0, py = 0;
            segment_intersection_point(ax, ay, bx, by, cx, cy, dx, dy, px, py, retain_crossings);
            point_keys.insert(pack_xy(px, py));
        }
    });

    // Drop candidate points already covered by a collinear overlap segment.
    // This must be spatially indexed: OTC-sized layers can contain millions of
    // point candidates and many overlap spans, so a point x span scan is
    // catastrophically expensive.
    EdgeSpatialIndex overlap_index;
    if (collinear_part && collinear_part->size() > 0) {
        collinear_part->finalize_writes();
        overlap_index.build(*collinear_part);
    }
    SeenEpoch overlap_seen;
    overlap_seen.reset_size(overlap_index.segments.size());
    std::vector<int32_t> overlap_candidates;

    std::vector<int32_t> point_coords;
    point_coords.reserve(point_keys.size() * 4u);
    for (uint64_t key : point_keys) {
        const int32_t px = static_cast<int32_t>(static_cast<uint32_t>(key >> 32));
        const int32_t py = static_cast<int32_t>(static_cast<uint32_t>(key & 0xFFFFFFFFu));
        bool on_overlap = false;
        if (!overlap_index.grid.empty()) {
            const BBox64 point_bbox{
                static_cast<int64_t>(px), static_cast<int64_t>(py),
                static_cast<int64_t>(px), static_cast<int64_t>(py),
                true,
            };
            collect_edge_candidates(overlap_index, point_bbox, overlap_seen, overlap_candidates);
            for (int32_t cand_idx : overlap_candidates) {
                const auto& seg = overlap_index.segments[static_cast<size_t>(cand_idx)];
                if (point_on_segment_closed(px, py, seg.ax, seg.ay, seg.bx, seg.by)) {
                    on_overlap = true;
                    break;
                }
            }
        }
        // A point already represented by an overlap span is not an
        // additional intersection marker, including at a span's endpoint.
        if (on_overlap) continue;
        point_coords.push_back(px);
        point_coords.push_back(py);
        point_coords.push_back(px);
        point_coords.push_back(py);
    }

    if (!point_coords.empty()) {
        output->append_raw_edges(point_coords.data(), point_coords.size() / 4u, nullptr);
    }
    if (!overlap_index.segments.empty()) {
        std::vector<int32_t> seg_coords;
        seg_coords.reserve(overlap_index.segments.size() * 4u);
        for (const auto& seg : overlap_index.segments) {
            seg_coords.push_back(static_cast<int32_t>(seg.ax));
            seg_coords.push_back(static_cast<int32_t>(seg.ay));
            seg_coords.push_back(static_cast<int32_t>(seg.bx));
            seg_coords.push_back(static_cast<int32_t>(seg.by));
        }
        output->append_raw_edges(seg_coords.data(), overlap_index.segments.size(), nullptr);
    }

    output->finalize_writes();
    return output;
}

// Existing callers retain their rounding and degenerate-edge contract.
std::unique_ptr<davinci::api::EdgeSet> compute_intersections(
    davinci::api::EdgeSet& lhs, davinci::api::EdgeSet& rhs) {
    return compute_intersections(lhs,rhs,false);
}

} // namespace davinci::operations::detail
