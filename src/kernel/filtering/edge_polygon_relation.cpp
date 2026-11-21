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

#include "filtering/edge_relation.hpp"
#include "filtering/detail/edge_relation_dispatch.hpp"
#include "filtering/detail/edge_relation_primitives.hpp"

#include "bridge/edge_meet.hpp"
#include "bridge/rings.hpp"
#include "geometry/types.hpp"
#include "geometry/property_sidecar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using davinci::filtering::detail::BBox64;
using davinci::filtering::detail::CellGrid;
using davinci::filtering::detail::EdgeRelationKnownResult;
using davinci::filtering::detail::I128;
using davinci::filtering::detail::Segment64;
using davinci::filtering::detail::SeenEpoch;
using davinci::filtering::detail::UniformGridGeometry;
using davinci::filtering::detail::count_in_range;
using davinci::filtering::detail::edge_bbox64;
using davinci::filtering::detail::edges_share_any_point_i64;
using davinci::filtering::detail::orient_i64;
using davinci::filtering::detail::segment_bbox;
using davinci::filtering::detail::segment_bbox_overlaps;
using davinci::filtering::detail::select_by_edge_relation;
using davinci::filtering::detail::split_by_edge_relation;
using davinci::filtering::detail::stream_each_edge;

constexpr long double kParamEps = 1e-15L;

// Uniform-grid spatial index over both polygon boundary segments and ring bounding
// boxes. The segment cells drive the per-edge intersection sweep; the ring cells
// drive point-in-polygon queries so we never walk rings whose bbox doesn't even
// contain the query point.
struct PolyBoundaryIndex {
    // Per-segment endpoints in raw int64 coords. bboxes are derived on demand
    // from min/max of the four coordinates -- storing them separately would
    // double the memory footprint for the biggest array in the index.
    std::vector<Segment64> segments;
    std::vector<int32_t> segment_owner_idx;
    // Per-ring metadata: bbox + signed orientation flag for winding number math.
    std::vector<BBox64> ring_bboxes;
    std::vector<uint8_t> ring_is_positive;
    std::vector<int32_t> ring_owner_idx;

    // Shared uniform grid geometry; seg_grid and ring_grid both index into it.
    UniformGridGeometry geom;
    CellGrid seg_grid;
    CellGrid ring_grid;

    void build(const davinci::geometry::LayerPolygons& layer) {
        segments.clear();
        segment_owner_idx.clear();
        ring_bboxes.assign(layer.paths.size(), BBox64{});
        ring_is_positive.assign(layer.paths.size(), 0u);
        ring_owner_idx.assign(layer.paths.size(), -1);
        seg_grid.clear();
        ring_grid.clear();

        if (layer.paths.empty()) return;

        int64_t gmin_x = std::numeric_limits<int64_t>::max();
        int64_t gmin_y = std::numeric_limits<int64_t>::max();
        int64_t gmax_x = std::numeric_limits<int64_t>::min();
        int64_t gmax_y = std::numeric_limits<int64_t>::min();
        bool any = false;

        // First pass: count segments so we can reserve exactly once.
        size_t seg_count = 0;
        for (size_t r = 0; r < layer.paths.size(); ++r) {
            const auto& ring = layer.paths[r];
            if (ring.size() < 3) continue;
            const size_t n = ring.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % n];
                if (a.x != b.x || a.y != b.y) ++seg_count;
            }
        }
        segments.reserve(seg_count);
        segment_owner_idx.reserve(seg_count);

        const bool topology_valid = layer.has_valid_topology();
        for (size_t r = 0; r < layer.paths.size(); ++r) {
            const auto& ring = layer.paths[r];
            if (ring.size() < 3) continue;
            ring_is_positive[r] = static_cast<uint8_t>(Clipper2Lib::IsPositive(ring));
            int32_t owner = static_cast<int32_t>(r);
            if (topology_valid && r < layer.owner_idx.size()) {
                const int32_t candidate_owner = layer.owner_idx[r];
                if (candidate_owner >= 0 && static_cast<size_t>(candidate_owner) < layer.paths.size()) {
                    owner = candidate_owner;
                }
            }
            ring_owner_idx[r] = owner;
            BBox64 rb{};
            for (const auto& p : ring) {
                if (!rb.valid) {
                    rb.min_x = rb.max_x = p.x;
                    rb.min_y = rb.max_y = p.y;
                    rb.valid = true;
                } else {
                    rb.min_x = std::min<int64_t>(rb.min_x, p.x);
                    rb.min_y = std::min<int64_t>(rb.min_y, p.y);
                    rb.max_x = std::max<int64_t>(rb.max_x, p.x);
                    rb.max_y = std::max<int64_t>(rb.max_y, p.y);
                }
            }
            ring_bboxes[r] = rb;
            if (rb.valid) {
                gmin_x = std::min(gmin_x, rb.min_x);
                gmin_y = std::min(gmin_y, rb.min_y);
                gmax_x = std::max(gmax_x, rb.max_x);
                gmax_y = std::max(gmax_y, rb.max_y);
                any = true;
            }
            const size_t n = ring.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % n];
                if (a.x == b.x && a.y == b.y) continue;
                segments.push_back(Segment64{a.x, a.y, b.x, b.y});
                segment_owner_idx.push_back(owner);
            }
        }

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
        std::vector<uint32_t> seg_counts(cell_count, 0);
        std::vector<uint32_t> ring_counts(cell_count, 0);

        for (const auto& seg : segments) {
            const BBox64 sb = segment_bbox(seg);
            geom.walk_bbox_cells(sb.min_x, sb.min_y, sb.max_x, sb.max_y,
                [&](size_t cell_idx) { ++seg_counts[cell_idx]; });
        }
        for (const auto& rb : ring_bboxes) {
            if (!rb.valid) continue;
            geom.walk_bbox_cells(rb.min_x, rb.min_y, rb.max_x, rb.max_y,
                [&](size_t cell_idx) { ++ring_counts[cell_idx]; });
        }

        auto build_grid = [](CellGrid& grid, std::vector<uint32_t>& counts) {
            grid.offsets.assign(counts.size() + 1u, 0u);
            uint64_t total = 0;
            for (size_t i = 0; i < counts.size(); ++i) {
                total += counts[i];
                if (total > std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("edge-polygon relation grid has too many cell entries");
                }
                grid.offsets[i + 1u] = static_cast<uint32_t>(total);
            }
            grid.entries.assign(static_cast<size_t>(total), 0);
            for (size_t i = 0; i < counts.size(); ++i) {
                counts[i] = grid.offsets[i];
            }
        };

        build_grid(seg_grid, seg_counts);
        build_grid(ring_grid, ring_counts);

        for (int32_t s = 0; s < static_cast<int32_t>(segments.size()); ++s) {
            const BBox64 sb = segment_bbox(segments[static_cast<size_t>(s)]);
            geom.walk_bbox_cells(sb.min_x, sb.min_y, sb.max_x, sb.max_y,
                [&](size_t cell_idx) { seg_grid.entries[seg_counts[cell_idx]++] = s; });
        }
        for (int32_t r = 0; r < static_cast<int32_t>(ring_bboxes.size()); ++r) {
            const auto& rb = ring_bboxes[static_cast<size_t>(r)];
            if (!rb.valid) continue;
            geom.walk_bbox_cells(rb.min_x, rb.min_y, rb.max_x, rb.max_y,
                [&](size_t cell_idx) { ring_grid.entries[ring_counts[cell_idx]++] = r; });
        }
    }

    template <typename Callback>
    void grid_walk(const BBox64& q, Callback&& cb) const {
        if (!geom.query_intersects(q)) return;
        geom.walk_bbox_cells(q.min_x, q.min_y, q.max_x, q.max_y, std::forward<Callback>(cb));
    }
};

void collect_grid_candidates(
    const PolyBoundaryIndex& idx,
    const CellGrid& grid,
    const BBox64& q,
    SeenEpoch& seen,
    std::vector<int32_t>& out
) {
    out.clear();
    if (grid.empty()) {
        return;
    }
    seen.begin_query();
    idx.grid_walk(q, [&](size_t cell) {
        const uint32_t begin = grid.offsets[cell];
        const uint32_t end = grid.offsets[cell + 1u];
        for (uint32_t i = begin; i < end; ++i) {
            const int32_t entry = grid.entries[i];
            if (entry < 0) continue;
            if (!seen.mark(static_cast<size_t>(entry))) continue;
            out.push_back(entry);
        }
    });
}

enum class PointRelation : uint8_t { Outside, Inside, OnBoundary };

inline bool point_on_segment_ld(long double px, long double py,
                                long double ax, long double ay,
                                long double bx, long double by) {
    const long double dx = bx - ax;
    const long double dy = by - ay;
    const long double cross = (px - ax) * dy - (py - ay) * dx;
    const long double tol = 1e-9L * (std::abs(dx) + std::abs(dy) + 1.0L);
    if (std::abs(cross) > tol) return false;
    const long double min_x = std::min(ax, bx) - tol;
    const long double max_x = std::max(ax, bx) + tol;
    const long double min_y = std::min(ay, by) - tol;
    const long double max_y = std::max(ay, by) + tol;
    return px >= min_x && px <= max_x && py >= min_y && py <= max_y;
}

struct RingPointInfo {
    bool on_boundary = false;
    int local_winding = 0;
};

// Classifies (px, py) against a single ring `ridx`.
RingPointInfo classify_point_against_ring(
    long double px,
    long double py,
    const davinci::geometry::LayerPolygons& layer,
    const PolyBoundaryIndex& idx,
    int32_t ridx
) {
    RingPointInfo info;
    if (ridx < 0) return info;
    const size_t r = static_cast<size_t>(ridx);
    if (r >= layer.paths.size()) return info;
    const auto& ring = layer.paths[r];
    if (ring.size() < 3) return info;
    const auto& bb = idx.ring_bboxes[r];
    if (bb.valid) {
        // Skip rings whose bbox can't contain the query point. The 0.5L slack
        // keeps points that sit exactly on the bbox edge classified as
        // OnBoundary rather than missed entirely.
        if (px < static_cast<long double>(bb.min_x) - 0.5L ||
            px > static_cast<long double>(bb.max_x) + 0.5L ||
            py < static_cast<long double>(bb.min_y) - 0.5L ||
            py > static_cast<long double>(bb.max_y) + 0.5L) {
            return info;
        }
    }
    const size_t n = ring.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& a = ring[i];
        const auto& b = ring[(i + 1) % n];
        if (a.x == b.x && a.y == b.y) continue;
        const long double ax = static_cast<long double>(a.x);
        const long double ay = static_cast<long double>(a.y);
        const long double bx = static_cast<long double>(b.x);
        const long double by = static_cast<long double>(b.y);
        if (point_on_segment_ld(px, py, ax, ay, bx, by)) {
            info.on_boundary = true;
            return info;
        }
        if (ay <= py) {
            if (by > py) {
                const long double cross =
                    (bx - ax) * (py - ay) - (by - ay) * (px - ax);
                if (cross > 0.0L) ++info.local_winding;
            }
        } else if (by <= py) {
            const long double cross =
                (bx - ax) * (py - ay) - (by - ay) * (px - ax);
            if (cross < 0.0L) --info.local_winding;
        }
    }
    return info;
}

// Winding-number PIP restricted to a precomputed candidate ring list. Walks
// only rings whose bbox already overlapped the source edge's bbox and folds
// each ring's contribution into a single global winding.
PointRelation classify_point_against_candidates(
    long double px,
    long double py,
    const davinci::geometry::LayerPolygons& layer,
    const PolyBoundaryIndex& idx,
    const std::vector<int32_t>& candidate_rings
) {
    int winding = 0;
    bool on_boundary = false;
    for (int32_t ridx : candidate_rings) {
        const RingPointInfo info = classify_point_against_ring(px, py, layer, idx, ridx);
        if (info.on_boundary) {
            on_boundary = true;
            continue;
        }
        if (info.local_winding != 0) {
            winding += idx.ring_is_positive[static_cast<size_t>(ridx)] ? 1 : -1;
        }
    }
    if (on_boundary) return PointRelation::OnBoundary;
    return (winding != 0) ? PointRelation::Inside : PointRelation::Outside;
}

inline void append_t_safe(std::vector<long double>& ts, long double t) {
    if (!std::isfinite(static_cast<double>(t))) return;
    if (t < 0.0L) {
        if (t > -kParamEps) t = 0.0L; else return;
    }
    if (t > 1.0L) {
        if (t < 1.0L + kParamEps) t = 1.0L; else return;
    }
    ts.push_back(t);
}

inline void add_polygon_segment_split_ts(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    int64_t cx, int64_t cy, int64_t dx_, int64_t dy_,
    std::vector<long double>& ts
) {
    const int64_t ax = x1;
    const int64_t ay = y1;
    const int64_t bx = x2;
    const int64_t by = y2;

    const I128 o_c = orient_i64(ax, ay, bx, by, cx, cy);
    const I128 o_d = orient_i64(ax, ay, bx, by, dx_, dy_);

    // Collinear: project CD's endpoints onto AB's parametric axis and clip to
    // [0, 1]. Use the dominant axis of AB to keep the quotient well-conditioned.
    if (o_c == 0 && o_d == 0) {
        const int64_t r_x = bx - ax;
        const int64_t r_y = by - ay;
        long double tc, td;
        if (std::llabs(r_x) >= std::llabs(r_y)) {
            if (r_x == 0) return;
            tc = static_cast<long double>(cx - ax) / static_cast<long double>(r_x);
            td = static_cast<long double>(dx_ - ax) / static_cast<long double>(r_x);
        } else {
            if (r_y == 0) return;
            tc = static_cast<long double>(cy - ay) / static_cast<long double>(r_y);
            td = static_cast<long double>(dy_ - ay) / static_cast<long double>(r_y);
        }
        if (td < tc) std::swap(tc, td);
        const long double t0 = std::max<long double>(0.0L, tc);
        const long double t1 = std::min<long double>(1.0L, td);
        if (t1 - t0 > kParamEps) {
            append_t_safe(ts, t0);
            append_t_safe(ts, t1);
        }
        return;
    }

    if ((o_c < 0 && o_d < 0) || (o_c > 0 && o_d > 0)) return;

    const I128 sx = static_cast<I128>(dx_) - static_cast<I128>(cx);
    const I128 sy = static_cast<I128>(dy_) - static_cast<I128>(cy);
    const I128 denom = o_d - o_c;
    if (denom == 0) return;
    const I128 t_num =
        (static_cast<I128>(cx) - static_cast<I128>(ax)) * sy -
        (static_cast<I128>(cy) - static_cast<I128>(ay)) * sx;
    const long double t = static_cast<long double>(t_num) /
                          static_cast<long double>(denom);
    append_t_safe(ts, t);
}

// Per-edge scratch buffers held by the predicate so heap allocation is amortized
// across the whole primary-edge stream rather than per call.
struct EdgePolygonRelationScratch {
    std::vector<long double> split_t;
    std::vector<int32_t> candidate_segs;
    std::vector<int32_t> candidate_rings;
    std::vector<int32_t> point_owner_ids;
    std::vector<int32_t> point_owner_winding;
    std::vector<int32_t> interacting_owners;
    SeenEpoch seen_segs;
    SeenEpoch seen_rings;
    SeenEpoch seen_owners;
};

inline bool add_unique_interacting_owner(
    const PolyBoundaryIndex& idx,
    EdgePolygonRelationScratch& scratch,
    int32_t owner,
    int64_t& count,
    int64_t max_count
) {
    if (owner < 0 || static_cast<size_t>(owner) >= idx.ring_bboxes.size()) {
        return true;
    }
    if (!scratch.seen_owners.mark(static_cast<size_t>(owner))) {
        return true;
    }
    scratch.interacting_owners.push_back(owner);
    ++count;
    return count <= max_count;
}

void accumulate_point_owner_winding(
    EdgePolygonRelationScratch& scratch,
    int32_t owner,
    int winding_delta
) {
    for (size_t i = 0; i < scratch.point_owner_ids.size(); ++i) {
        if (scratch.point_owner_ids[i] == owner) {
            scratch.point_owner_winding[i] += winding_delta;
            return;
        }
    }
    scratch.point_owner_ids.push_back(owner);
    scratch.point_owner_winding.push_back(winding_delta);
}

bool add_point_interacting_owners(
    long double px,
    long double py,
    const davinci::geometry::LayerPolygons& layer,
    const PolyBoundaryIndex& idx,
    const std::vector<int32_t>& candidate_rings,
    EdgePolygonRelationScratch& scratch,
    int64_t& count,
    int64_t max_count
) {
    scratch.point_owner_ids.clear();
    scratch.point_owner_winding.clear();

    for (int32_t ridx : candidate_rings) {
        const RingPointInfo info = classify_point_against_ring(px, py, layer, idx, ridx);
        if (!info.on_boundary && info.local_winding == 0) continue;
        const size_t r = static_cast<size_t>(ridx);
        const int32_t owner = r < idx.ring_owner_idx.size()
            ? idx.ring_owner_idx[r]
            : static_cast<int32_t>(r);
        if (info.on_boundary) {
            if (!add_unique_interacting_owner(idx, scratch, owner, count, max_count)) {
                return false;
            }
        } else {  // local_winding != 0
            accumulate_point_owner_winding(
                scratch,
                owner,
                idx.ring_is_positive[r] ? 1 : -1
            );
        }
    }

    for (size_t i = 0; i < scratch.point_owner_ids.size(); ++i) {
        if (scratch.point_owner_winding[i] != 0) {
            if (!add_unique_interacting_owner(
                    idx, scratch, scratch.point_owner_ids[i], count, max_count)) {
                return false;
            }
        }
    }
    return true;
}

// Bbox + ring/segment candidate collection shared by Inside/Outside/Interacting
BBox64 prepare_polygon_edge_candidates(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    const PolyBoundaryIndex& idx,
    EdgePolygonRelationScratch& scratch
) {
    const BBox64 q = edge_bbox64(x1, y1, x2, y2);
    collect_grid_candidates(idx, idx.ring_grid, q, scratch.seen_rings, scratch.candidate_rings);
    if (scratch.candidate_rings.empty() || (x1 == x2 && y1 == y2)) {
        return q;
    }
    collect_grid_candidates(idx, idx.seg_grid, q, scratch.seen_segs, scratch.candidate_segs);
    return q;
}

// Builds the deduplicated subspan split-point list for primary edge AB.
void build_polygon_edge_split_points(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    const BBox64& q,
    const PolyBoundaryIndex& idx,
    EdgePolygonRelationScratch& scratch
) {
    auto& split_t = scratch.split_t;
    split_t.clear();
    split_t.push_back(0.0L);
    split_t.push_back(1.0L);

    for (int32_t s : scratch.candidate_segs) {
        if (s < 0 || static_cast<size_t>(s) >= idx.segments.size()) continue;
        const auto& seg = idx.segments[static_cast<size_t>(s)];
        if (!segment_bbox_overlaps(seg, q)) continue;
        add_polygon_segment_split_ts(
            x1, y1, x2, y2, seg.ax, seg.ay, seg.bx, seg.by, split_t);
    }

    std::sort(split_t.begin(), split_t.end());
    size_t out = 0;
    for (size_t i = 0; i < split_t.size(); ++i) {
        if (out == 0 || std::abs(split_t[i] - split_t[out - 1u]) > kParamEps) {
            split_t[out++] = split_t[i];
        }
    }
    split_t.resize(out);
}

int64_t edge_interacting_polygon_count(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    const davinci::geometry::LayerPolygons& layer,
    const PolyBoundaryIndex& idx,
    EdgePolygonRelationScratch& scratch,
    int64_t max_count
) {
    int64_t count = 0;
    scratch.interacting_owners.clear();

    const BBox64 q = prepare_polygon_edge_candidates(x1, y1, x2, y2, idx, scratch);
    if (scratch.candidate_rings.empty()) {
        return 0;
    }

    scratch.seen_owners.begin_query();

    if (x1 == x2 && y1 == y2) {
        add_point_interacting_owners(
            static_cast<long double>(x1),
            static_cast<long double>(y1),
            layer,
            idx,
            scratch.candidate_rings,
            scratch,
            count,
            max_count
        );
        return count;
    }

    // Direct segment-vs-edge hits: owners whose boundary actually touches AB
    // can be recorded without needing to walk subspan midpoints. Early-exits
    // when the cumulative count would overshoot max_count.
    const int64_t ax_i = x1;
    const int64_t ay_i = y1;
    const int64_t bx_i = x2;
    const int64_t by_i = y2;
    for (int32_t s : scratch.candidate_segs) {
        if (s < 0 || static_cast<size_t>(s) >= idx.segments.size()) continue;
        const auto& seg = idx.segments[static_cast<size_t>(s)];
        if (!segment_bbox_overlaps(seg, q)) continue;
        if (!edges_share_any_point_i64(
                ax_i, ay_i, bx_i, by_i, seg.ax, seg.ay, seg.bx, seg.by)) {
            continue;
        }
        const int32_t owner = static_cast<size_t>(s) < idx.segment_owner_idx.size()
            ? idx.segment_owner_idx[static_cast<size_t>(s)]
            : -1;
        if (!add_unique_interacting_owner(idx, scratch, owner, count, max_count)) {
            return count;
        }
    }

    build_polygon_edge_split_points(x1, y1, x2, y2, q, idx, scratch);
    auto& split_t = scratch.split_t;
    if (split_t.size() < 2u) {
        return count;
    }

    const long double ax = static_cast<long double>(x1);
    const long double ay = static_cast<long double>(y1);
    const long double dx = static_cast<long double>(x2) - ax;
    const long double dy = static_cast<long double>(y2) - ay;
    for (size_t i = 0; i + 1u < split_t.size(); ++i) {
        const long double t0 = split_t[i];
        const long double t1 = split_t[i + 1u];
        if ((t1 - t0) <= kParamEps) continue;
        const long double mid_t = (t0 + t1) * 0.5L;
        if (!add_point_interacting_owners(
                ax + dx * mid_t,
                ay + dy * mid_t,
                layer,
                idx,
                scratch.candidate_rings,
                scratch,
                count,
                max_count)) {
            return count;
        }
    }
    return count;
}


std::vector<std::vector<int32_t>> build_owner_groups(
    const davinci::geometry::LayerPolygons& layer
) {
    std::vector<std::vector<int32_t>> groups(layer.paths.size());
    const bool topology_valid = layer.has_valid_topology();
    for (size_t i = 0; i < layer.paths.size(); ++i) {
        int32_t owner = static_cast<int32_t>(i);
        if (topology_valid && i < layer.owner_idx.size()) {
            const int32_t candidate_owner = layer.owner_idx[i];
            if (candidate_owner >= 0 && static_cast<size_t>(candidate_owner) < layer.paths.size()) {
                owner = candidate_owner;
            }
        }
        groups[static_cast<size_t>(owner)].push_back(static_cast<int32_t>(i));
    }
    return groups;
}

davinci::geometry::LayerPolygons materialize_selected_polygon_owners(
    const davinci::geometry::LayerPolygons& source,
    const std::vector<std::vector<int32_t>>& groups,
    const std::vector<uint8_t>& keep_group
) {
    davinci::geometry::LayerPolygons out;
    out.layer_key = source.layer_key;
    if (source.paths.empty() || groups.empty() || keep_group.empty()) {
        return out;
    }

    std::vector<uint8_t> selected_path(source.paths.size(), 0u);
    for (size_t g = 0; g < groups.size() && g < keep_group.size(); ++g) {
        if (!keep_group[g]) continue;
        for (int32_t idx : groups[g]) {
            if (idx >= 0 && static_cast<size_t>(idx) < selected_path.size()) {
                selected_path[static_cast<size_t>(idx)] = 1u;
            }
        }
    }

    size_t selected_count = 0;
    for (size_t i = 0; i < selected_path.size(); ++i) {
        if (selected_path[i] && source.paths[i].size() >= 3) ++selected_count;
    }
    if (selected_count == 0) {
        return out;
    }

    out.paths.reserve(selected_count);
    out.parent_idx.assign(selected_count, -1);
    out.owner_idx.assign(selected_count, -1);

    std::vector<int32_t> old_to_new(source.paths.size(), -1);
    int32_t next_new = 0;
    for (size_t i = 0; i < source.paths.size(); ++i) {
        if (!selected_path[i] || source.paths[i].size() < 3) continue;
        old_to_new[i] = next_new++;
        out.paths.push_back(source.paths[i]);
    }

    const bool topology_valid = source.has_valid_topology();
    for (size_t old_idx = 0; old_idx < source.paths.size(); ++old_idx) {
        const int32_t new_idx = old_to_new[old_idx];
        if (new_idx < 0) continue;

        int32_t parent = -1;
        int32_t owner = new_idx;
        if (topology_valid) {
            parent = source.parent_idx[old_idx];
            if (parent >= 0 && static_cast<size_t>(parent) < old_to_new.size()) {
                parent = old_to_new[static_cast<size_t>(parent)];
            } else {
                parent = -1;
            }

            owner = source.owner_idx[old_idx];
            if (owner >= 0 && static_cast<size_t>(owner) < old_to_new.size()) {
                owner = old_to_new[static_cast<size_t>(owner)];
            } else {
                owner = new_idx;
            }
            if (owner < 0) owner = new_idx;
        }

        out.parent_idx[static_cast<size_t>(new_idx)] = parent;
        out.owner_idx[static_cast<size_t>(new_idx)] = owner;
    }

    out.topology_valid = true;
    davinci::geometry::properties::copy_selected_path_properties(
        out,
        source,
        old_to_new,
        "edge polygon pull_interacting materialize_selected_polygon_owners"
    );
    return out;
}

enum class EdgePolygonSubspanPolicy : uint8_t { Inside, Outside };

// Classifies the primary edge AB under `policy`. Inside and Outside share the
// candidate bbox/ring/seg collection (prepare_polygon_edge_candidates) and the
// subspan split-point construction (build_polygon_edge_split_points); they
// differ only in which midpoint relation disqualifies the edge.
bool edge_matches_polygon_subspans(
    int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    const davinci::geometry::LayerPolygons& layer,
    const PolyBoundaryIndex& idx,
    EdgePolygonRelationScratch& scratch,
    EdgePolygonSubspanPolicy policy
) {
    // Outside trivially matches when the edge bbox doesn't touch any ring;
    // Inside has no candidate area in that case so it rejects.
    const bool default_no_contact = (policy == EdgePolygonSubspanPolicy::Outside);

    const BBox64 q = prepare_polygon_edge_candidates(x1, y1, x2, y2, idx, scratch);
    if (scratch.candidate_rings.empty()) {
        return default_no_contact;
    }

    if (x1 == x2 && y1 == y2) {
        const auto rel = classify_point_against_candidates(
            static_cast<long double>(x1),
            static_cast<long double>(y1),
            layer, idx, scratch.candidate_rings);
        switch (policy) {
        case EdgePolygonSubspanPolicy::Inside:  return rel == PointRelation::Inside;
        case EdgePolygonSubspanPolicy::Outside: return rel != PointRelation::Inside;
        }
        return false;
    }

    build_polygon_edge_split_points(x1, y1, x2, y2, q, idx, scratch);
    auto& split_t = scratch.split_t;
    if (split_t.size() < 2u) {
        return default_no_contact;
    }

    const long double ax = static_cast<long double>(x1);
    const long double ay = static_cast<long double>(y1);
    const long double dx_ = static_cast<long double>(x2) - ax;
    const long double dy_ = static_cast<long double>(y2) - ay;

    for (size_t i = 0; i + 1u < split_t.size(); ++i) {
        const long double t0 = split_t[i];
        const long double t1 = split_t[i + 1u];
        if ((t1 - t0) <= kParamEps) continue;
        const long double mid_t = (t0 + t1) * 0.5L;
        const long double mx = ax + dx_ * mid_t;
        const long double my = ay + dy_ * mid_t;
        const auto rel = classify_point_against_candidates(
            mx, my, layer, idx, scratch.candidate_rings);
        switch (policy) {
        case EdgePolygonSubspanPolicy::Inside:
            if (rel == PointRelation::Outside) return false;
            break;
        case EdgePolygonSubspanPolicy::Outside:
            if (rel == PointRelation::Inside) return false;
            break;
        }
    }
    return true;
}

struct EdgePolygonRelationPredicate {
    const davinci::geometry::LayerPolygons& layer;
    PolyBoundaryIndex index;
    EdgePolygonRelationScratch scratch;
    davinci::filtering::EdgeRelationMode mode;
    EdgePolygonSubspanPolicy subspan_policy;  // unused when mode == Interacting
    int64_t min_count;
    int64_t max_count;
    // Empty layer disposition: Outside trivially matches every edge,
    // Inside / Interacting reject every edge (no polygon area to relate to).
    bool match_when_empty_layer;

    EdgePolygonRelationPredicate(
        const davinci::geometry::LayerPolygons& secondary,
        davinci::filtering::EdgeRelationMode mode_,
        int64_t min_count_,
        int64_t max_count_
    )
        : layer(secondary),
          mode(mode_),
          subspan_policy(EdgePolygonSubspanPolicy::Inside),
          min_count(min_count_),
          max_count(max_count_),
          match_when_empty_layer(false) {
        switch (mode) {
        case davinci::filtering::EdgeRelationMode::Inside:
            subspan_policy = EdgePolygonSubspanPolicy::Inside;
            match_when_empty_layer = false;
            break;
        case davinci::filtering::EdgeRelationMode::Outside:
            subspan_policy = EdgePolygonSubspanPolicy::Outside;
            match_when_empty_layer = true;
            break;
        case davinci::filtering::EdgeRelationMode::Interacting:
            match_when_empty_layer = count_in_range(0, min_count, max_count);
            break;
        default:
            throw std::runtime_error("unsupported edge-polygon relation mode");
        }
        index.build(layer);
        scratch.seen_segs.reset_size(index.segments.size());
        scratch.seen_rings.reset_size(index.ring_bboxes.size());
        scratch.seen_owners.reset_size(index.ring_bboxes.size());
    }

    EdgeRelationKnownResult known_result() const {
        if (layer.paths.empty() || index.ring_grid.empty()) {
            return match_when_empty_layer ? EdgeRelationKnownResult::AllMatch
                                          : EdgeRelationKnownResult::NoMatch;
        }
        return EdgeRelationKnownResult::Unknown;
    }

    bool operator()(int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
        if (mode == davinci::filtering::EdgeRelationMode::Interacting) {
            const int64_t count = edge_interacting_polygon_count(
                x1, y1, x2, y2, layer, index, scratch, max_count);
            return count_in_range(count, min_count, max_count);
        }
        return edge_matches_polygon_subspans(
            x1, y1, x2, y2, layer, index, scratch, subspan_policy);
    }
};

} // namespace

namespace davinci::filtering {

std::unique_ptr<api::EdgeSet> select_by_edge_polygon_relation_mode(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    EdgeRelationMode mode,
    EdgeRelationSelection selection,
    int64_t min_count,
    int64_t max_count
) {
    EdgePolygonRelationPredicate predicate(secondary, mode, min_count, max_count);
    return select_by_edge_relation(primary, predicate, selection);
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
split_by_edge_polygon_relation_mode(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    EdgeRelationMode mode,
    int64_t min_count,
    int64_t max_count
) {
    EdgePolygonRelationPredicate predicate(secondary, mode, min_count, max_count);
    return split_by_edge_relation(primary, predicate);
}

std::vector<uint8_t> compute_interacting_owner_keep_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
) {
    if (secondary.paths.empty()) {
        return {};
    }

    // THE UN-COUNTED WINDOW (interacting / not_interacting with no count) asks only whether
    // some edge meets each polygon: the parallel, indexed meet answers that, and stops
    // testing a polygon once found. On caravel_180014fb's metal1 against its 8.07 M short
    // edges this path took 461 s at one CPU; a counted window still counts below.
    if (min_count == 1 && max_count == std::numeric_limits<int64_t>::max()) {
        std::vector<int32_t> rows;
        bridge::edges_from_edge_set(primary, false, rows);
        std::vector<uint8_t> found = bridge::polygons_meeting_edges(secondary, rows);
        if (!found.empty()) {
            return found;  // by hull path index, which is the owner index the callers group by
        }
    }

    PolyBoundaryIndex index;
    index.build(secondary);
    if (index.ring_grid.empty()) {
        // No indexable rings: let the caller decide the degenerate fallback.
        return {};
    }

    EdgePolygonRelationScratch scratch;
    scratch.seen_segs.reset_size(index.segments.size());
    scratch.seen_rings.reset_size(index.ring_bboxes.size());
    scratch.seen_owners.reset_size(index.ring_bboxes.size());

    std::vector<int64_t> counts(secondary.paths.size(), 0);
    stream_each_edge(
        primary,
        [&](int32_t x1, int32_t y1, int32_t x2, int32_t y2, size_t) {
            edge_interacting_polygon_count(
                x1,
                y1,
                x2,
                y2,
                secondary,
                index,
                scratch,
                std::numeric_limits<int64_t>::max()
            );
            for (int32_t owner : scratch.interacting_owners) {
                if (owner < 0 || static_cast<size_t>(owner) >= counts.size()) continue;
                int64_t& count = counts[static_cast<size_t>(owner)];
                if (count <= max_count) ++count;
            }
        }
    );

    const auto groups = build_owner_groups(secondary);
    std::vector<uint8_t> keep_group(groups.size(), 0u);
    for (size_t owner = 0; owner < groups.size() && owner < counts.size(); ++owner) {
        keep_group[owner] = static_cast<uint8_t>(count_in_range(counts[owner], min_count, max_count));
    }
    return keep_group;
}

geometry::LayerPolygons pull_interacting_polygons_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
) {
    geometry::LayerPolygons out;
    out.layer_key = secondary.layer_key;
    if (secondary.paths.empty()) {
        return out;
    }

    std::vector<uint8_t> keep_group =
        compute_interacting_owner_keep_by_edge_relation(primary, secondary, min_count, max_count);
    if (keep_group.empty()) {
        // No indexable rings: preserve the historical fast path where a count of
        // zero in range pulls the whole secondary, otherwise nothing.
        return count_in_range(0, min_count, max_count) ? secondary : std::move(out);
    }

    return materialize_selected_polygon_owners(secondary, build_owner_groups(secondary), keep_group);
}

std::pair<geometry::LayerPolygons, geometry::LayerPolygons>
split_interacting_polygons_by_edge_relation(
    api::EdgeSet& primary,
    const geometry::LayerPolygons& secondary,
    int64_t min_count,
    int64_t max_count
) {
    geometry::LayerPolygons matched;
    geometry::LayerPolygons unmatched;
    matched.layer_key = secondary.layer_key;
    unmatched.layer_key = secondary.layer_key;
    if (secondary.paths.empty()) {
        return {std::move(matched), std::move(unmatched)};
    }

    std::vector<uint8_t> keep_group =
        compute_interacting_owner_keep_by_edge_relation(primary, secondary, min_count, max_count);
    if (keep_group.empty()) {
        if (count_in_range(0, min_count, max_count)) {
            matched = secondary;
        } else {
            unmatched = secondary;
        }
        return {std::move(matched), std::move(unmatched)};
    }

    std::vector<uint8_t> reject_group(keep_group.size(), 0u);
    for (size_t i = 0; i < keep_group.size(); ++i) {
        reject_group[i] = static_cast<uint8_t>(!keep_group[i]);
    }

    const auto groups = build_owner_groups(secondary);
    matched = materialize_selected_polygon_owners(secondary, groups, keep_group);
    unmatched = materialize_selected_polygon_owners(secondary, groups, reject_group);
    return {std::move(matched), std::move(unmatched)};
}

} // namespace davinci::filtering
