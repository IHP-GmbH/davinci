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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <clipper2/clipper.h>

namespace davinci::geometry {

// Collapse of sub-pixel crossing overhangs in union output, to the
// reference DRC tool's answer.
//
// The reference's merged answers behave as a snap-rounded union (the
// textbook "hot pixel" rule): every edge crossing defines a hot pixel, the
// 1-DBU square centred on the rounded crossing point, and an edge passing
// through the OPEN square of a hot pixel is taken through its centre. When
// one polygon overhangs another by less than ~half a DBU at a crossing,
// that collapses the overhang to zero area, where plain nearest-integer
// vertex rounding keeps a half-DBU^2 spike (gf180 SB.14a). Whether a spike
// goes depends on the EXACT (pre-round) crossing positions -- probes exist
// whose rounded output is identical yet the reference keeps one and drops
// the other -- so the exact union inputs must take part in the decision.
//
// Applying the rule as one global pass over the union INPUTS over-applies
// it: crossings elsewhere moved by 1 DBU and needle slivers split off
// (regressed gf180 MDN.11/MDN.12). This pass therefore leaves the union
// itself untouched and post-filters the OUTPUT: it finds micro-spike
// vertices (wedge tips hanging on <=1-DBU^2 triangles), reconstructs the
// exact wedge/boundary crossings from the original inputs, and deletes the
// tip only when a wedge edge passes through the open hot-pixel square of
// the opposite crossing -- the drop rule the probes measured. Anything it
// cannot positively match is kept, so every other vertex of the union is
// bit-identical to the plain result.

namespace union_snap_detail {

inline __int128 cross_2d(int64_t ux, int64_t uy, int64_t vx, int64_t vy) noexcept {
    return static_cast<__int128>(ux) * vy - static_cast<__int128>(uy) * vx;
}

struct ExactCrossing {
    // intersection point as exact rationals (x_num/den, y_num/den), den > 0
    __int128 x_num = 0;
    __int128 y_num = 0;
    __int128 den = 1;
};

// Exact round-half-away-from-zero of num/den (den > 0), matching the
// rounding Clipper2 applies to crossing vertices.
inline int64_t round_div_half_away(__int128 num, __int128 den) noexcept {
    if (num >= 0) {
        return static_cast<int64_t>((2 * num + den) / (2 * den));
    }
    return static_cast<int64_t>(-((-2 * num + den) / (2 * den)));
}

struct SnapEdge {
    int64_t ax = 0, ay = 0, bx = 0, by = 0;
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    size_t path_idx = 0;
};

// Proper interior-interior crossing of two segments (exact).
inline bool proper_crossing(const SnapEdge& e1,
                            const SnapEdge& e2,
                            ExactCrossing& out) noexcept {
    const int64_t d1x = e1.bx - e1.ax;
    const int64_t d1y = e1.by - e1.ay;
    const int64_t d2x = e2.bx - e2.ax;
    const int64_t d2y = e2.by - e2.ay;

    __int128 denom = cross_2d(d1x, d1y, d2x, d2y);
    if (denom == 0) {
        return false;
    }
    const int64_t ex = e2.ax - e1.ax;
    const int64_t ey = e2.ay - e1.ay;
    __int128 t_num = cross_2d(ex, ey, d2x, d2y);
    __int128 u_num = cross_2d(ex, ey, d1x, d1y);
    if (denom < 0) {
        denom = -denom;
        t_num = -t_num;
        u_num = -u_num;
    }
    if (t_num <= 0 || t_num >= denom || u_num <= 0 || u_num >= denom) {
        return false;
    }
    out.x_num = static_cast<__int128>(e1.ax) * denom + t_num * d1x;
    out.y_num = static_cast<__int128>(e1.ay) * denom + t_num * d1y;
    out.den = denom;
    return true;
}

// Does the segment intersect the OPEN unit square centered on `c`?
// Separating-axis test in doubled coordinates so the +-0.5 square walls
// stay integral; every comparison is exact (__int128). Open-box semantics:
// boundary-only contact does not capture, which matches the probed 
// keep/drop threshold (a crossing exactly 0.5 DBU off an edge keeps it).
inline bool segment_hits_open_unit_box(const SnapEdge& e,
                                       const Clipper2Lib::Point64& c) noexcept {
    const __int128 ax = 2 * static_cast<__int128>(e.ax);
    const __int128 ay = 2 * static_cast<__int128>(e.ay);
    const __int128 bx = 2 * static_cast<__int128>(e.bx);
    const __int128 by = 2 * static_cast<__int128>(e.by);
    const __int128 left = 2 * static_cast<__int128>(c.x) - 1;
    const __int128 right = 2 * static_cast<__int128>(c.x) + 1;
    const __int128 bottom = 2 * static_cast<__int128>(c.y) - 1;
    const __int128 top = 2 * static_cast<__int128>(c.y) + 1;

    // Axis-aligned separation (strict: touching a wall is outside).
    if (std::max(ax, bx) <= left || std::min(ax, bx) >= right ||
        std::max(ay, by) <= bottom || std::min(ay, by) >= top) {
        return false;
    }

    // Segment-normal separation: all four corners strictly on one side of
    // the segment line means no interior contact.
    const __int128 dx = bx - ax;
    const __int128 dy = by - ay;
    bool has_pos = false;
    bool has_neg = false;
    const __int128 corner_x[2] = {left, right};
    const __int128 corner_y[2] = {bottom, top};
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            const __int128 side = dx * (corner_y[iy] - ay) - dy * (corner_x[ix] - ax);
            if (side > 0) has_pos = true;
            if (side < 0) has_neg = true;
        }
    }
    return has_pos && has_neg;
}

// Sparse uniform grid over the union input edges, built lazily on the
// first micro-spike candidate (most unions never pay for it).
struct InputEdgeGrid {
    std::vector<SnapEdge> edges;
    std::vector<std::vector<int32_t>> cells;
    int64_t min_x = 0, min_y = 0;
    int64_t cell = 1;
    int nx = 1, ny = 1;
    bool built = false;

    void build(const Clipper2Lib::Paths64& paths) {
        built = true;
        int64_t g_min_x = std::numeric_limits<int64_t>::max();
        int64_t g_min_y = std::numeric_limits<int64_t>::max();
        int64_t g_max_x = std::numeric_limits<int64_t>::min();
        int64_t g_max_y = std::numeric_limits<int64_t>::min();
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            const size_t n = path.size();
            for (size_t v = 0; v < n; ++v) {
                const auto& a = path[v];
                const auto& b = path[(v + 1) % n];
                if (a.x == b.x && a.y == b.y) continue;
                SnapEdge e;
                e.ax = a.x; e.ay = a.y; e.bx = b.x; e.by = b.y;
                e.min_x = std::min(a.x, b.x); e.max_x = std::max(a.x, b.x);
                e.min_y = std::min(a.y, b.y); e.max_y = std::max(a.y, b.y);
                e.path_idx = i;
                edges.push_back(e);
                g_min_x = std::min(g_min_x, e.min_x);
                g_min_y = std::min(g_min_y, e.min_y);
                g_max_x = std::max(g_max_x, e.max_x);
                g_max_y = std::max(g_max_y, e.max_y);
            }
        }
        if (edges.empty()) {
            cells.assign(1, {});
            return;
        }
        min_x = g_min_x;
        min_y = g_min_y;
        const int64_t span_x = std::max<int64_t>(1, g_max_x - g_min_x + 1);
        const int64_t span_y = std::max<int64_t>(1, g_max_y - g_min_y + 1);
        const int64_t target_cells = std::max<int64_t>(
            16, std::min<int64_t>(262144, static_cast<int64_t>(edges.size()) * 4));
        double cell_d = std::sqrt(static_cast<double>(span_x) * static_cast<double>(span_y) /
                                  static_cast<double>(target_cells));
        if (!std::isfinite(cell_d) || cell_d < 1.0) cell_d = 1.0;
        cell = static_cast<int64_t>(cell_d) + 1;
        nx = static_cast<int>((span_x + cell - 1) / cell);
        ny = static_cast<int>((span_y + cell - 1) / cell);
        constexpr int64_t kMaxCells = 1'048'576;
        while (static_cast<int64_t>(nx) * ny > kMaxCells) {
            cell *= 2;
            nx = static_cast<int>((span_x + cell - 1) / cell);
            ny = static_cast<int>((span_y + cell - 1) / cell);
        }
        nx = std::max(nx, 1);
        ny = std::max(ny, 1);
        cells.assign(static_cast<size_t>(nx) * ny, {});
        for (size_t ei = 0; ei < edges.size(); ++ei) {
            const auto& e = edges[ei];
            int ix0 = static_cast<int>((e.min_x - min_x) / cell);
            int ix1 = static_cast<int>((e.max_x - min_x) / cell);
            int iy0 = static_cast<int>((e.min_y - min_y) / cell);
            int iy1 = static_cast<int>((e.max_y - min_y) / cell);
            ix0 = std::clamp(ix0, 0, nx - 1); ix1 = std::clamp(ix1, 0, nx - 1);
            iy0 = std::clamp(iy0, 0, ny - 1); iy1 = std::clamp(iy1, 0, ny - 1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                for (int gx = ix0; gx <= ix1; ++gx) {
                    cells[static_cast<size_t>(gy) * nx + gx].push_back(static_cast<int32_t>(ei));
                }
            }
        }
    }

    // Edges whose bbox comes within `slack` of point p.
    void query(int64_t px, int64_t py, int64_t slack, std::vector<int32_t>& out) const {
        out.clear();
        if (edges.empty()) return;
        int ix0 = static_cast<int>((px - slack - min_x) / cell);
        int ix1 = static_cast<int>((px + slack - min_x) / cell);
        int iy0 = static_cast<int>((py - slack - min_y) / cell);
        int iy1 = static_cast<int>((py + slack - min_y) / cell);
        ix0 = std::clamp(ix0, 0, nx - 1); ix1 = std::clamp(ix1, 0, nx - 1);
        iy0 = std::clamp(iy0, 0, ny - 1); iy1 = std::clamp(iy1, 0, ny - 1);
        for (int gy = iy0; gy <= iy1; ++gy) {
            for (int gx = ix0; gx <= ix1; ++gx) {
                for (int32_t ei : cells[static_cast<size_t>(gy) * nx + gx]) {
                    const auto& e = edges[static_cast<size_t>(ei)];
                    if (e.min_x > px + slack || e.max_x < px - slack ||
                        e.min_y > py + slack || e.max_y < py - slack) {
                        continue;
                    }
                    out.push_back(ei);
                }
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
};

// Decide whether the wedge tip at B (between output neighbors A and C)
// is a -collapsed sub-pixel overhang. E1/E2 are the input edges
// incident at B; the boundary edge is any edge of another input ring that
// properly crosses both, with crossings rounding exactly onto A and C.
inline bool wedge_tip_collapses(const SnapEdge& e1,
                                const SnapEdge& e2,
                                const std::vector<int32_t>& nearby,
                                const std::vector<SnapEdge>& edges,
                                size_t wedge_path,
                                const Clipper2Lib::Point64& a,
                                const Clipper2Lib::Point64& c) noexcept {
    ExactCrossing x1, x2;
    for (int32_t ei : nearby) {
        const SnapEdge& eb = edges[static_cast<size_t>(ei)];
        if (eb.path_idx == wedge_path) continue;
        if (!proper_crossing(e1, eb, x1) || !proper_crossing(e2, eb, x2)) {
            continue;
        }
        const Clipper2Lib::Point64 h1(round_div_half_away(x1.x_num, x1.den),
                                      round_div_half_away(x1.y_num, x1.den));
        const Clipper2Lib::Point64 h2(round_div_half_away(x2.x_num, x2.den),
                                      round_div_half_away(x2.y_num, x2.den));
        const bool matches = (h1 == a && h2 == c) || (h1 == c && h2 == a);
        if (!matches) continue;
        if (segment_hits_open_unit_box(e1, h2) || segment_hits_open_unit_box(e2, h1)) {
            return true;
        }
    }
    return false;
}

}  // namespace union_snap_detail

// Removes -collapsed sub-pixel overhang spikes from `merged`, the
// union of `inputs` (see file comment). Call right after the union of a
// sloped group; Manhattan groups cannot produce off-grid crossings, so
// callers gate on paths_have_sloped_edges and skip the scan entirely.
inline void collapse_subpixel_union_overhangs(const Clipper2Lib::Paths64& inputs,
                                              Clipper2Lib::Paths64& merged) {
    using namespace union_snap_detail;
    using Clipper2Lib::Point64;

    // A collapsible wedge needs edges from two different input rings within
    // 2 DBU of the tip, so only ring-bbox overlap zones matter. Staircase-45
    // rings are full of unit-step triples that pass the micro-spike gate;
    // this coarse pre-gate keeps them from ever touching the edge grid.
    struct PathBounds {
        int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
        bool valid = false;
    };
    std::vector<PathBounds> bounds;
    bool bounds_ready = false;
    auto near_two_paths = [&](const Point64& p) {
        if (!bounds_ready) {
            bounds_ready = true;
            bounds.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                if (inputs[i].size() < 2) continue;
                const auto r = Clipper2Lib::GetBounds(inputs[i]);
                bounds[i] = PathBounds{r.left, r.top, r.right, r.bottom, true};
            }
        }
        int hits = 0;
        for (const auto& bb : bounds) {
            if (!bb.valid) continue;
            if (p.x >= bb.min_x - 2 && p.x <= bb.max_x + 2 &&
                p.y >= bb.min_y - 2 && p.y <= bb.max_y + 2) {
                if (++hits >= 2) return true;
            }
        }
        return false;
    };

    InputEdgeGrid grid;
    std::vector<int32_t> nearby;
    std::vector<size_t> drop;

    for (auto& ring : merged) {
        const size_t n = ring.size();
        if (n < 4) continue;
        drop.clear();
        for (size_t i = 0; i < n; ++i) {
            const Point64& a = ring[(i + n - 1) % n];
            const Point64& b = ring[i];
            const Point64& c = ring[(i + 1) % n];
            // Micro-spike gate: wedge tip within 2 DBU of both neighbors,
            // hanging on a triangle of at most 1 DBU^2.
            if (std::llabs(b.x - a.x) > 2 || std::llabs(b.y - a.y) > 2 ||
                std::llabs(c.x - b.x) > 2 || std::llabs(c.y - b.y) > 2) {
                continue;
            }
            const __int128 area2 = cross_2d(b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y);
            if (area2 == 0 || area2 > 2 || area2 < -2) {
                continue;
            }
            if (!near_two_paths(b)) {
                continue;
            }
            if (!grid.built) {
                grid.build(inputs);
            }
            grid.query(b.x, b.y, 2, nearby);
            // The wedge edges are the two input edges meeting exactly at B.
            const SnapEdge* e1 = nullptr;
            const SnapEdge* e2 = nullptr;
            size_t wedge_path = 0;
            bool ambiguous = false;
            for (int32_t ei : nearby) {
                const SnapEdge& e = grid.edges[static_cast<size_t>(ei)];
                if ((e.ax == b.x && e.ay == b.y) || (e.bx == b.x && e.by == b.y)) {
                    if (e1 == nullptr) {
                        e1 = &e;
                        wedge_path = e.path_idx;
                    } else if (e2 == nullptr && e.path_idx == wedge_path) {
                        e2 = &e;
                    } else {
                        ambiguous = true;
                        break;
                    }
                }
            }
            if (ambiguous || e1 == nullptr || e2 == nullptr) {
                continue;
            }
            if (wedge_tip_collapses(*e1, *e2, nearby, grid.edges, wedge_path, a, c)) {
                drop.push_back(i);
            }
        }
        if (drop.empty()) continue;
        Clipper2Lib::Path64 rebuilt;
        rebuilt.reserve(n - drop.size());
        size_t cursor = 0;
        for (size_t i = 0; i < n; ++i) {
            if (cursor < drop.size() && drop[cursor] == i) {
                ++cursor;
                continue;
            }
            rebuilt.push_back(ring[i]);
        }
        ring = std::move(rebuilt);
    }
}

}  // namespace davinci::geometry
