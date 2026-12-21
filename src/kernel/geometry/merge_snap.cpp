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
#include "geometry/merge_snap.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace davinci::geometry {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

struct Pt {
    int64_t x = 0;
    int64_t y = 0;
};

inline bool pt_eq(const Pt& a, const Pt& b) noexcept {
    return a.x == b.x && a.y == b.y;
}

// The reference orders points by y first, then x.
inline bool pt_less(const Pt& a, const Pt& b) noexcept {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

inline __int128 cross(int64_t ax, int64_t ay, int64_t bx, int64_t by) noexcept {
    return static_cast<__int128>(ax) * by - static_cast<__int128>(ay) * bx;
}

inline __int128 abs128(__int128 v) noexcept {
    return v < 0 ? -v : v;
}

inline int sign128(__int128 v) noexcept {
    return (v > 0) - (v < 0);
}

// One edge in the reference's orientation (material on its right).
struct Edge {
    Pt p1;
    Pt p2;
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
    uint32_t ring = 0;
    // Index in the ring AS STORED of the endpoint that comes first there.
    uint32_t from = 0;
    bool sloped = false;
    bool reversed = false;  // p1 is the stored ring's later endpoint

    int64_t dx() const noexcept { return p2.x - p1.x; }
    int64_t dy() const noexcept { return p2.y - p1.y; }
    bool ortho() const noexcept { return p1.x == p2.x || p1.y == p2.y; }
};

inline bool edge_less(const Edge& a, const Edge& b) noexcept {
    return pt_less(a.p1, b.p1) || (pt_eq(a.p1, b.p1) && pt_less(a.p2, b.p2));
}

// Sign of cross(p2 - p1, p - p1): the reference's side_of.
inline int side_of(const Edge& e, const Pt& p) noexcept {
    return sign128(cross(e.dx(), e.dy(), p.x - e.p1.x, p.y - e.p1.y));
}

inline bool parallel(const Edge& a, const Edge& b) noexcept {
    return cross(a.dx(), a.dy(), b.dx(), b.dy()) == 0;
}

inline bool in_bbox(const Edge& e, const Pt& p) noexcept {
    return p.x >= e.min_x && p.x <= e.max_x && p.y >= e.min_y && p.y <= e.max_y;
}

// The reference's edge::contains: the point's distance to the line rounds to
// zero (strictly under half a dbu, in the same double arithmetic) and its
// projection falls within the edge, ends included.
inline bool contains_fuzzy(const Edge& e, const Pt& p) noexcept {
    const __int128 axb = cross(e.dx(), e.dy(), p.x - e.p1.x, p.y - e.p1.y);
    const double ddx = static_cast<double>(e.dx());
    const double ddy = static_cast<double>(e.dy());
    const double d = std::fabs(static_cast<double>(axb)) / std::sqrt(ddx * ddx + ddy * ddy);
    if (!(static_cast<int64_t>(d + 0.5) < 1)) {
        return false;
    }
    const __int128 s1 = static_cast<__int128>(p.x - e.p1.x) * e.dx() +
                        static_cast<__int128>(p.y - e.p1.y) * e.dy();
    const __int128 s2 = static_cast<__int128>(p.x - e.p2.x) * (-e.dx()) +
                        static_cast<__int128>(p.y - e.p2.y) * (-e.dy());
    return s1 >= 0 && s2 >= 0;
}

// The reference's crossed_by: e's ends on both sides of t's line, or on it.
inline bool crossed_by(const Edge& t, const Edge& e) noexcept {
    bool res = true;
    const int vsa = side_of(t, e.p1);
    if (vsa < 0) {
        res = false;
    } else if (vsa == 0) {
        return true;
    }
    const int vsb = side_of(t, e.p2);
    if (vsb > 0) {
        res = !res;
    } else if (vsb == 0) {
        return true;
    }
    return res;
}

// a*b/d rounded to the nearest integer, a tie towards minus infinity
// (the reference's div_exact; b >= 0, d > 0).
inline int64_t div_exact(int64_t a, __int128 b, __int128 d) noexcept {
    if (a < 0) {
        return -static_cast<int64_t>((static_cast<__int128>(-a) * b + d / 2) / d);
    }
    return static_cast<int64_t>((static_cast<__int128>(a) * b + (d - 1) / 2) / d);
}

inline bool ortho_point(const Edge& e) noexcept {
    return e.ortho();
}

// The reference's edge::intersect_point of t with e (t the smaller edge).
inline bool intersect_point(const Edge& t, const Edge& e, Pt& out) noexcept {
    if (t.max_x < e.min_x || e.max_x < t.min_x || t.max_y < e.min_y || e.max_y < t.min_y) {
        return false;
    }
    if (ortho_point(t) && ortho_point(e)) {
        out = Pt{std::max(t.min_x, e.min_x), std::max(t.min_y, e.min_y)};
        return true;
    }
    if (!crossed_by(t, e)) {
        return false;
    }
    bool res = true;
    bool ends_on_edge = false;
    const __int128 vsa = cross(e.dx(), e.dy(), t.p1.x - e.p1.x, t.p1.y - e.p1.y);
    if (vsa < 0) {
        res = false;
    } else if (vsa == 0) {
        ends_on_edge = true;
    }
    const __int128 vsb = cross(e.dx(), e.dy(), t.p2.x - e.p1.x, t.p2.y - e.p1.y);
    if (vsb > 0) {
        res = !res;
    } else if (vsb == 0) {
        ends_on_edge = true;
    }
    if (ends_on_edge) {
        if (contains_fuzzy(t, e.p1)) {
            out = e.p1;
        } else if (contains_fuzzy(t, e.p2)) {
            out = e.p2;
        } else if (contains_fuzzy(e, t.p1)) {
            out = t.p1;
        } else if (contains_fuzzy(e, t.p2)) {
            out = t.p2;
        } else {
            return false;
        }
        return true;
    }
    if (!res) {
        return false;
    }
    const __int128 vxa = abs128(vsa);
    const __int128 vxb = abs128(vsb);
    out = Pt{t.p1.x + div_exact(t.dx(), vxa, vxa + vxb), t.p1.y + div_exact(t.dy(), vxa, vxa + vxb)};
    return true;
}

inline bool safe_intersect_point(const Edge& a, const Edge& b, Pt& out) noexcept {
    return edge_less(a, b) ? intersect_point(a, b, out) : intersect_point(b, a, out);
}

inline bool is_point_on_exact(const Edge& e, const Pt& p) noexcept {
    if (!in_bbox(e, p)) {
        return false;
    }
    if (e.ortho()) {
        return true;
    }
    return side_of(e, p) == 0;
}

// The reference's is_point_on_fuzzy: not an end, inside the box, and the
// edge's line crosses the open unit pixel around the point -- a touch of the
// pixel's corner counts on one side of a falling edge only.
inline bool is_point_on_fuzzy(const Edge& e, const Pt& p) noexcept {
    if (pt_eq(p, e.p1) || pt_eq(p, e.p2)) {
        return false;
    }
    if (!in_bbox(e, p)) {
        return false;
    }
    if (e.ortho()) {
        return true;
    }
    const int64_t dx = e.dx();
    const int64_t dy = e.dy();
    bool with_equal = false;
    int64_t ox = -1;
    int64_t oy = 1;
    if ((dx < 0 && dy > 0) || (dx > 0 && dy < 0)) {
        ox = 1;
        with_equal = true;
    }
    __int128 a1 = 2 * cross(p.x - e.p1.x, p.y - e.p1.y, dx, dy);
    __int128 a2 = cross(ox, oy, dx, dy);
    if ((a1 < 0) == (a2 < 0)) {
        with_equal = false;
    }
    a1 = abs128(a1);
    a2 = abs128(a2);
    return a1 < a2 || (a1 == a2 && with_equal);
}

inline bool path_is_sloped(const Path64& path) noexcept {
    const size_t n = path.size();
    for (size_t i = 0; i < n; ++i) {
        const Point64& a = path[i];
        const Point64& b = path[(i + 1) % n];
        if (a.x != b.x && a.y != b.y) {
            return true;
        }
    }
    return false;
}

inline __int128 signed_area_2x(const Path64& path) noexcept {
    const size_t n = path.size();
    __int128 a = 0;
    for (size_t i = 0; i < n; ++i) {
        const Point64& p = path[i];
        const Point64& q = path[(i + 1) % n];
        a += cross(p.x - path[0].x, p.y - path[0].y, q.x - path[0].x, q.y - path[0].y);
    }
    return a;
}

// A uniform grid over the edges' boxes, each box widened by one dbu so an
// edge shares a cell with everything within half a dbu of it.
struct Grid {
    int64_t min_x = 0, min_y = 0, cell = 1;
    int nx = 1, ny = 1;
    std::vector<uint32_t> items;    // edge indices, cell by cell
    std::vector<uint32_t> starts;   // cells + 1 offsets into items
    std::vector<uint8_t> has_sloped;

    void build(const std::vector<Edge>& edges) {
        int64_t g_min_x = std::numeric_limits<int64_t>::max();
        int64_t g_min_y = std::numeric_limits<int64_t>::max();
        int64_t g_max_x = std::numeric_limits<int64_t>::min();
        int64_t g_max_y = std::numeric_limits<int64_t>::min();
        for (const Edge& e : edges) {
            g_min_x = std::min(g_min_x, e.min_x);
            g_min_y = std::min(g_min_y, e.min_y);
            g_max_x = std::max(g_max_x, e.max_x);
            g_max_y = std::max(g_max_y, e.max_y);
        }
        min_x = g_min_x - 1;
        min_y = g_min_y - 1;
        const int64_t span_x = std::max<int64_t>(1, g_max_x - g_min_x + 3);
        const int64_t span_y = std::max<int64_t>(1, g_max_y - g_min_y + 3);
        const int64_t target_cells = std::max<int64_t>(
            16, std::min<int64_t>(262144, static_cast<int64_t>(edges.size()) * 2));
        double cell_d = std::sqrt(static_cast<double>(span_x) * static_cast<double>(span_y) /
                                  static_cast<double>(target_cells));
        if (!std::isfinite(cell_d) || cell_d < 4.0) cell_d = 4.0;
        cell = static_cast<int64_t>(cell_d) + 1;
        auto dims = [&]() {
            nx = static_cast<int>((span_x + cell - 1) / cell);
            ny = static_cast<int>((span_y + cell - 1) / cell);
        };
        dims();
        constexpr int64_t kMaxCells = 1'048'576;
        while (static_cast<int64_t>(nx) * ny > kMaxCells) {
            cell *= 2;
            dims();
        }
        nx = std::max(nx, 1);
        ny = std::max(ny, 1);
        const size_t cells = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        std::vector<uint32_t> counts(cells + 1, 0);
        has_sloped.assign(cells, 0);
        auto span_of = [&](const Edge& e, int& ix0, int& ix1, int& iy0, int& iy1) {
            ix0 = std::clamp(static_cast<int>((e.min_x - 1 - min_x) / cell), 0, nx - 1);
            ix1 = std::clamp(static_cast<int>((e.max_x + 1 - min_x) / cell), 0, nx - 1);
            iy0 = std::clamp(static_cast<int>((e.min_y - 1 - min_y) / cell), 0, ny - 1);
            iy1 = std::clamp(static_cast<int>((e.max_y + 1 - min_y) / cell), 0, ny - 1);
        };
        for (const Edge& e : edges) {
            int ix0, ix1, iy0, iy1;
            span_of(e, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                for (int gx = ix0; gx <= ix1; ++gx) {
                    const size_t c = static_cast<size_t>(gy) * nx + gx;
                    ++counts[c + 1];
                    if (e.sloped) has_sloped[c] = 1;
                }
            }
        }
        for (size_t c = 0; c < cells; ++c) {
            counts[c + 1] += counts[c];
        }
        starts = counts;
        items.resize(counts[cells]);
        std::vector<uint32_t> fill(counts.begin(), counts.end() - 1);
        for (uint32_t ei = 0; ei < edges.size(); ++ei) {
            const Edge& e = edges[ei];
            int ix0, ix1, iy0, iy1;
            span_of(e, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                for (int gx = ix0; gx <= ix1; ++gx) {
                    const size_t c = static_cast<size_t>(gy) * nx + gx;
                    items[fill[c]++] = ei;
                }
            }
        }
    }

    // Is p inside cell c (half-open, so one cell owns every point)?
    bool owns(size_t c, const Pt& p) const noexcept {
        const int gx = static_cast<int>(c % static_cast<size_t>(nx));
        const int gy = static_cast<int>(c / static_cast<size_t>(nx));
        const int64_t x0 = min_x + static_cast<int64_t>(gx) * cell;
        const int64_t y0 = min_y + static_cast<int64_t>(gy) * cell;
        const bool x_ok = p.x >= x0 && (p.x < x0 + cell || gx == nx - 1);
        const bool y_ok = p.y >= y0 && (p.y < y0 + cell || gy == ny - 1);
        return x_ok && y_ok;
    }
};

struct Cut {
    uint32_t edge;
    Pt p;
};

struct Attractor {
    uint32_t vertex_edge;  // the edge whose p1 is the vertex
    uint32_t target;       // the sloped edge it attracts
};

// Dot product of (p - e.p1) with e's direction: the reference's projection order.
inline __int128 projection(const Edge& e, const Pt& p) noexcept {
    return static_cast<__int128>(p.x - e.p1.x) * e.dx() + static_cast<__int128>(p.y - e.p1.y) * e.dy();
}

}  // namespace

bool snap_rings_for_merge(Paths64& paths) {
    // 1. Gate and orientation.
    bool any_sloped = false;
    __int128 total_area = 0;
    std::vector<__int128> areas;
    areas.reserve(paths.size());
    for (const Path64& path : paths) {
        const __int128 a = path.size() >= 3 ? signed_area_2x(path) : 0;
        areas.push_back(a);
        total_area += a;
        if (!any_sloped && path.size() >= 3 && path_is_sloped(path)) {
            any_sloped = true;
        }
    }
    if (!any_sloped) {
        return false;
    }
    // The reference's hull runs clockwise (negative area), its holes
    // counter-clockwise: a ring with the total's sign is a hull.
    const int hull_sign = total_area < 0 ? -1 : 1;
    const bool trace = std::getenv("DAVINCI_SNAP_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "snap: %zu rings, hull_sign %d\n", paths.size(), hull_sign);
        for (size_t r = 0; r < paths.size(); ++r) {
            std::fprintf(stderr, "  ring %zu area2x %lld:", r, static_cast<long long>(areas[r]));
            for (const Point64& p : paths[r]) std::fprintf(stderr, " (%lld,%lld)", static_cast<long long>(p.x), static_cast<long long>(p.y));
            std::fprintf(stderr, "\n");
        }
    }

    // 2. The edges, oriented as the reference orients them.
    std::vector<Edge> edges;
    size_t vertex_total = 0;
    for (const Path64& path : paths) vertex_total += path.size();
    edges.reserve(vertex_total);
    for (uint32_t r = 0; r < paths.size(); ++r) {
        const Path64& path = paths[r];
        const size_t n = path.size();
        if (n < 3) continue;
        const bool hull = sign128(areas[r]) != -hull_sign;
        // Stored order has material on the right when the area has the hull sign
        // and it is a hull (clockwise under the reference's convention); the
        // same sign for a hole must be reversed, and so on.
        const int stored_sign = sign128(areas[r]) == 0 ? hull_sign : sign128(areas[r]);
        const bool reversed = hull ? (stored_sign != -1) : (stored_sign != 1);
        for (size_t k = 0; k < n; ++k) {
            // Edge from stored vertex k to k+1, oriented per `reversed`.
            const Point64& a = path[k];
            const Point64& b = path[(k + 1) % n];
            if (a.x == b.x && a.y == b.y) continue;
            Edge e;
            if (!reversed) {
                e.p1 = Pt{a.x, a.y};
                e.p2 = Pt{b.x, b.y};
            } else {
                e.p1 = Pt{b.x, b.y};
                e.p2 = Pt{a.x, a.y};
            }
            e.min_x = std::min(a.x, b.x);
            e.max_x = std::max(a.x, b.x);
            e.min_y = std::min(a.y, b.y);
            e.max_y = std::max(a.y, b.y);
            e.ring = r;
            e.from = static_cast<uint32_t>(k);
            e.sloped = a.x != b.x && a.y != b.y;
            e.reversed = reversed;
            edges.push_back(e);
        }
    }
    if (edges.size() < 2) {
        return false;
    }

    // 3. Grid, then the cells holding a sloped edge.
    Grid grid;
    grid.build(edges);

    std::vector<Cut> cuts;             // every cut point of a sloped edge
    std::vector<uint8_t> strong(edges.size(), 0);
    std::vector<Attractor> attractors;
    std::vector<uint32_t> cell_edges;
    std::vector<uint32_t> cell_sloped;
    std::vector<Pt> weak_points;

    const size_t cells = static_cast<size_t>(grid.nx) * static_cast<size_t>(grid.ny);
    for (size_t c = 0; c < cells; ++c) {
        if (!grid.has_sloped[c]) continue;
        const uint32_t begin = grid.starts[c];
        const uint32_t end = grid.starts[c + 1];
        if (end - begin < 2) continue;
        cell_edges.assign(grid.items.begin() + begin, grid.items.begin() + end);
        cell_sloped.clear();
        for (uint32_t ei : cell_edges) {
            if (edges[ei].sloped) cell_sloped.push_back(ei);
        }
        weak_points.clear();

        // Rule 1: the intersection points owned by this cell, and the vertex tests.
        for (size_t i = 0; i < cell_edges.size(); ++i) {
            const Edge& c1 = edges[cell_edges[i]];
            const bool p1_here = grid.owns(c, c1.p1);
            for (size_t j = 0; j < cell_edges.size(); ++j) {
                if (i == j) continue;
                const Edge& c2 = edges[cell_edges[j]];
                const bool share_end = pt_eq(c1.p1, c2.p1) || pt_eq(c1.p2, c2.p1) ||
                                       pt_eq(c1.p1, c2.p2) || pt_eq(c1.p2, c2.p2);
                if (c2.dy() == 0) {
                    // A horizontal partner: only its crossing matters, found once per pair.
                    if (c1.dy() != 0 && i < j && !share_end) {
                        Pt cp;
                        if (safe_intersect_point(c1, c2, cp) && grid.owns(c, cp)) {
                            weak_points.push_back(cp);
                            if (trace) std::fprintf(stderr, "  xing h (%lld,%lld)\n", static_cast<long long>(cp.x), static_cast<long long>(cp.y));
                        }
                    }
                    continue;
                }
                if (parallel(c1, c2) && side_of(c1, c2.p1) == 0) {
                    // Collinear: the reference cuts at the ends exactly, which
                    // changes no geometry and promotes nothing.
                    continue;
                }
                if (i < j && !share_end) {
                    Pt cp;
                    if (safe_intersect_point(c1, c2, cp) && grid.owns(c, cp)) {
                        weak_points.push_back(cp);
                        if (trace) {
                            std::fprintf(stderr, "  xing (%lld,%lld)-(%lld,%lld) x (%lld,%lld)-(%lld,%lld) -> (%lld,%lld)\n",
                                         static_cast<long long>(c1.p1.x), static_cast<long long>(c1.p1.y), static_cast<long long>(c1.p2.x), static_cast<long long>(c1.p2.y),
                                         static_cast<long long>(c2.p1.x), static_cast<long long>(c2.p1.y), static_cast<long long>(c2.p2.x), static_cast<long long>(c2.p2.y),
                                         static_cast<long long>(cp.x), static_cast<long long>(cp.y));
                        }
                    }
                }
                if (p1_here && c2.sloped && is_point_on_fuzzy(c2, c1.p1)) {
                    if (is_point_on_exact(c2, c1.p1)) {
                        cuts.push_back(Cut{cell_edges[j], c1.p1});
                        strong[cell_edges[j]] = 1;
                    } else {
                        attractors.push_back(Attractor{cell_edges[i], cell_edges[j]});
                    }
                }
            }
        }

        // Rule 2: every intersection point into every sloped edge it is fuzzily on.
        if (!weak_points.empty() && !cell_sloped.empty()) {
            std::sort(weak_points.begin(), weak_points.end(),
                      [](const Pt& a, const Pt& b) { return pt_less(a, b); });
            weak_points.erase(std::unique(weak_points.begin(), weak_points.end(),
                                          [](const Pt& a, const Pt& b) { return pt_eq(a, b); }),
                              weak_points.end());
            for (const Pt& wp : weak_points) {
                for (uint32_t si : cell_sloped) {
                    const Edge& s = edges[si];
                    if (is_point_on_fuzzy(s, wp)) {
                        cuts.push_back(Cut{si, wp});
                        if (!is_point_on_exact(s, wp)) strong[si] = 1;
                    }
                }
            }
        }
    }

    // Rule 3: attractors become cuts where their edge, or an edge sharing an
    // attractor with it, is strong (the reference's chained promotion).
    if (!attractors.empty()) {
        std::sort(attractors.begin(), attractors.end(), [](const Attractor& a, const Attractor& b) {
            return a.vertex_edge < b.vertex_edge || (a.vertex_edge == b.vertex_edge && a.target < b.target);
        });
        attractors.erase(std::unique(attractors.begin(), attractors.end(), [](const Attractor& a, const Attractor& b) {
                             return a.vertex_edge == b.vertex_edge && a.target == b.target;
                         }), attractors.end());
        // Groups: one per vertex edge, a run in the sorted vector.
        std::vector<uint32_t> group_start;
        for (size_t k = 0; k < attractors.size(); ++k) {
            if (k == 0 || attractors[k].vertex_edge != attractors[k - 1].vertex_edge) {
                group_start.push_back(static_cast<uint32_t>(k));
            }
        }
        group_start.push_back(static_cast<uint32_t>(attractors.size()));
        const size_t groups = group_start.size() - 1;
        // target -> groups holding it
        std::vector<std::pair<uint32_t, uint32_t>> by_target;  // (target, group)
        by_target.reserve(attractors.size());
        for (size_t g = 0; g < groups; ++g) {
            for (uint32_t k = group_start[g]; k < group_start[g + 1]; ++k) {
                by_target.emplace_back(attractors[k].target, static_cast<uint32_t>(g));
            }
        }
        std::sort(by_target.begin(), by_target.end());
        std::vector<uint8_t> promoted(groups, 0);
        std::vector<uint32_t> queue;
        for (const auto& [target, g] : by_target) {
            if (strong[target]) queue.push_back(target);
        }
        std::sort(queue.begin(), queue.end());
        queue.erase(std::unique(queue.begin(), queue.end()), queue.end());
        while (!queue.empty()) {
            const uint32_t t = queue.back();
            queue.pop_back();
            auto lo = std::lower_bound(by_target.begin(), by_target.end(), std::make_pair(t, 0U));
            for (auto it = lo; it != by_target.end() && it->first == t; ++it) {
                const uint32_t g = it->second;
                if (promoted[g]) continue;
                promoted[g] = 1;
                const Pt p = edges[attractors[group_start[g]].vertex_edge].p1;
                for (uint32_t k = group_start[g]; k < group_start[g + 1]; ++k) {
                    const uint32_t target = attractors[k].target;
                    cuts.push_back(Cut{target, p});
                    if (!strong[target]) {
                        strong[target] = 1;
                        queue.push_back(target);
                    }
                }
            }
        }
    }
    if (trace) {
        for (const Cut& cut : cuts) {
            const Edge& e = edges[cut.edge];
            std::fprintf(stderr, "  cut (%lld,%lld)-(%lld,%lld) at (%lld,%lld)%s\n",
                         static_cast<long long>(e.p1.x), static_cast<long long>(e.p1.y), static_cast<long long>(e.p2.x), static_cast<long long>(e.p2.y),
                         static_cast<long long>(cut.p.x), static_cast<long long>(cut.p.y), strong[cut.edge] ? " strong" : "");
        }
    }
    if (cuts.empty()) {
        return false;
    }

    // Rule 4: split each cut edge, in the reference's order with its "z" rule.
    std::sort(cuts.begin(), cuts.end(), [&](const Cut& a, const Cut& b) {
        if (a.edge != b.edge) return a.edge < b.edge;
        const __int128 pa = projection(edges[a.edge], a.p);
        const __int128 pb = projection(edges[a.edge], b.p);
        if (pa != pb) return pa < pb;
        return pt_less(a.p, b.p);
    });
    // insertions per ring: (from index, points in stored order)
    struct Insertion {
        uint32_t ring;
        uint32_t from;
        std::vector<Pt> points;
    };
    std::vector<Insertion> insertions;
    std::vector<Pt> seq;
    for (size_t k = 0; k < cuts.size();) {
        const uint32_t ei = cuts[k].edge;
        const Edge& e = edges[ei];
        seq.clear();
        seq.push_back(e.p1);
        for (; k < cuts.size() && cuts[k].edge == ei; ++k) {
            const Pt& p = cuts[k].p;
            if (pt_eq(p, seq.back()) || pt_eq(p, e.p1) || pt_eq(p, e.p2)) continue;
            seq.push_back(p);
        }
        if (seq.size() == 1) continue;
        seq.push_back(e.p2);
        // The "z" rule: a middle point making an axis-parallel step from its
        // predecessor while the successor returns to the predecessor's axis is dropped.
        for (size_t i = 1; i + 1 < seq.size();) {
            const Pt& pll = seq[i - 1];
            const Pt& pl = seq[i];
            const Pt& cp = seq[i + 1];
            if ((pl.y == pll.y && cp.x != pl.x && cp.x == pll.x) ||
                (pl.x == pll.x && cp.y != pl.y && cp.y == pll.y)) {
                seq.erase(seq.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        if (seq.size() <= 2) continue;
        Insertion ins;
        ins.ring = e.ring;
        ins.from = e.from;
        ins.points.assign(seq.begin() + 1, seq.end() - 1);
        if (e.reversed) {
            std::reverse(ins.points.begin(), ins.points.end());
        }
        insertions.push_back(std::move(ins));
    }
    if (insertions.empty()) {
        return false;
    }
    std::sort(insertions.begin(), insertions.end(), [](const Insertion& a, const Insertion& b) {
        return a.ring < b.ring || (a.ring == b.ring && a.from < b.from);
    });
    for (size_t k = 0; k < insertions.size();) {
        const uint32_t r = insertions[k].ring;
        const Path64& old = paths[r];
        Path64 rebuilt;
        size_t extra = 0;
        for (size_t m = k; m < insertions.size() && insertions[m].ring == r; ++m) extra += insertions[m].points.size();
        rebuilt.reserve(old.size() + extra);
        size_t m = k;
        for (uint32_t v = 0; v < old.size(); ++v) {
            rebuilt.push_back(old[v]);
            while (m < insertions.size() && insertions[m].ring == r && insertions[m].from == v) {
                for (const Pt& p : insertions[m].points) rebuilt.emplace_back(p.x, p.y);
                ++m;
            }
        }
        paths[r] = std::move(rebuilt);
        k = m;
    }
    return true;
}

}  // namespace davinci::geometry
