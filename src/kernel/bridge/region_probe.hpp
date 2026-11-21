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

// Reading the polygons of a LayerPolygons by box and by point, exactly.
//
// A probe answers two questions about one polygon p of a set: which of its
// edges meet a box, and where a point lies against it (in its material,
// outside it, or on its boundary). A polygon is either a hull with the holes
// it owns (a set with topology, grouped by group_polygons) or one path alone
// (no grouping stored). A polygon of more than kIndexedEdges edges gets its
// own edge grid, so both questions cost the edges near the box or the ray,
// not the whole polygon; a smaller one is scanned whole.
//
// Points are given in DOUBLED coordinates (X = 2 x, Y = 2 y), so the centre
// of a rectangle and the midpoint of a segment between two grid points are
// exact. Every test is a 128-bit integer product: no floating point.
//
// Memory: one EdgeIndex per indexed polygon -- 8 B per edge for its
// reference plus the grid's 32 B per edge box and its stamps (BoxGrid);
// a grouping stores 4 B per path plus 4 B per polygon.

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "bridge/box_grid.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

namespace davinci::bridge {

// A polygon with more edges than this gets its own edge index; below it,
// scanning every edge is cheaper than asking an index.
inline constexpr size_t kIndexedEdges = 64;

// One edge of a polygon: its path and the vertex it starts at.
struct EdgeRef {
    uint32_t path;
    uint32_t vertex;
};

// The edges of one big polygon, indexed by their boxes.
struct EdgeIndex {
    std::vector<EdgeRef> edges;
    BoxGrid grid;
};

// The polygons a probe reads: polygon p is the paths path(first(p)) ..
// path(last(p) - 1), its hull first. With `start` empty every path is a
// polygon of its own (raw rows, or the rings of a merged set read one by
// one), and nothing is stored per path.
struct PolygonGroups {
    std::vector<uint32_t> start;
    std::vector<uint32_t> path_of;
    // The first slot of polygon p's paths. O(1).
    uint32_t first(uint32_t p) const { return start.empty() ? p : start[p]; }
    // One past the last slot of polygon p's paths. O(1).
    uint32_t last(uint32_t p) const { return start.empty() ? p + 1 : start[p + 1]; }
    // The path in slot k. O(1).
    uint32_t path(uint32_t k) const { return start.empty() ? k : path_of[k]; }
};

// The box of a path; a path of no vertices is the box at the origin.
// O(vertices).
inline GridBox box_of_path(const Clipper2Lib::Path64& path) {
    if (path.empty()) return GridBox{0, 0, 0, 0};
    GridBox b{path[0].x, path[0].y, path[0].x, path[0].y};
    for (const Clipper2Lib::Point64& p : path) {
        b.x0 = std::min(b.x0, p.x);
        b.y0 = std::min(b.y0, p.y);
        b.x1 = std::max(b.x1, p.x);
        b.y1 = std::max(b.y1, p.y);
    }
    return b;
}

// How edge a-b meets the rightward ray from the point (X / 2, Y / 2) -- the
// point in doubled coordinates: 1 when it crosses the ray (half-open in y, so
// a vertex on the ray counts once), 0 when not, -1 when the point lies on the
// edge, its two ends included. All in 128 bits. O(1).
inline int crosses_rightward_ray(const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b,
                                 __int128 X, __int128 Y) {
    const __int128 ay = static_cast<__int128>(a.y) * 2;
    const __int128 by = static_cast<__int128>(b.y) * 2;
    const __int128 ax = static_cast<__int128>(a.x) * 2;
    const __int128 bx = static_cast<__int128>(b.x) * 2;
    if ((ay > Y) == (by > Y)) {
        // No crossing of the line, but the point may still lie on a level
        // edge, or be an end of an edge that leaves it downward. The end is
        // tested by itself because the half-open rule never reports it: at a
        // vertex whose two edges both run below the point (a local maximum
        // in y), neither edge crosses, and without this test the point read
        // as off the boundary.
        if (ay == Y && by == Y) {
            if (std::min(ax, bx) <= X && X <= std::max(ax, bx)) return -1;
        }
        if ((ay == Y && ax == X) || (by == Y && bx == X)) return -1;
        return 0;
    }
    // the crossing's x minus X, times (by - ay): its sign against by - ay's
    const __int128 t = (bx - ax) * (Y - ay) - (X - ax) * (by - ay);
    if (t == 0) return -1;
    return (t > 0) == (by > ay) ? 1 : 0;
}

// Reads one polygon's edges for a box or a point. `boxes` holds every
// polygon's box (its hull's), by polygon number; `indexes` an edge index per
// polygon, null for the small ones. Holds references only: the set, the
// grouping, the indexes and the box grid must outlive it. Safe to share
// between threads.
class PolygonProbe {
public:
    PolygonProbe(const geometry::LayerPolygons& set, const PolygonGroups& polys,
                 const std::vector<std::unique_ptr<EdgeIndex>>& indexes, const BoxGrid& boxes)
        : set_(set), polys_(polys), indexes_(indexes), boxes_(boxes) {}

    // Calls visit(a, b) for the edges of polygon p that may meet `box`: for
    // an indexed polygon exactly those whose box meets it, for a small one
    // every edge. Stops, answering false, when visit answers false.
    // O(edges near the box) or O(edges of p).
    template <typename Visit>
    bool for_each_edge_near(uint32_t p, const GridBox& box, Visit&& visit) const {
        if (indexes_[p]) {
            const EdgeIndex& idx = *indexes_[p];
            return idx.grid.for_each_meeting(box, [&](uint32_t e) {
                const auto [a, b] = ends(idx.edges[e]);
                return visit(a, b);
            });
        }
        for (uint32_t k = polys_.first(p); k < polys_.last(p); ++k) {
            const Clipper2Lib::Path64& path = set_.paths[polys_.path(k)];
            for (size_t v = 0; v < path.size(); ++v) {
                if (!visit(path[v], path[(v + 1) % path.size()])) return false;
            }
        }
        return true;
    }

    // Where the point (X / 2, Y / 2) lies against polygon p: 1 in its
    // material, 0 outside it (beyond its hull or in a hole), -1 on its
    // boundary. Even-odd count of the boundary crossings on the point's
    // rightward ray, which is the material test for a hull with holes inside
    // it whatever way each ring runs. O(edges near the ray) or O(edges of p).
    int locate_doubled(uint32_t p, __int128 X, __int128 Y) const {
        int crossings = 0;
        bool on = false;
        // the floor of the point, and its ray to the polygon's right side
        const auto px = static_cast<int64_t>(X >> 1);
        const auto py = static_cast<int64_t>(Y >> 1);
        const GridBox ray{px, py, std::max(boxes_.box(p).x1, px + 1), py + 1};
        for_each_edge_near(p, ray, [&](const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b) {
            const int c = crosses_rightward_ray(a, b, X, Y);
            on = on || c < 0;
            crossings += c > 0 ? 1 : 0;
            return true;
        });
        if (on) return -1;
        return crossings % 2;
    }

    // Where the point (X / 2, Y / 2) lies against polygon p, as
    // locate_doubled answers, but counted along whichever of the four axis
    // rays -- right, left, up or down -- leaves the polygon's box soonest.
    // For a point off the boundary every ray gives the same parity; the
    // shortest reads the fewest edges when the polygon is long one way (in
    // a comb ring a rightward ray from one tooth meets every tooth to its
    // right, an upward one only that tooth's tip). Each other ray is the
    // rightward ray of a mirrored or transposed frame (x -> -x; x <-> y;
    // then y -> -y), which maps grid points to grid points, so the same
    // exact half-open test applies. A point on the boundary answers -1:
    // every edge holding it (its span or an end) lies in the chosen ray's
    // box, and crosses_rightward_ray reports both. O(edges near the
    // shortest ray) or O(edges of p).
    int locate_doubled_shortest(uint32_t p, __int128 X, __int128 Y) const {
        const GridBox& b = boxes_.box(p);
        const __int128 to_right = 2 * static_cast<__int128>(b.x1) - X;
        const __int128 to_left = X - 2 * static_cast<__int128>(b.x0);
        const __int128 to_top = 2 * static_cast<__int128>(b.y1) - Y;
        const __int128 to_bottom = Y - 2 * static_cast<__int128>(b.y0);
        const __int128 shortest = std::min(std::min(to_right, to_left), std::min(to_top, to_bottom));
        if (shortest == to_right) return locate_doubled(p, X, Y);
        const auto px = static_cast<int64_t>(X >> 1);
        const auto py = static_cast<int64_t>(Y >> 1);
        using Clipper2Lib::Point64;
        if (shortest == to_left) {  // mirrored: (x, y) -> (-x, y)
            const GridBox ray{std::min(b.x0, px), py, px + 1, py + 1};
            return count_ray_crossings(p, ray, -X, Y, [](const Point64& q) { return Point64(-q.x, q.y); });
        }
        if (shortest == to_top) {  // transposed: (x, y) -> (y, x)
            const GridBox ray{px, py, px + 1, std::max(b.y1, py + 1)};
            return count_ray_crossings(p, ray, Y, X, [](const Point64& q) { return Point64(q.y, q.x); });
        }
        // transposed then mirrored: (x, y) -> (-y, x)
        const GridBox ray{px, std::min(b.y0, py), px + 1, py + 1};
        return count_ray_crossings(p, ray, -Y, X, [](const Point64& q) { return Point64(-q.y, q.x); });
    }

    // Whether the point just right of (X / 2, Y / 2) -- Y odd, so on no
    // grid row -- lies in polygon p's material: 1 in it, 0 outside. "Just
    // right" is (X / 2 + eps, Y / 2) for an eps too small to reach any line
    // but those through the point itself, so an edge through (X / 2, Y / 2)
    // lies left of it and is not counted, and the answer is never "on the
    // boundary". The rightward ray of locate_doubled, its edges through the
    // point dropped. O(as locate_doubled).
    int locate_doubled_right_of(uint32_t p, __int128 X, __int128 Y) const {
        int crossings = 0;
        const auto px = static_cast<int64_t>(X >> 1);
        const auto py = static_cast<int64_t>(Y >> 1);
        const GridBox ray{px, py, std::max(boxes_.box(p).x1, px + 1), py + 1};
        for_each_edge_near(p, ray, [&](const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b) {
            crossings += crosses_rightward_ray(a, b, X, Y) > 0 ? 1 : 0;
            return true;
        });
        return crossings % 2;
    }

    // Where the centre of the rectangle r lies against polygon p, as
    // locate_doubled answers, along the shortest axis ray out of p's box
    // (locate_doubled_shortest). The rightward ray made the sort of many
    // small rectangles against one chip-wide polygon read, per rectangle,
    // every edge between it and the chip's right side: basilisk's Metal1
    // power mesh (16.9 M vertices, its box covering all 545,992 fill
    // squares). O(edges near the shortest ray) or O(edges of p).
    int locate_centre(uint32_t p, const GridBox& r) const {
        return locate_doubled_shortest(p, static_cast<__int128>(r.x0) + r.x1, static_cast<__int128>(r.y0) + r.y1);
    }

private:
    // The even-odd answer for the point (FX / 2, FY / 2) of a frame in which
    // the ray runs rightward: the edges of polygon p near `ray` (a box in the
    // ORIGINAL coordinates) are mapped into the frame by `to_frame` and
    // tested as locate_doubled tests them. -1 on the boundary, else the
    // crossing count mod 2. O(edges near the ray) or O(edges of p).
    template <typename ToFrame>
    int count_ray_crossings(uint32_t p, const GridBox& ray, __int128 FX, __int128 FY, ToFrame&& to_frame) const {
        int crossings = 0;
        bool on = false;
        for_each_edge_near(p, ray, [&](const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b) {
            const int c = crosses_rightward_ray(to_frame(a), to_frame(b), FX, FY);
            on = on || c < 0;
            crossings += c > 0 ? 1 : 0;
            return true;
        });
        if (on) return -1;
        return crossings % 2;
    }

    // The two vertices of an indexed edge, start then end. O(1).
    std::pair<Clipper2Lib::Point64, Clipper2Lib::Point64> ends(const EdgeRef& e) const {
        const Clipper2Lib::Path64& path = set_.paths[e.path];
        return {path[e.vertex], path[(e.vertex + 1) % path.size()]};
    }

    const geometry::LayerPolygons& set_;
    const PolygonGroups& polys_;
    const std::vector<std::unique_ptr<EdgeIndex>>& indexes_;
    const BoxGrid& boxes_;
};

// The set's paths grouped by the hull that owns them, and each polygon's box
// (its hull's) into `boxes`. False when some path's owner is not a hull (a
// sidecar the merge never makes): a hole read as a polygon of its own would
// read its inside as material, so the caller then decides nothing.
// Precondition: set.has_valid_topology(). O(paths).
inline bool group_polygons(const geometry::LayerPolygons& set, PolygonGroups& out,
                           std::vector<GridBox>& boxes) {
    const size_t n = set.paths.size();
    std::vector<int64_t> polygon_of(n, -1);
    uint32_t polygons = 0;
    for (size_t k = 0; k < n; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(set.owner_idx[k], n, k)) == k) {
            polygon_of[k] = polygons++;
        }
    }
    out.start.assign(polygons + 1, 0);
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        if (polygon_of[owner] < 0) return false;
        ++out.start[static_cast<size_t>(polygon_of[owner]) + 1];
    }
    for (uint32_t p = 0; p < polygons; ++p) out.start[p + 1] += out.start[p];
    out.path_of.resize(n);
    std::vector<uint32_t> cursor(out.start.begin(), out.start.end() - 1);
    for (size_t k = 0; k < n; ++k) {  // the hull first: it owns itself and comes first in path order
        if (polygon_of[k] >= 0) out.path_of[cursor[static_cast<size_t>(polygon_of[k])]++] = static_cast<uint32_t>(k);
    }
    for (size_t k = 0; k < n; ++k) {
        if (polygon_of[k] >= 0) continue;
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        out.path_of[cursor[static_cast<size_t>(polygon_of[owner])]++] = static_cast<uint32_t>(k);
    }
    boxes.resize(polygons);
    for (uint32_t p = 0; p < polygons; ++p) boxes[p] = box_of_path(set.paths[out.path_of[out.start[p]]]);
    return true;
}

// The edge index of polygon p into `out`, left null when p has few edges.
// False -- and nothing built -- when p has more edges than one box grid
// holds (box_grid_fits): the caller then decides nothing. O(edges of p).
inline bool index_polygon_edges(const geometry::LayerPolygons& set, const PolygonGroups& polys, uint32_t p,
                                std::unique_ptr<EdgeIndex>& out) {
    size_t edges = 0;
    for (uint32_t k = polys.first(p); k < polys.last(p); ++k) edges += set.paths[polys.path(k)].size();
    if (edges <= kIndexedEdges) return true;
    if (!box_grid_fits(edges)) return false;
    std::vector<EdgeRef> refs;
    std::vector<GridBox> boxes;
    refs.reserve(edges);
    boxes.reserve(edges);
    for (uint32_t k = polys.first(p); k < polys.last(p); ++k) {
        const Clipper2Lib::Path64& path = set.paths[polys.path(k)];
        for (size_t v = 0; v < path.size(); ++v) {
            const Clipper2Lib::Point64& a = path[v];
            const Clipper2Lib::Point64& c = path[(v + 1) % path.size()];
            refs.push_back(EdgeRef{polys.path(k), static_cast<uint32_t>(v)});
            boxes.push_back(GridBox{std::min(a.x, c.x), std::min(a.y, c.y), std::max(a.x, c.x),
                                    std::max(a.y, c.y)});
        }
    }
    out.reset(new EdgeIndex{std::move(refs), BoxGrid(std::move(boxes))});
    return true;
}

}  // namespace davinci::bridge
