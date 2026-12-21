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

#include "bridge/rings.hpp"

#include "bridge/box_grid.hpp"
#include "bridge/edge_rows.hpp"
#include "bridge/exact.hpp"
#include "port/geom/geometry_columns.hpp"
#include "bridge/keyhole.hpp"
#include "bridge/piece_sort.hpp"
#include "bridge/predicate_columns.hpp"
#include "bridge/row_crossing.hpp"
#include "bridge/region_probe.hpp"
#include "checks/lane/lane.hpp"
#include "connectivity/net_components.hpp"
#include "filtering/polygon_relation.hpp"
#include "geometry/property_sidecar.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <omp.h>

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

// Per hull path: its own index, and the indices of the holes it owns, in
// path order. A merged set always carries the topology sidecar; a set
// without one (a join) is treated as hulls only, every path its own
// polygon, which is what the product's carrier holds for a join too.
struct Polygons {
    std::vector<size_t> hulls;
    std::vector<std::vector<size_t>> holes;
};

Polygons group_polygons(const geometry::LayerPolygons& data) {
    Polygons out;
    const size_t n = data.paths.size();
    if (!data.has_valid_topology()) {
        out.hulls.resize(n);
        out.holes.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out.hulls[i] = i;
        }
        return out;
    }
    std::vector<int64_t> slot(n, -1);
    for (size_t i = 0; i < n; ++i) {
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(data.owner_idx[i], n, i));
        if (owner == i) {
            slot[i] = static_cast<int64_t>(out.hulls.size());
            out.hulls.push_back(i);
        }
    }
    out.holes.resize(out.hulls.size());
    for (size_t i = 0; i < n; ++i) {
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(data.owner_idx[i], n, i));
        if (owner != i && slot[owner] >= 0) {
            out.holes[static_cast<size_t>(slot[owner])].push_back(i);
        }
    }
    return out;
}

// FROM THIS MANY HOLES a polygon's keyhole ring is built by one sweep
// (bridge/keyhole.hpp) instead of hole by hole: each hole-by-hole cut scans
// the whole contour and each join copies it, O(holes x contour), while below
// this count that is cheaper than the sweep's sorts and index.
constexpr size_t kSweptHoles = 32;

size_t leftmost(const Path64& ring) {
    size_t best = 0;
    for (size_t i = 1; i < ring.size(); ++i) {
        if (ring[i].x < ring[best].x ||
            (ring[i].x == ring[best].x && ring[i].y < ring[best].y)) {
            best = i;
        }
    }
    return best;
}

// THE EDGES THE POLYGON HOLDS, for the hole-by-hole stitch: the hull and the
// holes stitched so far, numbered ring after ring (an edge by the vertex it
// leaves). Each contour edge names the one it lies on, so a cut landing on a
// sloped edge is placed on that edge and not on the piece that earlier,
// rounded landings left of it. The rings are read where they lie, never
// copied. Memory: 12 B per ring.
class OriginalEdges {
public:
    // A contour edge that lies on no ring: a cut (always horizontal).
    static constexpr uint32_t kCut = std::numeric_limits<uint32_t>::max();

    // Adds `ring` (which must outlive this object) and answers the number of
    // its edge leaving vertex 0; its edge leaving vertex v is that plus v.
    uint32_t add(const Path64& ring) {
        const uint32_t first = edge_count_;
        rings_.push_back(&ring);
        first_.push_back(first);
        edge_count_ += static_cast<uint32_t>(ring.size());
        return first;
    }

    // The two ends of edge `edge`, in its ring's direction. O(log rings).
    std::pair<Point64, Point64> ends(uint32_t edge) const {
        const size_t r = static_cast<size_t>(
            std::upper_bound(first_.begin(), first_.end(), edge) - first_.begin() - 1);
        const Path64& ring = *rings_[r];
        const size_t v = edge - first_[r];
        return {ring[v], ring[(v + 1) % ring.size()]};
    }

private:
    std::vector<const Path64*> rings_;
    std::vector<uint32_t> first_;
    uint32_t edge_count_ = 0;
};

// THE CUT of a hole whose leftmost vertex is (hx, hy): the nearest contour
// edge on the ray leftward from it, and the point the ray meets it at.
// False when the ray meets no edge -- the vertex is not inside the
// contour. Where the ray crosses a sloped edge strictly between its ends,
// the crossing is taken exactly on the original edge that contour edge lies
// on -- `along[i]` names it among `originals` -- and rounded once
// (bridge/row_crossing.hpp); with `along` null, the contour's own edges are
// the originals (a hull read as it stands). Candidates are compared exactly,
// the first of equal ones kept. `best_at`, when given, receives the crossing
// itself, unrounded. O(contour).
bool find_cut(const Path64& contour, const std::vector<uint32_t>* along,
              const OriginalEdges* originals, int64_t hx, int64_t hy,
              size_t& best_edge, Point64& best_point, RowCrossing* best_at = nullptr) {
    const size_t n = contour.size();
    const RowCrossing source = grid_crossing(hx);
    RowCrossing best;
    best_edge = n;
    best_point = Point64{0, 0};
    for (size_t i = 0; i < n; ++i) {
        const Point64& a = contour[i];
        const Point64& b = contour[(i + 1) % n];
        RowCrossing at;
        Point64 point;
        if (a.y == b.y) {
            // A HORIZONTAL EDGE ON THE RAY is met at its right end.
            if (a.y != hy) {
                continue;
            }
            point = a.x >= b.x ? a : b;
            at = grid_crossing(point.x);
        } else if (hy < std::min(a.y, b.y) || hy > std::max(a.y, b.y)) {
            continue;
        } else if (hy == a.y || hy == b.y) {
            point = hy == a.y ? a : b;  // met at an end: that vertex
            at = grid_crossing(point.x);
        } else {
            std::pair<Point64, Point64> edge{a, b};
            if (along != nullptr && (*along)[i] != OriginalEdges::kCut) {
                edge = originals->ends((*along)[i]);
            }
            at = row_crossing(edge.first, edge.second, hy);
            point = Point64(nearest_grid_x(at), hy);
        }
        if (left_of(source, at)) {
            continue;  // right of the hole's vertex
        }
        if (best_edge == n || left_of(best, at)) {
            best = at;
            best_edge = i;
            best_point = point;
        }
    }
    if (best_at != nullptr) *best_at = best;
    return best_edge != n;
}

// WHETHER NO VERTEX OF THE POLYGON lies in the thin triangle of a turn
// (corner_route_is_clear, bridge/row_crossing.hpp): the crossing of the
// sloped edge a -> b with `row`, the turn point (turn_x, row) and `corner`.
// Every ring of the polygon (`rings`: the hull and all its holes, stitched
// or not) is read; a vertex counts on the edge and on the dog-leg too, the
// corner itself excepted. A straight ring edge that enters the triangle
// ends at a vertex inside it, since it crosses neither the edge nor the row
// between the crossing and the turn point -- so this is the grid test with
// the polygon's own vertices for the grid points. Exact; O(vertices).
bool turn_is_clear_of_vertices(const std::vector<const Path64*>& rings, const Point64& a,
                               const Point64& b, const Point64& corner, int64_t turn_x,
                               int64_t row) {
    const int64_t low = std::min(row, corner.y), high = std::max(row, corner.y);
    const Point64 turn(turn_x, row);
    for (const Path64* ring : rings) {
        for (const Point64& p : *ring) {
            if (p.y <= low || p.y >= high) continue;  // the row holds nothing inside; the corner's is it
            const RowCrossing on_edge = row_crossing(a, b, p.y);
            const RowCrossing on_dog_leg = row_crossing(turn, corner, p.y);
            const RowCrossing at = grid_crossing(p.x);
            if (!left_of(at, on_edge) && !left_of(on_dog_leg, at)) return false;
        }
    }
    return true;
}

// THE CORNER A CUT MAY TURN TO, for `stitch`: the index in `contour` of the
// end of contour edge `edge` that the cut from `source` (a hole's leftmost
// vertex) turns to, nearer end first, or contour.size() when it lands on the
// edge as before. The edge must cross the source's row strictly between its
// ends, off the grid, and be the whole original edge; the corner must appear
// once in the contour, the rows from the cut's to the corner's must hold no
// other hole's leftmost vertex (`hole_rows`, sorted), and no vertex of the
// polygon's `rings` may lie in the turn's thin triangle.
// O(contour + vertices) per cut.
size_t turn_corner(const Path64& contour, const std::vector<uint32_t>& along,
                   const OriginalEdges& originals, size_t edge, const Point64& source,
                   const std::vector<int64_t>& hole_rows,
                   const std::vector<const Path64*>& rings) {
    const size_t n = contour.size();
    const size_t ends[2] = {edge, (edge + 1) % n};
    const Point64& a = contour[ends[0]];
    const Point64& b = contour[ends[1]];
    const int64_t row = source.y;
    if (a.y == b.y || row <= std::min(a.y, b.y) || row >= std::max(a.y, b.y)) return n;
    if (along[edge] == OriginalEdges::kCut || originals.ends(along[edge]) != std::make_pair(a, b)) {
        return n;
    }
    const RowCrossing at = row_crossing(a, b, row);
    const int64_t turn_x = at.whole + 1;
    if (at.remainder == 0 || turn_x > source.x) return n;
    const bool a_nearer = std::llabs(a.y - row) <= std::llabs(b.y - row);
    for (const size_t c : {ends[a_nearer ? 0 : 1], ends[a_nearer ? 1 : 0]}) {
        const Point64& corner = contour[c];
        const int64_t low = std::min(row, corner.y), high = std::max(row, corner.y);
        const auto rows_in = std::upper_bound(hole_rows.begin(), hole_rows.end(), high) -
                             std::lower_bound(hole_rows.begin(), hole_rows.end(), low);
        if (rows_in != 1) continue;  // only this hole's own row
        if (std::count(contour.begin(), contour.end(), corner) != 1) continue;
        if (turn_is_clear_of_vertices(rings, a, b, corner, turn_x, row)) return c;
    }
    return n;
}

// A ring written with a repeated point -- a cut of zero length lands on the
// very vertex it leaves from, or a hole's vertex IS the contour's -- holds a
// zero-length edge, which a distance check would pair with its neighbours.
// Every repeat is dropped, the later visit's edge leading on (`along` kept in
// step when given), the wrap-around repeat too. O(ring).
void drop_repeated_points(Path64& out, std::vector<uint32_t>* along) {
    size_t w = 0;
    for (size_t r = 0; r < out.size(); ++r) {
        if (w > 0 && out[r] == out[w - 1]) {
            if (along != nullptr) (*along)[w - 1] = (*along)[r];
            continue;
        }
        out[w] = out[r];
        if (along != nullptr) (*along)[w] = (*along)[r];
        ++w;
    }
    out.resize(w);
    if (along != nullptr) along->resize(w);
    while (out.size() > 1 && out.back() == out.front()) {
        out.pop_back();
        if (along != nullptr) along->pop_back();
    }
}

// STITCH ONE HOLE INTO THE CONTOUR by a horizontal cut from the hole's
// leftmost vertex to the nearest contour edge on its left. Holes are
// stitched in order of that vertex, left first, so everything the ray can
// meet is already part of the contour -- the hull, or a hole stitched
// before -- and the cut crosses nothing. A sloped edge is met at the exact
// crossing with the original edge, rounded once, so every landing lies
// within half a dbu of the edge it cuts, however many cuts land on that
// edge. `along[i]` names the original edge under contour edge i and is kept
// in step with the contour; `originals` gains the hole's edges.
// O(contour + hole) per hole.
//
// WHERE IT CAN, A CUT MEETING A SLOPED EDGE OFF THE GRID KEEPS THE EDGE
// WHOLE instead (turn_corner): it stops at the first grid point past the
// crossing and turns to the nearer end of the edge that passes the test --
// the contour edge is still the whole original edge (no earlier landing
// split it), the corner appears once in the contour (no earlier join
// there), no other hole's leftmost vertex lies in the rows from the cut's
// to the corner's (`hole_rows`, those rows of every hole of the polygon,
// sorted) so no other cut can meet the dog-leg or the corner, and no vertex
// of the polygon (`rings`) lies in the turn's thin triangle. The rounded
// landing above moves the area by up to half a dbu times the edge's length;
// the turn moves nothing.
void stitch(Path64& contour, std::vector<uint32_t>& along, OriginalEdges& originals,
            const Path64& hole, const std::vector<int64_t>& hole_rows,
            const std::vector<const Path64*>& rings) {
    constexpr uint32_t kCut = OriginalEdges::kCut;
    const size_t k = leftmost(hole);
    const size_t m = hole.size();
    const size_t n = contour.size();
    size_t best_edge = n;
    Point64 best_point{0, 0};
    if (!find_cut(contour, &along, &originals, hole[k].x, hole[k].y, best_edge, best_point)) {
        throw std::runtime_error(
            "bridge: a hole has no contour edge to its left -- the hole is "
            "not inside its hull");
    }
    const size_t corner =
        turn_corner(contour, along, originals, best_edge, hole[k], hole_rows, rings);
    const uint32_t hole_edges = originals.add(hole);
    if (corner != n) {
        // contour[corner] -> turn point -> the hole once round -> turn
        // point -> contour[corner] again, whose own edge then leads on.
        const RowCrossing at = row_crossing(contour[best_edge], contour[(best_edge + 1) % n], hole[k].y);
        const Point64 turn(at.whole + 1, hole[k].y);
        Path64 out;
        std::vector<uint32_t> out_along;
        out.reserve(n + m + 4);
        out_along.reserve(n + m + 4);
        for (size_t i = 0; i <= corner; ++i) {
            out.push_back(contour[i]);
            out_along.push_back(i == corner ? kCut : along[i]);
        }
        if (turn != hole[k]) {
            out.push_back(turn);
            out_along.push_back(kCut);
        }
        for (size_t j = 0; j <= m; ++j) {
            out.push_back(hole[(k + j) % m]);
            out_along.push_back(j < m ? hole_edges + static_cast<uint32_t>((k + j) % m) : kCut);
        }
        if (turn != hole[k]) {
            out.push_back(turn);
            out_along.push_back(kCut);
        }
        out.push_back(contour[corner]);
        out_along.push_back(along[corner]);
        for (size_t i = corner + 1; i < n; ++i) {
            out.push_back(contour[i]);
            out_along.push_back(along[i]);
        }
        drop_repeated_points(out, &out_along);
        contour = std::move(out);
        along = std::move(out_along);
        return;
    }
    Path64 out;
    std::vector<uint32_t> out_along;
    out.reserve(n + m + 3);
    out_along.reserve(n + m + 3);
    for (size_t i = 0; i <= best_edge; ++i) {
        out.push_back(contour[i]);
        out_along.push_back(along[i]);
    }
    // The cut leaves from the landing point; the rest of the edge it cut
    // leaves from the landing's second visit, after the hole.
    if (out.back() == best_point) {
        out_along.back() = kCut;
    } else {
        out.push_back(best_point);
        out_along.push_back(kCut);
    }
    for (size_t j = 0; j <= m; ++j) {
        out.push_back(hole[(k + j) % m]);
        out_along.push_back(j < m ? hole_edges + static_cast<uint32_t>((k + j) % m) : kCut);
    }
    out.push_back(best_point);
    out_along.push_back(along[best_edge]);
    for (size_t i = best_edge + 1; i < n; ++i) {
        if (contour[i] == out.back()) {
            out_along.back() = along[i];  // the same point: its edge leads on
        } else {
            out.push_back(contour[i]);
            out_along.push_back(along[i]);
        }
    }
    drop_repeated_points(out, &out_along);
    contour = std::move(out);
    along = std::move(out_along);
}

// ---- keyhole cuts that join two vertices (vertex_keyhole_rings_from_polygon_set)

// Twice the signed area of the triangle (a, b, c): positive when c lies left
// of the line from a to b. Exact in 128 bits for coordinates within +-2^60.
__int128 turn(const Point64& a, const Point64& b, const Point64& c) {
    return static_cast<__int128>(b.x - a.x) * (c.y - a.y) - static_cast<__int128>(b.y - a.y) * (c.x - a.x);
}

// The cross product of two directions, exact as `turn`.
__int128 cross(int64_t ux, int64_t uy, int64_t vx, int64_t vy) {
    return static_cast<__int128>(ux) * vy - static_cast<__int128>(uy) * vx;
}

// Whether the direction (dx, dy) leaves contour vertex `at` INTO the
// contour's inside, strictly: between the outgoing edge and the reversed
// incoming one, turning counter-clockwise (the contour is counter-clockwise,
// so its inside lies left of every edge). At a reflex vertex that wedge is
// wider than a half-plane; on a straight run it is the half-plane on the
// left. A vertex a cut has visited twice is asked at each visit: only one
// visit's wedge holds a given direction. The edges are taken to the nearest
// contour points DIFFERENT from the vertex on either side: a hole whose
// leftmost vertex touches the contour is joined by a cut of zero length,
// which writes that point twice in a row, and a zero-length edge has no
// direction to judge a wedge by. O(1) but for such repeats.
bool leaves_inward(const Path64& contour, size_t at, int64_t dx, int64_t dy) {
    const size_t n = contour.size();
    const Point64& here = contour[at];
    size_t before = (at + n - 1) % n, after = (at + 1) % n;
    for (size_t step = 0; step < n && contour[before] == here; ++step) before = (before + n - 1) % n;
    for (size_t step = 0; step < n && contour[after] == here; ++step) after = (after + 1) % n;
    const Point64& prev = contour[before];
    const Point64& next = contour[after];
    const int64_t in_x = here.x - prev.x, in_y = here.y - prev.y;
    const int64_t out_x = next.x - here.x, out_y = next.y - here.y;
    const __int128 bend = cross(in_x, in_y, out_x, out_y);
    const bool left_of_out = cross(out_x, out_y, dx, dy) > 0;
    const bool left_of_in = cross(in_x, in_y, dx, dy) > 0;
    if (bend > 0) return left_of_out && left_of_in;  // convex
    if (bend < 0) return left_of_out || left_of_in;  // reflex
    return left_of_out;                              // straight on (or a spike: asked as straight)
}

// THE VERTEX A HOLE'S CUT CAN JOIN when the horizontal cut from the hole's
// leftmost vertex `m` would land on contour edge `edge` strictly inside it,
// off the grid. Of that edge's two ends, take the one further left, `p`: the
// cut m-p sweeps the triangle (m, landing, p), which lies in the polygon but
// for the contour vertices inside it. If none is, p is seen from m;
// otherwise the vertex inside whose direction from m turns least away from
// the leftward ray is (nearest first among equal turns) -- nothing of the
// contour can lie between it and m. Exact: the triangle's sides lie on the
// row of m, on the edge's line and on the line m-p, all tested by integer
// turns. Returns the contour position of that vertex at which the cut
// enters the inside (see leaves_inward), or n when no visit admits it.
// O(contour).
size_t seen_vertex(const Path64& contour, size_t edge, const Point64& m) {
    const size_t n = contour.size();
    const Point64& a = contour[edge];
    const Point64& b = contour[(edge + 1) % n];
    const Point64 p = a.x <= b.x ? a : b;
    const int side_of_p = p.y > m.y ? 1 : -1;        // the triangle's half above or below the row
    const int side_of_m = turn(a, b, m) > 0 ? 1 : -1;  // m's side of the edge's line
    auto sign = [](__int128 v) { return (v > 0) - (v < 0); };
    // "q turns less from the ray than best": |dy_q| / dx_q < |dy_best| / dx_best, then nearer
    auto turns_less = [&](const Point64& q, const Point64& best) {
        const int64_t qdx = m.x - q.x, qdy = q.y > m.y ? q.y - m.y : m.y - q.y;
        const int64_t bdx = m.x - best.x, bdy = best.y > m.y ? best.y - m.y : m.y - best.y;
        const __int128 l = static_cast<__int128>(qdy) * bdx, r = static_cast<__int128>(bdy) * qdx;
        return l < r || (l == r && qdx < bdx);
    };
    Point64 best = p;
    for (size_t k = 0; k < n; ++k) {
        const Point64& q = contour[k];
        if (q == p || q.x >= m.x) continue;
        if ((q.y > m.y ? 1 : (q.y < m.y ? -1 : 0)) != side_of_p) continue;  // on the row, or the other half
        if (side_of_p > 0 ? q.y > p.y : q.y < p.y) continue;                 // beyond p's row
        const int edge_side = sign(turn(a, b, q));
        if (edge_side != 0 && edge_side != side_of_m) continue;              // beyond the edge's line
        const int cut_side = sign(turn(m, p, q));
        if (cut_side != 0 && cut_side != side_of_p) continue;                // beyond the line m-p
        if (turns_less(q, best)) best = q;
    }
    for (size_t k = 0; k < n; ++k) {
        if (contour[k] == best && leaves_inward(contour, k, m.x - best.x, m.y - best.y)) return k;
    }
    return n;
}

// The contour with `hole` joined at contour position `at`: ... at, the hole
// from its vertex `first` round to that vertex again, at again, ... -- a cut
// from contour[at] to hole[first] run both ways. O(contour + hole).
// A cut of zero length (the hole's vertex IS the contour's) writes the
// shared point once at each passage, never twice in a row: a repeated point
// is a zero-length edge, which a distance check would pair.
void join_at_vertex(Path64& contour, size_t at, const Path64& hole, size_t first) {
    const size_t n = contour.size(), m = hole.size();
    Path64 out;
    out.reserve(n + m + 2);
    out.insert(out.end(), contour.begin(), contour.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    for (size_t j = 0; j <= m; ++j) {
        const Point64& p = hole[(first + j) % m];
        if (p != out.back()) out.push_back(p);
    }
    for (size_t i = at; i < n; ++i) {
        if (contour[i] != out.back()) out.push_back(contour[i]);
    }
    if (out.size() > 1 && out.back() == out.front()) out.pop_back();
    contour = std::move(out);
}

// The contour with `hole` joined at the grid point `landing` of contour edge
// `edge` (an end of it, or a point the edge passes exactly): the stitch's
// splice, landing kept once where it is an end. O(contour + hole).
void join_at_landing(Path64& contour, size_t edge, const Point64& landing, const Path64& hole,
                     size_t first) {
    const size_t n = contour.size(), m = hole.size();
    Path64 out;
    out.reserve(n + m + 3);
    out.insert(out.end(), contour.begin(), contour.begin() + static_cast<std::ptrdiff_t>(edge) + 1);
    if (out.back() != landing) out.push_back(landing);
    for (size_t j = 0; j <= m; ++j) {
        const Point64& p = hole[(first + j) % m];
        if (p != out.back()) out.push_back(p);
    }
    if (out.back() != landing) out.push_back(landing);
    for (size_t i = edge + 1; i < n; ++i) {
        if (contour[i] != out.back()) out.push_back(contour[i]);
    }
    if (out.size() > 1 && out.back() == out.front()) out.pop_back();
    contour = std::move(out);
}

// Whether every edge of `ring` is horizontal, vertical or at 45 degrees: a
// row crosses such an edge at a grid point, so no cut into it is rounded.
bool cuts_land_on_grid(const Path64& ring) {
    const size_t n = ring.size();
    for (size_t i = 0; i < n; ++i) {
        const int64_t dx = ring[(i + 1) % n].x - ring[i].x, dy = ring[(i + 1) % n].y - ring[i].y;
        if (dx != 0 && dy != 0 && dx != dy && dx != -dy) return false;
    }
    return true;
}

// ONE POLYGON AS A KEYHOLE RING WHOSE CUTS ROUND NOTHING: holes joined left
// first (by leftmost vertex), each by the horizontal cut from its leftmost
// vertex where that cut meets the contour at a grid point (a vertex, or an
// exact crossing), else by a cut to a vertex it sees (seen_vertex). Read as
// a ring and merged, it is the polygon exactly. `hull` counter-clockwise,
// holes clockwise. Throws as the stitch does when a hole has no contour edge
// to its left. O(holes x contour).
void join_holes_by_vertices(Path64& contour, std::vector<const Path64*> holes);

Path64 vertex_keyhole_contour(const Path64& hull, std::vector<const Path64*> holes) {
    Path64 contour = hull;
    join_holes_by_vertices(contour, std::move(holes));
    return contour;
}

// The joins of vertex_keyhole_contour, into a contour that may already hold
// joined holes (the sweep's, keyhole_contour): each hole, left first, by the
// horizontal cut where it meets the contour at a grid point, else by a cut
// to a vertex it sees. A "hole" may be a cycle the sweep left (keyhole.hpp:
// a hole with others spliced into it, a point visited twice); it is joined
// from its leftmost point, which is its own hole's leftmost vertex, the
// cycle's other holes lying right of it. O(holes x contour).
void join_holes_by_vertices(Path64& contour, std::vector<const Path64*> holes) {
    std::sort(holes.begin(), holes.end(), [](const Path64* a, const Path64* b) {
        const Point64& p = (*a)[leftmost(*a)];
        const Point64& q = (*b)[leftmost(*b)];
        return p.x < q.x || (p.x == q.x && p.y < q.y);
    });
    for (const Path64* hole : holes) {
        const size_t first = leftmost(*hole);
        const Point64& m = (*hole)[first];
        size_t edge = 0;
        Point64 landing{0, 0};
        RowCrossing at;
        if (!find_cut(contour, nullptr, nullptr, m.x, m.y, edge, landing, &at)) {
            throw std::runtime_error(
                "bridge: a hole has no contour edge to its left -- the hole is not inside its hull");
        }
        if (at.remainder != 0) {
            const size_t seen = seen_vertex(contour, edge, m);
            if (seen < contour.size()) {
                join_at_vertex(contour, seen, *hole, first);
                continue;
            }
            // no visit of the vertex admits the cut (degenerate contours
            // only): the stitch's rounded landing, as rings_from_layer_polygons
        }
        join_at_landing(contour, edge, landing, *hole, first);
    }
}

// THE EXACT MERGE (bridge/exact.hpp): the geometry core's own merge
// (PolygonSet::ensure_merge_normalized -> BooleanEngine) tiles a layer
// above 2,048 items and stitches the seams afterwards; the covered area is
// identical but a seam can leave vertices in the rings -- measured on
// trident: two psd vertices off the 5 nm grid and a metal2 spike read as
// an acute corner, none of which KLayout or the geometry core's reader has.
// Vertex-reading checks (ongrid, corners, edges) need the clean rings.
void merge_exact(geometry::LayerPolygons& data) {
    data = exact_boolean(data, nullptr, ExactOp::Merge, data.layer_key);
}

std::unique_ptr<api::PolygonSet> wrap(geometry::LayerPolygons&& data) {
    auto out = std::make_unique<api::PolygonSet>(std::move(data));
    out->set_derived_layer(true);
    return out;
}

}  // namespace

// Stop between native merge stages; connected clipping tasks remain indivisible.
std::unique_ptr<api::PolygonSet> merged_exact(api::PolygonSet& set, Cancellation cancel) {
    cancel.checkpoint();
    const geometry::LayerPolygons& src = set.get_data();
    return wrap(exact_boolean(src, nullptr, ExactOp::Merge, src.layer_key, cancel));
}

std::unique_ptr<api::PolygonSet> merged_exact_with_clusters(api::PolygonSet& set, MergeClusters& clusters) {
    const geometry::LayerPolygons& src = set.get_data();
    return wrap(exact_merge_with_clusters(src, src.layer_key, clusters));
}

void mark_subset_merged(api::PolygonSet& subset, api::PolygonSet& source) {
    // A SUBSET OF A MERGED SET'S POLYGONS IS MERGED, but the geometry core's
    // filters (hole counts, ratios, select_by_mask) do not say so. Unflagged,
    // the next to_edges / corners / interacting merged it again IN PLACE by
    // the tiled BooleanEngine -- seams, and its healer's temp files on disk.
    if (!source.is_merge_normalized()) {
        return;
    }
    auto& data = const_cast<geometry::LayerPolygons&>(subset.get_data());
    if (!data.has_valid_topology()) {
        geometry::topology::attach_or_throw(data, "bridge: a subset of a merged set");
    }
    data.merge_normalized = true;
}

std::unique_ptr<api::PolygonSet> holes_exact(api::PolygonSet& set) {
    // THE HOLES AS POLYGONS OF THEIR OWN, which is what KLayout's holes()
    // answers. A hole path runs the hole's way round -- Clipper2 holes are
    // negative -- so it is turned POSITIVE here: copied as it stood (the
    // geometry core's own holes()), each one was a self-owning negative ring,
    // and everything downstream read it inside out (`holes().sized(+d)`
    // shrank). ONE ROW PER HOLE, UNMERGED, as KLayout answers: two holes touching at a corner are two rows, and a hole
    // inside the hole of another polygon is a row of its own (merged, they
    // were one). The answer is not flagged merged; the route
    // keeps its merged view for the commands that read one.
    const geometry::LayerPolygons& data = set.get_data();
    const Polygons polys = group_polygons(data);
    geometry::LayerPolygons out;
    out.layer_key = data.layer_key;
    for (const auto& owned : polys.holes) {
        for (size_t h : owned) {
            Path64 ring = data.paths[h];
            if (Clipper2Lib::Area(ring) < 0) {
                std::reverse(ring.begin(), ring.end());
            }
            out.paths.push_back(std::move(ring));
        }
    }
    geometry::topology::assign_self_topology(out);
    return wrap(std::move(out));
}

std::unique_ptr<api::PolygonSet> boolean_exact(api::PolygonSet& a,
                                               api::PolygonSet& b,
                                               int32_t op) {
    const geometry::LayerPolygons& pa = a.get_data();
    const geometry::LayerPolygons& pb = b.get_data();
    return wrap(exact_boolean(pa, &pb, static_cast<ExactOp>(op), pa.layer_key));
}

namespace {

// `more`'s polygons appended after `out`'s, their topology indices moved by
// the paths already there. Both carry a valid sidecar.
void append_polygons(geometry::LayerPolygons& out, geometry::LayerPolygons&& more) {
    const auto base = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < more.paths.size(); ++k) {
        out.paths.push_back(std::move(more.paths[k]));
        out.parent_idx.push_back(more.parent_idx[k] < 0 ? -1 : more.parent_idx[k] + base);
        out.owner_idx.push_back(more.owner_idx[k] < 0 ? -1 : more.owner_idx[k] + base);
    }
}

}  // namespace

// The pieces of `a op b` and, where it differs from them, their merged view
// (pieces touching at a point joined, as a merged-semantics reader needs).
//
// THE ROWS OF AN XOR ARE ITS TWO HALVES, a - b and then b - a, each the
// pieces its own boolean answers, never joined across the halves: two
// pieces sharing an edge, one from each half, stay two rows. That is
// KLayout's count (two abutting boxes xor are 2, a hole xor the plug that
// fills it is 2 in deep mode).
//
// The merged view is that one Clipper2 xor of the operands, as a
// merged-semantics reader sees it -- so the covered area is the same either
// way. Its own answer is mended where it traces an edge the two halves share
// twice (run_task, exact.cpp), and its pieces touching at a point are
// joined, so the view is KLayout's merged xor. (A merge of the two halves
// gives the same view, but on a filled GF180 caravel, caravel_180014fb,
// Metal1 ^ Metal2 -- 13.7 M vertices in, 3.4 M rows -- it raised the step's
// peak from 6.75 to 7.77 GB.) A half that is empty leaves the xor's own
// rows, which are then that other half.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_exact_split(api::PolygonSet& a, api::PolygonSet& b, int32_t op, Cancellation cancel) {
    cancel.checkpoint();
    const geometry::LayerPolygons& pa = a.get_data();
    const geometry::LayerPolygons& pb = b.get_data();
    geometry::LayerPolygons view;
    bool differs = false;
    auto merged = exact_boolean_split(pa, &pb, static_cast<ExactOp>(op),
                                      pa.layer_key, &view, &differs, nullptr, cancel);
    if (static_cast<ExactOp>(op) != ExactOp::Xor) {
        return {wrap(std::move(merged)), differs ? wrap(std::move(view)) : nullptr};
    }
    geometry::LayerPolygons halves = exact_boolean(pa, &pb, ExactOp::Not, pa.layer_key, cancel);
    geometry::LayerPolygons theirs = exact_boolean(pb, &pa, ExactOp::Not, pa.layer_key, cancel);
    if (halves.paths.empty() || theirs.paths.empty()) {
        return {wrap(std::move(merged)), differs ? wrap(std::move(view)) : nullptr};
    }
    append_polygons(halves, std::move(theirs));
    return {wrap(std::move(halves)), wrap(differs ? std::move(view) : std::move(merged))};
}

// Preserve original-contour crossing history, including in both xor halves.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_original_split(api::PolygonSet& a, api::PolygonSet& b, int32_t op, Cancellation cancel) {
    const auto& pa = a.get_data();
    const auto& pb = b.get_data();
    geometry::LayerPolygons view;
    bool differs = false;
    auto result = exact_boolean_original_split(pa, &pb, static_cast<ExactOp>(op), pa.layer_key,
                                               &view, &differs, cancel);
    if (static_cast<ExactOp>(op) != ExactOp::Xor)
        return {wrap(std::move(result)), differs ? wrap(std::move(view)) : nullptr};
    auto first = exact_boolean_original_split(pa, &pb, ExactOp::Not, pa.layer_key, nullptr, nullptr, cancel);
    auto second = exact_boolean_original_split(pb, &pa, ExactOp::Not, pa.layer_key, nullptr, nullptr, cancel);
    if (first.paths.empty() || second.paths.empty())
        return {wrap(std::move(result)), differs ? wrap(std::move(view)) : nullptr};
    append_polygons(first, std::move(second));
    return {wrap(std::move(first)), wrap(differs ? std::move(view) : std::move(result))};
}

// Read-only test over the set's paths (rings.hpp). O(vertices).
bool has_sloped_edge(api::PolygonSet& set) {
    return exact_has_sloped_edge(set.get_data());
}

namespace {

// Whether any ring of the stored stream has an edge with both a dx and a dy
// (closing edge included). Ring starts by one prefix sum, then one parallel
// pass over the rings with an or-reduction. See rings.hpp.
template <typename Coord>
bool stream_has_sloped_edge(const Coord* x, const Coord* y, const int64_t* sizes, size_t ring_count,
                            size_t available) {
    std::vector<int64_t> starts(ring_count + 1, 0);
    bool overrun = false;
    for (size_t r = 0; r < ring_count; ++r) {
        const int64_t count = sizes[r];
        if (count < 0) throw std::invalid_argument("bridge: a ring size is negative");
        if (static_cast<size_t>(count) > available - static_cast<size_t>(starts[r]) ||
            count > INT64_MAX - starts[r]) overrun = true;
        starts[r + 1] = overrun ? starts[r] : starts[r] + count;
    }
    if (overrun) throw std::out_of_range("Out of bounds on buffer access (axis 0)");
    bool sloped = false;
#pragma omp parallel for schedule(static) reduction(||:sloped)
    for (int64_t r = 0; r < static_cast<int64_t>(ring_count); ++r) {
        const int64_t first = starts[r], n = starts[r + 1] - first;
        for (int64_t v = 0; v < n; ++v) {
            const int64_t a = first + v, b = first + (v + 1) % n;
            if (x[a] != x[b] && y[a] != y[b]) {
                sloped = true;
                break;
            }
        }
    }
    return sloped;
}

}  // namespace

bool rings_have_sloped_edge(const int32_t* x, const int32_t* y, const int64_t* sizes, size_t ring_count) {
    return stream_has_sloped_edge(x, y, sizes, ring_count, INT64_MAX);
}

bool rings_have_sloped_edge(const int32_t* x, const int32_t* y, const int64_t* sizes, size_t ring_count,
                            size_t available) {
    return stream_has_sloped_edge(x, y, sizes, ring_count, available);
}

bool rings_have_sloped_edge(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t ring_count) {
    return stream_has_sloped_edge(x, y, sizes, ring_count, INT64_MAX);
}

bool rings_have_sloped_edge(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t ring_count,
                            size_t available) {
    return stream_has_sloped_edge(x, y, sizes, ring_count, available);
}

namespace {

// `pieces` then `more` as one set (append_polygons); either may be empty.
geometry::LayerPolygons joined_answers(api::PolygonSet& pieces, api::PolygonSet& more) {
    geometry::LayerPolygons out = pieces.get_data();
    const geometry::LayerPolygons& tail = more.get_data();
    if (out.paths.empty()) return tail;
    if (tail.paths.empty()) return out;
    geometry::LayerPolygons copy = tail;
    append_polygons(out, std::move(copy));
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

// `data`'s polygons (hull and holes) in the order `order` lists their
// positions; every path's parent and owner follow it. One gather of the
// paths. Memory: the answer once more while it is rebuilt.
geometry::LayerPolygons reordered(geometry::LayerPolygons&& data, const std::vector<int64_t>& order) {
    const Polygons polys = group_polygons(data);
    const size_t n = data.paths.size();
    std::vector<size_t> sequence;
    sequence.reserve(n);
    for (int64_t p : order) {
        sequence.push_back(polys.hulls[static_cast<size_t>(p)]);
        sequence.insert(sequence.end(), polys.holes[static_cast<size_t>(p)].begin(),
                        polys.holes[static_cast<size_t>(p)].end());
    }
    if (sequence.size() != n) return std::move(data);  // a path no polygon owns: keep the order as it is
    std::vector<int32_t> moved_to(n, -1);
    for (size_t k = 0; k < n; ++k) moved_to[sequence[k]] = static_cast<int32_t>(k);
    const bool topology = data.has_valid_topology();
    geometry::LayerPolygons out;
    out.layer_key = data.layer_key;
    out.paths.reserve(n);
    for (size_t k = 0; k < n; ++k) {
        const size_t old = sequence[k];
        out.paths.push_back(std::move(data.paths[old]));
        if (topology) {
            const int32_t parent = data.parent_idx[old];
            const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[old], n, old));
            out.parent_idx.push_back(parent < 0 ? -1 : moved_to[static_cast<size_t>(parent)]);
            out.owner_idx.push_back(moved_to[owner]);
        }
    }
    out.topology_valid = data.topology_valid;
    out.merge_normalized = data.merge_normalized;
    return out;
}

}  // namespace

// Groups with a sloped edge swept as drawn, the rest from the merged
// operands (rings.hpp). The two answers never touch; they are joined and
// put in the merged boolean's order of groups (exact_contour_order), so a
// group answers where the merged operands' boolean answers it.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_contour_split(api::PolygonSet& a_rows, api::PolygonSet& b_rows,
                      api::PolygonSet& a_merged, api::PolygonSet& b_merged, int32_t op, Cancellation cancel) {
    cancel.checkpoint();
    if (!has_sloped_edge(a_rows) && !has_sloped_edge(b_rows)) {
        return boolean_exact_split(a_merged, b_merged, op, cancel);
    }
    const ContourGroups groups = exact_contour_groups(a_rows.get_data(), b_rows.get_data(),
                                                      a_merged.get_data(), b_merged.get_data(), cancel);
    if (groups.a_merged.empty() && groups.b_merged.empty()) {
        return boolean_original_split(a_rows, b_rows, op, cancel);
    }
    if (groups.a_rows.empty() && groups.b_rows.empty()) {
        return boolean_exact_split(a_merged, b_merged, op, cancel);
    }
    auto merged_a = select_polygons(a_merged, groups.a_merged.data(), groups.a_merged.size());
    auto merged_b = select_polygons(b_merged, groups.b_merged.data(), groups.b_merged.size());
    auto rows_a = select_polygons(a_rows, groups.a_rows.data(), groups.a_rows.size());
    auto rows_b = select_polygons(b_rows, groups.b_rows.data(), groups.b_rows.size());
    auto plain = boolean_exact_split(*merged_a, *merged_b, op, cancel);
    auto swept = boolean_original_split(*rows_a, *rows_b, op, cancel);
    // (An xor's rows are its two halves, each half in its own order: kept
    // as joined.)
    const bool halves = static_cast<ExactOp>(op) == ExactOp::Xor;
    const auto in_group_order = [&](geometry::LayerPolygons&& joined) {
        if (halves) return wrap(std::move(joined));
        const auto order = exact_contour_order(a_rows.get_data(), b_rows.get_data(), a_merged.get_data(),
                                               b_merged.get_data(), joined, cancel);
        return wrap(reordered(std::move(joined), order));
    };
    auto pieces = in_group_order(joined_answers(*plain.first, *swept.first));
    if (plain.second == nullptr && swept.second == nullptr) return {std::move(pieces), nullptr};
    auto view = in_group_order(joined_answers(plain.second ? *plain.second : *plain.first,
                                              swept.second ? *swept.second : *swept.first));
    return {std::move(pieces), std::move(view)};
}

namespace {

// A MERGE'S ANSWER AS THE KEYHOLE EXPORT CAN STITCH IT: `merged` itself, or,
// when some hole's cut finds no edge of its hull (rings_exportable false),
// the same polygons with that hole placed (with_stranded_holes_placed) if
// that makes every hole placeable; otherwise `merged` unchanged. Rounding
// the crossings of many sloped edges within one pixel can leave a hole edge
// crossing its hull edge off the grid (the merge of the four rings
// (6,9) (5,12) (1,9) (9,1) | (0,3) (11,2) (5,0) (14,15) | (7,14) (5,7) (1,4)
// (2,0) | (14,6) (3,16) (4,12): a hole vertex at (3,6) lies a pixel outside
// its hull); the export then raised long after the merge, wherever the rings
// were first read -- a deck's output step. Placed here, every reader of the
// merge gets polygons it can export. Work: the export's own test, one pass
// over each hull per hole (a sweep for a hull of many holes), no copy; only
// a failing answer pays for the placement.
std::unique_ptr<api::PolygonSet> exportable_merge(std::unique_ptr<api::PolygonSet> merged, FlatBuildCounts* counts = nullptr) {
    if (rings_exportable(*merged, counts)) return merged;
    std::unique_ptr<api::PolygonSet> placed = with_stranded_holes_placed(*merged);
    FlatBuildCounts placed_counts;
    if (placed == nullptr || !rings_exportable(*placed, counts ? &placed_counts : nullptr)) return merged;
    if (counts) *counts = placed_counts;
    return placed;
}

}  // namespace

template <bool bounded, typename Coord>
static std::unique_ptr<api::PolygonSet> build_rings(
    uint32_t layer_key, const Coord* x, const Coord* y,
    const int64_t* sizes, size_t ring_count, size_t vertices, bool merge) {
    // THE GEOMETRY CORE'S COORDINATE RANGE, the same bound the binding's
    // stream check holds (`_kernel._stream`): within +-2^60 every span is
    // below 2^61 and every cell offset, tile corner and cross-product factor
    // the geometry forms stays in int64.
    constexpr int64_t kCoordinateLimit = int64_t{1} << 60;
    geometry::LayerPolygons data;
    data.layer_key = layer_key;
    data.paths.resize(ring_count);
    size_t at = 0;
    for (size_t r = 0; r < ring_count; ++r) {
        const auto count = static_cast<size_t>(sizes[r]);
        // Public buffers can change between preflight and construction.
        if constexpr (bounded) {
            if (count > vertices - at) throw std::invalid_argument("bridge: ring sizes do not tile the columns");
        }
        Path64& path = data.paths[r];
        path.resize(count);
        // REVERSED: the product's outers are clockwise, Clipper2's
        // positive rings counter-clockwise.
        for (size_t v = 0; v < count; ++v) {
            const size_t src = at + count - 1 - v;
            const Point64 point(x[src], y[src]);
            if (point.x < -kCoordinateLimit || point.x > kCoordinateLimit ||
                point.y < -kCoordinateLimit || point.y > kCoordinateLimit) {
                throw std::overflow_error(
                    "bridge: a ring coordinate is beyond +-2^60, the geometry core's range");
            }
            path[v] = point;
        }
        // AND THEN EVERY RING POSITIVE, whatever the stream said. A flatten
        // through a MIRRORED placement keeps the vertex order and so runs
        // the ring the other way; under the non-zero rule an overlap of a
        // positive and a negative ring winds to zero and is cut out of the
        // union -- measured on trident, a false notch in psd and metal2
        // (three off-grid vertices, twenty acute corners) when the bridge
        // skipped the product's own re-orientation. One signed area per
        // ring; a keyhole's area is its outer's less its holes', so a
        // keyhole is oriented by its outer as it must be.
        if (Clipper2Lib::Area(path) < 0) {
            std::reverse(path.begin(), path.end());
        }
        at += count;
    }
    if constexpr (bounded) {
        if (at != vertices) throw std::invalid_argument("bridge: ring sizes do not tile the columns");
    }
    if (merge) {
        merge_exact(data);
    } else {
        // EVERY RING ITS OWN POLYGON: a keyhole carries its hole inside
        // the one ring, so no ring owns another.
        geometry::topology::assign_self_topology(data);
    }
    auto set = std::make_unique<api::PolygonSet>(std::move(data));
    set->set_derived_layer(true);
    return merge ? exportable_merge(std::move(set)) : std::move(set);
}

std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, bool merge) {
    return build_rings<false>(layer_key, x, y, sizes, ring_count, 0, merge);
}

std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int32_t* x, const int32_t* y,
    const int64_t* sizes, size_t ring_count, size_t vertices, bool merge) {
    return build_rings<true>(layer_key, x, y, sizes, ring_count, vertices, merge);
}

std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, size_t vertices, bool merge) {
    return build_rings<true>(layer_key, x, y, sizes, ring_count, vertices, merge);
}

namespace {

// Both widths: describe the stream, merge it where it lies, wrap the answer.
template <typename Coord>
std::unique_ptr<api::PolygonSet> merged_from_spans(uint32_t layer_key, const Coord* x,
                                                   const Coord* y, const int64_t* sizes,
                                                   size_t ring_count, uint64_t vertex_count,
                                                   bool clockwise, FlatBuildCounts* counts) {
    RingSpans<Coord> spans;
    spans.x = x;
    spans.y = y;
    spans.sizes = sizes;
    spans.ring_count = ring_count;
    spans.vertex_count = vertex_count;
    spans.clockwise = clockwise;
    return exportable_merge(wrap(exact_merge_spans(spans, layer_key)), counts);
}

// The `op` of boolean_by_reach_from_spans that answers the reached rings'
// merge alone (outside ExactOp's codes).
constexpr int32_t kReachedOnly = 3;

// Both widths: describe the stream, split it by the partner's reach, and
// answer the boolean (boolean_by_reach_from_spans). With `op` 0 the two
// parts themselves: `rows` the far rows, `view` the reached rows' merge;
// with kReachedOnly `rows` the reached rows' merge alone, `view` null.
// An `and` or `not` with `by_outline` places the rings by the partner's
// outline, so a ring wholly inside the partner is never merged: `not` drops
// it, `and` answers it as it stands (then `unmerged`).
template <typename Coord>
bool reach_boolean_from_spans(uint32_t layer_key, const Coord* x, const Coord* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              bool clockwise, api::PolygonSet& partner, int32_t op,
                              uint64_t most_reached, bool by_outline,
                              std::unique_ptr<api::PolygonSet>& rows,
                              std::unique_ptr<api::PolygonSet>& view, bool& unmerged) {
    unmerged = false;
    if (op != 0 && op != kReachedOnly && static_cast<ExactOp>(op) != ExactOp::And &&
        static_cast<ExactOp>(op) != ExactOp::Not) {
        throw std::invalid_argument("bridge: a boolean by reach is `and` or `not`");
    }
    RingSpans<Coord> spans;
    spans.x = x;
    spans.y = y;
    spans.sizes = sizes;
    spans.ring_count = ring_count;
    spans.vertex_count = vertex_count;
    spans.clockwise = clockwise;
    if (op == kReachedOnly) {
        // THE LARGE OPERAND NEAR A SMALL ONE: only the reached rings, merged;
        // the far ones are neither copied nor merged
        geometry::LayerPolygons reached;
        if (!exact_split_spans_by_reach(spans, partner.get_data(), most_reached, layer_key, nullptr,
                                        reached, false, nullptr)) {
            return false;
        }
        rows = wrap(std::move(reached));
        view = nullptr;
        return true;
    }
    const bool is_and = op != 0 && static_cast<ExactOp>(op) == ExactOp::And;
    const bool placed = op != 0 && by_outline;
    geometry::LayerPolygons far_rows, reached, within_rows;
    // `and` never reads the far rows (they share no point with the partner),
    // so they are not built: one path per far ring, the bulk of the layer
    if (!exact_split_spans_by_reach(spans, partner.get_data(), most_reached, layer_key,
                                    is_and ? nullptr : &far_rows, reached, placed,
                                    placed && is_and ? &within_rows : nullptr)) {
        return false;
    }
    if (op == 0) {
        rows = wrap(std::move(far_rows));
        view = wrap(std::move(reached));
        return true;
    }
    geometry::LayerPolygons merged_view;
    bool differs = false;
    geometry::LayerPolygons pieces = exact_boolean_split(
        reached, &partner.get_data(), static_cast<ExactOp>(op), layer_key, &merged_view, &differs);
    if (is_and) {
        // the far rows share no point with the partner: the pieces are all,
        // with the rows wholly inside it -- UNMERGED then, as `not`'s are
        if (within_rows.paths.empty()) {
            rows = wrap(std::move(pieces));
            view = differs ? wrap(std::move(merged_view)) : nullptr;
            return true;
        }
        merged_view = geometry::LayerPolygons{};
        append_polygons(within_rows, std::move(pieces));
        within_rows.topology_valid = true;
        rows = wrap(std::move(within_rows));
        view = nullptr;
        unmerged = true;
        return true;
    }
    // THE FAR ROWS AND THE PIECES, appended in place (the far rows are the
    // bulk; no second copy of them is made). Unmerged: a piece may overlap a
    // far row, so the merged view is made from these rows when read.
    merged_view = geometry::LayerPolygons{};
    append_polygons(far_rows, std::move(pieces));
    far_rows.topology_valid = true;
    rows = wrap(std::move(far_rows));
    view = nullptr;
    return true;
}

}  // namespace

bool boolean_by_reach_from_spans(
    uint32_t layer_key, const int32_t* x, const int32_t* y, const int64_t* sizes,
    size_t ring_count, uint64_t vertex_count, bool clockwise, api::PolygonSet& partner,
    int32_t op, uint64_t most_reached, bool by_outline, std::unique_ptr<api::PolygonSet>& rows,
    std::unique_ptr<api::PolygonSet>& view, bool& unmerged) {
    return reach_boolean_from_spans(layer_key, x, y, sizes, ring_count, vertex_count, clockwise,
                                    partner, op, most_reached, by_outline, rows, view, unmerged);
}

bool boolean_by_reach_from_spans(
    uint32_t layer_key, const int64_t* x, const int64_t* y, const int64_t* sizes,
    size_t ring_count, uint64_t vertex_count, bool clockwise, api::PolygonSet& partner,
    int32_t op, uint64_t most_reached, bool by_outline, std::unique_ptr<api::PolygonSet>& rows,
    std::unique_ptr<api::PolygonSet>& view, bool& unmerged) {
    return reach_boolean_from_spans(layer_key, x, y, sizes, ring_count, vertex_count, clockwise,
                                    partner, op, most_reached, by_outline, rows, view, unmerged);
}

std::unique_ptr<api::PolygonSet> polygon_set_from_spans(
    uint32_t layer_key, const int32_t* x, const int32_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count, bool clockwise, FlatBuildCounts* counts) {
    return merged_from_spans(layer_key, x, y, sizes, ring_count, vertex_count, clockwise, counts);
}

bool exact_area_dbu2(api::PolygonSet& set, int64_t& area) {
    const geometry::LayerPolygons& data = set.get_data();
    const size_t n = data.paths.size();
    area = 0;
    if (n == 0) return true;
    if (!data.has_valid_topology()) return false;
    // twice each polygon's area: its hull's, less its holes', each path's
    // shoelace exact in 128 bits (a path's vertices are within +-2^62)
    std::vector<__int128> twice(n, 0);
    const auto paths = static_cast<int64_t>(n);
    std::vector<__int128> path_twice(n, 0);
#pragma omp parallel for schedule(static) if (paths > 4096)
    for (int64_t k = 0; k < paths; ++k) {
        const Path64& path = data.paths[static_cast<size_t>(k)];
        __int128 sum = 0;
        for (size_t i = 0; i < path.size(); ++i) {
            const Point64& a = path[i];
            const Point64& b = path[(i + 1) % path.size()];
            sum += static_cast<__int128>(a.x) * b.y - static_cast<__int128>(b.x) * a.y;
        }
        path_twice[static_cast<size_t>(k)] = sum < 0 ? -sum : sum;
    }
    for (size_t k = 0; k < n; ++k) {
        const size_t owner = static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[k], n, k));
        twice[owner] += owner == k ? path_twice[k] : -path_twice[k];
    }
    __int128 total = 0;
    for (size_t k = 0; k < n; ++k) {
        if (twice[k] > 0) total += twice[k] >> 1;  // floored per polygon
    }
    if (total > std::numeric_limits<int64_t>::max()) return false;
    area = static_cast<int64_t>(total);
    return true;
}

std::unique_ptr<api::PolygonSet> polygon_set_from_spans(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count, bool clockwise, FlatBuildCounts* counts) {
    return merged_from_spans(layer_key, x, y, sizes, ring_count, vertex_count, clockwise, counts);
}

std::unique_ptr<api::PolygonSet> polygon_set_from_merged_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count) {
    RingSpans<int64_t> spans;
    spans.x = x;
    spans.y = y;
    spans.sizes = sizes;
    spans.ring_count = ring_count;
    spans.vertex_count = vertex_count;
    spans.clockwise = true;
    return wrap(exact_polygons_from_merged_rings(spans, layer_key));
}

std::unique_ptr<api::PolygonSet> polygon_set_from_merged_paths(uint32_t layer_key, Clipper2Lib::Paths64&& paths) {
    return wrap(exact_polygons_from_merged_paths(std::move(paths), layer_key));
}

std::unique_ptr<api::PolygonSet> polygon_set_from_merged_polygons(uint32_t layer_key, Clipper2Lib::Paths64&& paths,
                                                                  std::vector<int32_t>&& hull_of) {
    return wrap(exact_polygons_from_merged_polygons(std::move(paths), std::move(hull_of), layer_key));
}

void rings_from_polygon_set(api::PolygonSet& set, RingStream& out) {
    rings_from_layer_polygons(set.get_data(), out);
}

namespace {

// Whether polygon `p` needs vertex_keyhole_contour for its cuts to round
// nothing: it has a hole, and some edge of its hull or holes is sloped
// other than at 45 degrees. O(vertices of the polygon).
bool needs_vertex_cuts(const geometry::LayerPolygons& data, const Polygons& polys, size_t p) {
    bool any_hole = false;
    for (size_t h : polys.holes[p]) {
        if (data.paths[h].size() < 3) continue;
        any_hole = true;
        if (!cuts_land_on_grid(data.paths[h])) return true;
    }
    return any_hole && !cuts_land_on_grid(data.paths[polys.hulls[p]]);
}

// Polygon `p` as vertex_keyhole_contour joins it: its hull turned
// counter-clockwise and its holes clockwise first (copies, transient: 16 B a
// vertex of this polygon).
Path64 vertex_keyhole_polygon(const geometry::LayerPolygons& data, const Polygons& polys, size_t p) {
    Path64 hull = data.paths[polys.hulls[p]];
    if (Clipper2Lib::Area(hull) < 0) std::reverse(hull.begin(), hull.end());
    std::vector<Path64> holes;
    holes.reserve(polys.holes[p].size());
    for (size_t h : polys.holes[p]) {
        if (data.paths[h].size() < 3) continue;
        holes.push_back(data.paths[h]);
        if (Clipper2Lib::Area(holes.back()) > 0) std::reverse(holes.back().begin(), holes.back().end());
    }
    std::vector<const Path64*> refs;
    refs.reserve(holes.size());
    for (const Path64& h : holes) refs.push_back(&h);
    return vertex_keyhole_contour(hull, std::move(refs));
}

// The work vertex_keyhole_contour does on polygon `p`, as a count of contour
// vertex visits: each of its holes scans the contour the holes before it
// have grown, at most all of the polygon's vertices -- holes x vertices, an
// upper bound within a factor of about two. O(holes of the polygon).
uint64_t vertex_keyhole_work(const geometry::LayerPolygons& data, const Polygons& polys, size_t p) {
    uint64_t holes = 0;
    uint64_t vertices = data.paths[polys.hulls[p]].size();
    for (size_t h : polys.holes[p]) {
        if (data.paths[h].size() < 3) continue;
        ++holes;
        vertices += data.paths[h].size();
    }
    return holes * vertices;
}

// FROM THIS MUCH WORK (vertex_keyhole_work) a polygon that needs vertex cuts
// tries the sweep first, which costs about as much as joining hole by hole
// does here: measured on plates of 32-gon holes, 100 holes (3.2e5) joined
// hole by hole in half the sweep's time, 400 holes (5.1e6) in 1.4 times it.
// Below it a sweep that rounds a landing would only add its own cost.
constexpr uint64_t kSweepFirstWork = uint64_t{1} << 21;

// WHEN A TEAM PAYS IN ring_stream -- measured on the server, Region.rings()
// at 1 and 12 threads, synthetic merged regions, same bytes at both:
//   - polygons with ONE small hole (a guard ring's shape; 2e3-6.5e4 join work a
//     batch) never: 300,000 of them 321 ms on one thread, 490 ms and 2,901 CPU-ms
//     on a team -- each joins in about a microsecond, its allocations contend
//     on a team and the idle threads spin; 10,000 among 290,000 boxes 92 ms
//     against 347 ms. Release 1.2.0 wrote every stream on the calling thread.
//   - plates of many holes from about 2e6 join work a batch: 512 plates of 32
//     holes (2.2e6) 22.6 -> 10.3 ms, 64 of 400 (4.1e7) 60 -> 19 ms; below it
//     no gain (2,000 plates of 8 holes, 5.8e5: 17.3 -> 15.5 ms at 5x the CPU).
//   - a hull-only copy from about 4e6 vertices: 1.2e6 31.5 -> 40 ms on a
//     team, 4.0e6 102 -> 80 ms, 1.2e7 308 -> 229 ms.
// Join work (vertex_keyhole_work, holes x vertices, summed over a batch's
// polygons with holes) above which the batch's contours are built on a team.
constexpr uint64_t kStreamTeamWork = uint64_t{1} << 21;
// Vertices of a copy above which it is written on a team.
constexpr size_t kStreamCopyTeamVertices = size_t{1} << 22;

// Teams ring_stream has opened (ring_stream_team_count).
std::atomic<int64_t> ring_stream_teams{0};

// Polygons per batch of ring_stream: at most one thread team per batch. A batch of
// one polygon per thread opened a team per few polygons -- 76,000 teams for
// the 910,712 polygons of a GF180 caravel_1800c979 implant region, and on a
// loaded machine each team's barrier waits for its slowest thread: the
// region's stream took over ten minutes where one serial pass takes 0.3 s.
// 8,192 polygons hold a batch's contours to a few MB and open about one team
// per 8,192 polygons.
constexpr size_t kStreamBatchPolygons = 8192;

// The ring stream of `data`, one ring per polygon (see rings.hpp). With
// `vertex_cuts`, a polygon whose cuts could land off the grid
// (needs_vertex_cuts) is joined by vertex_keyhole_contour instead of the
// stitch -- unless it has enough holes for the sweep: then the sweep's ring
// is kept, its cuts landing on a grid point, turned to or run straight to an
// end of the sloped edge they meet, and the holes whose cut would round are
// joined into it by vertex cuts alone (keyhole_contour's `deferred`). Every
// other polygon is written as rings_from_layer_polygons writes it.
// `max_work` (0: no bound) caps the joining by vertex cuts for any one
// polygon -- vertex_keyhole_work for a polygon joined hole by hole, the
// held-back cycles x the points of contour and cycles after the sweep; past
// it the stream is left empty and false returned, before that polygon is
// joined.
// Independent polygons run in bounded batches (kStreamBatchPolygons, or the
// thread count if larger). Only a batch's polygons with holes build a contour,
// on a thread team when their join work passes kStreamTeamWork; the copy
// writes the others' hulls as they stand, on a team past
// kStreamCopyTeamVertices; prefix offsets preserve bytes and order, at any
// thread count. A batch's polygons with holes each record their own outcome,
// and the first refusal or failure in POLYGON order decides, so the call
// refuses or throws exactly as the serial order would, whatever the batch
// size. Work is the sum of contour work plus O(vertices) packing; scratch holds
// at most one batch's contours (its polygons with holes), plus 33 B a polygon of
// the batch for its source pointer, outcome and failure slot. Input topology must be valid.
bool ring_stream(const geometry::LayerPolygons& data, RingStream& out, bool vertex_cuts,
                 uint64_t max_work) {
    const Polygons polys = group_polygons(data);
    out.x.clear();
    out.y.clear();
    out.sizes.clear();
    out.sizes.reserve(polys.hulls.size());
    size_t total = 0;
    for (const auto& path : data.paths) {
        total += path.size();
    }
    out.x.reserve(total);
    out.y.reserve(total);
    // A THREAD TEAM ONLY WHERE IT PAYS (kStreamTeamWork, kStreamCopyTeamVertices):
    // every region a command hands back is streamed here, and below those lines
    // the polygons are written on the calling thread, in the same order and bytes.
    // Hull-only output needs no contour scratch or per-batch team launches.
    if (std::all_of(polys.holes.begin(), polys.holes.end(), [](const auto& holes) { return holes.empty(); })) {
        std::vector<size_t> offsets(polys.hulls.size()+1,0);
        for (size_t p=0; p<polys.hulls.size(); ++p) {
            const size_t count = data.paths[polys.hulls[p]].size();
            offsets[p+1] = offsets[p]+count;
            out.sizes.push_back(static_cast<int64_t>(count));
        }
        out.x.resize(offsets.back()); out.y.resize(offsets.back());
        const bool copy_team = total > kStreamCopyTeamVertices && polys.hulls.size() > 1;
        if (copy_team) ring_stream_teams.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(static) if(copy_team)
        for (size_t p=0; p<polys.hulls.size(); ++p) {
            const auto& path = data.paths[polys.hulls[p]];
            for (size_t v=0; v<path.size(); ++v) {
                out.x[offsets[p]+v] = path[path.size()-1-v].x;
                out.y[offsets[p]+v] = path[path.size()-1-v].y;
            }
        }
        return true;
    }
    const size_t batch_size = std::max(kStreamBatchPolygons, static_cast<size_t>(std::max(1, omp_get_max_threads())));
    for (size_t first = 0; first < polys.hulls.size(); first += batch_size) {
        const size_t count = std::min(batch_size, polys.hulls.size() - first);
        // ONLY A POLYGON WITH HOLES HAS A CONTOUR TO BUILD. One without any
        // is its hull, written straight by the copy below (as the hull-only
        // path writes it), and can neither refuse nor fail. `holed` lists the
        // batch's others in polygon order, and their summed join work
        // (vertex_keyhole_work: holes x vertices) decides the team.
        std::vector<size_t> holed;
        uint64_t join_work = 0;
        for (size_t slot = 0; slot < count; ++slot) {
            if (polys.holes[first + slot].empty()) continue;
            holed.push_back(slot);
            const uint64_t w = vertex_keyhole_work(data, polys, first + slot);
            join_work = w > std::numeric_limits<uint64_t>::max() - join_work ? std::numeric_limits<uint64_t>::max()
                                                                            : join_work + w;
        }
        Paths64 contours(holed.size());
        // One outcome a polygon with holes (kRefused / kFailed, else 0) and
        // its exception; each iteration writes only its own slots.
        constexpr uint8_t kRefused = 1, kFailed = 2;
        std::vector<uint8_t> outcome(holed.size(), 0);
        std::vector<std::exception_ptr> failures(holed.size());
        const bool join_team = join_work > kStreamTeamWork && holed.size() > 1;
        if (join_team) ring_stream_teams.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic, 1) if(join_team)
        for (size_t k = 0; k < holed.size(); ++k) {
          try {
        const size_t p = first + holed[k];
        // MANY HOLES: the same cuts found in one sweep and joined on a linked
        // contour (keyhole_contour); where it declines, the stitch below.
        Path64& contour = contours[k];
        bool joined = false;
        const bool vertex_joined = vertex_cuts && needs_vertex_cuts(data, polys, p);
        const uint64_t work = vertex_joined ? vertex_keyhole_work(data, polys, p) : 0;
        if (polys.holes[p].size() >= kSweptHoles && (!vertex_joined || work > kSweepFirstWork)) {
            std::vector<const Path64*> holes;
            holes.reserve(polys.holes[p].size());
            for (size_t h : polys.holes[p]) {
                if (data.paths[h].size() >= 3) holes.push_back(&data.paths[h]);
            }
            // A POLYGON THAT NEEDS VERTEX CUTS often needs none in fact: a
            // photonic-crystal plate's rows of holes meet each other at
            // vertices. Measured on such a plate (12,000 holes, 153,194
            // vertices): the same ring, the sweep 27 times faster than
            // joining hole by hole.
            // A hole whose cut would round is left out of the sweep's ring
            // (with the holes the sweep joined to it, as one cycle) and
            // joined here by a cut to a vertex, as vertex_keyhole_contour
            // joins it: the work is those cycles x the contour, not every
            // hole x the contour. Orientations checked first: the hull
            // counter-clockwise, every cycle clockwise; else the whole
            // polygon is joined hole by hole below.
            bool rounded = false;
            std::vector<Path64> deferred;
            joined = keyhole_contour(data.paths[polys.hulls[p]], holes, contour,
                                     vertex_joined ? &rounded : nullptr,
                                     vertex_joined ? &deferred : nullptr);
            if (rounded) joined = false;
            if (joined && !deferred.empty()) {
                bool oriented = Clipper2Lib::Area(contour) > 0;
                uint64_t points = contour.size();
                for (const Path64& cycle : deferred) {
                    oriented = oriented && Clipper2Lib::Area(cycle) < 0;
                    points += cycle.size();
                }
                // `max_work` bounds the joining by vertex cuts, here the
                // cycles' (each scans the contour the cycles grow).
                const uint64_t cycle_work = deferred.size() * points;
                if (max_work != 0 && cycle_work > max_work) {
                    outcome[k] = kRefused;
                    continue;
                }
                if (oriented) {
                    std::vector<const Path64*> refs;
                    refs.reserve(deferred.size());
                    for (const Path64& cycle : deferred) refs.push_back(&cycle);
                    join_holes_by_vertices(contour, std::move(refs));
                } else {
                    joined = false;
                }
            }
        }
        if (!joined && vertex_joined) {
            if (max_work != 0 && work > max_work) {
                outcome[k] = kRefused;
                continue;
            }
            contour = vertex_keyhole_polygon(data, polys, p);
            joined = true;
        }
        if (!joined) contour = data.paths[polys.hulls[p]];
        if (!joined && !polys.holes[p].empty()) {
            // Each contour edge's original edge, the hull's to begin with:
            // 4 B per contour vertex while this polygon is stitched.
            OriginalEdges originals;
            const uint32_t hull_edges = originals.add(data.paths[polys.hulls[p]]);
            std::vector<uint32_t> along(contour.size());
            std::iota(along.begin(), along.end(), hull_edges);
            std::vector<size_t> order = polys.holes[p];
            std::vector<Point64> keys(order.size());
            for (size_t h = 0; h < order.size(); ++h) {
                const Path64& ring = data.paths[order[h]];
                keys[h] = ring[leftmost(ring)];
            }
            std::vector<size_t> idx(order.size());
            for (size_t h = 0; h < idx.size(); ++h) {
                idx[h] = h;
            }
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
                return keys[a].x < keys[b].x ||
                       (keys[a].x == keys[b].x && keys[a].y < keys[b].y);
            });
            // What a cut's turn to a corner is checked against (stitch):
            // 8 B per hole for its row, 8 B per ring for its address.
            std::vector<int64_t> hole_rows(keys.size());
            for (size_t h = 0; h < keys.size(); ++h) hole_rows[h] = keys[h].y;
            std::sort(hole_rows.begin(), hole_rows.end());
            std::vector<const Path64*> rings{&data.paths[polys.hulls[p]]};
            for (size_t h : order) rings.push_back(&data.paths[h]);
            for (size_t h : idx) {
                const Path64& hole = data.paths[order[h]];
                if (hole.size() >= 3) {
                    stitch(contour, along, originals, hole, hole_rows, rings);
                }
            }
        }
          } catch (...) {
              failures[k] = std::current_exception();
              outcome[k] = kFailed;
          }
        }
        // The first polygon in order that did not succeed decides, as the
        // serial loop would have stopped there: a refusal leaves the stream
        // empty and answers false, a failure is rethrown. Only a polygon with
        // holes can do either, and `holed` is in polygon order.
        for (size_t k = 0; k < holed.size(); ++k) {
            if (outcome[k] == kRefused) {
                out.x.clear(); out.y.clear(); out.sizes.clear();
                return false;
            }
            if (outcome[k] == kFailed) std::rethrow_exception(failures[k]);
        }
        // Each slot's ring: its joined contour, or its hull as it stands.
        std::vector<const Path64*> source(count);
        for (size_t slot = 0; slot < count; ++slot) source[slot] = &data.paths[polys.hulls[first + slot]];
        for (size_t k = 0; k < holed.size(); ++k) source[holed[k]] = &contours[k];
        std::vector<size_t> offsets(count + 1, out.x.size());
        for (size_t slot = 0; slot < count; ++slot) {
            offsets[slot + 1] = offsets[slot] + source[slot]->size();
            out.sizes.push_back(static_cast<int64_t>(source[slot]->size()));
        }
        out.x.resize(offsets.back()); out.y.resize(offsets.back());
        const bool copy_team = offsets.back() - offsets.front() > kStreamCopyTeamVertices && count > 1;
        if (copy_team) ring_stream_teams.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(static) if(copy_team)
        for (size_t slot = 0; slot < count; ++slot) {
            const auto& contour = *source[slot];
            for (size_t v = 0; v < contour.size(); ++v) {
                out.x[offsets[slot] + v] = contour[contour.size() - 1 - v].x;
                out.y[offsets[slot] + v] = contour[contour.size() - 1 - v].y;
            }
        }
    }
    return true;
}

}  // namespace

// EVERY STREAM LANDS ITS CUTS EXACTLY. A cut along a row that meets a sloped
// edge (not at 45 degrees) lands between grid points and was rounded there:
// the ring then covers a sliver more or less than the polygon it stands for
// (a 1,403-point self-overlapping glyph of 169 holes: 156 rounded landings,
// its ring's area 4 dbu^2 short at scale 1, and 11 / 32 / 46 dbu^2 off once
// the same polygon is merged at scale 2 / 3 / 4 -- where the merge before
// the stream is exact), and a reader magnifying the ring magnifies the
// error. So a polygon whose cuts could land off the grid (needs_vertex_cuts)
// is joined vertex to vertex, after the sweep where that lands every cut
// exactly; no bound, so the stream never refuses. Every other polygon --
// all of a Manhattan or 45-degree layer -- is written as before, byte for byte.
void rings_from_layer_polygons(const geometry::LayerPolygons& data, RingStream& out) {
    ring_stream(data, out, true, 0);
}

int64_t ring_stream_team_count() { return ring_stream_teams.load(std::memory_order_relaxed); }

bool vertex_keyhole_rings_from_polygon_set(api::PolygonSet& set, RingStream& out, uint64_t max_work) {
    return ring_stream(set.get_data(), out, true, max_work);
}

void hull_and_hole_rings_from_polygon_set(api::PolygonSet& set, RingStream& out) {
    const geometry::LayerPolygons& data = set.get_data();
    const Polygons polys = group_polygons(data);
    out.x.clear();
    out.y.clear();
    out.sizes.clear();
    size_t total = 0, rings = 0;
    for (size_t p = 0; p < polys.hulls.size(); ++p) {
        total += data.paths[polys.hulls[p]].size();
        ++rings;
        for (size_t h : polys.holes[p]) {
            if (data.paths[h].size() < 3) continue;
            total += data.paths[h].size();
            ++rings;
        }
    }
    out.x.reserve(total);
    out.y.reserve(total);
    out.sizes.reserve(rings);
    // One ring in the product's sense: `clockwise` for a hull, the other way
    // for a hole. The geometry core's own winding is read rather than assumed
    // (a positive area is counter-clockwise there), so a path stored the
    // other way round still comes out wound against its hull.
    auto emit = [&](const Path64& path, bool clockwise) {
        const bool counter_clockwise_now = Clipper2Lib::Area(path) > 0;
        if (counter_clockwise_now == clockwise) {
            for (size_t v = path.size(); v-- > 0;) {
                out.x.push_back(path[v].x);
                out.y.push_back(path[v].y);
            }
        } else {
            for (const Point64& point : path) {
                out.x.push_back(point.x);
                out.y.push_back(point.y);
            }
        }
        out.sizes.push_back(static_cast<int64_t>(path.size()));
    };
    for (size_t p = 0; p < polys.hulls.size(); ++p) {
        emit(data.paths[polys.hulls[p]], true);
        for (size_t h : polys.holes[p]) {
            if (data.paths[h].size() >= 3) emit(data.paths[h], false);
        }
    }
}

namespace {

// Whether every hole of polygon `p` (non-degenerate, three points or more)
// finds a cut into its hull -- the export's own test, rings_exportable,
// for one polygon. O(holes x hull).
bool holes_placed(const geometry::LayerPolygons& data, const Polygons& polys, size_t p) {
    const Path64& hull = data.paths[polys.hulls[p]];
    for (size_t h : polys.holes[p]) {
        const Path64& hole = data.paths[h];
        if (hole.size() < 3) {
            continue;
        }
        const Point64& v = hole[leftmost(hole)];
        size_t edge = 0;
        Point64 at{0, 0};
        if (!find_cut(hull, nullptr, nullptr, v.x, v.y, edge, at)) {
            return false;
        }
    }
    return true;
}

// The bounding box of polygon `p`: its hull's, widened by any hole that
// reaches outside it (the holes that cannot be placed do).
Clipper2Lib::Rect64 polygon_box(const geometry::LayerPolygons& data, const Polygons& polys, size_t p) {
    Clipper2Lib::Rect64 box = Clipper2Lib::GetBounds(data.paths[polys.hulls[p]]);
    for (size_t h : polys.holes[p]) {
        const Clipper2Lib::Rect64 hole = Clipper2Lib::GetBounds(data.paths[h]);
        box.left = std::min(box.left, hole.left);
        box.top = std::min(box.top, hole.top);
        box.right = std::max(box.right, hole.right);
        box.bottom = std::max(box.bottom, hole.bottom);
    }
    return box;
}

// THE POLYGONS MARKED `involved` MERGED AGAIN, the rest kept as they are.
// Their rings -- hulls positive, holes negative, as the merge wrote them --
// are merged under the POSITIVE fill rule, which counts each point's
// winding over all of them: a hole that one hull's ring does not contain
// but the hulls together do (two hulls touching at a point, the hole across
// that point) is then cut from both, and the answer's covered area is
// unchanged up to this merge's rounding of the hole's crossings with the
// hull it was not filed under (under one unit wide). The kept polygons keep
// their order and their topology (an
// island whose hole was merged again keeps no parent, as an island of
// another cluster of the merge has none); the merged ones follow. Per-path
// provenance is not carried (the caller asks only for a set without
// output properties). O(involved rings) plus one exact merge of them.
geometry::LayerPolygons with_polygons_merged_again(const geometry::LayerPolygons& data,
                                                   const Polygons& polys,
                                                   const std::vector<char>& involved) {
    const size_t n = data.paths.size();
    std::vector<char> path_involved(n, 0);
    for (size_t p = 0; p < polys.hulls.size(); ++p) {
        if (!involved[p]) {
            continue;
        }
        path_involved[polys.hulls[p]] = 1;
        for (size_t h : polys.holes[p]) {
            path_involved[h] = 1;
        }
    }
    geometry::LayerPolygons rings;  // no topology: each ring its own item
    rings.layer_key = data.layer_key;
    geometry::LayerPolygons out;
    out.layer_key = data.layer_key;
    std::vector<int32_t> kept_at(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (path_involved[i]) {
            rings.paths.push_back(data.paths[i]);
        } else {
            kept_at[i] = static_cast<int32_t>(out.paths.size());
            out.paths.push_back(data.paths[i]);
        }
    }
    auto moved = [&](int32_t index) {
        return index < 0 || static_cast<size_t>(index) >= n ? -1 : kept_at[static_cast<size_t>(index)];
    };
    for (size_t i = 0; i < n; ++i) {
        if (!path_involved[i]) {
            out.parent_idx.push_back(moved(data.parent_idx[i]));
            out.owner_idx.push_back(moved(data.owner_idx[i]));
        }
    }
    append_polygons(out, exact_boolean(rings, nullptr, ExactOp::MergePositive, data.layer_key));
    out.topology_valid = true;
    out.merge_normalized = data.merge_normalized;
    return out;
}

}  // namespace

std::unique_ptr<api::PolygonSet> with_stranded_holes_placed(api::PolygonSet& set) {
    // A HOLE A PIXEL OUTSIDE ITS HULL. Clipper2 rounds each crossing to the
    // grid but bends no other edge through the rounded point; the reference
    // routes EVERY edge passing through that point's pixel through it. Where
    // three edges cross within one pixel, a hole's corner can so land just
    // outside the hull edge the reference would have bent through it -- a
    // self-crossing quadrilateral and a triangle, `a & b`: the hole corner
    // (-16,-5) lies 0.24 units outside the hull edge (-14,-15)-(-17,2) that
    // passes through its pixel, and the export refused the whole command
    // (test_cpproute_regressions.py). Here such a corner -- a vertex of a hole
    // the export cannot place, lying outside its hull -- is inserted into the
    // first hull edge through its pixel (Clipper2Lib::SegmentPassesThroughPixel),
    // as the reference does.
    // A HOLE ACROSS TWO HULLS that touch at a point is the other case: the
    // merge filed it under one of them, yet it reaches into the other --
    // a triangle subtracted across the point where two outers meet once
    // their crossings are rounded (test_cpproute_regressions.py,
    // TestAHoleAcrossTwoHulls). No corner insertion places it; the polygon
    // and every polygon whose box touches its box are merged again
    // (with_polygons_merged_again), which cuts the hole from both hulls.
    // Output: a new set, or null when nothing could be changed (the caller
    // then refuses as before; it also refuses when the new set is still
    // not exportable). Asked only after rings_exportable said no:
    // O(holes x hull) for the polygons that fail, a copy of the set's data,
    // and for a hole across hulls one merge of the polygons around it.
    const geometry::LayerPolygons& source = set.get_data();
    if (!source.has_valid_topology()) {
        return nullptr;
    }
    const Polygons polys = group_polygons(source);
    geometry::LayerPolygons data = source;
    bool routed = false;
    for (size_t p = 0; p < polys.hulls.size(); ++p) {
        Path64& hull = data.paths[polys.hulls[p]];
        for (size_t h : polys.holes[p]) {
            const Path64& hole = data.paths[h];
            if (hole.size() < 3) {
                continue;
            }
            const Point64& v = hole[leftmost(hole)];
            size_t edge = 0;
            Point64 at{0, 0};
            if (find_cut(hull, nullptr, nullptr, v.x, v.y, edge, at)) {
                continue;  // this hole is placed already
            }
            for (const Point64& corner : hole) {
                if (Clipper2Lib::PointInPolygon(corner, hull) !=
                    Clipper2Lib::PointInPolygonResult::IsOutside) {
                    continue;
                }
                for (size_t i = 0, n = hull.size(); i < n; ++i) {
                    if (Clipper2Lib::SegmentPassesThroughPixel(hull[i], hull[(i + 1) % n], corner)) {
                        hull.insert(hull.begin() + static_cast<std::ptrdiff_t>(i + 1), corner);
                        routed = true;
                        break;
                    }
                }
            }
        }
    }
    // The holes still not placed: their polygons, and every polygon whose
    // box touches one of theirs, merged again. Not for a set carrying
    // output properties, which the merge would not carry.
    std::vector<char> failing(polys.hulls.size(), 0);
    std::vector<Clipper2Lib::Rect64> failing_boxes;
    for (size_t p = 0; p < polys.hulls.size(); ++p) {
        if (!holes_placed(data, polys, p)) {
            failing[p] = 1;
            failing_boxes.push_back(polygon_box(data, polys, p));
        }
    }
    if (!failing_boxes.empty() && !source.has_output_properties()) {
        std::vector<char> involved = failing;
        for (size_t p = 0; p < polys.hulls.size(); ++p) {
            if (involved[p]) {
                continue;
            }
            const Clipper2Lib::Rect64 box = polygon_box(data, polys, p);
            for (const Clipper2Lib::Rect64& other : failing_boxes) {
                if (box.Intersects(other)) {
                    involved[p] = 1;
                    break;
                }
            }
        }
        data = with_polygons_merged_again(data, polys, involved);
        routed = true;
    }
    if (!routed) {
        return nullptr;
    }
    return wrap(std::move(data));
}

namespace {

// Whether every hole of ONE hull finds a cut into it: `hull_and_hole` holds
// `hole_count` (hull, hole) path-index pairs of that hull, degenerate holes
// of fewer than three points included and skipped (the export drops them).
// From kSweptHoles holes on, one sweep answers all their rays
// (every_hole_sees_hull, O((hull + holes) log hull)); below, one pass over
// the hull per hole (find_cut, O(holes x hull)). The holes are counted with
// their degenerate rings, so the choice is the one the export makes.
// `holes`: the caller's scratch.
bool hull_sees_its_holes(const geometry::LayerPolygons& data, const Path64& hull,
                         const std::pair<size_t, size_t>* hull_and_hole, size_t hole_count,
                         std::vector<const Path64*>& holes) {
    holes.clear();
    for (size_t k = 0; k < hole_count; ++k) {
        const Path64& hole = data.paths[hull_and_hole[k].second];
        if (hole.size() >= 3) holes.push_back(&hole);
    }
    if (hole_count >= kSweptHoles) return every_hole_sees_hull(hull, holes);
    for (const Path64* hole : holes) {
        const Point64& v = (*hole)[leftmost(*hole)];
        size_t edge = 0;
        Point64 at{0, 0};
        if (!find_cut(hull, nullptr, nullptr, v.x, v.y, edge, at)) return false;
    }
    return true;
}

}  // namespace

bool rings_exportable(api::PolygonSet& set, FlatBuildCounts* counts) {
    if (counts) *counts = {};
    // THE STITCH'S OWN TEST, against the hull alone: the contour a hole is
    // stitched into holds every hull edge (a cut splits one at the point
    // it meets), so a cut that meets the hull meets the contour. No copy --
    // the export's cost without its stitching.
    //
    // ONLY THE HOLES ARE VISITED. Every rings and spans merge asks this of
    // its answer (exportable_merge), and a merge's answer is mostly hulls
    // without holes. Grouping every polygon first (a hole list per hull)
    // made the span merge 4-5 % slower: SRAMBlocksTest_filled's 23 M
    // polygons 21.3 s against 20.5 s, caravel_180014fb's 32 M 26.4 s against
    // 25.3 s (12 threads, means of three runs). Here one scan of the owners
    // lists the holes alone as (hull, hole) pairs (16 B per hole; a set
    // without holes answers after that scan, allocating nothing); one sort
    // groups them by hull, in path order within a hull as the export reads
    // them; the hulls are tested across the threads when there are many.
    const geometry::LayerPolygons& data = set.get_data();
    if (!data.has_valid_topology()) {
        return true;
    }
    const size_t n = data.paths.size();
    auto owner_of = [&](size_t i) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[i], n, i));
    };
    // a ring owned by a ring that owns itself (a hull) is that hull's hole
    std::vector<std::pair<size_t, size_t>> hull_and_hole;
    for (size_t i = 0; i < n; ++i) {
        const size_t owner = owner_of(i);
        if (counts) {
            counts->polygons += owner == i;
            counts->points += data.paths[i].size();
        }
        if (owner != i && owner_of(owner) == owner) hull_and_hole.emplace_back(owner, i);
    }
    if (hull_and_hole.empty()) {
        return true;
    }
    std::sort(hull_and_hole.begin(), hull_and_hole.end());
    std::vector<size_t> run_start;  // the first pair of each hull's run, then the end
    for (size_t k = 0; k < hull_and_hole.size(); ++k) {
        if (k == 0 || hull_and_hole[k].first != hull_and_hole[k - 1].first) run_start.push_back(k);
    }
    run_start.push_back(hull_and_hole.size());
    const auto runs = static_cast<int64_t>(run_start.size() - 1);
    bool every_hull = true;
    std::exception_ptr failure;
#pragma omp parallel if (runs > 4096) reduction(&& : every_hull)
    {
        std::vector<const Path64*> holes;
#pragma omp for schedule(dynamic, 256)
        for (int64_t r = 0; r < runs; ++r) {
            // CAUGHT HERE: an exception leaving an OpenMP region ends the process
            try {
                const size_t begin = run_start[static_cast<size_t>(r)];
                const size_t end = run_start[static_cast<size_t>(r) + 1];
                const Path64& hull = data.paths[hull_and_hole[begin].first];
                every_hull = hull_sees_its_holes(data, hull, hull_and_hole.data() + begin, end - begin, holes) &&
                             every_hull;
            } catch (...) {
#pragma omp critical(davinci_bridge_exportable_failure)
                if (!failure) failure = std::current_exception();
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return every_hull;
}

size_t polygon_count(api::PolygonSet& set) {
    const auto& data = set.get_data();
    if (!data.has_valid_topology()) return data.paths.size();
    size_t count = 0;
    for (size_t i = 0; i < data.paths.size(); ++i)
        count += geometry::topology::normalize_owner_index(data.owner_idx[i], data.paths.size(), i) ==
                 static_cast<int32_t>(i);
    return count;
}

size_t vertex_count(api::PolygonSet& set) {
    size_t vertices = 0;
    for (const auto& ring : set.get_data().paths) {
        vertices += ring.size();
    }
    return vertices;
}

std::unique_ptr<api::PolygonSet> select_polygons(
    api::PolygonSet& set, const int64_t* rows, size_t row_count) {
    return PolygonRows(set).select(rows, row_count);
}

PolygonRows::PolygonRows(api::PolygonSet& set, bool spatial)
    : data_(set.get_data()), derived_(set.is_derived_layer()) {
    auto polys = group_polygons(data_);
    hulls_ = std::move(polys.hulls); holes_ = std::move(polys.holes);
    if (spatial) {
        boxes_.reserve(hulls_.size());
        for (auto h : hulls_) boxes_.push_back(box_of_path(data_.paths[h]));
        if (box_grid_fits(boxes_.size())) grid_ = std::make_unique<BoxGrid>(std::move(boxes_));
    }
}
GridBox PolygonRows::box(size_t row) const {
    if (grid_) return grid_->box(row);
    if (!boxes_.empty()) return boxes_[row];
    return box_of_path(data_.paths[hulls_.at(row)]);
}
std::vector<int64_t> PolygonRows::meeting(const GridBox& query) const {
    std::vector<int64_t> out;
    if (grid_) {
        grid_->for_each_meeting(query, [&](size_t row) { out.push_back(row); return true; });
        std::sort(out.begin(), out.end());
    } else {
        for (size_t row = 0; row < size(); ++row)
            if (grid_boxes_meet(box(row), query)) out.push_back(row);
    }
    return out;
}
std::unique_ptr<api::PolygonSet> PolygonRows::select(const int64_t* rows, size_t row_count) const {
    std::vector<size_t> paths;
    for (size_t r = 0; r < row_count; ++r) {
        if (rows[r] < 0 || static_cast<size_t>(rows[r]) >= size()) {
            throw std::out_of_range("bridge: select row " +
                                    std::to_string(rows[r]) +
                                    " is outside the layer");
        }
        const auto p = static_cast<size_t>(rows[r]);
        paths.push_back(hulls_[p]);
        paths.insert(paths.end(), holes_[p].begin(), holes_[p].end());
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    geometry::LayerPolygons result;
    result.layer_key = data_.layer_key;
    result.paths.reserve(paths.size());
    const auto remap = [&](int32_t old) -> int32_t {
        if (old < 0) return -1;
        const auto at = std::lower_bound(paths.begin(), paths.end(), static_cast<size_t>(old));
        return at != paths.end() && *at == static_cast<size_t>(old) ? at - paths.begin() : -1;
    };
    std::map<int32_t, int32_t> properties, sources;
    const bool provenance = !data_.source_path_idx.empty() && data_.has_valid_source_provenance();
    const bool topology = data_.has_valid_topology();
    const bool props = data_.has_output_properties();
    for (auto old : paths) {
        const auto current = static_cast<int32_t>(result.paths.size());
        result.paths.push_back(data_.paths[old]);
        if (topology) {
            result.parent_idx.push_back(remap(data_.parent_idx[old]));
            const auto owner = remap(geometry::topology::normalize_owner_index(data_.owner_idx[old], data_.paths.size(), old));
            result.owner_idx.push_back(owner < 0 ? current : owner);
        }
        if (provenance) {
            const auto source = data_.source_path_idx[old];
            int32_t mapped = -1;
            if (source >= 0 && static_cast<size_t>(source) < data_.source_paths.size()) {
                auto [at, fresh] = sources.emplace(source, result.source_paths.size());
                if (fresh) result.source_paths.push_back(data_.source_paths[source]);
                mapped = at->second;
            }
            result.source_path_idx.push_back(mapped);
        }
        if (props) {
            const auto property = data_.path_property_set_idx[old];
            int32_t mapped = -1;
            if (property >= 0 && static_cast<size_t>(property) < data_.property_sets.size()) {
                auto [at, fresh] = properties.emplace(property, result.property_sets.size());
                if (fresh) geometry::properties::clone_property_set(result, data_, property);
                mapped = at->second;
            }
            result.path_property_set_idx.push_back(mapped);
        }
    }
    if (!paths.empty() && topology) {
        result.topology_valid = true;
        result.merge_normalized = data_.merge_normalized;
        result.merge_sticky_raw = data_.merge_sticky_raw;
    }
    auto out = std::make_unique<api::PolygonSet>(std::move(result));
    out->set_derived_layer(derived_);
    return out;
}

// THE ROWS ARE THE HULLS IN PATH ORDER, as group_polygons numbers them, but
// read without grouping: a hull is a path that owns itself, and its box is
// the polygon's, since every hole lies inside its hull. So the window costs
// one pass over the paths and nothing per polygon -- where measuring the
// rows as product columns copied every merged polygon out first (a via
// layer of 4.4 M squares: 0.5 s and +0.5 GB for a window that kept 76).
// The comparisons are the product filter's (rowfilter.window_mask) on the
// same integer extents: max - min of the hull's coordinates, in int64.
std::vector<int64_t> polygon_rows_by_extent(api::PolygonSet& set, BoxExtent extent,
                                            bool has_lo, int64_t lo, bool has_hi, int64_t hi,
                                            bool hi_inclusive, bool negate) {
    const geometry::LayerPolygons& data = set.get_data();
    const size_t n = data.paths.size();
    const bool grouped = data.has_valid_topology();
    std::vector<int64_t> rows;
    int64_t row = 0;
    for (size_t i = 0; i < n; ++i) {
        if (grouped && static_cast<size_t>(geometry::topology::normalize_owner_index(
                           data.owner_idx[i], n, i)) != i) {
            continue;  // a hole: its polygon is measured by its hull
        }
        const Path64& hull = data.paths[i];
        int64_t measured = 0;
        if (!hull.empty()) {
            int64_t x0 = hull[0].x, x1 = hull[0].x, y0 = hull[0].y, y1 = hull[0].y;
            for (const Point64& p : hull) {
                x0 = std::min(x0, p.x);
                x1 = std::max(x1, p.x);
                y0 = std::min(y0, p.y);
                y1 = std::max(y1, p.y);
            }
            const int64_t w = x1 - x0, h = y1 - y0;
            switch (extent) {
                case BoxExtent::Width: measured = w; break;
                case BoxExtent::Height: measured = h; break;
                case BoxExtent::Smaller: measured = std::min(w, h); break;
                case BoxExtent::Larger: measured = std::max(w, h); break;
            }
        }
        bool keep = (!has_lo || measured >= lo) &&
                    (!has_hi || (hi_inclusive ? measured <= hi : measured < hi));
        if (keep != negate) rows.push_back(row);
        ++row;
    }
    return rows;
}

std::vector<int64_t> polygon_rows_near(api::PolygonSet& set, api::PolygonSet& partner) {
    const geometry::LayerPolygons& data = set.get_data();
    const size_t n = data.paths.size();
    std::vector<int64_t> rows;
    if (!data.has_valid_topology()) {  // no polygons to tell apart: every row is near
        rows.resize(n);
        std::iota(rows.begin(), rows.end(), int64_t{0});
        return rows;
    }
    const std::vector<uint8_t> verdict = pieces_apart(data, partner.get_data());
    int64_t row = 0;
    for (size_t i = 0; i < n; ++i) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[i], n, i)) != i) {
            continue;  // a hole goes with its hull
        }
        if (verdict[i] != static_cast<uint8_t>(PieceVerdict::Outside)) rows.push_back(row);
        ++row;
    }
    return rows;
}

namespace {

// A hash of one path's vertices, in path order. Equal paths hash equal;
// a collision only costs the vertex-by-vertex comparison it triggers.
uint64_t path_hash(const Path64& path) {
    uint64_t h = 1469598103934665603ULL ^ path.size();
    for (const Point64& p : path) {
        h = (h ^ static_cast<uint64_t>(p.x)) * 1099511628211ULL;
        h = (h ^ static_cast<uint64_t>(p.y)) * 1099511628211ULL;
    }
    return h;
}

}  // namespace

std::vector<int64_t> rows_in_reach(api::PolygonSet& rows, api::PolygonSet& partner,
                                   int64_t reach, int64_t most, bool whole_clusters,
                                   int64_t sloped_reach) {
    return rows_within_reach(rows.get_data(), partner.get_data(), reach, most, whole_clusters,
                             sloped_reach);
}

std::unique_ptr<api::PolygonSet> polygons_near_partner_edges(api::PolygonSet& set, api::PolygonSet& partner,
                                                             int64_t reach, int64_t sloped_reach,
                                                             int64_t most_vertices) {
    if (reach < 0) throw std::invalid_argument("bridge: a negative reach");
    if (sloped_reach < 0) sloped_reach = reach;
    const geometry::LayerPolygons& data = set.get_data();
    const size_t n = data.paths.size();
    // what this copy would not carry over: the caller reads the whole set
    if (n == 0 || !data.has_valid_topology() || data.has_output_properties() ||
        !data.source_path_idx.empty() || data.has_source_ring_idx() ||
        n >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return nullptr;
    }
    // every partner edge's box, grown by the reach (a sloped edge's by its own)
    std::vector<GridBox> reach_boxes;
    for (const Path64& path : partner.get_data().paths) {
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& p = path[v];
            const Point64& q = path[(v + 1) % path.size()];
            if (p == q) continue;
            const int64_t grow = (p.x == q.x || p.y == q.y) ? reach : sloped_reach;
            reach_boxes.push_back(GridBox{std::min(p.x, q.x) - grow, std::min(p.y, q.y) - grow,
                                          std::max(p.x, q.x) + grow, std::max(p.y, q.y) + grow});
        }
    }
    if (!box_grid_fits(reach_boxes.size())) return nullptr;
    const BoxGrid zone(std::move(reach_boxes));
    // 1. Each hull's flag: its closed box meets a grown partner edge box. The
    // box is formed on the fly -- a hole lies inside its hull, so the hull's
    // box is the polygon's. Under a bound the threads add up the vertices of
    // the hulls they flag, handed in every 64 Ki, and stop asking once the
    // sum read passes it.
    std::vector<uint8_t> near(n, 0);
    std::atomic<int64_t> flagged{0};
    const bool bounded = most_vertices >= 0;
    const auto paths = static_cast<int64_t>(n);
#pragma omp parallel if (paths > 16384)
    {
        constexpr int64_t kFlagBatch = 65536;
        int64_t batch = 0;
#pragma omp for schedule(dynamic, 4096)
        for (int64_t k = 0; k < paths; ++k) {
            if (bounded && flagged.load(std::memory_order_relaxed) > most_vertices) continue;
            const auto at = static_cast<size_t>(k);
            if (static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[at], n, at)) != at) {
                continue;  // a hole goes with its hull
            }
            const Path64& hull = data.paths[at];
            if (hull.empty()) continue;
            GridBox b{hull[0].x, hull[0].y, hull[0].x, hull[0].y};
            for (const Point64& p : hull) {
                b.x0 = std::min(b.x0, p.x);
                b.y0 = std::min(b.y0, p.y);
                b.x1 = std::max(b.x1, p.x);
                b.y1 = std::max(b.y1, p.y);
            }
            const bool met = !zone.for_each_meeting(b, [](uint32_t) { return false; });
            near[at] = met ? 1 : 0;
            if (met && bounded && (batch += static_cast<int64_t>(hull.size())) >= kFlagBatch) {
                flagged.fetch_add(batch, std::memory_order_relaxed);
                batch = 0;
            }
        }
        if (batch != 0) flagged.fetch_add(batch, std::memory_order_relaxed);
    }
    if (bounded && flagged.load() > most_vertices) return nullptr;
    // 2. The kept paths -- a flagged hull and every path it owns -- ascending,
    // then copied as they stand with their parents and owners renumbered
    // (found among the kept by bisection: a dropped parent becomes none).
    std::vector<uint32_t> kept;
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[k], n, k));
        if (near[owner]) kept.push_back(static_cast<uint32_t>(k));
    }
    std::vector<uint8_t>().swap(near);
    auto renumbered = [&](int64_t old) -> int32_t {
        if (old < 0 || static_cast<size_t>(old) >= n) return -1;
        const auto at = std::lower_bound(kept.begin(), kept.end(), static_cast<uint32_t>(old));
        return at != kept.end() && *at == static_cast<uint32_t>(old) ? static_cast<int32_t>(at - kept.begin()) : -1;
    };
    geometry::LayerPolygons out;
    out.layer_key = data.layer_key;
    out.paths.reserve(kept.size());
    out.parent_idx.reserve(kept.size());
    out.owner_idx.reserve(kept.size());
    for (size_t i = 0; i < kept.size(); ++i) {
        const size_t old = kept[i];
        out.paths.push_back(data.paths[old]);
        out.parent_idx.push_back(renumbered(data.parent_idx[old]));
        const int32_t owner = renumbered(geometry::topology::normalize_owner_index(data.owner_idx[old], n, old));
        out.owner_idx.push_back(owner < 0 ? static_cast<int32_t>(i) : owner);
    }
    out.topology_valid = true;
    out.merge_normalized = data.merge_normalized;
    out.merge_sticky_raw = data.merge_sticky_raw;
    auto selected = std::make_unique<api::PolygonSet>(std::move(out));
    selected->set_derived_layer(set.is_derived_layer());
    return selected;
}

bool rows_sharing_area(api::PolygonSet& rows, api::PolygonSet& partner, bool negate,
                       std::vector<int64_t>& out) {
    // an empty set is merged whatever its flag says
    const geometry::LayerPolygons& data = rows.get_data();
    const geometry::LayerPolygons& other = partner.get_data();
    if ((!data.paths.empty() && (!rows.is_merge_normalized() || rows.is_merge_sticky_raw())) ||
        (!other.paths.empty() && (!partner.is_merge_normalized() || partner.is_merge_sticky_raw())) ||
        (!data.paths.empty() && !data.has_valid_topology())) {
        return false;
    }
    std::vector<uint8_t> shares;
    if (!polygons_sharing_area(data, other, shares)) return false;
    out.clear();
    const size_t n = data.paths.size();
    int64_t row = 0;
    for (size_t k = 0; k < n; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[k], n, k)) != k) {
            continue;
        }
        if (data.paths[k].size() >= 3 && (shares[k] != 0) != negate) out.push_back(row);
        ++row;
    }
    return true;
}

int64_t area_test_host_bytes(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b) {
    const size_t na = a.paths.size();
    const size_t nb = b.paths.size();
    uint64_t bytes = na;
    for (size_t k = 0; k < na; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[k], na, k)) != k) bytes += 8;
    }
    std::vector<uint32_t> edges(nb, 0);  // per polygon of B, at its hull
    for (size_t k = 0; k < nb; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(b.owner_idx[k], nb, k));
        edges[owner] += static_cast<uint32_t>(std::min<size_t>(b.paths[k].size(), UINT32_MAX - edges[owner]));
    }
    bytes += 4 * static_cast<uint64_t>(nb);
    for (size_t k = 0; k < nb; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(b.owner_idx[k], nb, k)) != k) continue;
        bytes += 45;
        if (edges[k] > kIndexedEdges) bytes += 40 * static_cast<uint64_t>(edges[k]);
    }
    return static_cast<int64_t>(std::min<uint64_t>(bytes, static_cast<uint64_t>(INT64_MAX)));
}

bool rows_sharing_area_on_device(api::PolygonSet& rows, api::PolygonSet& partner, bool negate,
                                 int64_t lane_budget, int64_t lane_min_rings, int64_t lane_min_join_rings,
                                 int threads, std::vector<int64_t>& out) {
    if (lane_min_rings <= 0) return false;
    const geometry::LayerPolygons& data = rows.get_data();
    const geometry::LayerPolygons& other = partner.get_data();
    // rows_sharing_area's own conditions, and both sets non-empty (the join's)
    if (data.paths.empty() || other.paths.empty() || !rows.is_merge_normalized() || rows.is_merge_sticky_raw() ||
        !partner.is_merge_normalized() || partner.is_merge_sticky_raw() || !data.has_valid_topology() ||
        !other.has_valid_topology()) {
        return false;
    }
    const auto degenerate = [](const geometry::LayerPolygons& layer) {
        return std::any_of(layer.paths.begin(), layer.paths.end(), [](const Path64& p) { return p.size() < 3; });
    };
    if (degenerate(data) || degenerate(other)) return false;
    connectivity::NetLaneOptions lane;
    lane.min_rings = lane_min_rings;
    lane.budget_bytes = lane_budget;
    lane.min_join_rings = std::max<int64_t>(lane_min_join_rings, 0);
    lane.host_path_bytes = area_test_host_bytes(data, other);
    // the polygon groups the join's pairs are decided by, which the area test does not build:
    // per polygon a list (48 B with its allocation), per ring its entry and its group (8 B)
    const auto hulls = [](const geometry::LayerPolygons& layer) {
        const size_t n = layer.paths.size();
        int64_t count = 0;
        for (size_t k = 0; k < n; ++k) {
            count += static_cast<size_t>(geometry::topology::normalize_owner_index(layer.owner_idx[k], n, k)) == k;
        }
        return count;
    };
    lane.caller_device_bytes = 48 * (hulls(data) + hulls(other)) +
                               8 * static_cast<int64_t>(data.paths.size() + other.paths.size());
    // THE CURVE BEFORE ANYTHING IS BUILT: the join's int32 columns alone (8 B a vertex and a
    // ring of both sets) are a floor of what the device path holds, so where they and the
    // groups pass the area test's bytes an automatic run's admission refuses the call -- it is
    // refused here, before the groups and the columns are built for nothing
    const auto vertices = [](const geometry::LayerPolygons& layer) {
        int64_t n = 0;
        for (const Path64& p : layer.paths) n += static_cast<int64_t>(p.size());
        return n;
    };
    const int64_t floor_bytes = lane.caller_device_bytes +
                                8 * (vertices(data) + vertices(other) +
                                     static_cast<int64_t>(data.paths.size() + other.paths.size()));
    if (floor_bytes > lane.host_path_bytes && checks::lane::automatic_run()) return false;
    std::vector<std::vector<int32_t>> groups;
    std::vector<uint64_t> keys;
    if (!filtering::device_polygon_pairs(data, other, threads, lane, groups, keys)) return false;
    // THE CANDIDATES: every ring of a receiver polygon some argument polygon shares a point with
    // (keys ascending, so one receiver's pairs are adjacent)
    std::vector<uint8_t> shares(data.paths.size(), 0);
    for (size_t i = 0; i < keys.size();) {
        const auto g = static_cast<size_t>(keys[i] >> 32);
        if (g >= groups.size()) return false;  // a pair naming no polygon: the CPU answers
        for (const int32_t r : groups[g]) shares[static_cast<size_t>(r)] = 1;
        while (i < keys.size() && static_cast<size_t>(keys[i] >> 32) == g) ++i;
    }
    keys = {};
    groups = {};
    if (!polygons_sharing_area(data, other, shares, true)) return false;
    out.clear();
    const size_t n = data.paths.size();
    int64_t row = 0;
    for (size_t k = 0; k < n; ++k) {
        if (static_cast<size_t>(geometry::topology::normalize_owner_index(data.owner_idx[k], n, k)) != k) {
            continue;
        }
        if ((shares[k] != 0) != negate) out.push_back(row);
        ++row;
    }
    return true;
}

std::vector<int64_t> subset_rows(api::PolygonSet& whole,
                                 api::PolygonSet& subset) {
    // WHICH ROWS A SELECTION KEPT. The geometry core's selectors answer a new
    // set holding copies of the kept polygons; a reference must name them
    // by their positions in the receiver instead. A selector copies a hull
    // path as it stood, so a kept polygon is found by its hull: hashed
    // once per receiver hull (16 bytes a row, sorted), then each kept hull
    // is looked up and compared vertex by vertex. Hulls of a merged set
    // never coincide, so the first unused equal hull is THE row; the
    // `used` flags keep a degenerate repeat from being named twice.
    const geometry::LayerPolygons& wdata = whole.get_data();
    const geometry::LayerPolygons& sdata = subset.get_data();
    const Polygons wpolys = group_polygons(wdata);
    const Polygons spolys = group_polygons(sdata);
    std::vector<std::pair<uint64_t, size_t>> keyed(wpolys.hulls.size());
    for (size_t r = 0; r < wpolys.hulls.size(); ++r) {
        keyed[r] = {path_hash(wdata.paths[wpolys.hulls[r]]), r};
    }
    std::sort(keyed.begin(), keyed.end());
    std::vector<uint8_t> used(wpolys.hulls.size(), 0);
    std::vector<int64_t> rows(spolys.hulls.size(), -1);
    for (size_t s = 0; s < spolys.hulls.size(); ++s) {
        const Path64& hull = sdata.paths[spolys.hulls[s]];
        const uint64_t h = path_hash(hull);
        auto it = std::lower_bound(keyed.begin(), keyed.end(),
                                   std::make_pair(h, size_t{0}));
        for (; it != keyed.end() && it->first == h; ++it) {
            const size_t r = it->second;
            if (!used[r] && wdata.paths[wpolys.hulls[r]] == hull) {
                used[r] = 1;
                rows[s] = static_cast<int64_t>(r);
                break;
            }
        }
    }
    return rows;
}

std::vector<int64_t> selection_rows(api::PolygonSet& whole, api::PolygonSet& subset, bool& found) {
    std::vector<int64_t> rows = subset_rows(whole, subset);
    found = std::none_of(rows.begin(), rows.end(), [](int64_t row) { return row < 0; });
    if (!found) return {};
    // subset_rows names each receiver row at most once (its `used` flags), so
    // ordering the rows is all a selection still needs.
    std::sort(rows.begin(), rows.end());
    return rows;
}

std::vector<int64_t> subset_edge_rows(api::EdgeSet& whole,
                                      api::EdgeSet& subset) {
    // WHICH EDGES A SELECTION KEPT, by one forward walk: an edge selector
    // filters its receiver in order, so each kept edge is the next equal
    // edge of the receiver at or after the previous match. An edge the
    // walk does not find (a selector that reordered) ends the walk and
    // leaves -1 from there on, which the caller refuses. Both edge lists
    // are read for the walk and released with it (16 bytes an edge each).
    std::vector<int32_t> wrows;
    std::vector<int32_t> srows;
    edges_from_edge_set(whole, false, wrows);
    edges_from_edge_set(subset, false, srows);
    const size_t wn = wrows.size() / 4u;
    const size_t sn = srows.size() / 4u;
    std::vector<int64_t> rows(sn, -1);
    size_t w = 0;
    for (size_t s = 0; s < sn; ++s) {
        while (w < wn && !std::equal(srows.begin() + 4 * s,
                                     srows.begin() + 4 * s + 4,
                                     wrows.begin() + 4 * w)) {
            ++w;
        }
        if (w == wn) {
            break;
        }
        rows[s] = static_cast<int64_t>(w++);
    }
    return rows;
}

void edges_from_edge_set(api::EdgeSet& set, bool reverse,
                         std::vector<int32_t>& out) {
    const size_t n = set.size();
    out.assign(n * 4u, 0);
    if (n == 0) {
        return;
    }
    set.finalize_writes();
    const std::string path = set.path();
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        throw std::runtime_error("bridge: cannot open edge cache " + path);
    }
    const size_t got = std::fread(out.data(), sizeof(int32_t), n * 4u, file);
    std::fclose(file);
    if (got != n * 4u) {
        throw std::runtime_error("bridge: short read from edge cache " + path);
    }
    if (reverse) {
        for (size_t e = 0; e < n; ++e) {
            std::swap(out[4 * e], out[4 * e + 2]);
            std::swap(out[4 * e + 1], out[4 * e + 3]);
        }
    }
}

void PredicateWords::assign(port::stream::StreamColumn source, bool pinned_readonly) {
    count_ = source.count;
    if (!count_) {
        data_ = &empty_;
    } else if (pinned_readonly && source.width == sizeof(int64_t) && !source.swapped &&
               (count_ == 1 || source.stride == sizeof(int64_t)) &&
               reinterpret_cast<uintptr_t>(source.data) % alignof(int64_t) == 0) {
        data_ = reinterpret_cast<const int64_t*>(source.data);
    } else {
        words_ = std::make_unique_for_overwrite<int64_t[]>(count_);
        source.copy_to(sizeof(int64_t), words_.get());
        data_ = words_.get();
    }
    check_range_ = source.width == 8;
    unsigned_ = source.is_unsigned;
}

port::stream::Result PredicateWords::range(port::stream::Field field) const noexcept {
    if (!check_range_) return {};
    return port::stream::check_range(
        {reinterpret_cast<const unsigned char*>(data()), sizeof(int64_t), static_cast<int64_t>(size())},
        field, unsigned_, false);
}

port::stream::Result PredicateWords::sizes(int64_t vertices) const noexcept {
    return port::stream::check_sizes({data(), static_cast<int64_t>(size())}, vertices);
}

bool checked_ring_crosses(const PredicateWords& x, const PredicateWords& y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("ring: x and y have " + std::to_string(x.size()) +
                                    " and " + std::to_string(y.size()) + " vertices");
    }
    using namespace port::stream;
    if (x.range(Field::x).failure == Failure::coordinate ||
        y.range(Field::y).failure == Failure::coordinate) {
        throw std::overflow_error("ring: a coordinate is beyond +-2**60");
    }
    return exact_ring_crosses_itself(x.data(), y.data(), x.size());
}

void check_ring_pair_side(const PredicateWords& x, const PredicateWords& y,
                          const PredicateWords& sizes, bool receiver) {
    using namespace port::stream;
    const char* side = receiver ? "receiver" : "partner";
    if (x.size() != y.size() || sizes.sizes(x.size()).failure != Failure::none) {
        throw std::invalid_argument(std::string("ring pairs: the ") + side + " stream's columns do not tile");
    }
    if (x.range(Field::x).failure == Failure::coordinate ||
        y.range(Field::y).failure == Failure::coordinate) {
        throw std::overflow_error(std::string("ring pairs: a ") + side + " coordinate is beyond +-2**60");
    }
}

template<class Word>
static std::unique_ptr<api::EdgeSet> store_edge_rows(
    uint32_t layer_key, const Word* rows, size_t edge_count, bool reverse) {
    if (edge_count > std::numeric_limits<size_t>::max() / 4u) {
        throw std::length_error("bridge: more edges than one buffer can index");
    }
    std::vector<int32_t> coords(edge_count * 4u);
    bool outside = false;
    const size_t flip = reverse ? 2 : 0;
    #pragma omp simd reduction(||:outside)
    for (size_t i = 0; i < coords.size(); ++i) {
        const Word value = rows[i ^ flip];
        if constexpr (sizeof(Word) > sizeof(int32_t)) {
            outside |= value < std::numeric_limits<int32_t>::min() ||
                       value > std::numeric_limits<int32_t>::max();
        }
        coords[i] = static_cast<int32_t>(value);
    }
    if (outside) {
        throw std::overflow_error("bridge: an edge coordinate is beyond int32, which the "
                                  "geometry core's edges cannot hold");
    }
    auto set = std::make_unique<api::EdgeSet>(layer_key);
    set->append_raw_edges(coords.data(), edge_count);
    set->finalize_writes();
    return set;
}

std::unique_ptr<api::EdgeSet> edge_set_from_rows(
    uint32_t key, const int64_t* rows, size_t count, bool reverse) {
    return store_edge_rows(key, rows, count, reverse);
}

std::unique_ptr<api::EdgeSet> edge_set_from_rows(
    uint32_t key, const int32_t* rows, size_t count, bool reverse) {
    return store_edge_rows(key, rows, count, reverse);
}

std::unique_ptr<api::EdgeSet> select_edge_rows(api::EdgeSet& set, const int64_t* rows, size_t count) {
    std::vector<uint8_t> keep(set.size(), 0);
    port::geom::mark_rows(rows, count, keep);
    return set.select_by_mask(keep);
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
corner_edge_pairs(api::PolygonSet& set,
                  const operations::CornerOptions& options) {
    set.ensure_merge_normalized();
    return operations::build_corner_edge_pairs(set.get_data(), false, false,
                                               0, std::string(), options);
}

}  // namespace davinci::bridge
