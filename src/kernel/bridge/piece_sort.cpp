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

#include "bridge/piece_sort.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bridge/box_grid.hpp"
#include "bridge/region_probe.hpp"
#include "geometry/topology.hpp"

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Point64;

// set_rightward_centre_ray's switch: false, the shortest ray (the default).
std::atomic<bool> rightward_centre_ray{false};

// Where the centre of rectangle r lies against polygon p of `probe` (1 in
// its material, 0 outside, -1 on its boundary): along the shortest axis ray
// (PolygonProbe::locate_centre), or the rightward one when the A/B switch
// asks for it. O(edges near the ray).
int centre_place(const PolygonProbe& probe, uint32_t p, const GridBox& r) {
    if (rightward_centre_ray.load(std::memory_order_relaxed)) {
        return probe.locate_doubled(p, static_cast<__int128>(r.x0) + r.x1, static_cast<__int128>(r.y0) + r.y1);
    }
    return probe.locate_centre(p, r);
}

// Whether `path` is a positive (counter-clockwise) axis-aligned rectangle of
// four distinct corners; its box into `box` if so. O(1).
bool positive_rectangle(const Path64& path, GridBox& box) {
    if (path.size() != 4) return false;
    for (size_t k = 0; k < 4; ++k) {
        const Point64& a = path[k];
        const Point64& b = path[(k + 1) % 4];
        if ((a.x == b.x) == (a.y == b.y)) return false;  // sloped, or a repeated corner
    }
    __int128 twice_area = 0;
    for (size_t k = 0; k < 4; ++k) {
        const Point64& a = path[k];
        const Point64& b = path[(k + 1) % 4];
        twice_area += static_cast<__int128>(a.x) * b.y - static_cast<__int128>(b.x) * a.y;
    }
    if (twice_area <= 0) return false;
    box = box_of_path(path);
    return true;
}

// Whether the closed segment a-b meets the OPEN box `r` (r.x0 < r.x1,
// r.y0 < r.y1). The two convex sets are apart exactly when one of three
// lines weakly separates them: a vertical or a horizontal one (the
// segment's extent on that axis stays on one side of the box's open
// extent), or the segment's own line (every corner of the box on one closed
// side of it). Exact: the side tests are 128-bit cross products. O(1).
bool segment_enters_open_box(const Point64& a, const Point64& b, const GridBox& r) {
    if (std::max(a.x, b.x) <= r.x0 || std::min(a.x, b.x) >= r.x1 ||
        std::max(a.y, b.y) <= r.y0 || std::min(a.y, b.y) >= r.y1) {
        return false;
    }
    if (a == b) return true;  // a vertex strictly inside: let the clip decide
    const __int128 dx = static_cast<__int128>(b.x) - a.x;
    const __int128 dy = static_cast<__int128>(b.y) - a.y;
    bool left = false, right = false;
    const int64_t xs[2] = {r.x0, r.x1};
    const int64_t ys[2] = {r.y0, r.y1};
    for (int64_t cx : xs) {
        for (int64_t cy : ys) {
            const __int128 side = dx * (static_cast<__int128>(cy) - a.y) -
                                  dy * (static_cast<__int128>(cx) - a.x);
            left |= side > 0;
            right |= side < 0;
        }
    }
    return left && right;
}

// Whether any edge of polygon p passes through the open rectangle r.
// O(edges of p near r).
bool boundary_enters(const PolygonProbe& probe, uint32_t p, const GridBox& r) {
    return !probe.for_each_edge_near(p, r, [&](const Point64& a, const Point64& b) {
        return !segment_enters_open_box(a, b, r);
    });
}

// What the B polygons near one receiver polygon of A say about sharing area
// with it.
enum class ReceiverShare : uint8_t {
    Shares,     // B's snapped boundary passes through the open receiver, or B holds it
    Apart,      // no polygon of B holds any of its interior
    Undecided,  // a zero-length edge of B near it: left to the intersection
};

// ---- B's boundary near a receiver, moved onto the grid --------------------
//
// The reference DRC tool (KLayout 0.30.9) decides `not_outside` on a sweep
// over both operands' edges AFTER moving them onto the integer grid, and its
// answer differs from the exact one wherever B's edges cross the receiver
// off the grid (measured on twin cases: a sub-dbu sliver of overlap is
// outside, a zero-width spike of B inside the receiver is not). The moves,
// as measured: each crossing of a B edge with an edge of the receiver is
// rounded to the nearest grid point (a tie k + 1/2 to k) and becomes a hot
// point; an edge whose unit pixel path holds a hot point is bent through it;
// an edge bent anywhere is also bent through every grid vertex its pixel path
// holds (the receiver's corners, B's vertices), and so is every edge sharing
// such a vertex with it. A rectilinear receiver is not moved itself: a
// crossing on an axis-parallel edge rounds onto that edge. Only the edges
// near the receiver are moved: what happens farther away cannot bring B's
// boundary inside it.

// floor(num / den), den > 0. O(1).
__int128 floor_quotient(__int128 num, __int128 den) {
    const __int128 q = num / den;
    return (num % den != 0 && num < 0) ? q - 1 : q;
}

// The integer nearest num / den (den != 0), a tie k + 1/2 going to k: the
// ceiling of num / den - 1/2. O(1).
int64_t nearest_tie_down(__int128 num, __int128 den) {
    if (den < 0) {
        num = -num;
        den = -den;
    }
    return static_cast<int64_t>(-floor_quotient(den - 2 * num, 2 * den));
}

// Whether the closed box of segment a-b holds point v.
bool segment_box_holds(const Point64& a, const Point64& b, const Point64& v) {
    return v.x >= std::min(a.x, b.x) && v.x <= std::max(a.x, b.x) &&
           v.y >= std::min(a.y, b.y) && v.y <= std::max(a.y, b.y);
}

// How the line of segment a-b passes the unit pixel centred on grid point v
// (v inside the segment's closed box and not one of its ends): 2 the
// segment runs through v itself, 1 it crosses the pixel elsewhere, 0 it
// misses it. A line through a corner of the pixel crosses it only when it
// falls (dx * dy < 0) and v lies below-left of it -- the measured
// convention. An axis-parallel segment meets the pixel of a point in its
// box only through that point. Exact (128-bit). O(1).
int pixel_crossing(const Point64& a, const Point64& b, const Point64& v) {
    if (v == a || v == b || !segment_box_holds(a, b, v)) return 0;
    const __int128 dx = static_cast<__int128>(b.x) - a.x;
    const __int128 dy = static_cast<__int128>(b.y) - a.y;
    if (dx == 0 || dy == 0) return 2;
    // twice the signed area of (a, b, v): positive when v is left of a->b;
    // the pixel's half-extent across the line, doubled, is |dx| + |dy|
    const __int128 twice = 2 * (dx * (static_cast<__int128>(v.y) - a.y) -
                                dy * (static_cast<__int128>(v.x) - a.x));
    if (twice == 0) return 2;
    const __int128 off = twice < 0 ? -twice : twice;
    const __int128 reach = (dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy);
    if (off != reach) return off < reach ? 1 : 0;
    const bool falls = (dx < 0) != (dy < 0);
    return falls && ((twice > 0) == (dx < 0)) ? 1 : 0;
}

// One edge of a rectilinear receiver polygon of A, its material on the left
// (merged output winds a hull counter-clockwise and a hole clockwise).
struct ReceiverEdge {
    Point64 from;
    Point64 to;
};

// A receiver polygon of more edges than this goes to the intersection: the
// snapped test reads every receiver edge once per B edge near it.
constexpr size_t kMaxReceiverEdges = 256;

// Per-thread scratch of the snapped-boundary test; reused between receivers.
struct SnapScratch {
    std::vector<ReceiverEdge> receiver;                  // the receiver polygon's edges
    std::vector<std::pair<Point64, Point64>> edges;      // B's edges near it
    std::vector<Point64> hot;                            // rounded crossings with its edges
    std::vector<Point64> vertices;                       // its corners and those edges' ends
    std::vector<uint8_t> bent;                           // per edge: moved somewhere
    std::vector<std::pair<uint32_t, uint32_t>> pulls;    // (vertex, edge): an off-line pixel hit
    std::vector<Point64> chain;                          // one edge's snapped vertices
    std::vector<std::pair<Point64, Point64>> flats;      // horizontal snapped pieces inside
    std::vector<int64_t> stops;                          // x stops along one height of them
    std::vector<Point64> corners;                        // the receiver's vertices, sorted
    std::vector<std::pair<__int128, __int128>> probes;   // doubled probe points inside it
    std::vector<uint8_t> flips;                          // per probe: the moves carried B across it
};

// Appends to `hot` the rounded crossing of segment a-b with the
// axis-parallel receiver edge s-t, when they meet. An edge sharing an end
// with the segment, or parallel to it, gives none (no crossing is computed
// there, and neither moves anything). O(1).
void add_hot_point(const Point64& a, const Point64& b, const Point64& s, const Point64& t,
                   std::vector<Point64>& hot) {
    if (a == s || a == t || b == s || b == t) return;
    const __int128 dx = static_cast<__int128>(b.x) - a.x;
    const __int128 dy = static_cast<__int128>(b.y) - a.y;
    if (s.x == t.x) {  // a vertical edge
        if (dx == 0 || s.x < std::min(a.x, b.x) || s.x > std::max(a.x, b.x)) return;
        // y at x = s.x is num / dx
        const __int128 num = static_cast<__int128>(a.y) * dx + (static_cast<__int128>(s.x) - a.x) * dy;
        const __int128 sign = dx < 0 ? -1 : 1;
        const __int128 lo = static_cast<__int128>(std::min(s.y, t.y)) * dx * sign;
        const __int128 hi = static_cast<__int128>(std::max(s.y, t.y)) * dx * sign;
        if (num * sign < lo || num * sign > hi) return;
        hot.push_back(Point64(s.x, nearest_tie_down(num, dx)));
    } else {  // a horizontal edge
        if (dy == 0 || s.y < std::min(a.y, b.y) || s.y > std::max(a.y, b.y)) return;
        const __int128 num = static_cast<__int128>(a.x) * dy + (static_cast<__int128>(s.y) - a.y) * dx;
        const __int128 sign = dy < 0 ? -1 : 1;
        const __int128 lo = static_cast<__int128>(std::min(s.x, t.x)) * dy * sign;
        const __int128 hi = static_cast<__int128>(std::max(s.x, t.x)) * dy * sign;
        if (num * sign < lo || num * sign > hi) return;
        hot.push_back(Point64(nearest_tie_down(num, dy), s.y));
    }
}

// Sorts (by x, then y) and drops repeats. O(n log n).
void sort_unique(std::vector<Point64>& points) {
    std::sort(points.begin(), points.end(), [](const Point64& p, const Point64& q) {
        return p.x != q.x ? p.x < q.x : p.y < q.y;
    });
    points.erase(std::unique(points.begin(), points.end()), points.end());
}

// The index range [first, last) of the points of `sorted` (sorted by x)
// whose x lies in the x extent of segment a-b: the only ones its pixel path
// can hold. O(log n).
std::pair<size_t, size_t> x_extent_range(const std::vector<Point64>& sorted, const Point64& a, const Point64& b) {
    const int64_t lo = std::min(a.x, b.x);
    const int64_t hi = std::max(a.x, b.x);
    const auto first = std::lower_bound(sorted.begin(), sorted.end(), lo,
                                        [](const Point64& p, int64_t x) { return p.x < x; });
    const auto last = std::upper_bound(first, sorted.end(), hi,
                                       [](int64_t x, const Point64& p) { return x < p.x; });
    return {static_cast<size_t>(first - sorted.begin()), static_cast<size_t>(last - sorted.begin())};
}

// The vector b - a, wide enough that a product of two never overflows.
struct Step {
    __int128 dx;
    __int128 dy;
};

Step step_between(const Point64& a, const Point64& b) {
    return {static_cast<__int128>(b.x) - a.x, static_cast<__int128>(b.y) - a.y};
}

// u x v: positive when v turns left from u. Exact. O(1).
__int128 step_cross(const Step& u, const Step& v) { return u.dx * v.dy - u.dy * v.dx; }

// Appends the edges of ring `path` of a receiver polygon to `edges` when the
// ring is rectilinear -- every edge axis-parallel and of non-zero length --
// and wound as merged output winds it (`hull` counter-clockwise, a hole
// clockwise), and the polygon stays within `most_edges` edges (by default
// kMaxReceiverEdges, the snapped test's bound). False otherwise (`edges` then
// partly filled). O(ring).
bool append_rectilinear_ring(const Path64& path, bool hull, std::vector<ReceiverEdge>& edges,
                             size_t most_edges = kMaxReceiverEdges) {
    const size_t m = path.size();
    if (m < 4 || edges.size() + m > most_edges) return false;
    __int128 twice_area = 0;
    for (size_t k = 0; k < m; ++k) {
        const Point64& a = path[k];
        const Point64& b = path[(k + 1) % m];
        if ((a.x == b.x) == (a.y == b.y)) return false;  // sloped, or a repeated vertex
        twice_area += static_cast<__int128>(a.x) * b.y - static_cast<__int128>(b.x) * a.y;
        edges.push_back({a, b});
    }
    return hull ? twice_area > 0 : twice_area < 0;
}

// Where grid point v lies against a rectilinear receiver: 1 in its
// material, 0 outside, -1 on its boundary. A rightward ray over the
// vertical edges, half-open in y. O(receiver edges).
int locate_in_receiver(const Point64& v, const std::vector<ReceiverEdge>& receiver) {
    bool inside = false;
    for (const ReceiverEdge& e : receiver) {
        if (segment_box_holds(e.from, e.to, v)) return -1;  // an axis-parallel edge is its own box
        if (e.from.x != e.to.x || e.from.x <= v.x) continue;
        if (v.y >= std::min(e.from.y, e.to.y) && v.y < std::max(e.from.y, e.to.y)) inside = !inside;
    }
    return inside ? 1 : 0;
}

// Whether the doubled point (X, Y) -- both odd: the centre of a unit cell --
// lies in a rectilinear receiver's material. The receiver's edges run along
// grid lines, so a unit cell lies wholly inside or wholly outside it, and
// its centre speaks for the whole cell. A rightward ray over the vertical
// edges; an odd Y never meets an edge's end. Exact. O(receiver edges).
bool receiver_holds_cell(__int128 X, __int128 Y, const std::vector<ReceiverEdge>& receiver) {
    bool inside = false;
    for (const ReceiverEdge& e : receiver) {
        if (e.from.x != e.to.x || 2 * static_cast<__int128>(e.from.x) < X) continue;
        const __int128 low = 2 * static_cast<__int128>(std::min(e.from.y, e.to.y));
        const __int128 high = 2 * static_cast<__int128>(std::max(e.from.y, e.to.y));
        if (Y > low && Y < high) inside = !inside;
    }
    return inside;
}

// Whether direction d (non-zero), leaving the receiver's vertex v, points
// strictly into its open material. Read from the four unit cells around v:
// a direction inside one quadrant enters when that quadrant's cell is
// material; a direction along an axis enters when the cells on both sides
// of it are (with one alone it runs along the boundary). The cells, not the
// two edges of one visit to v, decide, because a ring may pass v twice: two
// boxes touching at a corner merge into one ring through that point, whose
// material there is only two opposite quadrants -- a direction into either
// empty quadrant stays outside, though each visit alone turns like a reflex
// corner. O(receiver edges).
bool enters_at_vertex(const Point64& v, const Step& d, const std::vector<ReceiverEdge>& receiver) {
    const int sx = (d.dx > 0) - (d.dx < 0);
    const int sy = (d.dy > 0) - (d.dy < 0);
    auto cell_toward = [&](int qx, int qy) {
        return receiver_holds_cell(2 * static_cast<__int128>(v.x) + qx, 2 * static_cast<__int128>(v.y) + qy,
                                   receiver);
    };
    if (sx != 0 && sy != 0) return cell_toward(sx, sy);
    if (sx != 0) return cell_toward(sx, 1) && cell_toward(sx, -1);
    return cell_toward(1, sy) && cell_toward(-1, sy);
}

// Whether the closed segment p-q (p != q) has a point in the OPEN receiver
// (its material less its boundary). Yes when an end lies inside; otherwise
// the segment can only reach the interior through the boundary: across an
// edge, from an end lying within an edge, or through a corner, in each case
// toward the material's side. Exact (128-bit). O(receiver edges).
bool segment_enters_receiver(const Point64& p, const Point64& q, const std::vector<ReceiverEdge>& receiver) {
    if (locate_in_receiver(p, receiver) == 1 || locate_in_receiver(q, receiver) == 1) return true;
    const Step d = step_between(p, q);
    const Step back{-d.dx, -d.dy};
    for (const ReceiverEdge& e : receiver) {
        const Point64& s = e.from;
        const Point64& t = e.to;
        if (std::max(p.x, q.x) < std::min(s.x, t.x) || std::min(p.x, q.x) > std::max(s.x, t.x) ||
            std::max(p.y, q.y) < std::min(s.y, t.y) || std::min(p.y, q.y) > std::max(s.y, t.y)) {
            continue;
        }
        const Step side = step_between(s, t);
        const __int128 p_side = step_cross(side, step_between(s, p));
        const __int128 q_side = step_cross(side, step_between(s, q));
        const __int128 s_side = step_cross(d, step_between(p, s));
        const __int128 t_side = step_cross(d, step_between(p, t));
        if (((p_side < 0 && q_side > 0) || (p_side > 0 && q_side < 0)) &&
            ((s_side < 0 && t_side > 0) || (s_side > 0 && t_side < 0))) {
            return true;  // a proper crossing: the material lies on one side of the edge
        }
        const __int128 inward = step_cross(side, d);  // > 0: p -> q heads for the material's side
        if (p_side == 0 && p != s && p != t && segment_box_holds(s, t, p) && inward > 0) return true;
        if (q_side == 0 && q != s && q != t && segment_box_holds(s, t, q) && inward < 0) return true;
        if (s_side == 0 && segment_box_holds(p, q, s)) {  // the vertex s lies on the segment
            if (s != q && enters_at_vertex(s, d, receiver)) return true;
            if (s != p && enters_at_vertex(s, back, receiver)) return true;
        }
    }
    return false;
}

// Whether the point just right of the doubled point (X, Y) -- Y odd, so on
// no grid row -- lies in the loop that runs along `chain` (one edge's
// snapped vertices, its two ends first and last) and back along the edge
// itself: what moving that edge onto the grid sweeps over. "Just right":
// (X / 2 + eps, Y / 2) for an eps too small to reach any other line, so a
// step through (X, Y) itself lies left of the point and is not counted --
// the same reading as the probe's locate in B (snapped_share). A rightward
// ray, exact. O(chain).
bool inside_swept_loop(const std::vector<Point64>& chain, __int128 X, __int128 Y) {
    bool inside = false;
    const size_t m = chain.size();
    for (size_t k = 0; k < m; ++k) {
        const Point64& u = chain[k];
        const Point64& w = chain[(k + 1) % m];  // the last step closes back along the edge
        const __int128 uy = 2 * static_cast<__int128>(u.y);
        const __int128 wy = 2 * static_cast<__int128>(w.y);
        if ((uy > Y) == (wy > Y)) continue;
        // (crossing's doubled x - X) * (wy - uy)
        const __int128 beyond = (2 * static_cast<__int128>(u.x) - X) * (wy - uy) +
                                (Y - uy) * (2 * (static_cast<__int128>(w.x) - u.x));
        if (beyond != 0 && (beyond > 0) == (wy > uy)) inside = !inside;
    }
    return inside;
}

// Whether horizontal pieces of B's snapped boundary inside the open receiver
// (s.flats) leave B's material on one side somewhere: along one height, the
// pieces running right count +1 and those running left -1 over the stretch
// they cover, and a stretch inside the open receiver with a non-zero sum
// has material on one side only. Opposite pieces over the same stretch --
// a zero-width spike, which the reference's sweep does not see -- cancel,
// however the grid cuts them. Exact. O(f log f + f x stops x receiver
// edges) for the f pieces, at most a few per receiver in practice.
bool horizontal_pieces_count(SnapScratch& s) {
    std::sort(s.flats.begin(), s.flats.end(), [](const auto& f, const auto& g) { return f.first.y < g.first.y; });
    for (size_t i = 0; i < s.flats.size();) {
        const int64_t y = s.flats[i].first.y;
        size_t j = i;
        for (; j < s.flats.size() && s.flats[j].first.y == y; ++j) {}
        // the stops along this height: the pieces' ends, and where the
        // receiver's boundary meets it, so that each stretch between two
        // stops lies wholly inside, outside or on the receiver's boundary
        s.stops.clear();
        for (size_t k = i; k < j; ++k) {
            s.stops.push_back(s.flats[k].first.x);
            s.stops.push_back(s.flats[k].second.x);
        }
        for (const ReceiverEdge& e : s.receiver) {
            if (y >= std::min(e.from.y, e.to.y) && y <= std::max(e.from.y, e.to.y)) {
                s.stops.push_back(e.from.x);
                s.stops.push_back(e.to.x);
            }
        }
        std::sort(s.stops.begin(), s.stops.end());
        s.stops.erase(std::unique(s.stops.begin(), s.stops.end()), s.stops.end());
        for (size_t k = 0; k + 1 < s.stops.size(); ++k) {
            const int64_t x0 = s.stops[k];
            const int64_t x1 = s.stops[k + 1];
            int64_t sum = 0;
            for (size_t f = i; f < j; ++f) {
                const Point64& p = s.flats[f].first;
                const Point64& q = s.flats[f].second;
                if (std::min(p.x, q.x) <= x0 && std::max(p.x, q.x) >= x1) sum += p.x < q.x ? 1 : -1;
            }
            if (sum != 0 && segment_enters_receiver(Point64(x0, y), Point64(x1, y), s.receiver)) return true;
        }
        i = j;
    }
    return false;
}

// Whether B's boundary near the receiver, moved onto the grid as the
// reference moves it, has a piece inside the OPEN receiver that the
// reference's sweep sees: a piece that is not horizontal (B's material lies
// on one side of it, or it is a zero-width spike, which the sweep sees
// opening B), or horizontal pieces that leave material on one side
// (horizontal_pieces_count). With none, each connected piece of the open
// receiver lies wholly in B's moved material or wholly outside it, and
// s.flips[i] tells whether the moves carried B's boundary across probe
// point s.probes[i]: the parity of the bent edges' swept loops that hold
// it (read just right of the point, as inside_swept_loop reads it).
//
// Reads s.receiver, s.edges (B's edges near the receiver, none of zero
// length), s.vertices (their ends and the receiver's corners, sorted
// and unique) and s.probes; fills s.flips. O(k x receiver edges) for the
// k edges near it, plus, per edge, the hot points and vertices in its x
// extent and its swept loop once per probe; scratch reused.
bool snapped_boundary_enters(SnapScratch& s) {
    s.hot.clear();
    for (const auto& [a, b] : s.edges) {
        for (const ReceiverEdge& e : s.receiver) add_hot_point(a, b, e.from, e.to, s.hot);
    }
    sort_unique(s.hot);

    // which edges bend: a hot point in the pixel path off the line, or a
    // vertex on the line itself (that one moves nothing, but makes the edge
    // follow every vertex its path holds); then the vertices that pull
    // several edges carry a bend from one of them to all of them
    const size_t n = s.edges.size();
    s.bent.assign(n, 0);
    s.pulls.clear();
    for (size_t e = 0; e < n; ++e) {
        const auto& [a, b] = s.edges[e];
        const auto [hot_first, hot_last] = x_extent_range(s.hot, a, b);
        for (size_t h = hot_first; h < hot_last; ++h) {
            if (pixel_crossing(a, b, s.hot[h]) == 1) s.bent[e] = 1;
        }
        const auto [vertex_first, vertex_last] = x_extent_range(s.vertices, a, b);
        for (size_t v = vertex_first; v < vertex_last; ++v) {
            const int hit = pixel_crossing(a, b, s.vertices[v]);
            if (hit == 2) s.bent[e] = 1;
            if (hit == 1) s.pulls.emplace_back(static_cast<uint32_t>(v), static_cast<uint32_t>(e));
        }
    }
    std::sort(s.pulls.begin(), s.pulls.end());
    for (bool spread = true; spread;) {
        spread = false;
        for (size_t i = 0; i < s.pulls.size();) {
            size_t j = i;
            bool any = false;
            for (; j < s.pulls.size() && s.pulls[j].first == s.pulls[i].first; ++j) {
                if (s.bent[s.pulls[j].second]) any = true;
            }
            for (size_t k = i; any && k < j; ++k) {
                spread = spread || !s.bent[s.pulls[k].second];
                s.bent[s.pulls[k].second] = 1;
            }
            i = j;
        }
    }

    // each edge's snapped pieces against the open receiver
    s.flips.assign(s.probes.size(), 0);
    s.flats.clear();
    for (size_t e = 0; e < n; ++e) {
        const auto& [a, b] = s.edges[e];
        s.chain.assign(1, a);
        if (s.bent[e]) {
            const auto [hot_first, hot_last] = x_extent_range(s.hot, a, b);
            for (size_t h = hot_first; h < hot_last; ++h) {
                if (pixel_crossing(a, b, s.hot[h]) != 0) s.chain.push_back(s.hot[h]);
            }
            const auto [vertex_first, vertex_last] = x_extent_range(s.vertices, a, b);
            for (size_t v = vertex_first; v < vertex_last; ++v) {
                if (pixel_crossing(a, b, s.vertices[v]) != 0) s.chain.push_back(s.vertices[v]);
            }
            const __int128 dx = static_cast<__int128>(b.x) - a.x;
            const __int128 dy = static_cast<__int128>(b.y) - a.y;
            // A plain copy: some compilers cannot capture a structured binding in a parallel region.
            const Point64 origin = a;
            auto along = [&](const Point64& c) {
                return dx * (static_cast<__int128>(c.x) - origin.x) + dy * (static_cast<__int128>(c.y) - origin.y);
            };
            std::sort(s.chain.begin() + 1, s.chain.end(),
                      [&](const Point64& p, const Point64& q) { return along(p) < along(q); });
        }
        s.chain.push_back(b);
        for (size_t i = 0; s.chain.size() > 2 && i < s.probes.size(); ++i) {
            if (inside_swept_loop(s.chain, s.probes[i].first, s.probes[i].second)) s.flips[i] ^= 1;
        }
        for (size_t k = 0; k + 1 < s.chain.size(); ++k) {
            const Point64& p = s.chain[k];
            const Point64& q = s.chain[k + 1];
            if (p == q || !segment_enters_receiver(p, q, s.receiver)) continue;
            if (p.y != q.y) return true;
            s.flats.emplace_back(p, q);
        }
    }
    return horizontal_pieces_count(s);
}

// The area-share test for one rectilinear receiver polygon of A (its edges
// in s.receiver, its box `box`) against B's material, B read through two
// callables: for_each_edge_near(near, visit) calls visit(a, b) -- which
// answers false to stop -- for at least every B edge meeting box `near`,
// and locate_right_of(cell, X, Y) answers whether the point just right of
// the doubled point (X, Y) -- the centre of unit box `cell` -- lies in B's
// material (1) or not (0), an edge of B through (X, Y) itself counting as
// left of that point, as inside_swept_loop counts it.
//
// When no edge of B passes through the open receiver, it lies wholly in B's
// material or wholly outside it, and one probe point inside it -- the
// centre of the unit cell beside its first edge, on the material's side --
// says which (one per edge when the receiver touches itself at a vertex,
// below). When some edge does, B's boundary moved onto the grid decides
// (snapped_boundary_enters); with nothing of it left inside, the probe
// points again, each answer flipped where the moves carried B's boundary
// across it. An ORIGINAL edge of B may run through a probe point even
// then -- the moves took it off the receiver (a 45-degree edge along a unit
// box's diagonal, pulled onto two of its sides) -- so the probe is read
// just right of that point, where no line of B or of the moves lies; the
// moved boundary has nothing inside the open receiver, so any point there
// gives the receiver's answer. Reads the B edges near `box` grown by one
// unit (the reach of a pixel): O(those edges x receiver edges), plus one
// locate per probe, plus the snapped test when an edge enters; a receiver
// that touches itself pays a probe per edge, every other one a single probe.
template <typename ForEachEdgeNear, typename LocateRightOf>
ReceiverShare snapped_share(const GridBox& box, SnapScratch& s, ForEachEdgeNear&& for_each_edge_near,
                            LocateRightOf&& locate_right_of) {
    const GridBox near{box.x0 - 1, box.y0 - 1, box.x1 + 1, box.y1 + 1};
    s.edges.clear();
    s.vertices.clear();
    for (const ReceiverEdge& e : s.receiver) s.vertices.push_back(e.from);
    bool degenerate = false;
    bool enters = false;
    for_each_edge_near(near, [&](const Point64& a, const Point64& b) {
        if (std::max(a.x, b.x) < near.x0 || std::min(a.x, b.x) > near.x1 ||
            std::max(a.y, b.y) < near.y0 || std::min(a.y, b.y) > near.y1) {
            return true;
        }
        if (a == b) {
            degenerate = true;
            return false;
        }
        s.edges.emplace_back(a, b);
        s.vertices.push_back(a);
        s.vertices.push_back(b);
        enters = enters || segment_enters_receiver(a, b, s.receiver);
        return true;
    });
    if (degenerate) return ReceiverShare::Undecided;

    // the probe points, doubled: an edge's start, plus half a unit along
    // the edge and half a unit to its left -- the centre of the unit cell
    // beside it, in the material. The first edge's alone, unless the
    // receiver passes some vertex twice (it touches itself there, or a hole
    // touches its hull or another hole): its open inside is then cut into
    // pieces joined at points, which B may hold some of and not others, so
    // every edge gives one (each piece borders some edge on its left).
    s.corners.clear();
    for (const ReceiverEdge& e : s.receiver) s.corners.push_back(e.from);
    sort_unique(s.corners);
    const size_t probing = s.corners.size() == s.receiver.size() ? 1 : s.receiver.size();
    s.probes.clear();
    for (size_t k = 0; k < probing; ++k) {
        const ReceiverEdge& e = s.receiver[k];
        const int ux = (e.to.x > e.from.x) - (e.to.x < e.from.x);
        const int uy = (e.to.y > e.from.y) - (e.to.y < e.from.y);
        s.probes.emplace_back(2 * static_cast<__int128>(e.from.x) + ux - uy,
                              2 * static_cast<__int128>(e.from.y) + uy + ux);
    }

    s.flips.assign(s.probes.size(), 0);
    if (enters) {
        sort_unique(s.vertices);
        if (snapped_boundary_enters(s)) return ReceiverShare::Shares;
    }
    for (size_t i = 0; i < s.probes.size(); ++i) {
        const auto [X, Y] = s.probes[i];
        const GridBox cell{static_cast<int64_t>((X - 1) / 2), static_cast<int64_t>((Y - 1) / 2),
                           static_cast<int64_t>((X + 1) / 2), static_cast<int64_t>((Y + 1) / 2)};
        const bool in_b = locate_right_of(cell, X, Y) == 1;
        if (static_cast<bool>(s.flips[i]) != in_b) return ReceiverShare::Shares;
    }
    return ReceiverShare::Apart;
}

// snapped_share with B a merged layer, read through its polygon grid and
// edge indexes: the polygons whose box meets the query, their edges near it,
// and a locate along each polygon's shortest axis ray (polygons of merged
// output are disjoint, so the parities add up). A polygon whose boundary
// runs through the probe point is read again along the rightward ray, just
// right of the point; the others hold that point and its neighbour alike.
//
// `only`, when given, names the B polygons whose edges are read (those the
// caller has not ruled out, see sort_polygons_near_receiver); the probe
// points are still located against every polygon of B.
ReceiverShare receiver_share(const BoxGrid& polygon_grid, const PolygonProbe& probe, const GridBox& box,
                             SnapScratch& s, const std::vector<uint32_t>* only = nullptr) {
    auto each_edge = [&](const GridBox& near, auto&& visit) {
        if (only != nullptr) {
            for (uint32_t p : *only) {
                if (grid_boxes_meet(polygon_grid.box(p), near) && !probe.for_each_edge_near(p, near, visit)) return;
            }
            return;
        }
        polygon_grid.for_each_meeting(near, [&](uint32_t p) { return probe.for_each_edge_near(p, near, visit); });
    };
    auto locate = [&](const GridBox& cell, __int128 X, __int128 Y) {
        int where = 0;
        polygon_grid.for_each_meeting(cell, [&](uint32_t p) {
            int here = probe.locate_doubled_shortest(p, X, Y);
            if (here < 0) here = probe.locate_doubled_right_of(p, X, Y);
            if (here == 1) where = 1 - where;
            return true;
        });
        return where;
    };
    return snapped_share(box, s, each_edge, locate);
}

// Whether the point just right of the doubled point (X, Y) -- Y odd, so on
// no grid row -- lies inside one closed ring (odd crossings of a rightward
// ray): 1 inside, 0 outside. An edge through (X, Y) itself lies left of
// that point and is not counted. Exact. O(ring).
int locate_right_of_doubled_in_ring(const int64_t* x, const int64_t* y, size_t count, __int128 X, __int128 Y) {
    bool inside = false;
    for (size_t k = 0; k < count; ++k) {
        const size_t next = k + 1 == count ? 0 : k + 1;
        const __int128 ux = 2 * static_cast<__int128>(x[k]), uy = 2 * static_cast<__int128>(y[k]);
        const __int128 wx = 2 * static_cast<__int128>(x[next]), wy = 2 * static_cast<__int128>(y[next]);
        if ((uy > Y) == (wy > Y)) continue;  // Y is odd, so never equal to a doubled vertex
        // (crossing's x - X) * (wy - uy)
        const __int128 beyond = (ux - X) * (wy - uy) + (Y - uy) * (wx - ux);
        if (beyond != 0 && (beyond > 0) == (wy > uy)) inside = !inside;
    }
    return inside ? 1 : 0;
}

// Whether polygon `paths` of A (its hull first, then its holes) and B's
// material overlap with non-zero area: one intersection (non-zero rule, as
// both operands are merged; crossings rounded to the nearest grid point, as
// the reference rounds them) with the hull of each B polygon whose box meets
// `box` -- the hull's -- and those of its holes whose box meets it. A
// three-vertex answer with two vertices a unit apart counts like any other:
// the vendored Clipper2 drops a triangle only when it is collinear (patch
// 0004) or when the reference's snapping collapses it (patch 0005), and the
// reference keeps such a triangle (measured: 1.5 dbu^2 of a sloped B inside a
// U-shaped A). The clip is the
// fallback for receivers the snapped test does not read (a sloped edge, or
// more than kMaxReceiverEdges edges): it rounds crossings but does not bend
// edges through nearby grid points, so a sub-unit sliver it keeps may be
// one the reference drops. `subject` and `clip` are the caller's scratch.
// O(the B paths near the polygon, one Clipper2 call).
// `only`, when given, names the B polygons to clip with (those the caller
// has not ruled out); a polygon left out shares no area with the receiver.
bool clip_shares_area(const Clipper2Lib::Paths64& paths, const GridBox& box,
                      const geometry::LayerPolygons& b, const PolygonGroups& polys,
                      const BoxGrid& polygon_grid, Clipper2Lib::Paths64& clip,
                      const std::vector<uint32_t>* only = nullptr) {
    clip.clear();
    auto take = [&](uint32_t p) {
        for (uint32_t k = polys.first(p); k < polys.last(p); ++k) {
            const Path64& path = b.paths[polys.path(k)];
            if (k == polys.first(p) || grid_boxes_meet(box_of_path(path), box)) clip.push_back(path);
        }
        return true;
    };
    if (only != nullptr) {
        for (uint32_t p : *only) {
            if (grid_boxes_meet(polygon_grid.box(p), box)) take(p);
        }
    } else {
        polygon_grid.for_each_meeting(box, take);
    }
    if (clip.empty()) return false;
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(paths);
    clipper.AddClip(clip);
    Clipper2Lib::Paths64 overlap;
    clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, overlap);
    return std::any_of(overlap.begin(), overlap.end(),
                       [](const Path64& path) { return Clipper2Lib::Area(path) != 0; });
}

// Whether every ring of polygon p of B is rectilinear: every edge
// axis-parallel and of non-zero length. Such a polygon is never moved by the
// grid rule (its crossings with a rectilinear receiver lie on the grid, and
// a grid point in an axis-parallel edge's pixel lies on the edge). O(edges).
bool polygon_is_rectilinear(const geometry::LayerPolygons& b, const PolygonGroups& polys, uint32_t p) {
    for (uint32_t k = polys.first(p); k < polys.last(p); ++k) {
        const Path64& path = b.paths[polys.path(k)];
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& from = path[v];
            const Point64& to = path[(v + 1) % path.size()];
            if ((from.x == to.x) == (from.y == to.y)) return false;  // sloped, or a repeated vertex
        }
    }
    return true;
}

// The B polygons near one rectilinear receiver polygon of A, sorted by their
// boxes alone, before any of their edges is read.
enum class NearSort : uint8_t {
    Shares,   // a rectilinear B polygon lies wholly inside the receiver
    Sorted,   // `near_boundary` holds every polygon that may share area with it
    Unsorted  // a sloped polygon is near: every polygon must be read
};

// A receiver this large is not sorted: each candidate box is tested against
// every receiver edge.
constexpr size_t kMostSortedReceiverEdges = 1024;

// Sorts the B polygons whose boxes meet `box` -- the box of a receiver
// polygon of A whose rings are the rectilinear `receiver` -- by where their
// boxes lie. A box that comes within 2 units of a receiver edge's box is
// NEAR THE BOUNDARY (appended to `near_boundary`); any other box lies wholly
// inside or wholly outside the receiver, and the unit cell at its low corner
// (inside the box: a merged polygon has area) says which. A rectilinear
// polygon inside answers Shares at once: the grid rule moves nothing of it
// (polygon_is_rectilinear), so its whole area stays in the receiver. A
// polygon outside, at least 2 units from the boundary, shares no area, and
// while every polygon near is rectilinear nothing moves it -- so it is left
// out. A sloped polygon anywhere near answers Unsorted: the grid rule may
// bend a near edge through its vertices, so every edge is read as before.
//
// WHY: the receiver test reads every B edge inside the receiver's box. A
// large receiver over a dense layer (GF180's Dualgate over COMP: a few
// hundred receivers, millions of COMP polygons inside them) read them all,
// one receiver per thread, where one COMP polygon inside answers.
// O(candidates x receiver edges), stopping at the first polygon inside;
// 4 B per polygon kept.
NearSort sort_polygons_near_receiver(const BoxGrid& polygon_grid, const std::vector<uint8_t>& rectilinear,
                                     const GridBox& box, const std::vector<ReceiverEdge>& receiver,
                                     std::vector<uint32_t>& near_boundary) {
    near_boundary.clear();
    bool shares = false;
    bool sloped = false;
    polygon_grid.for_each_meeting(box, [&](uint32_t p) {
        const GridBox& pb = polygon_grid.box(p);
        if (!rectilinear[p]) sloped = true;
        const GridBox grown{pb.x0 - 2, pb.y0 - 2, pb.x1 + 2, pb.y1 + 2};
        const bool near_edge = std::any_of(receiver.begin(), receiver.end(), [&](const ReceiverEdge& e) {
            const GridBox eb{std::min(e.from.x, e.to.x), std::min(e.from.y, e.to.y),
                             std::max(e.from.x, e.to.x), std::max(e.from.y, e.to.y)};
            return grid_boxes_meet(eb, grown);
        });
        if (near_edge) {
            near_boundary.push_back(p);
            return true;
        }
        const bool inside = receiver_holds_cell(2 * static_cast<__int128>(pb.x0) + 1,
                                                2 * static_cast<__int128>(pb.y0) + 1, receiver);
        if (inside && rectilinear[p]) {
            shares = true;
            return false;
        }
        return true;  // outside (or sloped, which leaves the sort Unsorted)
    });
    if (shares) return NearSort::Shares;
    return sloped ? NearSort::Unsorted : NearSort::Sorted;
}

}  // namespace

// Classify each path of merged A against merged B, preserving path order.
// Requires valid topology; otherwise all paths stay Open. Work and memory
// are described in piece_sort.hpp. Independent queries use the calling team;
// allocation failures are rethrown after that team joins.
std::vector<uint8_t> sort_rectangle_pieces(const geometry::LayerPolygons& a,
                                           const geometry::LayerPolygons& b) {
    const size_t n = a.paths.size();
    std::vector<uint8_t> verdict(n, static_cast<uint8_t>(PieceVerdict::Open));
    if (n == 0 || !a.has_valid_topology() || !b.has_valid_topology() ||
        b.paths.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return verdict;
    }
    PolygonGroups polys;
    std::vector<GridBox> boxes;
    if (!group_polygons(b, polys, boxes)) return verdict;
    // MORE POLYGONS -- or edges of one polygon -- THAN A BOX GRID HOLDS:
    // nothing is sorted, and every piece goes to the exact boolean as it
    // did before this sort existed.
    if (!box_grid_fits(boxes.size())) return verdict;
    const auto polygon_count = static_cast<uint32_t>(boxes.size());
    std::vector<std::unique_ptr<EdgeIndex>> indexes(polygon_count);
    // Construction stays serial: each edge index keeps its grid, while its
    // transient cursor is released before the next index is allocated.
    for (uint32_t p = 0; p < polygon_count; ++p) {
        if (!index_polygon_edges(b, polys, p, indexes[p])) return verdict;
    }
    // The failure of the lowest path, so the exception follows input order.
    std::exception_ptr failure;
    int64_t failure_at = -1;
    const BoxGrid polygon_grid(std::move(boxes));
    const PolygonProbe probe(b, polys, indexes, polygon_grid);

    // A's lone rectangles: a hull with no hole. A path owned by another is
    // a hole, and its owner is no lone rectangle.
    std::vector<uint8_t> has_hole(n, 0);
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[k], n, k));
        if (owner != k) has_hole[owner] = 1;
    }
    const auto paths = static_cast<int64_t>(n);
#pragma omp parallel for schedule(dynamic, 1024) if (paths > 4096)
    for (int64_t k = 0; k < paths; ++k) {
        try {
            const auto at = static_cast<size_t>(k);
            GridBox r{};
            if (has_hole[at] ||
                static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[at], n, at)) != at ||
                !positive_rectangle(a.paths[at], r)) {
                continue;
            }
            bool open = false;
            bool inside = false;
            polygon_grid.for_each_meeting(r, [&](uint32_t p) {
                if (boundary_enters(probe, p, r)) {
                    open = true;
                    return false;
                }
                const int where = centre_place(probe, p, r);
                if (where < 0) {
                    open = true;  // not reached when no edge enters: kept for safety
                    return false;
                }
                inside = inside || where == 1;
                return true;
            });
            if (!open) {
                verdict[at] = static_cast<uint8_t>(inside ? PieceVerdict::Inside : PieceVerdict::Outside);
            }
        } catch (...) {
#pragma omp critical(davinci_rectangle_index_failure)
            if (failure_at < 0 || k < failure_at) {
                failure = std::current_exception();
                failure_at = k;
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return verdict;
}

std::vector<uint8_t> rectangles_inside_other_rows(const geometry::LayerPolygons& rows,
                                                  std::vector<int32_t>* holder) {
    const size_t n = rows.paths.size();
    std::vector<uint8_t> inside(n, 0);
    if (holder != nullptr) holder->assign(n, -1);
    // More rows -- or edges of one row, below -- than a box grid holds:
    // nothing is dropped, and the union takes every row as it did before.
    // (The grid's limit is below 2^32, so row numbers fit in 32 bits.)
    if (n < 2 || rows.has_valid_topology() || !box_grid_fits(n)) {
        return inside;
    }
    // Every path a polygon of its own: no grouping is stored (PolygonGroups
    // with an empty `start`), only the boxes, the areas that rank the rows,
    // and edge indexes for the rows of many edges.
    const PolygonGroups polys{};
    std::vector<GridBox> boxes(n);
    std::vector<double> area(n);
    const auto count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(static) if (count > 16384)
    for (int64_t k = 0; k < count; ++k) {
        boxes[static_cast<size_t>(k)] = box_of_path(rows.paths[static_cast<size_t>(k)]);
        area[static_cast<size_t>(k)] = std::fabs(Clipper2Lib::Area(rows.paths[static_cast<size_t>(k)]));
    }
    std::vector<std::unique_ptr<EdgeIndex>> indexes(n);
    for (size_t k = 0; k < n; ++k) {
        if (!index_polygon_edges(rows, polys, static_cast<uint32_t>(k), indexes[k])) return inside;  // still all 0
    }
    const BoxGrid row_grid(std::move(boxes));
    const PolygonProbe probe(rows, polys, indexes, row_grid);
    // A strict order on the rows -- larger area first, then lower index --
    // so a row is dropped only for one ranked above it: along any chain of
    // containments the top row is kept, and two equal rectangles keep one.
    auto ranks_above = [&](uint32_t s, uint32_t r) {
        return area[s] > area[r] || (area[s] == area[r] && s < r);
    };
#pragma omp parallel for schedule(dynamic, 1024) if (count > 4096)
    for (int64_t k = 0; k < count; ++k) {
        const auto r = static_cast<uint32_t>(k);
        GridBox box{};
        if (!positive_rectangle(rows.paths[r], box)) continue;
        row_grid.for_each_meeting(box, [&](uint32_t s) {
            const GridBox& sb = row_grid.box(s);
            if (s == r || sb.x0 > box.x0 || sb.y0 > box.y0 || sb.x1 < box.x1 || sb.y1 < box.y1 ||
                !ranks_above(s, r) || boundary_enters(probe, s, box) || centre_place(probe, s, box) != 1) {
                return true;
            }
            inside[r] = 1;
            if (holder != nullptr) (*holder)[r] = static_cast<int32_t>(s);
            return false;
        });
    }
    return inside;
}

bool set_rightward_centre_ray(bool rightward) {
    return rightward_centre_ray.exchange(rightward, std::memory_order_relaxed);
}

std::vector<uint8_t> pieces_apart(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b) {
    const size_t n = a.paths.size();
    std::vector<uint8_t> verdict(n, static_cast<uint8_t>(PieceVerdict::Open));
    if (n == 0 || !a.has_valid_topology() || !b.has_valid_topology()) return verdict;
    PolygonGroups polys;
    std::vector<GridBox> boxes;
    if (!group_polygons(b, polys, boxes) || !box_grid_fits(boxes.size())) return verdict;
    // B EMPTY: every lone piece is apart, and the grid would hold nothing.
    const bool b_empty = boxes.empty();
    const BoxGrid polygon_grid(std::move(boxes));

    // Only a hull without holes is decided: interleave_sorted copies one
    // path per piece, and a holed piece is rare enough to cluster as before.
    std::vector<uint8_t> has_hole(n, 0);
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[k], n, k));
        if (owner != k) has_hole[owner] = 1;
    }
    const auto paths = static_cast<int64_t>(n);
#pragma omp parallel for schedule(dynamic, 1024) if (paths > 4096)
    for (int64_t k = 0; k < paths; ++k) {
        const auto at = static_cast<size_t>(k);
        if (has_hole[at] ||
            static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[at], n, at)) != at ||
            a.paths[at].size() < 3) {
            continue;
        }
        bool meets = false;
        if (!b_empty) {
            polygon_grid.for_each_meeting(box_of_path(a.paths[at]), [&](uint32_t) {
                meets = true;
                return false;
            });
        }
        if (!meets) verdict[at] = static_cast<uint8_t>(PieceVerdict::Outside);
    }
    return verdict;
}

bool polygons_sharing_area(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b,
                           std::vector<uint8_t>& shares, bool only_flagged) {
    const size_t n = a.paths.size();
    if (only_flagged && shares.size() != n) return false;
    if (n == 0 || b.paths.empty()) {  // nothing shares area with nothing
        shares.assign(n, 0);
        return true;
    }
    if (!a.has_valid_topology() || !b.has_valid_topology() ||
        n >= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        b.paths.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    PolygonGroups polys;
    std::vector<GridBox> boxes;
    if (!group_polygons(b, polys, boxes) || !box_grid_fits(boxes.size())) return false;
    const auto polygon_count = static_cast<uint32_t>(boxes.size());
    std::vector<std::unique_ptr<EdgeIndex>> indexes(polygon_count);
    for (uint32_t p = 0; p < polygon_count; ++p) {
        if (!index_polygon_edges(b, polys, p, indexes[p])) return false;
    }
    // per B polygon: rectilinear (sort_polygons_near_receiver), 1 B each
    std::vector<uint8_t> rectilinear_b(polygon_count, 0);
    const auto polygon_total = static_cast<int64_t>(polygon_count);
#pragma omp parallel for schedule(static) if (polygon_total > 16384)
    for (int64_t p = 0; p < polygon_total; ++p) {
        rectilinear_b[static_cast<size_t>(p)] = polygon_is_rectilinear(b, polys, static_cast<uint32_t>(p)) ? 1 : 0;
    }
    const BoxGrid polygon_grid(std::move(boxes));
    const PolygonProbe probe(b, polys, indexes, polygon_grid);

    // A's holes by owner, for the few hulls that have any: (owner, hole)
    // pairs in owner order, path order within one owner.
    std::vector<std::pair<uint32_t, uint32_t>> holes;
    for (size_t k = 0; k < n; ++k) {
        const auto owner = static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[k], n, k));
        if (owner != k) holes.emplace_back(static_cast<uint32_t>(owner), static_cast<uint32_t>(k));
    }
    std::sort(holes.begin(), holes.end());

    if (!only_flagged) shares.assign(n, 0);
    const auto paths = static_cast<int64_t>(n);
    // A FEW LARGE RECEIVERS OVER A DENSE B ARE THE COSTLY CASE (Dualgate over
    // COMP), so the receivers run in parallel also when they are few, one at a
    // time per thread, once B is large; many receivers go in chunks.
    const bool parallel = paths > 4096 || (paths > 1 && polygon_total > 16384);
    const int chunk = static_cast<int>(std::clamp<int64_t>(paths / 4096, 1, 1024));
#pragma omp parallel if (parallel)
    {
        Clipper2Lib::Paths64 subject;
        Clipper2Lib::Paths64 clip;
        SnapScratch snap;
        std::vector<uint32_t> near_boundary;
#pragma omp for schedule(dynamic, chunk)
        for (int64_t k = 0; k < paths; ++k) {
            const auto at = static_cast<size_t>(k);
            const Path64& hull = a.paths[at];
            if (static_cast<size_t>(geometry::topology::normalize_owner_index(a.owner_idx[at], n, at)) != at ||
                hull.size() < 3 || (only_flagged && shares[at] == 0)) {
                if (only_flagged) shares[at] = 0;  // a hole, a degenerate hull, an unflagged polygon
                continue;
            }
            if (only_flagged) shares[at] = 0;  // decided below, as without the flags
            const auto first_hole = std::lower_bound(holes.begin(), holes.end(),
                                                     std::make_pair(static_cast<uint32_t>(at), uint32_t{0}));
            const GridBox box = box_of_path(hull);
            snap.receiver.clear();
            bool rectilinear = append_rectilinear_ring(hull, true, snap.receiver, kMostSortedReceiverEdges);
            for (auto h = first_hole; rectilinear && h != holes.end() && h->first == at; ++h) {
                rectilinear = append_rectilinear_ring(a.paths[h->second], false, snap.receiver,
                                                      kMostSortedReceiverEdges);
            }
            // the B polygons near it sorted by their boxes first: one inside
            // answers, and those outside are not read
            const std::vector<uint32_t>* only = nullptr;
            if (rectilinear) {
                const NearSort sorted = sort_polygons_near_receiver(polygon_grid, rectilinear_b, box, snap.receiver,
                                                                    near_boundary);
                if (sorted == NearSort::Shares) {
                    shares[at] = 1;
                    continue;
                }
                if (sorted == NearSort::Sorted) {
                    if (near_boundary.empty()) continue;  // every polygon near lies outside it
                    only = &near_boundary;
                }
            }
            if (rectilinear && snap.receiver.size() <= kMaxReceiverEdges) {
                const ReceiverShare share = receiver_share(polygon_grid, probe, box, snap, only);
                if (share != ReceiverShare::Undecided) {
                    shares[at] = share == ReceiverShare::Shares ? 1 : 0;
                    continue;
                }
            }
            subject.assign(1, hull);
            for (auto h = first_hole; h != holes.end() && h->first == at; ++h) subject.push_back(a.paths[h->second]);
            shares[at] = clip_shares_area(subject, box, b, polys, polygon_grid, clip, only) ? 1 : 0;
        }
    }
    return true;
}

void ring_pairs_sharing_area(const int64_t* ax, const int64_t* ay, const int64_t* a_sizes, size_t a_rings,
                             const int64_t* bx, const int64_t* by, const int64_t* b_sizes, size_t b_rings,
                             const int64_t* pair_a, const int64_t* pair_b, size_t pairs, uint8_t* out) {
    // where each ring starts, checked before any thread reads a vertex
    auto starts_of = [](const int64_t* sizes, size_t rings) {
        std::vector<size_t> start(rings + 1, 0);
        for (size_t r = 0; r < rings; ++r) {
            if (sizes[r] < 0) throw std::invalid_argument("ring pairs: a negative ring size");
            start[r + 1] = start[r] + static_cast<size_t>(sizes[r]);
        }
        return start;
    };
    const std::vector<size_t> a_start = starts_of(a_sizes, a_rings);
    const std::vector<size_t> b_start = starts_of(b_sizes, b_rings);
    for (size_t k = 0; k < pairs; ++k) {
        if (pair_a[k] < 0 || static_cast<size_t>(pair_a[k]) >= a_rings || pair_b[k] < 0 ||
            static_cast<size_t>(pair_b[k]) >= b_rings) {
            throw std::out_of_range("ring pairs: a pair names no ring");
        }
    }
    const auto count = static_cast<int64_t>(pairs);
#pragma omp parallel if (count > 4096)
    {
        SnapScratch s;
        Path64 ring;
#pragma omp for schedule(dynamic, 256)
        for (int64_t k = 0; k < count; ++k) {
            const auto at = static_cast<size_t>(k);
            out[at] = 2;
            // the receiver, counter-clockwise, its closing repeat dropped
            const size_t a0 = a_start[static_cast<size_t>(pair_a[at])];
            const size_t a1 = a_start[static_cast<size_t>(pair_a[at]) + 1];
            ring.clear();
            for (size_t v = a0; v < a1; ++v) ring.emplace_back(ax[v], ay[v]);
            if (ring.size() > 1 && ring.front() == ring.back()) ring.pop_back();
            if (Clipper2Lib::Area(ring) < 0) std::reverse(ring.begin(), ring.end());
            s.receiver.clear();
            if (!append_rectilinear_ring(ring, true, s.receiver)) continue;
            // the partner, read in place, its closing repeat dropped
            const size_t b0 = b_start[static_cast<size_t>(pair_b[at])];
            size_t m = b_start[static_cast<size_t>(pair_b[at]) + 1] - b0;
            const int64_t* px = bx + b0;
            const int64_t* py = by + b0;
            if (m > 1 && px[0] == px[m - 1] && py[0] == py[m - 1]) --m;
            if (m < 3) continue;
            auto each_edge = [&](const GridBox&, auto&& visit) {
                for (size_t e = 0; e < m; ++e) {
                    const size_t next = e + 1 == m ? 0 : e + 1;
                    if (!visit(Point64(px[e], py[e]), Point64(px[next], py[next]))) return;
                }
            };
            auto locate = [&](const GridBox&, __int128 X, __int128 Y) {
                return locate_right_of_doubled_in_ring(px, py, m, X, Y);
            };
            const ReceiverShare share = snapped_share(box_of_path(ring), s, each_edge, locate);
            if (share != ReceiverShare::Undecided) out[at] = share == ReceiverShare::Shares ? 1 : 0;
        }
    }
}

}  // namespace davinci::bridge
