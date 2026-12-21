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

#include "bridge/keyhole.hpp"

#include "bridge/row_crossing.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Point64;

constexpr uint32_t kNoVertex = std::numeric_limits<uint32_t>::max();

// Which side of the directed line a -> b the point p lies on: +1 left, -1
// right, 0 on the line. Exact: coordinates within +-2^60 (the geometry core's
// range) keep each difference below 2^61 and the cross product in 128 bits.
int side_of(const Point64& a, const Point64& b, const Point64& p) {
    const __int128 cross = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                           static_cast<__int128>(b.y - a.y) * (p.x - a.x);
    return (cross > 0) - (cross < 0);
}

// The index of a ring's leftmost vertex: least x, then least y, the first
// such vertex -- the vertex the stitch cuts a hole from.
size_t leftmost_vertex(const Path64& ring) {
    size_t best = 0;
    for (size_t i = 1; i < ring.size(); ++i) {
        if (ring[i].x < ring[best].x || (ring[i].x == ring[best].x && ring[i].y < ring[best].y)) {
            best = i;
        }
    }
    return best;
}

// THE RINGS OF ONE POLYGON, read where they lie: ring 0 the hull, rings 1..
// the holes in the order they are stitched. One index runs over the vertices
// of all rings, ring after ring; it also names the edge LEAVING that vertex.
// Memory: 4 B per vertex (its ring) and 12 B per ring.
class PolygonRings {
public:
    // Precondition: every ring has at least three vertices.
    PolygonRings(const Path64& hull, const std::vector<const Path64*>& holes) {
        rings_.reserve(holes.size() + 1);
        rings_.push_back(&hull);
        rings_.insert(rings_.end(), holes.begin(), holes.end());
        first_.reserve(rings_.size() + 1);
        uint64_t total = 0;
        for (const Path64* ring : rings_) {
            first_.push_back(static_cast<uint32_t>(total));
            total += ring->size();
        }
        if (total >= kNoVertex) {
            throw std::overflow_error("bridge: a polygon of 2^32 vertices or more");
        }
        first_.push_back(static_cast<uint32_t>(total));
        ring_of_.resize(total);
        for (uint32_t r = 0; r < rings_.size(); ++r) {
            std::fill(ring_of_.begin() + first_[r], ring_of_.begin() + first_[r + 1], r);
        }
    }

    uint32_t ring_count() const { return static_cast<uint32_t>(rings_.size()); }
    uint32_t vertex_count() const { return first_.back(); }
    uint32_t ring_of(uint32_t v) const { return ring_of_[v]; }
    // The index of ring r's vertex 0; ring_count() gives the vertex count.
    uint32_t first_of(uint32_t r) const { return first_[r]; }
    const Point64& point(uint32_t v) const { return (*rings_[ring_of_[v]])[v - first_[ring_of_[v]]]; }
    // The vertex after / before v along its own ring.
    uint32_t next(uint32_t v) const {
        const uint32_t r = ring_of_[v];
        return v + 1 == first_[r + 1] ? first_[r] : v + 1;
    }
    uint32_t prev(uint32_t v) const {
        const uint32_t r = ring_of_[v];
        return v == first_[r] ? first_[r + 1] - 1 : v - 1;
    }

private:
    std::vector<const Path64*> rings_;
    std::vector<uint32_t> first_;
    std::vector<uint32_t> ring_of_;
};

// Where an edge's lower and upper end lie (by y; the edge is not horizontal).
const Point64& lower_end(const PolygonRings& rings, uint32_t e) {
    const Point64& a = rings.point(e);
    const Point64& b = rings.point(rings.next(e));
    return a.y < b.y ? a : b;
}
const Point64& upper_end(const PolygonRings& rings, uint32_t e) {
    const Point64& a = rings.point(e);
    const Point64& b = rings.point(rings.next(e));
    return a.y < b.y ? b : a;
}

// THE LEFT-TO-RIGHT ORDER OF THE EDGES THAT CROSS ONE HORIZONTAL LINE, for
// the sweep's ordered set. Two edges compared are both crossing the band just
// above the sweep's current y; the rings of a merged polygon do not cross, so
// the order holds for as long as both stay in the set. The edge whose lower
// end is higher is placed by that end against the other edge's line, and by
// its upper end where the lower end lies on that line (the two touch there).
// Exact, by side_of. A point is ordered against an edge by the same test, so
// the set answers "the last edge at or left of this point" (upper_bound).
struct CrossingOrder {
    using is_transparent = void;
    const PolygonRings* rings;

    // +1 when edge e1 lies left of edge e2, -1 right, 0 collinear.
    int compare(uint32_t e1, uint32_t e2) const {
        const Point64& l1 = lower_end(*rings, e1);
        const Point64& l2 = lower_end(*rings, e2);
        if (l1.y >= l2.y) {
            const Point64& u2 = upper_end(*rings, e2);
            const int at = side_of(l2, u2, l1);
            return at != 0 ? at : side_of(l2, u2, upper_end(*rings, e1));
        }
        const Point64& u1 = upper_end(*rings, e1);
        const int at = side_of(l1, u1, l2);
        return -(at != 0 ? at : side_of(l1, u1, upper_end(*rings, e2)));
    }
    bool operator()(uint32_t e1, uint32_t e2) const {
        if (e1 == e2) return false;
        const int order = compare(e1, e2);
        return order != 0 ? order > 0 : e1 < e2;  // collinear: by index, so the order is strict
    }
    // Point p strictly left of edge e / edge e strictly left of point p.
    bool operator()(const Point64& p, uint32_t e) const {
        return side_of(lower_end(*rings, e), upper_end(*rings, e), p) > 0;
    }
    bool operator()(uint32_t e, const Point64& p) const {
        return side_of(lower_end(*rings, e), upper_end(*rings, e), p) < 0;
    }
};

// Which of the turns from direction `base` counter-clockwise a direction d
// makes: 0 none (d is base), 1 less than half a turn, 2 exactly half, 3 more.
int turn_class(const Point64& base, const Point64& d) {
    const __int128 cross = static_cast<__int128>(base.x) * d.y - static_cast<__int128>(base.y) * d.x;
    const __int128 dot = static_cast<__int128>(base.x) * d.x + static_cast<__int128>(base.y) * d.y;
    if (cross == 0) return dot > 0 ? 0 : 2;
    return cross > 0 ? 1 : 3;
}

// Whether direction d lies strictly inside the counter-clockwise sweep from
// direction `from` to direction `to`.
bool strictly_between_ccw(const Point64& from, const Point64& d, const Point64& to) {
    const int cd = turn_class(from, d);
    const int ct = turn_class(from, to);
    if (cd == 0) return false;
    if (cd != ct) return cd < ct || ct == 0;  // `to` == `from` is a full turn
    if (cd == 2) return false;
    const __int128 cross = static_cast<__int128>(d.x) * to.y - static_cast<__int128>(d.y) * to.x;
    return cross > 0;
}

// Whether a ray arriving at vertex v from the east lands in the material its
// ring bounds there: the wedge left of the ring's edges into and out of v,
// counter-clockwise from the outgoing edge to the incoming one reversed (the
// hull runs counter-clockwise and the holes clockwise, so the material is left
// of every edge). Decides which of several rings touching at one point a cut
// joins.
bool material_faces_east(const PolygonRings& rings, uint32_t v) {
    const Point64& at = rings.point(v);
    const Point64& before = rings.point(rings.prev(v));
    const Point64& after = rings.point(rings.next(v));
    const Point64 out{after.x - at.x, after.y - at.y};
    const Point64 back{before.x - at.x, before.y - at.y};
    return strictly_between_ccw(out, Point64{1, 0}, back);
}

// Where a cut lands: at a vertex, or inside an edge (named by the vertex it
// leaves). Neither set: the ray meets nothing.
struct CutTarget {
    uint32_t vertex = kNoVertex;
    uint32_t edge = kNoVertex;
};

// THE NEAREST BOUNDARY ON EACH HOLE'S LEFTWARD RAY, for all holes in one
// sweep. `sources[i]` is a hole's leftmost vertex; the ray runs left from it
// along its row. Targets are the rings 0 .. target_rings - 1, and of those only
// rings stitched before the source's own (a lower ring index): the hull and
// the holes left of it -- what the contour holds when the stitch reaches that
// hole.
//
// Two candidates per ray, the nearer kept (a vertex on the ray where both are
// at the same spot): the last target vertex in the ray's row at or left of the
// source (a binary search in the vertices sorted by row), and the last edge
// crossing the row strictly between its ends at or left of the source (the
// sweep's ordered set, upper_bound). An edge that merely touches the row at an
// end is met at that end, a vertex, so the set holds an edge only strictly
// inside its y range: at each y the edges ending there leave, the rays in that
// row are answered, then the edges starting there enter.
//
// Work: O((V + H) log V) for V target vertices and H rays. Memory: 4 B per
// target vertex (row-sorted index), 8 B per edge (two event lists), 8 B per
// edge for its place in the set plus one set node while it crosses the line.
std::vector<CutTarget> nearest_on_leftward_rays(const PolygonRings& rings, uint32_t target_rings,
                                                const std::vector<uint32_t>& sources) {
    const uint32_t targets = rings.first_of(target_rings);
    std::vector<uint32_t> by_row(targets);
    std::iota(by_row.begin(), by_row.end(), 0u);
    auto row_less = [&](const Point64& p, const Point64& q) {
        return p.y != q.y ? p.y < q.y : p.x < q.x;
    };
    std::sort(by_row.begin(), by_row.end(), [&](uint32_t a, uint32_t b) {
        const Point64& pa = rings.point(a);
        const Point64& pb = rings.point(b);
        return row_less(pa, pb) || (pa == pb && a < b);
    });
    std::vector<uint32_t> entering;
    for (uint32_t e = 0; e < targets; ++e) {
        if (rings.point(e).y != rings.point(rings.next(e)).y) entering.push_back(e);
    }
    std::vector<uint32_t> leaving = entering;
    std::sort(entering.begin(), entering.end(), [&](uint32_t a, uint32_t b) {
        return lower_end(rings, a).y < lower_end(rings, b).y;
    });
    std::sort(leaving.begin(), leaving.end(), [&](uint32_t a, uint32_t b) {
        return upper_end(rings, a).y < upper_end(rings, b).y;
    });
    std::vector<uint32_t> rays(sources.size());
    std::iota(rays.begin(), rays.end(), 0u);
    std::sort(rays.begin(), rays.end(), [&](uint32_t a, uint32_t b) {
        return rings.point(sources[a]).y < rings.point(sources[b]).y;
    });

    using Crossing = std::set<uint32_t, CrossingOrder>;
    Crossing crossing(CrossingOrder{&rings});
    std::vector<Crossing::iterator> place(targets, crossing.end());
    std::vector<CutTarget> found(sources.size());

    // The answer for one ray.
    auto answer = [&](uint32_t ray) {
        const uint32_t source = sources[ray];
        const Point64& from = rings.point(source);
        const uint32_t own = rings.ring_of(source);
        CutTarget hit;
        // The vertex candidate: the run of target vertices at the last spot
        // at or left of the source in its row, of rings before the source's.
        auto it = std::upper_bound(by_row.begin(), by_row.end(), from, [&](const Point64& p, uint32_t v) {
            return row_less(p, rings.point(v));
        });
        uint32_t vertex = kNoVertex;
        while (it != by_row.begin()) {
            --it;
            const Point64& p = rings.point(*it);
            if (p.y != from.y) break;
            if (rings.ring_of(*it) >= own) continue;
            // Several rings touching at this spot: the one whose material the
            // ray arrives in, else the first.
            vertex = *it;
            for (auto run = it; rings.point(*run) == p; --run) {
                if (rings.ring_of(*run) < own && material_faces_east(rings, *run)) {
                    vertex = *run;
                    break;
                }
                if (run == by_row.begin()) break;
            }
            break;
        }
        // The edge candidate.
        uint32_t edge = kNoVertex;
        for (auto at = crossing.upper_bound(from); at != crossing.begin();) {
            --at;
            if (rings.ring_of(*at) < own) {
                edge = *at;
                break;
            }
        }
        if (vertex != kNoVertex &&
            (edge == kNoVertex ||
             side_of(lower_end(rings, edge), upper_end(rings, edge), rings.point(vertex)) <= 0)) {
            hit.vertex = vertex;  // at or right of the edge: nearer, or the same spot
        } else if (edge != kNoVertex) {
            hit.edge = edge;
        }
        found[ray] = hit;
    };

    size_t next_in = 0, next_out = 0, next_ray = 0;
    while (next_ray < rays.size()) {
        int64_t y = rings.point(sources[rays[next_ray]]).y;
        if (next_in < entering.size()) y = std::min(y, lower_end(rings, entering[next_in]).y);
        if (next_out < leaving.size()) y = std::min(y, upper_end(rings, leaving[next_out]).y);
        while (next_out < leaving.size() && upper_end(rings, leaving[next_out]).y == y) {
            const uint32_t e = leaving[next_out++];
            if (place[e] != crossing.end()) {
                crossing.erase(place[e]);
                place[e] = crossing.end();
            }
        }
        while (next_ray < rays.size() && rings.point(sources[rays[next_ray]]).y == y) {
            answer(rays[next_ray++]);
        }
        while (next_in < entering.size() && lower_end(rings, entering[next_in]).y == y) {
            const uint32_t e = entering[next_in++];
            place[e] = crossing.insert(e).first;
        }
    }
    return found;
}

// The leftmost vertex of each ring 1.., as indices over all rings.
std::vector<uint32_t> hole_sources(const PolygonRings& rings,
                                   const std::vector<const Path64*>& holes) {
    std::vector<uint32_t> sources(holes.size());
    for (size_t h = 0; h < holes.size(); ++h) {
        sources[h] = rings.first_of(static_cast<uint32_t>(h + 1)) +
                     static_cast<uint32_t>(leftmost_vertex(*holes[h]));
    }
    return sources;
}

// THE POLYGON'S POINTS IN BUCKETS, for the question a direct cut asks
// (direct_route_is_clear): which points lie in a small box. Built on the
// first such question only, from every ring vertex; the turn points the
// sweep adds are added as they are made. About four points a bucket; 16 B a
// point plus 24 B a bucket.
class PointBuckets {
public:
    explicit PointBuckets(const PolygonRings& rings) {
        const uint32_t n = rings.vertex_count();
        int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = x0;
        int64_t x1 = std::numeric_limits<int64_t>::min(), y1 = x1;
        for (uint32_t v = 0; v < n; ++v) {
            const Point64& p = rings.point(v);
            x0 = std::min(x0, p.x); x1 = std::max(x1, p.x);
            y0 = std::min(y0, p.y); y1 = std::max(y1, p.y);
        }
        x0_ = x0;
        y0_ = y0;
        const double cells = std::max(1.0, n / 4.0);
        const double w = static_cast<double>(x1 - x0) + 1.0, h = static_cast<double>(y1 - y0) + 1.0;
        nx_ = static_cast<int64_t>(std::clamp(std::sqrt(cells * w / h), 1.0, 65536.0));
        ny_ = static_cast<int64_t>(std::clamp(cells / static_cast<double>(nx_), 1.0, 65536.0));
        sx_ = (x1 - x0) / nx_ + 1;
        sy_ = (y1 - y0) / ny_ + 1;
        cells_.resize(static_cast<size_t>(nx_ * ny_));
        for (uint32_t v = 0; v < n; ++v) add(rings.point(v), v);
    }

    // `id`: the ring vertex, or kNoVertex for a point that is no ring vertex.
    void add(const Point64& p, uint32_t id) {
        cells_[static_cast<size_t>(cell(p.y - y0_, sy_, ny_) * nx_ + cell(p.x - x0_, sx_, nx_))].push_back({p, id});
    }

    // Whether `blocks(point, id)` holds for some point in the closed box.
    template <class Blocks>
    bool any_in(int64_t xa, int64_t xb, int64_t ya, int64_t yb, Blocks&& blocks) const {
        const int64_t cx0 = cell(xa - x0_, sx_, nx_), cx1 = cell(xb - x0_, sx_, nx_);
        const int64_t cy0 = cell(ya - y0_, sy_, ny_), cy1 = cell(yb - y0_, sy_, ny_);
        for (int64_t cy = cy0; cy <= cy1; ++cy) {
            for (int64_t cx = cx0; cx <= cx1; ++cx) {
                for (const Entry& e : cells_[static_cast<size_t>(cy * nx_ + cx)]) {
                    if (e.p.x < xa || e.p.x > xb || e.p.y < ya || e.p.y > yb) continue;
                    if (blocks(e.p, e.id)) return true;
                }
            }
        }
        return false;
    }

private:
    struct Entry {
        Point64 p;
        uint32_t id;
    };
    static int64_t cell(int64_t offset, int64_t size, int64_t count) {
        return std::clamp<int64_t>(offset < 0 ? 0 : offset / size, 0, count - 1);
    }
    int64_t x0_ = 0, y0_ = 0, nx_ = 1, ny_ = 1, sx_ = 1, sy_ = 1;
    std::vector<std::vector<Entry>> cells_;
};

// Whether the cut from hole vertex m (id m_id) STRAIGHT to the end c (id
// c_id) of the edge c-d that m's leftward ray meets at a crossing between
// grid points crosses nothing. The closed triangle (m, crossing, c) is bounded
// by the ray (nothing nearer on it), by the edge, and by the cut. A ring edge
// that entered it through the cut would have to leave it through the ray or
// the edge, which it cannot, or end inside it; so would any earlier cut or
// turn whose ends are ring vertices or turn points -- the only points a
// contour holds when the sweep keeps it. So the cut is clear when no point
// other than m and c themselves lies in the closed triangle; a second point at
// m's or c's own place (two rings touching there) blocks too, as the order of
// the joins at that point would then matter. The caller rules out other cuts
// on the edge and other joins at c. Exact (side_of); work: the points in the
// triangle's box.
bool direct_route_is_clear(const PointBuckets& points, const Point64& m, uint32_t m_id,
                           const Point64& c, uint32_t c_id, const Point64& d, const RowCrossing& at,
                           int64_t row) {
    const int edge_side = side_of(c, d, m);
    const int cut_side = side_of(m, c, d);
    if (edge_side == 0 || cut_side == 0) return false;
    const int64_t xa = std::min(c.x, at.whole), xb = std::max(m.x, c.x);
    const int64_t ya = std::min(row, c.y), yb = std::max(row, c.y);
    return !points.any_in(xa, xb, ya, yb, [&](const Point64& p, uint32_t id) {
        if (id != kNoVertex && (id == m_id || id == c_id)) return false;
        const int e = side_of(c, d, p);
        const int k = side_of(m, c, p);
        return (e == 0 || e == edge_side) && (k == 0 || k == cut_side);
    });
}

}  // namespace

// THE JOINS, hole by hole in order of the leftmost vertex, on a linked
// contour. Node v < V is the ring vertex v (linked first along its own ring);
// nodes past V are the points a join adds: the cut's landing point inside an
// edge, and the second visits of the landing point and of the hole's leftmost
// vertex. A join at landing node A of hole K reads
//     A -> K -> (the hole once round) -> K' -> A' -> what followed A,
// which is the sequence the hole-by-hole stitch writes. An edge's piece
// between earlier landing points is found through `cuts` (by edge and row);
// the edge leaving a vertex that took a join now leaves from its second visit
// (`leaves_from`), and the edge into a joined hole's leftmost vertex now
// arrives at K' (`arrives_at`).
bool keyhole_contour(const Path64& hull, const std::vector<const Path64*>& holes,
                     Path64& contour, bool* rounded, std::vector<Path64>* deferred) {
    if (rounded != nullptr) *rounded = false;
    if (deferred != nullptr) deferred->clear();
    // The holes left unjoined where their cut would round (`deferred`), by
    // their place in the sweep's order.
    std::vector<uint32_t> unjoined;
    std::vector<uint32_t> order(holes.size());
    std::iota(order.begin(), order.end(), 0u);
    std::vector<Point64> key(holes.size());
    for (size_t h = 0; h < holes.size(); ++h) key[h] = (*holes[h])[leftmost_vertex(*holes[h])];
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return key[a].x < key[b].x || (key[a].x == key[b].x && key[a].y < key[b].y);
    });
    std::vector<const Path64*> in_order(holes.size());
    for (size_t h = 0; h < holes.size(); ++h) in_order[h] = holes[order[h]];
    std::vector<Point64>().swap(key);

    const PolygonRings rings(hull, in_order);
    const std::vector<uint32_t> sources = hole_sources(rings, in_order);
    const std::vector<CutTarget> targets = nearest_on_leftward_rays(rings, rings.ring_count(), sources);

    const uint32_t ring_vertices = rings.vertex_count();
    std::vector<uint32_t> next(ring_vertices);
    for (uint32_t v = 0; v < ring_vertices; ++v) next[v] = rings.next(v);
    next.reserve(ring_vertices + 4 * holes.size());
    std::vector<Point64> added;
    added.reserve(4 * holes.size());
    auto add_node = [&](Point64 p) {
        added.push_back(p);
        next.push_back(kNoVertex);
        return static_cast<uint32_t>(next.size() - 1);
    };
    auto point_of = [&](uint32_t node) -> Point64 {
        return node < ring_vertices ? rings.point(node) : added[node - ring_vertices];
    };
    std::unordered_map<uint32_t, uint32_t> leaves_from;
    std::unordered_map<uint32_t, uint32_t> arrives_at;
    auto start_of_edge = [&](uint32_t v) {
        const auto it = leaves_from.find(v);
        return it == leaves_from.end() ? v : it->second;
    };
    auto end_of_edge = [&](uint32_t v) {
        const auto it = arrives_at.find(v);
        return it == arrives_at.end() ? v : it->second;
    };
    // (edge, row) -> (landing node, its second visit)
    std::map<std::pair<uint32_t, int64_t>, std::pair<uint32_t, uint32_t>> cuts;

    // What a cut may turn to (corner_route_is_clear): an edge that no other
    // cut lands on, at an end that no other join uses -- no cut lands on it
    // as a vertex, it is no hole's leftmost vertex, and no earlier turn took
    // it. Each of those joins at the same point would need its place in the
    // turn order there. 8 B per sloped target edge, 4 B per such vertex.
    std::unordered_map<uint32_t, uint32_t> cuts_on_edge;
    std::unordered_set<uint32_t> joined_vertex(sources.begin(), sources.end());
    for (const CutTarget& t : targets) {
        if (t.edge != kNoVertex) ++cuts_on_edge[t.edge];
        if (t.vertex != kNoVertex) joined_vertex.insert(t.vertex);
    }
    // The points a direct cut is checked against (direct_route_is_clear):
    // built on the first one asked, with the turn points made before it.
    std::unique_ptr<PointBuckets> points;
    std::vector<Point64> turn_points;

    for (size_t h = 0; h < sources.size(); ++h) {
        const uint32_t hole_start = sources[h];
        const int64_t row = rings.point(hole_start).y;
        const CutTarget& target = targets[h];
        uint32_t landing = kNoVertex;
        std::pair<uint32_t, uint32_t>* cut = nullptr;
        if (target.vertex != kNoVertex) {
            landing = target.vertex;
        } else if (target.edge != kNoVertex) {
            const uint32_t e = target.edge;
            const uint32_t e_end = rings.next(e);
            const RowCrossing at = row_crossing(rings.point(e), rings.point(e_end), row);
            if (at.remainder != 0 && cuts_on_edge[e] == 1) {
                // THE TURN TO A CORNER, nearer end first: the cut runs from
                // the hole to the first grid point right of the crossing and
                // on to the corner, both ways, and the edge stays whole.
                const Point64& a = rings.point(e);
                const Point64& b = rings.point(e_end);
                const int64_t turn_x = at.whole + 1;
                const bool start_nearer = std::llabs(a.y - row) <= std::llabs(b.y - row);
                const uint32_t ends[2] = {start_nearer ? e : e_end, start_nearer ? e_end : e};
                uint32_t corner = kNoVertex;
                for (const uint32_t end : ends) {
                    if (joined_vertex.count(end) == 0 &&
                        corner_route_is_clear(a, b, rings.point(end), turn_x, row)) {
                        corner = end;
                        break;
                    }
                }
                const uint32_t piece_start = start_of_edge(e);
                const uint32_t piece_end = end_of_edge(e_end);
                const uint32_t before_hole = rings.prev(hole_start);
                if (corner != kNoVertex && turn_x <= rings.point(hole_start).x &&
                    next[piece_start] == piece_end && next[before_hole] == hole_start) {
                    // At the edge's end the turn follows the edge's arrival;
                    // at its start it comes just before the edge leaves,
                    // which then leaves from the corner's second visit.
                    const uint32_t anchor = corner == e_end ? piece_end : piece_start;
                    const uint32_t after_anchor = next[anchor];
                    uint32_t into_hole = hole_start;
                    const uint32_t hole_again = add_node(rings.point(hole_start));
                    uint32_t out_of_hole = hole_again;
                    if (turn_x != rings.point(hole_start).x) {
                        into_hole = add_node(Point64(turn_x, row));
                        next[into_hole] = hole_start;
                        out_of_hole = add_node(Point64(turn_x, row));
                        next[hole_again] = out_of_hole;
                        turn_points.emplace_back(turn_x, row);
                        if (points) points->add(Point64(turn_x, row), kNoVertex);
                    }
                    const uint32_t corner_again = add_node(rings.point(corner));
                    next[anchor] = into_hole;
                    next[before_hole] = hole_again;
                    next[out_of_hole] = corner_again;
                    next[corner_again] = after_anchor;
                    arrives_at.emplace(hole_start, hole_again);
                    // The edge leaving the corner now leaves its second visit.
                    if (corner == e) {
                        leaves_from.insert_or_assign(e, corner_again);
                    } else {
                        leaves_from.emplace(e_end, corner_again);
                    }
                    joined_vertex.insert(corner);
                    continue;
                }
                // NO TURN: THE CUT STRAIGHT TO A CORNER, nearer end first,
                // where the triangle it closes with the ray and the edge is
                // empty (direct_route_is_clear). Both ways along the cut; the
                // edge stays whole and nothing is rounded.
                if (next[piece_start] == piece_end && next[before_hole] == hole_start) {
                    if (!points) {
                        points = std::make_unique<PointBuckets>(rings);
                        for (const Point64& p : turn_points) points->add(p, kNoVertex);
                    }
                    corner = kNoVertex;
                    for (const uint32_t end : ends) {
                        const uint32_t other = end == e ? e_end : e;
                        if (joined_vertex.count(end) == 0 &&
                            direct_route_is_clear(*points, rings.point(hole_start), hole_start, rings.point(end),
                                                  end, rings.point(other), at, row)) {
                            corner = end;
                            break;
                        }
                    }
                    if (corner != kNoVertex) {
                        const uint32_t anchor = corner == e_end ? piece_end : piece_start;
                        const uint32_t after_anchor = next[anchor];
                        const uint32_t hole_again = add_node(rings.point(hole_start));
                        const uint32_t corner_again = add_node(rings.point(corner));
                        next[anchor] = hole_start;
                        next[before_hole] = hole_again;
                        next[hole_again] = corner_again;
                        next[corner_again] = after_anchor;
                        arrives_at.emplace(hole_start, hole_again);
                        if (corner == e) {
                            leaves_from.insert_or_assign(e, corner_again);
                        } else {
                            leaves_from.emplace(e_end, corner_again);
                        }
                        joined_vertex.insert(corner);
                        continue;
                    }
                }
            }
            if (at.remainder != 0 && deferred != nullptr) {
                // NO EXACT CUT FOR THIS HOLE HERE: left unjoined, for the
                // caller to join by a cut ending on a vertex. Its ring stays
                // closed on itself; holes whose rays meet it later join it.
                unjoined.push_back(static_cast<uint32_t>(h));
                continue;
            }
            const auto same = cuts.find({e, row});
            if (same != cuts.end()) {
                landing = same->second.first;
                cut = &same->second;
            } else {
                // The piece of e holding this row: between the landing points
                // just before and just after it along e (or e's own ends).
                const bool rising = rings.point(e_end).y > rings.point(e).y;
                const auto above = cuts.upper_bound({e, row});
                const bool has_above = above != cuts.end() && above->first.first == e;
                const bool has_below = above != cuts.begin() && std::prev(above)->first.first == e;
                const auto below = has_below ? std::prev(above) : cuts.end();
                const uint32_t piece_start =
                    rising ? (has_below ? below->second.second : start_of_edge(e))
                           : (has_above ? above->second.second : start_of_edge(e));
                const uint32_t piece_end =
                    rising ? (has_above ? above->second.first : end_of_edge(e_end))
                           : (has_below ? below->second.first : end_of_edge(e_end));
                if (next[piece_start] != piece_end) return false;
                // The crossing on e itself, exact and rounded once
                // (bridge/row_crossing.hpp) -- not on the piece, whose ends
                // may be earlier landings already rounded. The piece only
                // says where in the contour the landing is linked.
                // A turned cut (above) is exact and does not count as rounded.
                if (rounded != nullptr && at.remainder != 0) *rounded = true;
                landing = add_node(Point64(nearest_grid_x(at), row));
                next[landing] = piece_end;
                next[piece_start] = landing;
                cut = &cuts.emplace(std::make_pair(e, row), std::make_pair(landing, kNoVertex)).first->second;
            }
        } else {
            throw std::runtime_error(
                "bridge: a hole has no contour edge to its left -- the hole is "
                "not inside its hull");
        }
        const uint32_t before_hole = rings.prev(hole_start);
        if (next[before_hole] != hole_start) return false;
        const uint32_t hole_again = add_node(rings.point(hole_start));
        const uint32_t landing_again = add_node(point_of(landing));
        const uint32_t after_landing = next[landing];
        next[landing] = hole_start;
        next[before_hole] = hole_again;
        next[hole_again] = landing_again;
        next[landing_again] = after_landing;
        arrives_at.emplace(hole_start, hole_again);
        if (cut != nullptr) {
            if (cut->second == kNoVertex) cut->second = landing_again;
        } else if (landing < ring_vertices) {
            leaves_from.emplace(landing, landing_again);  // the first join's second visit leads on
        }
    }

    // The contour from the hull's first vertex, then each unjoined hole's
    // cycle from its leftmost vertex; together they must reach every node
    // exactly once.
    std::vector<uint8_t> reached(next.size(), 0);
    size_t total = 0;
    auto walk = [&](uint32_t start, Path64& ring) {
        ring.clear();
        uint32_t node = start;
        do {
            if (node >= next.size() || reached[node]) return false;  // the links do not close
            reached[node] = 1;
            ++total;
            // The two nodes of a zero-length cut are one contour vertex.
            const Point64 point = point_of(node);
            if (ring.empty() || ring.back() != point) ring.push_back(point);
            node = next[node];
        } while (node != start);
        if (ring.size() > 1 && ring.back() == ring.front()) ring.pop_back();
        return true;
    };
    if (!walk(0, contour)) return false;
    if (deferred != nullptr) {
        deferred->resize(unjoined.size());
        for (size_t k = 0; k < unjoined.size(); ++k) {
            if (!walk(sources[unjoined[k]], (*deferred)[k])) return false;
        }
    }
    if (total != next.size()) return false;  // a node no walk reached
    return true;
}

bool every_hole_sees_hull(const Path64& hull, const std::vector<const Path64*>& holes) {
    const PolygonRings rings(hull, holes);
    const std::vector<uint32_t> sources = hole_sources(rings, holes);
    for (const CutTarget& t : nearest_on_leftward_rays(rings, 1, sources)) {
        if (t.vertex == kNoVertex && t.edge == kNoVertex) return false;
    }
    return true;
}

}  // namespace davinci::bridge
