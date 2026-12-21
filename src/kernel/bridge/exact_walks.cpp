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

#include "bridge/exact_detail.hpp"

namespace davinci::bridge {

using namespace exact_detail;

namespace exact_detail {

// THE B PATHS ONE `and` / `not` TASK READS, appended to `clip`: every path
// of each B item, except that a B polygon with indexed holes gives its hull
// and only the holes whose box meets the box of the task's A items.
//
// WHY. A chip-sized B polygon whose holes are every region cut out of it --
// the IHP deck's pwell, the chip less every nwell -- is in every per-A-polygon
// task (tasks_of), and each task handed Clipper2 all its holes: work
// O(A polygons x B holes). Basilisk's `pactiv & pwell` ran for more than an
// hour on 12 threads; a synthetic twin of 220,000 pactiv polygons against one
// pwell of 137,262 vertices took 145 s, and 5.2 s at a quarter of each.
//
// EXACT: every point of the task's A items lies in their box, and a hole whose
// box does not meet that box shares no point with any of them, so leaving the
// hole out changes B only where no A item is -- and `a & B`, `a - B` read B
// only inside `a`. The hull and the kept holes keep their order (B's path
// order). The answer is the same REGION; with sloped edges the rounding of a
// crossing may move by up to 1 dbu, because the call no longer sees the far
// vertices, each of which could round a sloped edge at its own scanline
// (measured: three slivers of 15 and 48 dbu^2 on a sloped scene, each closer
// to KLayout 0.30.9's answer than before).
// Not for `or` / `xor`, whose answer holds B itself.
// Work: one grid query per indexed B item per task instead of a copy of all
// its holes.
void b_paths_near(const Inputs& in, const Task& t, Paths64& clip) {
    const bool restrict = in.holes != nullptr && (in.op == ExactOp::And || in.op == ExactOp::Not) &&
                          !t.a.empty();
    GridBox near{0, 0, 0, 0};
    if (restrict) {
        const Box& first = in.items[static_cast<size_t>(t.a[0])].box;
        near = GridBox{first.x0, first.y0, first.x1, first.y1};
        for (int32_t k : t.a) {
            const Box& b = in.items[static_cast<size_t>(k)].box;
            near = GridBox{std::min(near.x0, b.x0), std::min(near.y0, b.y0),
                           std::max(near.x1, b.x1), std::max(near.y1, b.y1)};
        }
    }
    std::vector<uint32_t> kept;
    for (int32_t k : t.b) {
        const Item& it = in.items[static_cast<size_t>(k)];
        const BoxGrid* holes = restrict ? in.holes->of(static_cast<size_t>(k)) : nullptr;
        if (holes == nullptr) {
            for (int32_t p : it.paths) clip.push_back(path_of(in, it, p));
            continue;
        }
        clip.push_back(path_of(in, it, it.paths[0]));
        kept.clear();
        holes->for_each_meeting(near, [&](uint32_t h) {
            kept.push_back(h);
            return true;
        });
        std::sort(kept.begin(), kept.end());
        for (uint32_t h : kept) clip.push_back(path_of(in, it, it.paths[h + 1]));
    }
}

namespace {

// Whether every point of a path lies on one line (exact, 128-bit cross
// products): such a loop winds 0 around every point off that line.
bool all_on_one_line(const Path64& path) {
    size_t far = 1;
    while (far < path.size() && path[far] == path[0]) ++far;
    if (far >= path.size()) return true;
    const Point64& a = path[0];
    const Point64& b = path[far];
    for (size_t k = far + 1; k < path.size(); ++k) {
        // widened before subtracting, so no difference can overflow int64
        const __int128 cross = (static_cast<__int128>(b.x) - a.x) * (static_cast<__int128>(path[k].y) - a.y) -
                               (static_cast<__int128>(b.y) - a.y) * (static_cast<__int128>(path[k].x) - a.x);
        if (cross != 0) return false;
    }
    return true;
}

}  // namespace

// THE LOOPS OF A RING THAT VISITS A VERTEX MORE THAN ONCE, appended to
// `out`; false, nothing appended, when the ring has fewer than
// kSplitRingVertices vertices or visits every vertex once.
//
// WHY. A polygon with holes stored as one ring (each hole joined to the
// outline by a cut running out and back between two vertices it visits
// twice -- the form a GDS writer gives a polygon with holes) reaches the
// union with every cut as two coincident edges running opposite ways.
// Clipper2 2.0.1 joins the output it builds along such edges one join at a
// time, and each horizontal join tests which output polygon contains which
// by walking whole polygons (ProcessHorzJoins -> Path2ContainsPath1, every
// sample of a profiled 39 s union), so a ring with thousands of cuts along
// its rows took time growing faster than the square of its vertices (one
// plane of 60 x 60 holes, 28,924 vertices: 39 s turned by 180 degrees,
// 0.03 s turned by 90 degrees, where the cuts run along columns). Split at
// the vertices it revisits, the ring is its outline and its holes, wound
// as the ring ran them, and every cut is a loop of no area, dropped: the
// union never sees a cut.
//
// EXACT. Walking the ring, a vertex seen before closes the loop walked
// since its first visit; the walk then goes on from that vertex. A closed
// walk cut at a point it passes twice is two closed walks whose winding
// numbers add up to the ring's around every point, so the NonZero union of
// the loops is the union of the ring. A loop is dropped only when all its
// points lie on one line (it winds 0 everywhere off that line); a loop of
// zero signed area that crosses itself (equal lobes wound opposite ways)
// is kept. Cost: one sort of the ring's points (16 B per vertex,
// transient), then one pass; the loops hold the ring's vertices once.
bool split_ring_at_revisited_vertices(const Path64& ring, Paths64& out) {
    if (ring.size() < kSplitRingVertices) return false;
    auto before = [](const Point64& u, const Point64& v) { return u.x != v.x ? u.x < v.x : u.y < v.y; };
    std::vector<Point64> repeated(ring.begin(), ring.end());
    std::sort(repeated.begin(), repeated.end(), before);
    size_t kept = 0;
    for (size_t k = 1; k < repeated.size(); ++k) {
        if (repeated[k] == repeated[k - 1] && (kept == 0 || repeated[kept - 1] != repeated[k])) {
            repeated[kept++] = repeated[k];
        }
    }
    if (kept == 0) return false;
    repeated.resize(kept);
    repeated.shrink_to_fit();
    // which repeated point a vertex is, or -1
    auto repeated_index = [&](const Point64& p) -> int64_t {
        const auto at = std::lower_bound(repeated.begin(), repeated.end(), p, before);
        return at != repeated.end() && *at == p ? at - repeated.begin() : -1;
    };
    auto emit = [&](Path64&& loop) {
        if (loop.size() >= 3 && !all_on_one_line(loop)) out.push_back(std::move(loop));
    };
    Path64 walk;                         // the vertices walked and not yet closed into a loop
    std::vector<int64_t> walk_repeated;  // per vertex of `walk`: its repeated index, or -1
    std::vector<int64_t> open_at(repeated.size(), -1);  // per repeated point: its place in `walk`, or -1
    walk.reserve(ring.size());
    walk_repeated.reserve(ring.size());
    for (const Point64& v : ring) {
        const int64_t r = repeated_index(v);
        if (r >= 0 && open_at[static_cast<size_t>(r)] >= 0) {
            const auto from = static_cast<size_t>(open_at[static_cast<size_t>(r)]);
            Path64 loop(walk.begin() + static_cast<std::ptrdiff_t>(from), walk.end());
            for (size_t k = from + 1; k < walk.size(); ++k) {
                if (walk_repeated[k] >= 0) open_at[static_cast<size_t>(walk_repeated[k])] = -1;
            }
            walk.resize(from + 1);
            walk_repeated.resize(from + 1);
            emit(std::move(loop));
            continue;
        }
        if (r >= 0) open_at[static_cast<size_t>(r)] = static_cast<int64_t>(walk.size());
        walk.push_back(v);
        walk_repeated.push_back(r);
    }
    emit(std::move(walk));
    return true;
}

namespace {

// Which of two directions `a`, `b` comes first turning counter-clockwise
// from the direction `from`; a direction equal to `from` itself (a turn of
// zero, i.e. straight back where the walk came from) comes last. Exact on
// int64 deltas: the cross products are taken in 128 bits.
bool turns_first(const Point64& from, const Point64& a, const Point64& b) {
    auto cross = [](const Point64& u, const Point64& v) {
        return static_cast<__int128>(u.x) * v.y - static_cast<__int128>(u.y) * v.x;
    };
    auto dot = [](const Point64& u, const Point64& v) {
        return static_cast<__int128>(u.x) * v.x + static_cast<__int128>(u.y) * v.y;
    };
    // 0: strictly inside the first half turn; 1: the second half turn;
    // 2: no turn at all.
    auto half = [&](const Point64& v) {
        const __int128 c = cross(from, v);
        if (c > 0) return 0;
        if (c < 0) return 1;
        return dot(from, v) > 0 ? 2 : 1;
    };
    const int ha = half(a);
    const int hb = half(b);
    if (ha != hb) return ha < hb;
    return cross(a, b) > 0;
}
void drop_shared_vertices_passed_straight(Path64& loop, const std::vector<Point64>& shared);

}  // namespace

// THE BOUNDARY WALKED SO THAT MATERIAL TOUCHING AT A POINT IS JOINED.
//
// Input: merged paths -- outers counter-clockwise, holes clockwise, so the
// material lies left of every edge -- in which some vertex is visited more
// than once. Around such a vertex the edges alternate in and out, and the
// wedges between them alternate material and empty. Leaving the vertex by
// the first outgoing edge counter-clockwise from the way the walk came in
// (its sharpest right turn) bounds ONE empty wedge between the two edges
// and carries the walk across the material on its other side. So the walk
// never separates two pieces of material that meet at a point, and an
// empty region they enclose comes back as a loop of its own running
// clockwise: a hole. Four bars kissing at their corners come back as a
// hull and a hole (the stitched ring alone hid the hole, G8); a hole
// touching its own hull at a point stays a hole, because the empty wedges
// there are the outside and the hole, each bounded by its own path's two
// edges.
//
// ONLY A SHARED VERTEX OFFERS A CHOICE. `shared` lists, sorted by (x, y),
// every point the paths visit more than once (split_edges_at_vertices
// finds them). A point visited once has one edge leaving it, the next edge
// of its own path, so there the walk simply goes on along the path; only
// the edges leaving a shared point are listed and turned between. The
// edges are taken in path order and claimed in that order, so the loops
// are those of the same rule applied with every vertex searched (as
// walk_edge_loops does for the strip merge's glue), without sorting the
// edges: a giant answer touching itself at a few points costs a pass over
// its edges, not a sort of them.
//
// Output: the loops, each a simple ring or one that touches itself at a
// joining point, without a shared point that a loop passes straight through
// (drop_shared_vertices_passed_straight); loops of no area are dropped;
// `paths` itself where some
// edge ends with no edge left to continue into (an open chain, not the
// closed merged boundary this expects). Work: O(E log S) for E edges and S
// shared points (each edge's end looked up among them), plus the turns at
// the shared points; memory about 50 B an edge besides the loops, as the
// sorted walk took.
Paths64 walk_joined_boundary(const Paths64& paths, const std::vector<Point64>& shared) {
    auto before = [](const Point64& u, const Point64& v) { return u.x != v.x ? u.x < v.x : u.y < v.y; };
    // The index of `v` among the shared points, or -1.
    auto shared_at = [&](const Point64& v) -> int64_t {
        const auto it = std::lower_bound(shared.begin(), shared.end(), v, before);
        return it != shared.end() && *it == v ? it - shared.begin() : -1;
    };
    std::vector<DirectedEdge> edges;
    std::vector<size_t> along;  // per edge, the next edge of its own path
    for (const auto& p : paths) {
        const size_t first = edges.size();
        for (size_t k = 0; k < p.size(); ++k) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % p.size()];
            if (a != b) edges.push_back({a, b});
        }
        const size_t count = edges.size() - first;
        for (size_t j = 0; j < count; ++j) along.push_back(first + (j + 1) % count);
    }
    const size_t n = edges.size();
    // The edges leaving each shared point, in edge order.
    std::vector<int64_t> leaves_at(n);
    std::vector<size_t> leave_start(shared.size() + 1, 0);
    for (size_t e = 0; e < n; ++e) {
        leaves_at[e] = shared_at(edges[e].from);
        if (leaves_at[e] >= 0) ++leave_start[static_cast<size_t>(leaves_at[e]) + 1];
    }
    for (size_t s = 0; s < shared.size(); ++s) leave_start[s + 1] += leave_start[s];
    std::vector<size_t> leaving(leave_start.back());
    {
        std::vector<size_t> cursor(leave_start.begin(), leave_start.end() - 1);
        for (size_t e = 0; e < n; ++e) {
            if (leaves_at[e] >= 0) leaving[cursor[static_cast<size_t>(leaves_at[e])]++] = e;
        }
    }
    std::vector<int64_t>().swap(leaves_at);
    // The edge each edge continues into: along its path, or at a shared
    // point the first unclaimed edge leaving it counter-clockwise from the
    // edge's way back.
    std::vector<size_t> next(n, n);
    std::vector<uint8_t> claimed(n, 0);
    for (size_t e = 0; e < n; ++e) {
        const Point64& v = edges[e].to;
        const int64_t s = shared_at(v);
        if (s < 0) {
            next[e] = along[e];
            claimed[along[e]] = 1;
            continue;
        }
        const Point64 back{edges[e].from.x - v.x, edges[e].from.y - v.y};
        size_t best = n;
        for (size_t k = leave_start[static_cast<size_t>(s)]; k < leave_start[static_cast<size_t>(s) + 1]; ++k) {
            const size_t candidate = leaving[k];
            if (claimed[candidate]) continue;
            if (best == n) {
                best = candidate;
                continue;
            }
            const Point64 dir{edges[candidate].to.x - v.x, edges[candidate].to.y - v.y};
            const Point64 best_dir{edges[best].to.x - v.x, edges[best].to.y - v.y};
            if (turns_first(back, dir, best_dir)) best = candidate;
        }
        if (best == n) return paths;
        next[e] = best;
        claimed[best] = 1;
    }
    Paths64 loops;
    std::vector<uint8_t> walked(n, 0);
    for (size_t start = 0; start < n; ++start) {
        if (walked[start]) continue;
        Path64 loop;
        for (size_t e = start; !walked[e]; e = next[e]) {
            walked[e] = 1;
            loop.push_back(edges[e].from);
        }
        drop_shared_vertices_passed_straight(loop, shared);
        if (loop.size() >= 3 && Clipper2Lib::Area(loop) != 0) loops.push_back(std::move(loop));
    }
    return loops;
}

namespace {

// A walked loop's vertices that are shared points and that the loop passes
// straight through (its edges before and after them run on in the same
// direction), dropped. The split pass inserts a vertex into every edge
// another ring's vertex lies on. Where the walk then keeps the two rings
// apart -- a hole whose corner touches its hull's edge stays a hole -- the
// inserted vertex is left in the middle of a straight edge of the hull: a
// vertex of no geometric meaning that a width or space check still reads
// as a corner, measured as zero-length edges KLayout 0.30.9's merge does not
// have (a 200 dbu box whose diamond hole's corner lies on its bottom edge:
// 4 width markers where KLayout has 2). The union drops collinear
// vertices itself, so only a shared point can be one, and only those are
// tested. The point set and the loops' count are unchanged. Work: one pass
// of cross products over the loop, a binary search of `shared` (sorted by
// (x, y)) per straight vertex, and a copy of the loop only if one is dropped.
void drop_shared_vertices_passed_straight(Path64& loop, const std::vector<Point64>& shared) {
    auto before = [](const Point64& u, const Point64& v) { return u.x != v.x ? u.x < v.x : u.y < v.y; };
    auto droppable = [&](const Point64& prev, const Point64& here, const Point64& next) {
        const __int128 ux = here.x - prev.x, uy = here.y - prev.y, vx = next.x - here.x, vy = next.y - here.y;
        return ux * vy - uy * vx == 0 && ux * vx + uy * vy > 0 &&
               std::binary_search(shared.begin(), shared.end(), here, before);
    };
    const size_t n = loop.size();
    if (n < 3) return;
    size_t k = 0;
    while (k < n && !droppable(loop[(k + n - 1) % n], loop[k], loop[(k + 1) % n])) ++k;
    if (k == n) return;
    // Dropping a vertex can leave its neighbour passed straight in turn (two
    // inserted vertices on one edge), so the pass repeats until none is left.
    bool changed = true;
    while (changed && loop.size() >= 3) {
        changed = false;
        Path64 kept;
        kept.reserve(loop.size());
        const size_t m = loop.size();
        for (size_t j = 0; j < m; ++j) {
            const Point64& prev = kept.empty() ? loop[(j + m - 1) % m] : kept.back();
            if (droppable(prev, loop[j], loop[(j + 1) % m])) {
                changed = true;
                continue;
            }
            kept.push_back(loop[j]);
        }
        loop.swap(kept);
    }
}

}  // namespace

// THE WALK of walk_joined_boundary over a bare list of directed edges (the
// strip merge's glue, which has no paths to follow), every vertex searched
// (each vertex with as many edges in as out): `loops` receives the loops, those
// of no area dropped. False, `loops` unspecified, when some edge ends where
// no unclaimed edge starts (an open chain). Work: O(E log E) for E edges
// (the sort by start vertex), plus the turns at shared vertices; memory
// about 17 B per edge besides the loops.
bool walk_edge_loops(const std::vector<DirectedEdge>& edges, Paths64& loops) {
    auto before = [](const Point64& u, const Point64& v) {
        return u.x != v.x ? u.x < v.x : u.y < v.y;
    };
    std::vector<size_t> by_start(edges.size());
    std::iota(by_start.begin(), by_start.end(), size_t{0});
    std::sort(by_start.begin(), by_start.end(),
              [&](size_t i, size_t j) { return before(edges[i].from, edges[j].from); });
    // The edge each edge continues into: the first unclaimed outgoing edge
    // of its end vertex, counter-clockwise from the edge's way back.
    std::vector<size_t> next(edges.size(), edges.size());
    std::vector<uint8_t> claimed(edges.size(), 0);
    for (size_t e = 0; e < edges.size(); ++e) {
        const Point64& v = edges[e].to;
        auto lo = std::lower_bound(by_start.begin(), by_start.end(), v,
                                   [&](size_t i, const Point64& q) { return before(edges[i].from, q); });
        const Point64 back{edges[e].from.x - v.x, edges[e].from.y - v.y};
        size_t best = edges.size();
        for (auto it = lo; it != by_start.end() && edges[*it].from == v; ++it) {
            if (claimed[*it]) continue;
            const Point64 dir{edges[*it].to.x - v.x, edges[*it].to.y - v.y};
            if (best == edges.size()) {
                best = *it;
                continue;
            }
            const Point64 best_dir{edges[best].to.x - v.x, edges[best].to.y - v.y};
            if (turns_first(back, dir, best_dir)) best = *it;
        }
        if (best == edges.size()) return false;
        next[e] = best;
        claimed[best] = 1;
    }
    loops.clear();
    std::vector<uint8_t> walked(edges.size(), 0);
    for (size_t start = 0; start < edges.size(); ++start) {
        if (walked[start]) continue;
        Path64 loop;
        for (size_t e = start; !walked[e]; e = next[e]) {
            walked[e] = 1;
            loop.push_back(edges[e].from);
        }
        if (loop.size() >= 3 && Clipper2Lib::Area(loop) != 0) loops.push_back(std::move(loop));
    }
    return true;
}

// THE CONTACTS OF AXIS-PARALLEL RINGS, FROM ONE SORT OF THEIR EDGES BY LINE.
// When every edge is horizontal or vertical and every vertex sits between
// one horizontal and one vertical edge (no collinear or spike vertex),
// each visit of a vertex brings it exactly one horizontal edge. Then:
//  - a vertex v lies strictly inside an edge e only where an edge
//    OVERLAPS e along its line: v's own edge along e's line starts at v,
//    inside e, so the two share a segment;
//  - v is visited twice exactly where two edges of its horizontal line
//    meet END TO END at v or overlap: its two horizontal edges leave it on
//    opposite sides (meeting at v) or on the same side (overlapping).
// So with the edges of each line sorted, a sweep that finds neither an
// overlap nor two edges meeting end to end proves that no vertex is
// visited twice and none lies inside an edge -- what the split pass and
// shared_vertices would have found -- in one sort, where those took
// their own sorts of the vertices. A union can leave two rings abutting
// along a segment (a 1-dbu overlap of two vertical sides is not joined);
// that is an overlap here, answered kAsk, and the caller's exact pass
// then splits it, as for any other answer. Exact; nothing is assumed of
// the union.
//
// kAsk also for a sloped edge, a collinear or spike vertex, or an edge of
// no length. Otherwise `shared` receives the vertices visited twice --
// where two horizontal edges meet end to end -- sorted by (x, y). Work:
// O(E log E) for E edges; memory 24 B an edge.
AxisContacts axis_parallel_contacts(const Paths64& paths, std::vector<Point64>& shared) {
    struct Span {
        int64_t line, lo, hi;  // the edge's line (y of a horizontal edge, x of a vertical one) and extent on it
    };
    // First whether the rings qualify, so a sloped answer leaves before anything is allocated.
    size_t vertices = 0;
    for (const auto& p : paths) {
        const size_t n = p.size();
        if (n % 2 != 0) return AxisContacts::kAsk;  // the two directions cannot alternate
        for (size_t k = 0; k < n; ++k) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % n];
            const Point64& c = p[(k + 2) % n];
            const bool horizontal = a.y == b.y && a.x != b.x;
            const bool vertical = a.x == b.x && a.y != b.y;
            if (!horizontal && !vertical) return AxisContacts::kAsk;
            // The next edge must turn: b sits between a horizontal and a vertical edge.
            if (horizontal ? (b.x != c.x || b.y == c.y) : (b.y != c.y || b.x == c.x)) return AxisContacts::kAsk;
        }
        vertices += n;
    }
    std::vector<Span> spans[2];  // [0] horizontal, [1] vertical
    spans[0].reserve(vertices / 2);
    spans[1].reserve(vertices / 2);
    for (const auto& p : paths) {
        const size_t n = p.size();
        for (size_t k = 0; k < n; ++k) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % n];
            if (a.y == b.y) {
                spans[0].push_back(Span{a.y, std::min(a.x, b.x), std::max(a.x, b.x)});
            } else {
                spans[1].push_back(Span{a.x, std::min(a.y, b.y), std::max(a.y, b.y)});
            }
        }
    }
    shared.clear();
    for (int vertical = 0; vertical < 2; ++vertical) {
        auto& line_spans = spans[vertical];
        std::sort(line_spans.begin(), line_spans.end(),
                  [](const Span& u, const Span& v) { return u.line != v.line ? u.line < v.line : u.lo < v.lo; });
        int64_t reach = 0;  // the furthest end of the spans so far on this line
        for (size_t k = 0; k < line_spans.size(); ++k) {
            const Span& s = line_spans[k];
            if (k > 0 && s.line == line_spans[k - 1].line) {
                if (s.lo < reach) return AxisContacts::kAsk;
                // Every shared vertex meets on its horizontal line, so the
                // vertical lines need not list them again.
                if (s.lo == reach && !vertical) shared.push_back(Point64{reach, s.line});
                reach = std::max(reach, s.hi);
            } else {
                reach = s.hi;
            }
        }
    }
    std::sort(shared.begin(), shared.end(), [](const Point64& u, const Point64& v) {
        return u.x != v.x ? u.x < v.x : u.y < v.y;
    });
    shared.erase(std::unique(shared.begin(), shared.end()), shared.end());
    return shared.empty() ? AxisContacts::kNone : AxisContacts::kSharedVertices;
}

namespace {

// The point at `at` along a run of `axis` that lies on line `line`.
inline Point64 point_on(int64_t line, int64_t at, RunAxis axis) {
    return axis == RunAxis::Row ? Point64(at, line) : Point64(line, at);
}

// One axis-parallel edge of an answer as the overlap test files it: its line
// (the y of a row, the x of a column), its extent along the line and which
// way it runs. 32 B.
struct AxisRun {
    int64_t line = 0;
    int64_t low = 0, high = 0;
    uint32_t edge = 0;        // index in the answer's edge list
    bool increasing = false;  // runs from low to high
};

// The lines of `runs` on which two runs overlap over a positive length,
// ascending; `runs` is left sorted by line and then by low. O(H log H) for H
// runs.
std::vector<int64_t> lines_traced_twice(std::vector<AxisRun>& runs) {
    std::sort(runs.begin(), runs.end(), [](const AxisRun& a, const AxisRun& b) {
        return a.line != b.line ? a.line < b.line : a.low < b.low;
    });
    std::vector<int64_t> lines;
    int64_t reach = 0;  // the furthest `high` of the line so far
    for (size_t k = 0; k < runs.size(); ++k) {
        const bool line_start = k == 0 || runs[k].line != runs[k - 1].line;
        if (!line_start && runs[k].low < reach && (lines.empty() || lines.back() != runs[k].line)) {
            lines.push_back(runs[k].line);
        }
        reach = line_start ? runs[k].high : std::max(reach, runs[k].high);
    }
    return lines;
}

}  // namespace

// WHERE A MERGED ANSWER TRACES A STRETCH OF A LINE TWICE, the two traces
// cancel and the boundary is walked again: on every such line of `axis` the
// runs are summed along it (a run toward increasing coordinates +1, the other
// way -1) between consecutive run ends, and each stretch keeps one edge the
// way its sum says -- none where the runs cancel; every other edge stays as
// it is. The edges then still close up (each vertex has as many edges in as
// out: the sum of closed loops minus pairs running both ways), and
// walk_edge_loops walks them -- material touching at a point joined, as
// everywhere in the merge -- with collinear joints dropped. A line whose sum
// leaves +-2 (a stretch run twice the SAME way) is no boundary this can mend,
// and the answer is left as it stands.
//
// Input: an answer's paths with the material on the left of every edge
// (outers counter-clockwise, holes clockwise), as Clipper2 and the walk give
// them; `axis`, the lines read (rows or columns). Output: true when the paths
// were replaced by the walked loops (their topology must then be rebuilt from
// the paths); false, `paths` untouched, when no line of that axis is traced
// twice -- the case for every answer measured but the keyhole cuts above.
// Work: one pass over the edges and the sort of those along the axis (32 B
// each, transient); a repair adds the walk of all the answer's edges
// (DirectedEdge, 32 B each).
bool untrace_doubled_lines(Paths64& paths, RunAxis axis) {
    std::vector<AxisRun> runs;
    uint32_t edge_count = 0;
    for (const Path64& p : paths) {
        for (size_t k = 0; k < p.size(); ++k, ++edge_count) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % p.size()];
            if (across(a, axis) != across(b, axis) || along(a, axis) == along(b, axis)) continue;
            runs.push_back({across(a, axis), std::min(along(a, axis), along(b, axis)),
                            std::max(along(a, axis), along(b, axis)), edge_count,
                            along(a, axis) < along(b, axis)});
        }
    }
    if (runs.size() < 2) return false;
    const std::vector<int64_t> lines = lines_traced_twice(runs);
    if (lines.empty()) return false;
    // every edge off those lines, as it stands
    std::vector<uint8_t> on_doubled_line(edge_count, 0);
    for (const AxisRun& r : runs) {
        if (std::binary_search(lines.begin(), lines.end(), r.line)) on_doubled_line[r.edge] = 1;
    }
    std::vector<DirectedEdge> edges;
    edges.reserve(edge_count);
    uint32_t e = 0;
    for (const Path64& p : paths) {
        for (size_t k = 0; k < p.size(); ++k, ++e) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % p.size()];
            if (!on_doubled_line[e] && a != b) edges.push_back({a, b});
        }
    }
    // each doubled line's stretches, from the sum of its runs between run ends
    std::vector<std::pair<int64_t, int>> ends;  // position along the line, change of the sum there
    for (size_t k = 0; k < runs.size();) {
        size_t line_end = k;
        while (line_end < runs.size() && runs[line_end].line == runs[k].line) ++line_end;
        const int64_t line = runs[k].line;
        if (!std::binary_search(lines.begin(), lines.end(), line)) {
            k = line_end;
            continue;
        }
        ends.clear();
        for (size_t j = k; j < line_end; ++j) {
            const int sense = runs[j].increasing ? 1 : -1;
            ends.emplace_back(runs[j].low, sense);
            ends.emplace_back(runs[j].high, -sense);
        }
        std::sort(ends.begin(), ends.end());
        int sum = 0;
        for (size_t j = 0; j + 1 < ends.size(); ++j) {
            sum += ends[j].second;
            const int64_t from = ends[j].first, to = ends[j + 1].first;
            if (from == to || sum == 0) continue;
            if (sum > 1 || sum < -1) return false;  // traced twice the same way: not mended here
            if (sum > 0) {
                edges.push_back({point_on(line, from, axis), point_on(line, to, axis)});
            } else {
                edges.push_back({point_on(line, to, axis), point_on(line, from, axis)});
            }
        }
        k = line_end;
    }
    Paths64 loops;
    if (!walk_edge_loops(edges, loops)) return false;
    Paths64 kept;
    kept.reserve(loops.size());
    for (Path64& loop : loops) {
        drop_straight_vertices(loop);
        if (!loop.empty()) kept.push_back(std::move(loop));
    }
    paths.swap(kept);
    return true;
}

}  // namespace exact_detail

}  // namespace davinci::bridge
