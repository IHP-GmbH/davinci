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

namespace {

// Whether r, known to lie on the line through p and q, lies on the closed
// segment p-q.
bool within_segment_box(const Point64& p, const Point64& q, const Point64& r) {
    return std::min(p.x, q.x) <= r.x && r.x <= std::max(p.x, q.x) &&
           std::min(p.y, q.y) <= r.y && r.y <= std::max(p.y, q.y);
}

// Whether the closed segments p-q and r-s share any point: a crossing, a
// touch at an end, or a collinear overlap.
bool segments_share_a_point(const Point64& p, const Point64& q, const Point64& r,
                            const Point64& s) {
    const int r_side = side_of_line(p, q, r), s_side = side_of_line(p, q, s);
    const int p_side = side_of_line(r, s, p), q_side = side_of_line(r, s, q);
    if (r_side * s_side < 0 && p_side * q_side < 0) return true;
    return (r_side == 0 && within_segment_box(p, q, r)) ||
           (s_side == 0 && within_segment_box(p, q, s)) ||
           (p_side == 0 && within_segment_box(r, s, p)) ||
           (q_side == 0 && within_segment_box(r, s, q));
}

// A direction out of a point of a ring, as integer coordinate differences
// (within +-2^61 for coordinates within +-2^60, so every product of two
// fits an __int128).
struct Direction {
    int64_t dx = 0, dy = 0;
};

Direction direction_from(const Point64& from, const Point64& to) {
    return Direction{to.x - from.x, to.y - from.y};
}

__int128 cross_of(const Direction& a, const Direction& b) {
    return static_cast<__int128>(a.dx) * b.dy - static_cast<__int128>(a.dy) * b.dx;
}

__int128 dot_of(const Direction& a, const Direction& b) {
    return static_cast<__int128>(a.dx) * b.dx + static_cast<__int128>(a.dy) * b.dy;
}

// Whether two non-zero directions point the same way (one ray).
bool same_direction(const Direction& a, const Direction& b) {
    return cross_of(a, b) == 0 && dot_of(a, b) > 0;
}

// Where `d` lies turning counter-clockwise from `reference`: 0 along it, 1
// within the first half-turn, 2 straight opposite, 3 within the second.
int half_turn_of(const Direction& reference, const Direction& d) {
    const __int128 cross = cross_of(reference, d);
    if (cross > 0) return 1;
    if (cross < 0) return 3;
    return dot_of(reference, d) > 0 ? 0 : 2;
}

// Whether `u` comes strictly before `v` turning counter-clockwise from
// `reference` (angles taken in [0, 2 pi)); exact, no angle is computed.
bool turns_before(const Direction& reference, const Direction& u, const Direction& v) {
    const int hu = half_turn_of(reference, u), hv = half_turn_of(reference, v);
    if (hu != hv) return hu < hv;
    return (hu == 1 || hu == 3) && cross_of(u, v) > 0;
}

// One pass of a ring through a point it meets itself at, as the direction
// it arrives from (`in`, pointing back along the ring) and the direction it
// leaves along (`out`). A pass is named by a code: v < n, the ring passes
// the point AT its vertex v; n + e, the point lies inside its edge e.
struct Passage {
    Direction in, out;
};

Passage passage_at(const Path64& ring, uint32_t code, const Point64& at) {
    const auto n = static_cast<uint32_t>(ring.size());
    if (code < n) {
        return Passage{direction_from(at, ring[code == 0 ? n - 1 : code - 1]),
                       direction_from(at, ring[code + 1 == n ? 0 : code + 1])};
    }
    const uint32_t e = code - n;
    return Passage{direction_from(at, ring[e]), direction_from(at, ring[e + 1 == n ? 0 : e + 1])};
}

// A BACK-TRACK: two passes A and B of the ring meet at `start`, and A
// leaves along the ray B arrives from, so from there the ring runs back
// over itself (a keyhole's cut line is one). The two strands are followed
// together -- A forward along the ring, B backward -- until they part at
// the back-track's far end, or until they join at a turn of the ring (a
// spike's tip: one strand turning into the other, which nothing can
// cross). Pulled a little apart, the strands cross each other unless they
// leave the shared stretch on the SAME sides at both ends: at each end,
// whether the pass entering the shared stretch arrives before the pass
// leaving it departs, turning counter-clockwise from the shared stretch.
// Returns false (undecided: treat as crossing) where the strands overlap
// running the same way. Cost: one step per vertex of the shared stretch.
bool back_track_keeps_its_sides(const Path64& ring, uint32_t a_code, uint32_t b_code,
                                const Point64& start) {
    const auto n = static_cast<uint32_t>(ring.size());
    auto next = [&](uint32_t v) { return v + 1 == n ? 0 : v + 1; };
    auto previous = [&](uint32_t v) { return v == 0 ? n - 1 : v - 1; };
    const Passage a = passage_at(ring, a_code, start), b = passage_at(ring, b_code, start);
    const bool start_side = turns_before(a.out, a.in, b.out);
    // the vertex each strand reaches next: A forward, B backward
    uint32_t a_next = a_code < n ? next(a_code) : next(a_code - n);
    uint32_t b_next = b_code < n ? previous(b_code) : b_code - n;
    Point64 at = start;
    Direction along = a.out;
    for (uint32_t step = 0; step <= 2 * n; ++step) {
        const Point64& a_point = ring[a_next];
        const Point64& b_point = ring[b_next];
        const __int128 a_reach = dot_of(along, direction_from(at, a_point));
        const __int128 b_reach = dot_of(along, direction_from(at, b_point));
        const Direction back{-along.dx, -along.dy};
        if (a_reach == b_reach) {  // both strands at one vertex
            if (a_next == b_next) return true;  // one turn of the ring: a tip
            const Direction a_leaves = direction_from(a_point, ring[next(a_next)]);
            const Direction b_arrived = direction_from(b_point, ring[previous(b_next)]);
            if (same_direction(a_leaves, b_arrived)) {  // still together, maybe bent
                at = a_point;
                along = a_leaves;
                a_next = next(a_next);
                b_next = previous(b_next);
                continue;
            }
            if (same_direction(a_leaves, back) || same_direction(b_arrived, back)) return false;
            return start_side == turns_before(back, b_arrived, a_leaves);
        }
        if (a_reach < b_reach) {  // A turns inside B's edge
            const Direction a_leaves = direction_from(a_point, ring[next(a_next)]);
            if (same_direction(a_leaves, along)) {
                at = a_point;
                a_next = next(a_next);
                continue;
            }
            if (same_direction(a_leaves, back)) return false;
            return start_side == turns_before(back, along, a_leaves);
        }
        const Direction b_arrived = direction_from(b_point, ring[previous(b_next)]);
        if (same_direction(b_arrived, along)) {  // B turns inside A's edge
            at = b_point;
            b_next = previous(b_next);
            continue;
        }
        if (same_direction(b_arrived, back)) return false;
        return start_side == turns_before(back, b_arrived, along);
    }
    return false;  // longer than the ring itself: undecided
}

// Two passes meeting at one point, decided: true when they cross (or
// overlap running the same way, or the decision needs a back-track that is
// undecided). Four distinct rays cross exactly when B's two rays lie on
// either side of A's; a shared ray is a back-track (or its inside, when
// both rays are shared), decided along it.
bool passes_cross(const Path64& ring, uint32_t first_code, uint32_t second_code,
                  const Point64& at) {
    const Passage p = passage_at(ring, first_code, at), q = passage_at(ring, second_code, at);
    if (same_direction(p.in, q.in) || same_direction(p.out, q.out)) return true;
    const bool p_leaves_where_q_came = same_direction(p.out, q.in);
    const bool q_leaves_where_p_came = same_direction(q.out, p.in);
    if (p_leaves_where_q_came && q_leaves_where_p_came) return false;  // inside a back-track
    if (p_leaves_where_q_came) return !back_track_keeps_its_sides(ring, first_code, second_code, at);
    if (q_leaves_where_p_came) return !back_track_keeps_its_sides(ring, second_code, first_code, at);
    return turns_before(p.in, q.in, p.out) != turns_before(p.in, q.out, p.out);
}

}  // namespace

// WHETHER A RING CROSSES ITSELF -- whether its winding number can leave
// {0, s} for one sign s, so that orienting it by its signed area does not
// make it a positive ring: a figure-8 winds -1 in one lobe, and that lobe
// then cancels another ring covering it in a union (a hole KLayout, which
// fills each polygon by itself, does not have); a ring traced twice winds
// 2. Such a ring is resolved by its own union (resolve_ring).
// A ring that only TOUCHES itself needs nothing and is not reported: a
// keyhole's cut line (the ring running back over itself), a spike, a
// vertex resting on another part of the ring from one side. That is the
// common case on real layouts (OpenTestChip: up to 0.11 % of a layer's
// rings; a photonics layer: 0.17 % of its rings, 66 % of its vertices).
// GUARANTEE: false => the ring winds 0 or s around every point off it --
// pulled apart by an arbitrarily small amount at every place it meets
// itself, it becomes a simple ring. Reported (true): two edges crossing
// inside both; two passes through one point whose rays interleave; a
// back-track whose strands part on opposite sides at its two ends; two
// edges overlapping running the same way; and, without deciding, three or
// more passes through one point.
// Input: a closed ring of n points (a repeated point is dropped first).
// Cost: the edges sorted by lowest x, the edge pairs whose x and y ranges
// overlap tested (a 4-point ring with no contact: two segment tests); then
// work only at the points where the ring meets itself.
bool ring_crosses_itself(const Path64& input, SelfCrossingScratch& scratch) {
    const Path64* source = &input;
    bool repeats = !input.empty() && input.front() == input.back();
    for (size_t v = 1; v < input.size() && !repeats; ++v) repeats = input[v] == input[v - 1];
    if (repeats) {
        scratch.ring.clear();
        for (const auto& p : input) {
            if (scratch.ring.empty() || !(p == scratch.ring.back())) scratch.ring.push_back(p);
        }
        while (scratch.ring.size() > 1 && scratch.ring.back() == scratch.ring.front()) {
            scratch.ring.pop_back();
        }
        source = &scratch.ring;
    }
    const Path64& ring = *source;
    const size_t n = ring.size();
    if (n < 4) return false;  // every two edges of a triangle are neighbours
    auto edge_end = [&](size_t e) -> const Point64& { return ring[e + 1 == n ? 0 : e + 1]; };
    if (n == 4 && !segments_share_a_point(ring[0], ring[1], ring[2], ring[3]) &&
        !segments_share_a_point(ring[1], ring[2], ring[3], ring[0])) {
        return false;
    }
    // the pass of edge e through a point of it: its start or end vertex, or
    // its inside
    auto pass_of_edge = [&](uint32_t e, const Point64& p) -> uint32_t {
        if (p == ring[e]) return e;
        if (p == edge_end(e)) return e + 1 == n ? 0 : e + 1;
        return static_cast<uint32_t>(n) + e;
    };
    auto low_x = [&](size_t e) { return std::min(ring[e].x, edge_end(e).x); };
    auto& order = scratch.order;
    auto& contacts = scratch.contacts;
    contacts.clear();
    order.resize(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return low_x(a) < low_x(b); });
    for (size_t i = 0; i < n; ++i) {
        const uint32_t a = order[i];
        const Point64& a0 = ring[a];
        const Point64& a1 = edge_end(a);
        const int64_t a_high_x = std::max(a0.x, a1.x);
        const int64_t a_low_y = std::min(a0.y, a1.y), a_high_y = std::max(a0.y, a1.y);
        for (size_t j = i + 1; j < n && low_x(order[j]) <= a_high_x; ++j) {
            const uint32_t b = order[j];
            const bool neighbours = b == (a + 1) % n || a == (b + 1) % n;
            if (neighbours) continue;
            const Point64& b0 = ring[b];
            const Point64& b1 = edge_end(b);
            if (std::max(b0.y, b1.y) < a_low_y || std::min(b0.y, b1.y) > a_high_y) continue;
            const int b0_side = side_of_line(a0, a1, b0), b1_side = side_of_line(a0, a1, b1);
            const int a0_side = side_of_line(b0, b1, a0), a1_side = side_of_line(b0, b1, a1);
            if (b0_side * b1_side < 0 && a0_side * a1_side < 0) return true;  // inside both
            if (b0_side == 0 && b1_side == 0) {
                // on one line: an overlap of positive length running the
                // same way is a ring traced twice there
                const bool by_x = a0.x != a1.x;
                const int64_t a_lo = by_x ? std::min(a0.x, a1.x) : std::min(a0.y, a1.y);
                const int64_t a_hi = by_x ? std::max(a0.x, a1.x) : std::max(a0.y, a1.y);
                const int64_t b_lo = by_x ? std::min(b0.x, b1.x) : std::min(b0.y, b1.y);
                const int64_t b_hi = by_x ? std::max(b0.x, b1.x) : std::max(b0.y, b1.y);
                if (std::min(a_hi, b_hi) > std::max(a_lo, b_lo) &&
                    dot_of(direction_from(a0, a1), direction_from(b0, b1)) > 0) {
                    return true;
                }
            }
            // every end of one edge lying on the other is a point where the
            // ring passes twice
            auto touch = [&](const Point64& p, uint32_t pass, uint32_t other) {
                contacts.emplace_back(p, pass);
                contacts.emplace_back(p, pass_of_edge(other, p));
            };
            if (b0_side == 0 && within_segment_box(a0, a1, b0)) touch(b0, b, a);
            if (b1_side == 0 && within_segment_box(a0, a1, b1)) touch(b1, b + 1 == n ? 0 : b + 1, a);
            if (a0_side == 0 && within_segment_box(b0, b1, a0)) touch(a0, a, b);
            if (a1_side == 0 && within_segment_box(b0, b1, a1)) touch(a1, a + 1 == n ? 0 : a + 1, b);
        }
    }
    if (contacts.empty()) return false;
    std::sort(contacts.begin(), contacts.end(), [](const auto& l, const auto& r) {
        if (l.first.x != r.first.x) return l.first.x < r.first.x;
        if (l.first.y != r.first.y) return l.first.y < r.first.y;
        return l.second < r.second;
    });
    contacts.erase(std::unique(contacts.begin(), contacts.end()), contacts.end());
    for (size_t k = 0; k < contacts.size();) {
        size_t end = k + 1;
        while (end < contacts.size() && contacts[end].first == contacts[k].first) ++end;
        if (end - k > 2) return true;  // three or more passes: not decided here
        if (end - k == 2 &&
            passes_cross(ring, contacts[k].second, contacts[k + 1].second, contacts[k].first)) {
            return true;
        }
        k = end;
    }
    return false;
}

// THE SELF-CROSSING RINGS OF ONE MERGE TASK, each replaced by the pieces of
// its own union (resolve_ring) where the task's single NonZero union would
// otherwise cancel it: a ring that crosses itself (ring_crosses_itself) and
// winds against another ring of the task over a common area
// (winds_against_its_cluster) -- the rule the span merge applies to its
// clusters (merge_spans, step 2). Without it a figure-8 whose small lobe
// winds -1 loses the part of that lobe another ring covers: the union holds
// a "hole" there that its hull does not surround, the keyhole export then
// finds no hull edge to cut to, and the merge's caller fails instead of
// answering (two rings: the quad (1,4) (2,1) (7,2) (0,2) and the triangle
// (1,0) (5,5) (0,4); the reference fills each polygon by itself and
// answers one polygon with no hole). Every other ring stays as it is, so
// its crossings are rounded in the one union with everything near them.
// `subject`: the task's rings as the union reads them; replaced only when
// a ring is resolved, the pieces then standing where the ring stood, so
// the union reads the rings in the same order. Work: one crossing test per
// ring (a 4-point ring with no contact: two segment tests); the boxes and
// the cluster test only when some ring crosses itself (none on a layout a
// foundry's rules accept).
void resolve_rings_wound_against_their_task(Paths64& subject) {
    if (subject.size() < 2) return;
    SelfCrossingScratch crossing_scratch;
    std::vector<uint32_t> crossing_rings;
    for (size_t k = 0; k < subject.size(); ++k) {
        if (ring_crosses_itself(subject[k], crossing_scratch)) crossing_rings.push_back(static_cast<uint32_t>(k));
    }
    if (crossing_rings.empty()) return;
    std::vector<Box> ring_boxes(subject.size());
    for (size_t k = 0; k < subject.size(); ++k) ring_boxes[k] = box_of(subject[k]);
    const auto ring_count = static_cast<uint32_t>(subject.size());
    std::vector<std::pair<uint32_t, Paths64>> resolved;  // (ring, its pieces), ascending
    for (const uint32_t ring : crossing_rings) {
        const bool against = winds_against_its_cluster(
            subject[ring], ring_count, ring, [&](uint32_t m) -> const Box& { return ring_boxes[m]; },
            [&](uint32_t m, Path64& path) { path = subject[m]; });
        if (!against) continue;
        Paths64 pieces;
        resolve_ring(subject[ring], pieces);
        resolved.emplace_back(ring, std::move(pieces));
    }
    if (resolved.empty()) return;
    size_t piece_count = 0;
    for (const auto& r : resolved) piece_count += r.second.size();
    Paths64 rebuilt;
    rebuilt.reserve(subject.size() - resolved.size() + piece_count);
    size_t next = 0;
    for (size_t k = 0; k < subject.size(); ++k) {
        if (next < resolved.size() && resolved[next].first == k) {
            for (Path64& piece : resolved[next].second) rebuilt.push_back(std::move(piece));
            ++next;
        } else {
            rebuilt.push_back(std::move(subject[k]));
        }
    }
    subject.swap(rebuilt);
}

// A RECTANGLE CLUSTER COALESCED BEFORE ITS UNION. The rails of a standard-cell
// row are thousands of pin rectangles of one height, each abutting the next,
// and a sweep union of many collinear horizontal edges on one scanline costs
// far more than its size: on basilisk, Metal1 pin's 7.4 M flat rectangles
// held 1,166 clusters of 257 to 65,536 rectangles that took 1,000 of the
// merge's 1,001 thread-seconds, each union answering one simple polygon.
//
// Two rectangles of the same y range whose x ranges overlap or touch cover
// exactly the one rectangle spanning both x ranges; the same holds with x and
// y swapped. So the boxes are sorted by (y0, y1, x0) and every run of one y
// range is joined left to right, then the same by (x0, x1, y0), and again
// until a pass joins nothing. The rectangles that remain cover exactly the
// points the cluster covered, so its union -- the same Clipper2 call -- is the
// same region; only the union's input shrinks.
//
// Input: `boxes`, the cluster's rectangles (positive, axis-aligned). Output:
// `boxes` rewritten as fewer (or as many) rectangles of the same union.
// O(k log k) per pass for k boxes; passes are few (each joins runs of one
// range); no memory beyond the boxes.
void coalesce_rectangles(std::vector<Box>& boxes) {
    // join the runs of one (lo, hi) range along the other axis; `key` gives
    // (range lo, range hi, start, end) of a box, `make` builds a box from them
    auto join_runs = [&](auto key, auto make) {
        std::sort(boxes.begin(), boxes.end(), [&](const Box& a, const Box& b) { return key(a) < key(b); });
        size_t kept = 0;
        for (size_t k = 0; k < boxes.size(); ++k) {
            const auto [lo, hi, start, end] = key(boxes[k]);
            if (kept > 0) {
                auto [klo, khi, kstart, kend] = key(boxes[kept - 1]);
                if (klo == lo && khi == hi && start <= kend) {
                    boxes[kept - 1] = make(lo, hi, kstart, std::max(kend, end));
                    continue;
                }
            }
            boxes[kept++] = boxes[k];
        }
        const bool joined = kept < boxes.size();
        boxes.resize(kept);
        return joined;
    };
    auto by_rows = [](const Box& b) { return std::tuple(b.y0, b.y1, b.x0, b.x1); };
    auto row_box = [](int64_t y0, int64_t y1, int64_t x0, int64_t x1) { return Box{x0, y0, x1, y1}; };
    auto by_columns = [](const Box& b) { return std::tuple(b.x0, b.x1, b.y0, b.y1); };
    auto column_box = [](int64_t x0, int64_t x1, int64_t y0, int64_t y1) { return Box{x0, y0, x1, y1}; };
    // a pass that joins nothing leaves the boxes the other pass just settled
    for (bool first = true;; first = false) {
        if (!join_runs(by_rows, row_box) && !first) break;
        if (!join_runs(by_columns, column_box)) break;
    }
}

// A COALESCED CLUSTER'S RINGS START AT THEIR LOWEST, THEN LEFTMOST VERTEX
// as the product reads them (Region.rings: each path back to front, so here
// a path ENDS at that vertex). The union answers the same rings for the
// coalesced rectangles as for the members, but the vertex a ring starts at
// follows the union's input, and no rule gives the start the members' own
// union would. Unturned, 2,793 of basilisk Metal1 pin's 2,820,591 merged
// rings started at another vertex of the same cycle, the members' union
// having started all 2,793 at the lowest, then leftmost one. Each ring of a
// coalesced cluster is turned to start there -- a start that does not depend
// on the members' order: from 256 rings (coalesced_cluster_rings) every ring
// of that layer is as before, and on OpenTestChip 528 of 27.2 M rings over
// its 101 polygon layers start elsewhere (the same cycle, the same
// orientation). Only the rings from index `from` on are turned (the cluster's
// own, appended to a buffer that holds others' before them). O(vertices of
// the part).
void end_at_lowest_leftmost(geometry::LayerPolygons& part, size_t from) {
    for (size_t k = from; k < part.paths.size(); ++k) {
        Path64& ring = part.paths[k];
        if (ring.empty()) continue;
        const auto lowest = std::min_element(ring.begin(), ring.end(), [](const Point64& a, const Point64& b) {
            return a.y < b.y || (a.y == b.y && a.x < b.x);
        });
        std::rotate(ring.begin(), lowest + 1, ring.end());
    }
}

// THE GLUE OF ONE SEAM at x = `x`. Input: the edges of the strips' polygons
// lying on the seam (`on_seam`, each with its side) and the y of every
// vertex of a seam polygon on the seam (`points`, any order, duplicates
// allowed; reordered here). Output: the seam's boundary edges, appended to
// `out`, split at every one of those vertices.
//
// EACH SIDE'S COVER IS ITS OWN WINDING. Along the seam, the material just
// west of it is the winding of the WEST strip's seam edges alone (an edge
// running up adds one, down takes one away; material lies left of every
// edge), and the material just east is the winding of the east strip's
// alone (down adds, up takes away). Telling the sides by direction instead
// fails on a union that joins two of its pieces by a zero-width bridge
// along the strip's side -- Clipper2 answers so where a ring's edge lies
// on the clip line: the bridge runs up and back down the seam, and its
// down edge would read as the other side's material. Where exactly one
// side is covered the seam is boundary, running up when the material is
// west; where both are, it is inside and dropped. A cover other than 0 or
// 1 is no union's answer and throws StripSeamsOpen.
// Work: O(E log E) for E seam edges and points.
void glue_seam(int64_t x, const std::vector<SeamEdge>& on_seam, std::vector<int64_t>& points,
               std::vector<DirectedEdge>& out) {
    std::vector<int64_t>& ys = points;
    for (const auto& e : on_seam) {
        ys.push_back(e.from.y);
        ys.push_back(e.to.y);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    if (ys.size() < 2) return;
    // the change of each side's winding at ys[k], summed up the seam below
    std::vector<int32_t> west_change(ys.size(), 0), east_change(ys.size(), 0);
    auto slot = [&](int64_t y) { return static_cast<size_t>(std::lower_bound(ys.begin(), ys.end(), y) - ys.begin()); };
    for (const auto& e : on_seam) {
        const bool going_up = e.to.y > e.from.y;
        // west material is left of an up edge; east material left of a down one
        const int32_t adds = (e.from_left == going_up) ? 1 : -1;
        auto& change = e.from_left ? west_change : east_change;
        change[slot(std::min(e.from.y, e.to.y))] += adds;
        change[slot(std::max(e.from.y, e.to.y))] -= adds;
    }
    int32_t west = 0, east = 0;
    for (size_t k = 0; k + 1 < ys.size(); ++k) {
        west += west_change[k];
        east += east_change[k];
        if (west < 0 || west > 1 || east < 0 || east > 1) {
            throw StripSeamsOpen("bridge: the strip merge's seams left an open boundary (a seam side covered " +
                                 std::to_string(west < 0 || west > 1 ? west : east) + " times)");
        }
        if (west == 1 && east == 0) out.push_back({Point64(x, ys[k]), Point64(x, ys[k + 1])});
        if (east == 1 && west == 0) out.push_back({Point64(x, ys[k + 1]), Point64(x, ys[k])});
    }
}

// The vertices of `loop` where it turns: a vertex its two edges pass
// straight through (or fold back over) is dropped, as the union drops
// collinear joints. A loop left with fewer than three vertices or no area
// is cleared. O(vertices).
void drop_straight_vertices(Path64& loop) {
    auto cross = [](const Point64& o, const Point64& a, const Point64& b) {
        return static_cast<__int128>(a.x - o.x) * (b.y - o.y) - static_cast<__int128>(a.y - o.y) * (b.x - o.x);
    };
    bool changed = true;
    while (changed && loop.size() >= 3) {
        changed = false;
        Path64 kept;
        kept.reserve(loop.size());
        const size_t n = loop.size();
        for (size_t k = 0; k < n; ++k) {
            const Point64& prev = kept.empty() ? loop[(k + n - 1) % n] : kept.back();
            const Point64& here = loop[k];
            const Point64& next = loop[(k + 1) % n];
            if (here == prev || cross(prev, here, next) == 0) {
                changed = true;
                continue;
            }
            kept.push_back(here);
        }
        loop.swap(kept);
    }
    if (loop.size() < 3 || Clipper2Lib::Area(loop) == 0) loop.clear();
}

// The seam lines of a strip merge: about `wanted` x values cut between the
// rings' box centres at even ring counts, each moved right past every
// sloped edge that would cross it (`sloped`: the x ranges of the sloped
// edges, widened by a dbu each side; a seam from a range's start up to,
// not at, its end is moved to the end -- a seam on the start itself would
// be safe, but moving it costs nothing), so that a seam only ever meets
// horizontal edges, at integer points, and vertical edges lying on it.
// Strictly increasing and strictly inside (x_low, x_high).
// Work: O(n log n) for n rings plus sloped edges (the two sorts).
std::vector<int64_t> seam_lines(std::vector<int64_t>& centres, std::vector<std::pair<int64_t, int64_t>>& sloped,
                                size_t wanted, int64_t x_low, int64_t x_high) {
    std::sort(centres.begin(), centres.end());
    std::sort(sloped.begin(), sloped.end());
    // the sloped ranges, united into disjoint open intervals
    std::vector<std::pair<int64_t, int64_t>> blocked;
    for (const auto& range : sloped) {
        if (!blocked.empty() && range.first < blocked.back().second) {
            blocked.back().second = std::max(blocked.back().second, range.second);
        } else {
            blocked.push_back(range);
        }
    }
    std::vector<int64_t> seams;
    for (size_t s = 1; s < wanted; ++s) {
        int64_t x = centres[centres.size() * s / wanted];
        // past the blocked interval holding x, if any: its end is no sloped
        // edge's strict inside
        auto at = std::upper_bound(blocked.begin(), blocked.end(), std::make_pair(x, std::numeric_limits<int64_t>::max()));
        if (at != blocked.begin() && x < std::prev(at)->second) x = std::prev(at)->second;
        if (x <= x_low || x >= x_high) continue;
        if (!seams.empty() && x <= seams.back()) continue;
        seams.push_back(x);
    }
    return seams;
}

}  // namespace exact_detail

geometry::LayerPolygons exact_polygons_from_merged_rings(const RingSpans<int64_t>& rings, uint32_t layer_key) {
    if (!rings.clockwise) {
        throw std::invalid_argument("bridge: merged rings must come wound (hulls clockwise)");
    }
    if (rings.ring_count >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
    }
    uint64_t total = 0;
    for (size_t r = 0; r < rings.ring_count; ++r) {
        if (rings.sizes[r] < 0) throw std::invalid_argument("bridge: a negative ring size");
        total += static_cast<uint64_t>(rings.sizes[r]);
    }
    if (total != rings.vertex_count) throw std::invalid_argument("bridge: ring sizes do not tile the columns");
    // a path is wound the other way round from the product's ring: a hull
    // counter-clockwise (positive), a hole clockwise
    Paths64 paths(rings.ring_count);
    uint64_t at = 0;
    for (size_t r = 0; r < rings.ring_count; ++r) {
        const auto n = static_cast<uint64_t>(rings.sizes[r]);
        Path64& path = paths[r];
        path.reserve(n);
        for (uint64_t v = n; v-- > 0;) {
            const int64_t x = rings.x[at + v], y = rings.y[at + v];
            if (x > kSpanCoordinateLimit || x < -kSpanCoordinateLimit || y > kSpanCoordinateLimit ||
                y < -kSpanCoordinateLimit) {
                throw std::overflow_error("bridge: a coordinate past +-2^60");
            }
            path.emplace_back(x, y);
        }
        at += n;
    }
    return exact_polygons_from_merged_paths(std::move(paths), layer_key);
}

namespace exact_detail {

namespace {

// Where a point lies against a closed ring: 1 inside, -1 outside, 0 on
// its boundary. Even-odd crossings, exact in 128 bits.
int point_against_ring(const Point64& p, const Path64& ring) {
    bool inside = false;
    const size_t n = ring.size();
    for (size_t v = 0; v < n; ++v) {
        const Point64& a = ring[v];
        const Point64& b = ring[v + 1 < n ? v + 1 : 0];
        const __int128 cross = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                               static_cast<__int128>(b.y - a.y) * (p.x - a.x);
        if (cross == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= p.y &&
            p.y <= std::max(a.y, b.y)) {
            return 0;
        }
        if ((a.y > p.y) == (b.y > p.y)) continue;
        // the edge crosses the horizontal through p: right of p?
        if (b.y > a.y ? cross > 0 : cross < 0) inside = !inside;
    }
    return inside ? 1 : -1;
}

}  // namespace

}  // namespace exact_detail

geometry::LayerPolygons exact_polygons_from_merged_polygons(Paths64&& paths, std::vector<int32_t>&& hull_of,
                                                            uint32_t layer_key) {
    const size_t n = paths.size();
    if (hull_of.size() != n) throw std::invalid_argument("bridge: one hull index a path");
    if (n >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
    }
    geometry::LayerPolygons out;
    out.layer_key = layer_key;
    out.parent_idx.assign(n, -1);
    out.owner_idx.assign(n, -1);
    std::vector<int32_t> holes;
    for (size_t k = 0; k < n; ++k) {
        if (hull_of[k] < 0) {
            out.owner_idx[k] = static_cast<int32_t>(k);
        } else {
            out.parent_idx[k] = hull_of[k];
            out.owner_idx[k] = hull_of[k];
            holes.push_back(static_cast<int32_t>(k));
        }
    }
    std::vector<int32_t>().swap(hull_of);
    if (!holes.empty()) {
        // A hull inside a hole lies in the hole's box, so the hole's box
        // holds the hull's lowest-left box corner: the holes on a uniform
        // grid (kSide x kSide cells over their extent), each listed in the
        // cells its box covers -- one over more than kMostCells cells in a
        // short list every hull reads -- and a hull asks the one cell of
        // its corner.
        constexpr int64_t kSide = 512;
        constexpr int64_t kMostCells = 64;
        std::vector<Box> hole_box(holes.size());
        std::vector<double> hole_area(holes.size());
        Box all{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
                std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
        for (size_t h = 0; h < holes.size(); ++h) {
            hole_box[h] = box_of(paths[static_cast<size_t>(holes[h])]);
            hole_area[h] = std::fabs(Clipper2Lib::Area(paths[static_cast<size_t>(holes[h])]));
            all.x0 = std::min(all.x0, hole_box[h].x0);
            all.y0 = std::min(all.y0, hole_box[h].y0);
            all.x1 = std::max(all.x1, hole_box[h].x1);
            all.y1 = std::max(all.y1, hole_box[h].y1);
        }
        const int64_t cw = std::max<int64_t>(1, (all.x1 - all.x0) / kSide + 1);
        const int64_t ch = std::max<int64_t>(1, (all.y1 - all.y0) / kSide + 1);
        auto cell_x = [&](int64_t x) { return std::min<int64_t>(kSide - 1, (x - all.x0) / cw); };
        auto cell_y = [&](int64_t y) { return std::min<int64_t>(kSide - 1, (y - all.y0) / ch); };
        std::vector<int64_t> cell_off(static_cast<size_t>(kSide * kSide) + 1, 0);
        std::vector<int32_t> big;
        for (size_t h = 0; h < holes.size(); ++h) {
            const Box& b = hole_box[h];
            const int64_t x0 = cell_x(b.x0), x1 = cell_x(b.x1), y0 = cell_y(b.y0), y1 = cell_y(b.y1);
            if ((x1 - x0 + 1) * (y1 - y0 + 1) > kMostCells) {
                big.push_back(static_cast<int32_t>(h));
                continue;
            }
            for (int64_t gy = y0; gy <= y1; ++gy)
                for (int64_t gx = x0; gx <= x1; ++gx) ++cell_off[static_cast<size_t>(gy * kSide + gx) + 1];
        }
        for (size_t c = 0; c + 1 < cell_off.size(); ++c) cell_off[c + 1] += cell_off[c];
        std::vector<int32_t> cell_holes(static_cast<size_t>(cell_off.back()));
        {
            std::vector<int64_t> fill(cell_off.begin(), cell_off.end() - 1);
            for (size_t h = 0; h < holes.size(); ++h) {
                const Box& b = hole_box[h];
                const int64_t x0 = cell_x(b.x0), x1 = cell_x(b.x1), y0 = cell_y(b.y0), y1 = cell_y(b.y1);
                if ((x1 - x0 + 1) * (y1 - y0 + 1) > kMostCells) continue;
                for (int64_t gy = y0; gy <= y1; ++gy)
                    for (int64_t gx = x0; gx <= x1; ++gx) {
                        cell_holes[static_cast<size_t>(fill[static_cast<size_t>(gy * kSide + gx)]++)] =
                            static_cast<int32_t>(h);
                    }
            }
        }
        // a hole of many vertices is asked through its bands (built at its
        // first question): a ring's hole around a block holds the boxes of
        // most hulls, and a full scan of it per hull would cost hulls x edges
        constexpr size_t kBandedFrom = 32;
        std::vector<std::unique_ptr<BandedRing>> banded(holes.size());
        auto locate = [&](size_t h, const Point64& p) {
            const Path64& hole = paths[static_cast<size_t>(holes[h])];
            if (hole.size() < kBandedFrom) return point_against_ring(p, hole);
            if (!banded[h]) banded[h] = std::make_unique<BandedRing>(hole);
            const int at = banded[h]->locate(p);
            return at > 0 ? 1 : (at == 0 ? -1 : 0);
        };
        bool undecided = false;
        std::vector<int32_t> candidates;
        for (size_t k = 0; k < n && !undecided; ++k) {
            if (out.parent_idx[k] >= 0 || out.owner_idx[k] != static_cast<int32_t>(k)) continue;
            const Box hb = box_of(paths[k]);
            if (hb.x0 < all.x0 || hb.x1 > all.x1 || hb.y0 < all.y0 || hb.y1 > all.y1) continue;
            candidates.assign(big.begin(), big.end());
            const size_t cell = static_cast<size_t>(cell_y(hb.y0) * kSide + cell_x(hb.x0));
            candidates.insert(candidates.end(), cell_holes.begin() + cell_off[cell],
                              cell_holes.begin() + cell_off[cell + 1]);
            int32_t best = -1;
            for (int32_t hh : candidates) {
                const size_t h = static_cast<size_t>(hh);
                const Box& ob = hole_box[h];
                if (ob.x0 > hb.x0 || ob.x1 < hb.x1 || ob.y0 > hb.y0 || ob.y1 < hb.y1) continue;
                if (out.owner_idx[static_cast<size_t>(holes[h])] == static_cast<int32_t>(k)) continue;
                int where = 0;
                for (const Point64& p : paths[k]) {
                    where = locate(h, p);
                    if (where != 0) break;
                }
                if (where == 0) {
                    undecided = true;
                    break;
                }
                if (where > 0 && (best < 0 || hole_area[h] < hole_area[static_cast<size_t>(best)])) {
                    best = static_cast<int32_t>(h);
                }
            }
            if (best >= 0) out.parent_idx[k] = holes[static_cast<size_t>(best)];
        }
        if (undecided) return exact_polygons_from_merged_paths(std::move(paths), layer_key);
    }
    out.paths = std::move(paths);
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

geometry::LayerPolygons exact_polygons_from_merged_paths(Paths64&& paths, uint32_t layer_key) {
    if (paths.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
    }
    geometry::LayerPolygons out;
    out.layer_key = layer_key;
    topology_from_rings(std::move(paths), out);
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

uint32_t set_coalesced_cluster_rings(uint32_t rings) {
    return coalesced_cluster_rings.exchange(std::max<uint32_t>(rings, 2), std::memory_order_relaxed);
}

uint32_t set_strip_merge_rings(uint32_t rings) {
    return strip_merge_rings.exchange(std::max<uint32_t>(rings, 2), std::memory_order_relaxed);
}

uint64_t strip_merges_cut_count() { return strip_merges_cut.load(std::memory_order_relaxed); }

uint64_t strip_merge_fallbacks_count() { return strip_merge_fallbacks.load(std::memory_order_relaxed); }

uint64_t strip_merge_fallback_rings_count() {
    return strip_merge_fallback_rings.load(std::memory_order_relaxed);
}

bool set_strip_seam_fault(bool refuse) { return strip_seam_fault.exchange(refuse, std::memory_order_relaxed); }

std::pair<uint32_t, uint32_t> set_band_merge_rings(uint32_t cluster_rings, uint32_t rings_per_band) {
    return {banded_cluster_rings.exchange(std::max<uint32_t>(cluster_rings, 2), std::memory_order_relaxed),
            band_rings.exchange(std::max<uint32_t>(rings_per_band, 1), std::memory_order_relaxed)};
}

uint64_t set_large_union_vertex_budget(uint64_t vertices) {
    return large_union_vertex_budget.exchange(std::max<uint64_t>(vertices, 1), std::memory_order_relaxed);
}

uint32_t set_large_union_threads(uint32_t threads) {
    return large_union_threads.exchange(std::max<uint32_t>(threads, 1), std::memory_order_relaxed);
}

uint64_t set_heavy_task_vertex_budget(uint64_t vertices) {
    return heavy_task_vertex_budget.exchange(std::max<uint64_t>(vertices, 1), std::memory_order_relaxed);
}

uint32_t set_heavy_task_threads(uint32_t threads) {
    return heavy_task_threads.exchange(std::max<uint32_t>(threads, 1), std::memory_order_relaxed);
}

std::pair<uint64_t, uint64_t> band_merge_counts() {
    return {band_merges.load(std::memory_order_relaxed), band_cuts_moved.load(std::memory_order_relaxed)};
}

bool set_stray_hole_placement(bool offered) {
    return stray_holes_offered.exchange(offered, std::memory_order_relaxed);
}

bool set_flat_boolean_answers(bool enabled) {
    return flat_boolean_answers.exchange(enabled, std::memory_order_relaxed);
}

std::pair<uint64_t, uint64_t> flat_boolean_answer_counts() {
    return {flat_boolean_taken.load(std::memory_order_relaxed),
            flat_boolean_retried.load(std::memory_order_relaxed)};
}

std::pair<uint64_t, uint64_t> boolean_task_counts() {
    return {boolean_tasks.load(std::memory_order_relaxed), boolean_task_vertices.load(std::memory_order_relaxed)};
}

std::pair<uint64_t, uint64_t> cluster_team_counts() {
    return {cluster_team_calls.load(std::memory_order_relaxed),
            cluster_team_regions.load(std::memory_order_relaxed)};
}

uint64_t cluster_cell_pair_tests_count() {
    return cluster_cell_pair_tests.load(std::memory_order_relaxed);
}

std::pair<uint64_t, uint64_t> stray_hole_counts() {
    return {stray_holes_placed.load(std::memory_order_relaxed),
            stray_holes_dropped.load(std::memory_order_relaxed)};
}

bool exact_ring_crosses_itself(const int64_t* x, const int64_t* y, size_t count) {
    Path64 ring;
    ring.reserve(count);
    for (size_t k = 0; k < count; ++k) ring.emplace_back(x[k], y[k]);
    SelfCrossingScratch scratch;
    return ring_crosses_itself(ring, scratch);
}

bool exact_source_coverage(const int64_t* x, const int64_t* y, const int64_t* sizes,
                           size_t rings, std::vector<int64_t>& out_x,
                           std::vector<int64_t>& out_y, std::vector<int64_t>& out_sizes,
                           std::vector<int64_t>& source) {
    SelfCrossingScratch scratch;
    Path64 path;
    size_t start = 0;
    bool changed = false;
    for (size_t r = 0; r < rings; ++r) {
        if (sizes[r] < 0) throw std::invalid_argument("bridge: a negative ring size");
        const size_t count = static_cast<size_t>(sizes[r]);
        path.clear();
        path.reserve(count);
        for (size_t v = 0; v < count; ++v) path.emplace_back(x[start + v], y[start + v]);
        // The fast detector is conservative at three or more passages
        // through a vertex. Confirm with the existing per-source winding
        // sweep so legal multi-hole keyholes retain their original bytes.
        if (ring_crosses_itself(path, scratch) && !strange_parts(path).empty()) {
            if (!changed) {
                // No output allocation/copy for an ordinary layer. Copy its
                // prefix only after the first exceptional source is found.
                out_x.assign(x, x + start);
                out_y.assign(y, y + start);
                out_sizes.assign(sizes, sizes + r);
                source.resize(r);
                std::iota(source.begin(), source.end(), int64_t{0});
                changed = true;
            }
            Paths64 pieces;
            resolve_ring(path, pieces);
            auto set = polygon_set_from_merged_paths(0, std::move(pieces));
            RingStream rows;
            rings_from_polygon_set(*set, rows);
            out_x.insert(out_x.end(), rows.x.begin(), rows.x.end());
            out_y.insert(out_y.end(), rows.y.begin(), rows.y.end());
            out_sizes.insert(out_sizes.end(), rows.sizes.begin(), rows.sizes.end());
            source.insert(source.end(), rows.sizes.size(), static_cast<int64_t>(r));
        } else if (changed) {
            out_x.insert(out_x.end(), x + start, x + start + count);
            out_y.insert(out_y.end(), y + start, y + start + count);
            out_sizes.push_back(sizes[r]);
            source.push_back(static_cast<int64_t>(r));
        }
        start += count;
    }
    return changed;
}

void exact_join_at_points(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings, bool stitch,
                          std::vector<int64_t>& out_x, std::vector<int64_t>& out_y,
                          std::vector<int64_t>& out_sizes) {
    Paths64 paths(rings);
    size_t at = 0;
    for (size_t r = 0; r < rings; ++r) {
        if (sizes[r] < 0) throw std::invalid_argument("bridge: a negative ring size");
        paths[r].reserve(static_cast<size_t>(sizes[r]));
        for (int64_t k = 0; k < sizes[r]; ++k, ++at) {
            if (x[at] > kSpanCoordinateLimit || x[at] < -kSpanCoordinateLimit || y[at] > kSpanCoordinateLimit ||
                y[at] < -kSpanCoordinateLimit) {
                throw std::overflow_error("bridge: a coordinate past +-2^60");
            }
            paths[r].emplace_back(x[at], y[at]);
        }
    }
    Paths64 joined;
    if (stitch) {
        joined = join_at_points(std::move(paths));
    } else {
        // merge_added's answer of one outer: split and walked, not stitched
        std::vector<Point64> shared;
        joined = split_edges_at_vertices(paths, shared) ? walk_joined_boundary(paths, shared) : std::move(paths);
    }
    for (const Path64& p : joined) {
        for (const Point64& v : p) {
            out_x.push_back(v.x);
            out_y.push_back(v.y);
        }
        out_sizes.push_back(static_cast<int64_t>(p.size()));
    }
}

// The merge's own mend of a row or column traced out and back
// (untrace_doubled_runs), for other readers of a Clipper2 answer (exact.hpp).
bool mend_rows_traced_twice(Paths64& paths) { return untrace_doubled_runs(paths); }

}  // namespace davinci::bridge
