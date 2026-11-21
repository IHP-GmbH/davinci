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

#include "hier/lift_clip.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "bridge/exact.hpp"

namespace davinci::hier {

namespace {

constexpr unsigned kSubject = 1u, kIntruder = 2u;

// The process's peak resident set so far, MiB (the study switch's reading;
// -1 where /proc is not there).
double peak_mib() {
    std::FILE* f = std::fopen("/proc/self/status", "r");
    if (f == nullptr) return -1;
    char line[256];
    double kib = -1;
    while (std::fgets(line, sizeof line, f) != nullptr) {
        if (std::sscanf(line, "VmHWM: %lf", &kib) == 1) break;
    }
    std::fclose(f);
    return kib / 1024.0;
}
// A context of more boxes than this is tested through a box grid.
constexpr std::size_t kContextGrid = 64;
// A cell placed this many times (array members counted) or more has its
// context gathered across the team.
constexpr i64 kSplitMembers = 256;
// A cell placed at most this many times (array members counted) keeps no
// context: what reaches it from outside is asked of its placements directly.
constexpr i64 kDirectMembers = 4;
// The own answers run in batches of this many rows, each batch's outcomes
// applied (in row order) before the next starts: the answers in flight stay
// bounded, whatever the layer's size.
constexpr std::size_t kOwnBatch = 4096;
// A piece (a stored row, or a piece lifted into a parent) over more intruder
// vertices than this is answered after its batch's parallel pass IN TILES of
// about kTileVertices intruder vertices each, the tiles of all such pieces of
// the batch across the team: a power plate over every contact of its cell
// (1.16 M intruder vertices under one OpenTestChip Metal1 row) is one exact
// boolean with a hole per contact otherwise -- 49 of the lift's 53 s and most
// of its peak. The bound is well above the tile: a tile line cuts the answer
// there, so a piece tiled for no need comes back in more pieces (OpenTestChip
// Activ - GatPoly with a bound of 2^12: 3x the rows of the untiled answer, every
// finger strip cut at the tile lines).
constexpr i64 kBigPieceVertices = i64{1} << 16;
constexpr i64 kTileVertices = i64{1} << 12;

// Rings in one frame, back to back.
struct Rings {
    std::vector<i64> x, y, sizes;
    void clear() { x.clear(), y.clear(), sizes.clear(); }
    std::size_t count() const { return sizes.size(); }
};

// The bounding box of the `n` vertices of `r` from `first_vertex` (empty for
// n == 0). O(n).
Box ring_box(const Rings& r, std::size_t first_vertex, i64 n) {
    Box b;
    for (i64 v = 0; v < n; ++v) {
        const i64 x = r.x[first_vertex + static_cast<std::size_t>(v)], y = r.y[first_vertex + static_cast<std::size_t>(v)];
        b.add(Box{x, y, x, y});
    }
    return b;
}

// One intruder row's vertices placed by `t`, appended to `out`.
void place_row(const LayerIndex& li, i32 row, const Trans& t, Rings& out) {
    const i64 v0 = li.voff[static_cast<std::size_t>(row)], v1 = li.voff[static_cast<std::size_t>(row) + 1];
    for (i64 v = v0; v < v1; ++v) {
        i64 x, y;
        t.apply(li.vx(v), li.vy(v), x, y);
        out.x.push_back(x);
        out.y.push_back(y);
    }
    out.sizes.push_back(v1 - v0);
}

// The rings of `r` merged by the geometry core's exact merge (each ring's way
// round read from its own area), tagged with layer `key`.
geometry::LayerPolygons merged(const Rings& r, std::uint32_t key) {
    bridge::RingSpans<int64_t> spans;
    spans.x = r.x.data();
    spans.y = r.y.data();
    spans.sizes = r.sizes.data();
    spans.ring_count = r.sizes.size();
    spans.vertex_count = r.x.size();
    spans.clockwise = false;
    return bridge::exact_merge_spans(spans, key);
}

// `from`'s rings appended to `to`. O(vertices of from).
void append_rings(Rings& to, const Rings& from) {
    to.x.insert(to.x.end(), from.x.begin(), from.x.end());
    to.y.insert(to.y.end(), from.y.begin(), from.y.end());
    to.sizes.insert(to.sizes.end(), from.sizes.begin(), from.sizes.end());
}

// A ring stream's rings (the exact boolean's answer) appended to `to`.
void append(Rings& to, const bridge::RingStream& from) {
    to.x.insert(to.x.end(), from.x.begin(), from.x.end());
    to.y.insert(to.y.end(), from.y.begin(), from.y.end());
    to.sizes.insert(to.sizes.end(), from.sizes.begin(), from.sizes.end());
}

// One horizontal edge of a rectilinear ring, clipped to a piece's box, for the
// slab sweep: it spans x0 < x1 at height y and moves the winding of the points
// below it by `piece` (an edge of the piece) or `intruder` (of an intruder).
struct HorizontalEdge {
    i64 x0, x1, y;
    int piece, intruder;
};

// The horizontal edges of `rings`, clipped to `box`, appended to `out` with
// their winding weight on the piece's side (`is_piece`) or the intruders'. A
// ring's edges weigh +1 left to right when the ring is clockwise and -1 when it
// is not, so every ring's inside counts +1 whichever way it runs (a mirrored
// placement reverses an intruder's traversal) and overlapping rings add up. An
// edge at or below box.y0 moves no point of the box and is dropped; one above
// box.y1 moves the whole column below it and is lowered to box.y1. False when
// an edge is neither horizontal nor vertical, or a coordinate lies past +-2^40
// (the exact boolean answers those): within that reach the ring's area, taken
// from its first vertex, cannot overflow -- each term is under 2^82 and a ring
// would need 2^44 vertices to pass 2^126. O(vertices).
bool horizontal_edges(const Rings& rings, const Box& box, bool is_piece, std::vector<HorizontalEdge>& out) {
    constexpr i64 kReach = i64{1} << 40;
    std::size_t at = 0;
    for (std::size_t r = 0; r < rings.count(); ++r) {
        const std::size_t n = static_cast<std::size_t>(rings.sizes[r]);
        const i64* x = rings.x.data() + at;
        const i64* y = rings.y.data() + at;
        __int128 twice_area = 0;  // positive counter-clockwise
        for (std::size_t v = 0; v < n; ++v) {
            const std::size_t w = v + 1 == n ? 0 : v + 1;
            if (x[v] != x[w] && y[v] != y[w]) return false;
            if (x[v] > kReach || x[v] < -kReach || y[v] > kReach || y[v] < -kReach) return false;
            twice_area += static_cast<__int128>(x[v] - x[0]) * (y[w] - y[0]) -
                          static_cast<__int128>(x[w] - x[0]) * (y[v] - y[0]);
        }
        const int clockwise = twice_area < 0 ? 1 : -1;
        for (std::size_t v = 0; v < n; ++v) {
            const std::size_t w = v + 1 == n ? 0 : v + 1;
            if (y[v] != y[w] || x[v] == x[w] || y[v] <= box.y0) continue;
            const i64 lo = std::max(std::min(x[v], x[w]), box.x0), hi = std::min(std::max(x[v], x[w]), box.x1);
            if (lo >= hi) continue;
            const int weight = (x[w] > x[v] ? 1 : -1) * clockwise;
            out.push_back(HorizontalEdge{lo, hi, std::min(y[v], box.y1), is_piece ? weight : 0, is_piece ? 0 : weight});
        }
        at += n;
    }
    return true;
}

// A rectangle as the exact boolean writes a rectangle answer: clockwise, from
// its bottom-right corner.
void push_rectangle(const Box& b, Rings& out) {
    out.x.insert(out.x.end(), {b.x1, b.x0, b.x0, b.x1});
    out.y.insert(out.y.end(), {b.y0, b.y0, b.y1, b.y1});
    out.sizes.push_back(4);
}

using Interval = std::pair<i64, i64>;

// THE RECTANGLES OF ONE ANSWER as the slabs go by, left to right: the open
// ones (a y-interval and the x it opened at, sorted by interval) and the
// closed ones.
struct SlabRuns {
    std::vector<std::pair<Interval, i64>> open, next;
    std::vector<Box> done;

    // The slab starting at `x` holds `now` (sorted, pairwise apart): a run
    // whose interval is in it goes on, any other closes at x, an interval not
    // yet running opens at x. O(open + now).
    void advance(const std::vector<Interval>& now, i64 x) {
        next.clear();
        std::size_t i = 0, j = 0;
        while (i < open.size() || j < now.size()) {
            if (j == now.size() || (i < open.size() && open[i].first < now[j])) {
                const Interval iv = open[i].first;
                done.push_back(Box{open[i].second, iv.first, x, iv.second});
                ++i;
            } else if (i == open.size() || now[j] < open[i].first) {
                next.emplace_back(now[j], x);
                ++j;
            } else {
                next.push_back(open[i]);
                ++i;
                ++j;
            }
        }
        open.swap(next);
    }
};

// THE RECTILINEAR PATH: a piece and intruders whose edges are all horizontal
// or vertical, answered without the exact boolean -- the case of almost every
// piece of a device derivation (an active rectangle cut by gate fingers),
// where the exact boolean's two merges and its sweep cost far more than the
// answer (measured on OpenTestChip's Activ - GatPoly lift: ~0.4 ms a call for
// a 4-vertex piece against ~10 rectangles; the lift 8x faster through this
// path, the same rings). The piece's box is cut into vertical
// slabs at every edge end, swept left to right; in each slab the horizontal
// edges spanning it, walked from the top down, give the piece's and the
// intruders' winding over each y-interval (a point is covered when its winding
// is not zero); a run of slabs with the same interval is one rectangle (of the
// NOT where the piece is covered and the intruders are not, of the AND where
// both are). Exact: integer coordinates, no arithmetic on them.
// When the rectangles of an answer are apart from each other (no shared edge
// or corner) they are exactly the polygons the exact boolean writes; where
// they touch (an L or U shape, a plate with holes) they are a HOLE-FREE CUT of
// the same area, which the exact boolean would write as fewer polygons, a
// plate's holes keyholed into its ring (OpenTestChip Metal1 - Cont: 1.87 M
// holes keyholed into 10,432 rings). The answer's form is free -- the lift's
// layer is registered raw (not clean), so every reader merges it -- and the
// cut is the form release 1.2.0's lift gave too.
// Returns false, `and_out` and `rest` untouched, for an edge that is neither
// horizontal nor vertical, a coordinate past +-2^40, a piece without area,
// and when the sweep's work (edges summed over the slabs) passes a budget
// linear in their number -- many edges spanning many slabs -- so the caller
// answers it exactly. Otherwise appends the NOT to `rest` and (want_and) the
// AND to `and_out`, and returns true.
// Cost: O(w log w) for w = the sweep's work, at most 32 (e + 16) for e edges.
bool rectilinear_answer(const Rings& piece, const Rings& intr, bool want_and, Rings& and_out, Rings& rest) {
    Box p;
    std::size_t at = 0;
    for (std::size_t r = 0; r < piece.count(); ++r) {
        p.add(ring_box(piece, at, piece.sizes[r]));
        at += static_cast<std::size_t>(piece.sizes[r]);
    }
    if (!p.has_area()) return false;
    std::vector<HorizontalEdge> edges;
    if (!horizontal_edges(piece, p, true, edges) || !horizontal_edges(intr, p, false, edges)) return false;
    std::vector<i64> xs{p.x0, p.x1};
    xs.reserve(2 * edges.size() + 2);
    for (const HorizontalEdge& e : edges) {
        xs.push_back(e.x0);
        xs.push_back(e.x1);
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    std::sort(edges.begin(), edges.end(), [](const HorizontalEdge& a, const HorizontalEdge& b) { return a.x0 < b.x0; });
    const std::size_t budget = 32 * (edges.size() + 16);
    std::size_t work = 0, entering = 0;
    std::vector<std::size_t> active;  // the edges spanning the current slab
    SlabRuns runs[2];                 // [0] NOT, [1] AND
    std::vector<Interval> found[2];
    for (std::size_t k = 0; k + 1 < xs.size(); ++k) {
        // every edge end is a slab line, so an edge spans a slab exactly when
        // x0 <= the slab's left line < x1
        active.erase(std::remove_if(active.begin(), active.end(), [&](std::size_t c) { return edges[c].x1 <= xs[k]; }),
                     active.end());
        while (entering < edges.size() && edges[entering].x0 <= xs[k]) active.push_back(entering++);
        work += active.size();
        if (work > budget) return false;
        std::sort(active.begin(), active.end(), [&](std::size_t a, std::size_t b) { return edges[a].y > edges[b].y; });
        // top down: the interval (y, top) between two edge heights has the
        // windings of the edges above it; each answer's intervals are united
        // where they meet, then turned bottom up
        found[0].clear();
        found[1].clear();
        int piece_w = 0, intr_w = 0;
        i64 top = p.y1;
        auto close = [&](i64 y) {
            if (y >= top || piece_w == 0) return;
            std::vector<Interval>& to = found[intr_w == 0 ? 0 : 1];
            if (!to.empty() && to.back().first == top) {
                to.back().first = y;
            } else {
                to.emplace_back(y, top);
            }
        };
        for (std::size_t i = 0; i < active.size();) {
            const i64 y = edges[active[i]].y;
            close(y);
            for (; i < active.size() && edges[active[i]].y == y; ++i) {
                piece_w += edges[active[i]].piece;
                intr_w += edges[active[i]].intruder;
            }
            top = std::min(top, y);
        }
        close(p.y0);
        std::reverse(found[0].begin(), found[0].end());
        std::reverse(found[1].begin(), found[1].end());
        runs[0].advance(found[0], xs[k]);
        if (want_and) runs[1].advance(found[1], xs[k]);
    }
    runs[0].advance({}, xs.back());
    if (want_and) runs[1].advance({}, xs.back());
    for (int which = 0; which < 2; ++which) {
        std::vector<Box>& done = runs[which].done;
        std::sort(done.begin(), done.end(), [](const Box& a, const Box& b) {
            return std::tie(a.x0, a.y0) < std::tie(b.x0, b.y0);
        });
        for (const Box& b : done) push_rectangle(b, which == 0 ? rest : and_out);
    }
    return true;
}

// A piece answered against the intruder rings `intr` (same frame): its AND
// with their union into `and_out` (when asked), what is left into `rest`.
// Met by nothing, the piece is its own remainder, untouched. Rectilinear
// input goes through the slab sweep unless `exact_only` (a study switch);
// the rest through the geometry core's exact boolean. Returns whether the exact
// boolean answered.
bool answer(const Rings& piece, const Rings& intr, bool want_and, std::uint32_t key, bool exact_only,
            Rings& and_out, Rings& rest) {
    and_out.clear();
    rest.clear();
    if (intr.count() == 0) {
        rest = piece;
        return false;
    }
    if (!exact_only && rectilinear_answer(piece, intr, want_and, and_out, rest)) return false;
    const geometry::LayerPolygons a = merged(piece, key);
    const geometry::LayerPolygons b = merged(intr, key);
    bridge::RingStream got;
    if (want_and) {
        bridge::rings_from_layer_polygons(bridge::exact_boolean(a, &b, bridge::ExactOp::And, key), got);
        append(and_out, got);
    }
    bridge::rings_from_layer_polygons(bridge::exact_boolean(a, &b, bridge::ExactOp::Not, key), got);
    append(rest, got);
    return true;
}

// A piece waiting in a cell: its rings in that cell's frame, and the placement
// member it came up through (-1: a stored row of the cell itself).
struct Piece {
    Rings rings;
    i32 via_place = -1;
    i64 via_member = 0;
};

// What one piece's answer in a cell produced: the AND emitted there, the NOT
// emitted there, and the copies lifted to each parent -- applied in a fixed
// order after the parallel pass, so the answer never depends on the threads.
struct Outcome {
    Rings and_out, not_out;
    std::vector<std::pair<i32, Piece>> lifted;
};

// THE PIECES WAITING IN ONE CELL, as columns: each a ring and the placement
// member it came up through. Columns rather than a Piece each (three vectors
// apiece), and filled by the thread that applies outcomes: the pieces a worker
// made are copied in and freed at once, so the workers' heaps stay as small as
// one batch -- a pool of 333 k pieces kept as Pieces left ~250 MiB resident in
// the twelve workers' heaps after the OpenTestChip GatPoly & Activ lift, which
// a trim does not return (glibc trims only the main heap's top). 16 B a
// vertex, 20 B a piece.
struct Pool {
    Rings rings;
    std::vector<i32> via_place;
    std::vector<i64> via_member;

    std::size_t count() const { return rings.count(); }

    // `p`'s rings appended, all with its placement member. A lifted piece is
    // ONE ring (settle lifts ring by ring); a piece of several rings -- a ring
    // with its holes as further rings -- would come back from `take` as
    // separate pieces, each read solid, so it is refused.
    void add(const Piece& p) {
        if (p.rings.count() != 1) throw std::logic_error("lift: a pooled piece must be one ring");
        append_rings(rings, p.rings);
        via_place.insert(via_place.end(), p.rings.count(), p.via_place);
        via_member.insert(via_member.end(), p.rings.count(), p.via_member);
    }

    // Pieces [from, from + n) as Pieces, one ring each; `first_vertex` is
    // piece `from`'s first vertex and comes back past the last one taken.
    std::vector<Piece> take(std::size_t from, std::size_t n, std::size_t& first_vertex) const {
        std::vector<Piece> out(n);
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t r = from + k;
            const std::size_t m = static_cast<std::size_t>(rings.sizes[r]);
            Piece& p = out[k];
            p.rings.x.assign(rings.x.begin() + static_cast<std::ptrdiff_t>(first_vertex),
                             rings.x.begin() + static_cast<std::ptrdiff_t>(first_vertex + m));
            p.rings.y.assign(rings.y.begin() + static_cast<std::ptrdiff_t>(first_vertex),
                             rings.y.begin() + static_cast<std::ptrdiff_t>(first_vertex + m));
            p.rings.sizes.assign(1, static_cast<i64>(m));
            p.via_place = via_place[r];
            p.via_member = via_member[r];
            first_vertex += m;
        }
        return out;
    }
};

class Lift {
public:
    Lift(const Index& index, i64 top, bool want_and, bool want_not, std::uint32_t key, int threads)
        : index_(index), subj_(index.layer(0)), intr_(index.layer(1)), top_(top), and_(want_and),
          not_(want_not), key_(key), threads_(threads > 0 ? threads : omp_get_max_threads()) {}

    void run(LiftAnswer& out);

private:
    const Index& index_;
    const LayerIndex& subj_;
    const LayerIndex& intr_;
    const i64 top_;
    const bool and_, not_;
    const std::uint32_t key_;
    const int threads_;
    std::vector<std::uint8_t> reached_;
    // per cell: at most kDirectMembers placement paths up to the nearest cell
    // that keeps a context (no context of its own; `outside` asks them)
    std::vector<std::uint8_t> direct_;
    std::vector<std::vector<std::pair<i32, i32>>> parents_;  // per cell: (parent, placement)
    // THE CONTEXTS, of the cells that are not direct: per cell, the boxes of
    // the outside intruders reaching it, in its frame, clipped to its footprint
    // and without repeats; built before the own pass for the cells it reads
    // (prebuild_contexts), on first use for any other; dropped once the cell's
    // pool is answered (the other readers -- its children's contexts and its
    // direct descendants' `outside` -- are done by then: their pools are
    // answered first, bottom up)
    mutable std::vector<std::vector<Box>> ctx_;
    mutable std::vector<BoxGrid> ctx_grid_;
    std::unique_ptr<std::once_flag[]> ctx_once_;
    std::vector<Pool> pool_;                                  // per cell, lifted pieces to answer
    // the study switch's counts (DAVINCI_LIFT_PROFILE): contexts built, their
    // boxes, the most boxes alive at once, the largest pool
    mutable std::atomic<i64> ctx_built_{0}, ctx_boxes_{0}, ctx_live_{0}, ctx_peak_{0}, ctx_ns_{0};
    std::size_t pool_peak_ = 0;
    i64 large_rows_ = 0, large_cost_ = 0, large_max_ = 0, own_rows_ = 0;
    double hwm_own_ = 0, hwm_lift_ = 0;
    double own_s_ = 0, large_s_ = 0, lift_s_ = 0, ctx_s_ = 0;
    LiftAnswer* out_ = nullptr;
    // the large-piece bound and the tile size in intruder vertices
    // (kBigPieceVertices, kTileVertices; DAVINCI_LIFT_BIG / DAVINCI_LIFT_TILE
    // set them for a study)
    i64 big_vertices_ = kBigPieceVertices, tile_vertices_ = kTileVertices;
    // every piece through the exact boolean (DAVINCI_LIFT_EXACT, a study and
    // test switch: the slab sweep's answers compared with the exact ones)
    bool exact_only_ = false;
    // pieces the exact boolean answered (the profile line; a test reads it to
    // see the sweep take the rectilinear ones)
    mutable std::atomic<i64> exact_calls_{0};

    // `answer` for this lift's operation, counting the exact booleans.
    void answer_here(const Rings& piece, const Rings& intr, Rings& and_out, Rings& rest) const {
        if (answer(piece, intr, and_, key_, exact_only_, and_out, rest)) exact_calls_ += 1;
    }

    const Box& footprint(i32 cell) const { return subj_.sub_bb[static_cast<std::size_t>(cell)]; }

    // Every intruder row under `root` whose box shares area with `q` (root
    // frame), the subtree a member path excludes skipped, placed into the
    // root's frame. A row that only touches `q` along an edge or at a corner
    // cannot change an AND or a NOT of what lies in `q`, so it is left out.
    void intruders(i32 root, const Box& q, i32 excl_place, i64 excl_member, Rings& out) const {
        out.clear();
        Step excl{excl_place, excl_member};
        index_.query(root, q, kIntruder, excl_place >= 0 ? &excl : nullptr, excl_place >= 0 ? 1 : 0,
                     [&](int, i32 row, const Trans& to_root) {
                         if (to_root.apply(intr_.bbox[static_cast<std::size_t>(row)]).overlaps(q)) {
                             place_row(intr_, row, to_root, out);
                         }
                     });
    }

    // Whether an outside intruder of `cell` (`outside`) shares area with box
    // `b`. Touching is not enough: an intruder that only meets a piece along
    // its border leaves the piece's answer as it is, and lifting the piece for
    // it would copy it into every placement of the cell for nothing (on
    // OpenTestChip, Activ - GatPoly lifted 2.4x the rows that way).
    bool touched(i32 cell, const Box& b) const {
        bool hit = false;
        outside(cell, b, [&](const Box& c) { hit = hit || c.overlaps(b); });
        return hit;
    }

    // Every box (in `cell`'s frame) of an intruder from OUTSIDE `cell`'s
    // subtree that touches box `q`, in any placement of the cell, handed to
    // `found` (a box may come more than once; it may only touch `q`, callers
    // test what they need). A cell placed many times reads its context; one
    // placed at most kDirectMembers times has none and asks its placements
    // directly: in each parent, the parent's intruder rows outside that
    // member, then what reaches the parent from outside (recursively). Such a
    // cell's context would hold every intruder over its footprint -- 2.07 M
    // boxes for the core of Arlet6502 under Metal1 - Cont, built by one thread
    // -- where these queries are each a few boxes, run by every thread.
    void outside(i32 cell, const Box& q, const std::function<void(const Box&)>& found) const {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (cell == top_) return;
        if (!direct_[c]) {
            const std::vector<Box>& ctx = context(cell);
            const BoxGrid& grid = ctx_grid_[c];
            if (grid.built()) {
                grid.query(q, [&](i32 k) { found(ctx[static_cast<std::size_t>(k)]); });
            } else {
                for (const Box& box : ctx) {
                    if (box.touches(q)) found(box);
                }
            }
            return;
        }
        for (const auto& [parent, place] : parents_[c]) {
            const Placement& pl = index_.placement(place);
            for (i64 m = 0; m < pl.members(); ++m) {
                const Trans t = pl.member(m);
                const Trans back = inverse(t);
                const Box up = t.apply(q);
                Step excl{place, m};
                index_.query(parent, up, kIntruder, &excl, 1, [&](int, i32 row, const Trans& to_parent) {
                    found(back.apply(to_parent.apply(intr_.bbox[static_cast<std::size_t>(row)])));
                });
                outside(parent, up, [&](const Box& box) { found(back.apply(box)); });
            }
        }
    }

    // The cell's context boxes, built once (thread safe; the first caller builds).
    const std::vector<Box>& context(i32 cell) const {
        std::call_once(ctx_once_[static_cast<std::size_t>(cell)], [&] { build_context(cell); });
        return ctx_[static_cast<std::size_t>(cell)];
    }

    // The intruder vertices under `cell`'s subtree whose boxes share area with
    // box `q` (the rows `intruders` would place).
    i64 intruder_vertices(i32 cell, const Box& q) const {
        i64 n = 0;
        index_.query(cell, q, kIntruder, nullptr, 0, [&](int, i32 row, const Trans& to_cell) {
            if (to_cell.apply(intr_.bbox[static_cast<std::size_t>(row)]).overlaps(q)) {
                n += intr_.voff[static_cast<std::size_t>(row) + 1] - intr_.voff[static_cast<std::size_t>(row)];
            }
        });
        return n;
    }

    // Rings `r` (in `cell`'s frame) appended to the AND or the NOT answer,
    // each attributed to `cell`.
    void emit(bool is_and, const Rings& r, i32 cell) {
        bridge::RingStream& to = is_and ? out_->and_rings : out_->not_rings;
        std::vector<i64>& cells = is_and ? out_->and_cell : out_->not_cell;
        to.x.insert(to.x.end(), r.x.begin(), r.x.end());
        to.y.insert(to.y.end(), r.y.begin(), r.y.end());
        to.sizes.insert(to.sizes.end(), r.sizes.begin(), r.sizes.end());
        cells.insert(cells.end(), r.sizes.size(), cell);
    }

    void build_parents();
    void build_context(i32 cell) const;
    void prebuild_contexts(const std::vector<i32>& top_down, const std::function<void(std::function<void()>)>& guarded,
                           std::exception_ptr& failure) const;
    void release_context(i32 cell);
    void own_answers(const std::vector<i32>& top_down, const std::function<void(std::function<void()>)>& guarded,
                     std::exception_ptr& failure);
    void settle(const Rings& rest, i32 cell, Outcome& o) const;
    void answer_piece(const Piece& p, i32 cell, Outcome& o) const;
    struct Tiling;
    Tiling tiling(const Piece& p, i64 cost) const;
    void answer_tile(const Piece& p, const Tiling& plan, i64 t, i32 cell, Outcome& o) const;
    void answer_batch(const std::vector<Piece>& pieces, const std::vector<i32>& cells, std::vector<Outcome>& got,
                      const std::function<void(std::function<void()>)>& guarded, std::exception_ptr& failure);
    void apply(Outcome& o, i32 cell);
};

// Per cell, its (parent, placement) pairs, and which cells the top reaches;
// cells outside the top's tree take no part. O(cells + placements).
void Lift::build_parents() {
    const i64 n = index_.cell_count();
    parents_.assign(static_cast<std::size_t>(n), {});
    reached_.assign(static_cast<std::size_t>(n), 0);
    std::vector<i32> stack;
    if (top_ >= 0 && top_ < n) {
        reached_[static_cast<std::size_t>(top_)] = 1;
        stack.push_back(static_cast<i32>(top_));
    }
    while (!stack.empty()) {
        const i32 c = stack.back();
        stack.pop_back();
        for (i64 p = index_.placements_begin(c); p < index_.placements_end(c); ++p) {
            const i32 child = index_.placement(static_cast<i32>(p)).child;
            parents_[static_cast<std::size_t>(child)].emplace_back(c, static_cast<i32>(p));
            if (!reached_[static_cast<std::size_t>(child)]) {
                reached_[static_cast<std::size_t>(child)] = 1;
                stack.push_back(child);
            }
        }
    }
    // DIRECT CELLS, parents first: a cell's paths up to the nearest cell that
    // keeps a context are its members in each parent, times the parent's own
    // paths when the parent is direct too -- so a chain of cells each placed
    // a few times does not multiply the queries `outside` makes (4 x 4 x ...).
    direct_.assign(static_cast<std::size_t>(n), 0);
    std::vector<i64> paths(static_cast<std::size_t>(n), 0);
    std::vector<i32> top_down = index_.bottom_up_order();
    std::reverse(top_down.begin(), top_down.end());
    for (i32 cell : top_down) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (!reached_[c] || cell == top_) continue;
        i64 count = 0;
        for (const auto& [parent, place] : parents_[c]) {
            const std::size_t pc = static_cast<std::size_t>(parent);
            const i64 up = (direct_[pc] && parent != top_) ? paths[pc] : 1;
            count += index_.placement(place).members() * up;
            if (count > kDirectMembers) break;
        }
        paths[c] = count;
        direct_[c] = count <= kDirectMembers ? 1 : 0;
    }
}

// ONE CELL'S CONTEXT: what reaches its footprint from outside its subtree, in
// any placement -- for each member e of each placement of the cell in a parent
// P, the intruder rows of P's subtree outside e over the placed footprint, and
// what reaches P from outside (`outside(P)`: its context, or for a direct P its
// own placements, asked) -- as boxes in the cell's frame,
// clipped to the footprint (every piece of the cell lies inside it, so a box
// shares area with a piece's box exactly when its clipped part does) and
// without repeats. A box whose clipped part has no area -- a neighbour's
// intruder abutting the footprint -- reaches no piece and is not kept.
//
// The placement members are walked as one range; with kSplitMembers or more of
// them, and not already inside a parallel region, across the team (each
// thread gathering its own boxes, the sort below making the order theirs
// regardless): built by one thread while the others waited on it, a large
// context kept the lift from scaling. Never called for a cell placed at most
// kDirectMembers times (`outside` asks its placements instead). Cost: one
// index query per member (plus what reaches the parent), then a sort.
void Lift::build_context(i32 cell) const {
    const std::size_t c = static_cast<std::size_t>(cell);
    if (!reached_[c] || cell == top_ || footprint(cell).empty()) return;
    const auto from = std::chrono::steady_clock::now();
    const Box fp = footprint(cell);
    const std::vector<std::pair<i32, i32>>& ups = parents_[c];
    // every parent's context first (each built once, here or earlier), and
    // where each placement's members start in the one range
    std::vector<i64> first(ups.size() + 1, 0);
    for (std::size_t k = 0; k < ups.size(); ++k) {
        if (!direct_[static_cast<std::size_t>(ups[k].first)]) context(ups[k].first);
        first[k + 1] = first[k] + index_.placement(ups[k].second).members();
    }
    const i64 total = first.back();
    // the boxes member `item` of the range brings, appended to `boxes`
    auto gather = [&](i64 item, std::vector<Box>& boxes) {
        const std::size_t k =
            static_cast<std::size_t>(std::upper_bound(first.begin(), first.end(), item) - first.begin()) - 1;
        const auto& [parent, place] = ups[k];
        const i64 m = item - first[k];
        auto keep = [&](const Box& b) {
            const Box clipped = b.clipped(fp);
            if (clipped.has_area()) boxes.push_back(clipped);
        };
        const Trans t = index_.placement(place).member(m);
        const Trans back = inverse(t);
        const Box q = t.apply(fp);
        Step excl{place, m};
        index_.query(parent, q, kIntruder, &excl, 1, [&](int, i32 row, const Trans& to_parent) {
            keep(back.apply(to_parent.apply(intr_.bbox[static_cast<std::size_t>(row)])));
        });
        outside(parent, q, [&](const Box& b) { keep(back.apply(b)); });
    };
    std::vector<Box> boxes;
    if (total >= kSplitMembers && threads_ > 1 && !omp_in_parallel()) {
        std::vector<std::vector<Box>> part(static_cast<std::size_t>(threads_));
        std::exception_ptr failure;
        std::mutex failure_lock;
#pragma omp parallel num_threads(threads_)
        {
            std::vector<Box>& mine = part[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 64)
            for (i64 item = 0; item < total; ++item) {
                try {
                    gather(item, mine);
                } catch (...) {
                    std::lock_guard<std::mutex> hold(failure_lock);
                    if (!failure) failure = std::current_exception();
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
        std::size_t n = 0;
        for (const auto& p : part) n += p.size();
        boxes.reserve(n);
        for (auto& p : part) {
            boxes.insert(boxes.end(), p.begin(), p.end());
            std::vector<Box>().swap(p);
        }
    } else {
        for (i64 item = 0; item < total; ++item) gather(item, boxes);
    }
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        return std::tie(a.x0, a.y0, a.x1, a.y1) < std::tie(b.x0, b.y0, b.x1, b.y1);
    });
    boxes.erase(std::unique(boxes.begin(), boxes.end()), boxes.end());
    boxes.shrink_to_fit();
    const i64 kept = static_cast<i64>(boxes.size());
    ctx_built_ += 1;
    ctx_boxes_ += kept;
    const i64 live = (ctx_live_ += kept);
    for (i64 seen = ctx_peak_.load(); live > seen && !ctx_peak_.compare_exchange_weak(seen, live);) {
    }
    ctx_[c] = std::move(boxes);
    if (ctx_[c].size() > kContextGrid) ctx_grid_[c].build(ctx_[c].data(), nullptr, static_cast<i64>(ctx_[c].size()));
    ctx_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - from).count();
}

// THE CONTEXTS THE OWN PASS READS, built before it: every cell holding subject
// rows and every ancestor of one (a child's context reads its parents'), level
// by level from the top, so a parent is always complete before its children
// ask. Within a level the cells of kSplitMembers placement members or more go
// one at a time, each across the team; the others side by side, one per
// thread. (Built lazily inside the own pass instead, a large context was built
// by one thread while the rest waited on its call_once.) Cells placed at most
// kDirectMembers times have no context and are skipped.
void Lift::prebuild_contexts(const std::vector<i32>& top_down,
                             const std::function<void(std::function<void()>)>& guarded,
                             std::exception_ptr& failure) const {
    const std::size_t n = parents_.size();
    std::vector<std::uint8_t> needed(n, 0);
    for (auto it = top_down.rbegin(); it != top_down.rend(); ++it) {  // children before parents
        const std::size_t c = static_cast<std::size_t>(*it);
        if (!reached_[c]) continue;
        if (subj_.cell_off[c + 1] > subj_.cell_off[c]) needed[c] = 1;
        if (!needed[c]) continue;
        for (const auto& up : parents_[c]) needed[static_cast<std::size_t>(up.first)] = 1;
    }
    std::vector<i64> depth(n, 0);
    std::vector<std::vector<i32>> levels;
    for (i32 cell : top_down) {  // parents before children
        const std::size_t c = static_cast<std::size_t>(cell);
        if (!reached_[c]) continue;
        for (const auto& up : parents_[c]) depth[c] = std::max(depth[c], depth[static_cast<std::size_t>(up.first)] + 1);
        if (!needed[c] || cell == top_ || direct_[c]) continue;
        if (levels.size() <= static_cast<std::size_t>(depth[c])) levels.resize(static_cast<std::size_t>(depth[c]) + 1);
        levels[static_cast<std::size_t>(depth[c])].push_back(cell);
    }
    for (const std::vector<i32>& level : levels) {
        std::vector<i32> small;
        for (i32 cell : level) {
            i64 members = 0;
            for (const auto& up : parents_[static_cast<std::size_t>(cell)]) members += index_.placement(up.second).members();
            if (members >= kSplitMembers) {
                context(cell);
            } else {
                small.push_back(cell);
            }
        }
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
        for (i64 k = 0; k < static_cast<i64>(small.size()); ++k) {
            guarded([&] { context(small[static_cast<std::size_t>(k)]); });
        }
        if (failure) std::rethrow_exception(failure);
    }
}

// `cell`'s context dropped (its pool is answered; nothing reads it again).
void Lift::release_context(i32 cell) {
    const std::size_t c = static_cast<std::size_t>(cell);
    ctx_live_ -= static_cast<i64>(ctx_[c].size());
    std::vector<Box>().swap(ctx_[c]);
    ctx_grid_[c] = BoxGrid{};
}

// A remainder in `cell`: each polygon untouched by the cell's context is the
// NOT answer there; a touched one lifts, a copy per placement of the cell.
void Lift::settle(const Rings& rest, i32 cell, Outcome& o) const {
    const bool top = cell == top_;
    std::size_t at = 0;
    for (std::size_t r = 0; r < rest.count(); ++r) {
        const i64 n = rest.sizes[r];
        const std::size_t from = at;
        at += static_cast<std::size_t>(n);
        if (top || !touched(cell, ring_box(rest, from, n))) {
            if (not_) {
                o.not_out.x.insert(o.not_out.x.end(), rest.x.begin() + static_cast<std::ptrdiff_t>(from),
                                   rest.x.begin() + static_cast<std::ptrdiff_t>(at));
                o.not_out.y.insert(o.not_out.y.end(), rest.y.begin() + static_cast<std::ptrdiff_t>(from),
                                   rest.y.begin() + static_cast<std::ptrdiff_t>(at));
                o.not_out.sizes.push_back(n);
            }
            continue;
        }
        for (const auto& [parent, place] : parents_[static_cast<std::size_t>(cell)]) {
            const Placement& pl = index_.placement(place);
            for (i64 m = 0; m < pl.members(); ++m) {
                const Trans t = pl.member(m);
                Piece up;
                up.via_place = place;
                up.via_member = m;
                up.rings.sizes.assign(1, n);
                up.rings.x.resize(static_cast<std::size_t>(n));
                up.rings.y.resize(static_cast<std::size_t>(n));
                for (std::size_t v = 0; v < static_cast<std::size_t>(n); ++v) {
                    t.apply(rest.x[from + v], rest.y[from + v], up.rings.x[v], up.rings.y[v]);
                }
                if (t.mirrors()) {
                    // A MIRROR REVERSES THE TRAVERSAL: turned back to the store's
                    // clockwise winding, as every stored ring is
                    std::reverse(up.rings.x.begin(), up.rings.x.end());
                    std::reverse(up.rings.y.begin(), up.rings.y.end());
                }
                o.lifted.emplace_back(parent, std::move(up));
            }
        }
    }
}

// One piece in `cell`: AND with the intruders it meets there (outside the
// placement it came up through) is emitted here; the remainder settles.
void Lift::answer_piece(const Piece& p, i32 cell, Outcome& o) const {
    Box b;
    std::size_t at = 0;
    for (std::size_t r = 0; r < p.rings.count(); ++r) {
        b.add(ring_box(p.rings, at, p.rings.sizes[r]));
        at += static_cast<std::size_t>(p.rings.sizes[r]);
    }
    Rings intr, and_out, rest;
    intruders(cell, b, p.via_place, p.via_member, intr);
    answer_here(p.rings, intr, and_out, rest);
    if (and_ && and_out.count()) o.and_out = std::move(and_out);
    if (rest.count()) settle(rest, cell, o);
}

// HOW A LARGE PIECE IS TILED: its box cut into side x side tiles of tw x th
// (the last row and column clipped to the box), and the piece merged once for
// the clips of all its tiles.
struct Lift::Tiling {
    Box box;
    i64 side = 1, tw = 1, th = 1;
    geometry::LayerPolygons whole;
    i64 tiles() const { return side * side; }
};

// The tiling of piece `p` whose box reaches `cost` intruder vertices: about
// one tile per tile_vertices_ of them, square-ish in the piece's box.
Lift::Tiling Lift::tiling(const Piece& p, i64 cost) const {
    Tiling plan;
    std::size_t at = 0;
    for (std::size_t r = 0; r < p.rings.count(); ++r) {
        plan.box.add(ring_box(p.rings, at, p.rings.sizes[r]));
        at += static_cast<std::size_t>(p.rings.sizes[r]);
    }
    const i64 want = std::max<i64>(1, (cost + tile_vertices_ - 1) / tile_vertices_);
    while (plan.side * plan.side < want) ++plan.side;
    const Box& b = plan.box;
    plan.tw = std::max<i64>(1, (b.x1 - b.x0 + plan.side - 1) / plan.side);
    plan.th = std::max<i64>(1, (b.y1 - b.y0 + plan.side - 1) / plan.side);
    plan.whole = merged(p.rings, key_);
    return plan;
}

// TILE `t` OF A LARGE PIECE: (piece AND tile) against the intruders reaching
// the tile, into `o`. The union over the tiles is the piece's answer, exactly
// (integer tile lines, exact booleans), cut at the tile lines.
void Lift::answer_tile(const Piece& p, const Tiling& plan, i64 t, i32 cell, Outcome& o) const {
    const Box& b = plan.box;
    const i64 x0 = b.x0 + (t % plan.side) * plan.tw, y0 = b.y0 + (t / plan.side) * plan.th;
    const Box tile{x0, y0, std::min(b.x1, x0 + plan.tw), std::min(b.y1, y0 + plan.th)};
    if (!tile.has_area()) return;
    Rings box;
    box.x = {tile.x0, tile.x0, tile.x1, tile.x1};
    box.y = {tile.y0, tile.y1, tile.y1, tile.y0};
    box.sizes = {4};
    bridge::RingStream clipped;
    const geometry::LayerPolygons cut = merged(box, key_);
    bridge::rings_from_layer_polygons(bridge::exact_boolean(plan.whole, &cut, bridge::ExactOp::And, key_), clipped);
    if (clipped.sizes.empty()) return;
    Rings part, intr, and_out, rest;
    append(part, clipped);
    intruders(cell, tile, p.via_place, p.via_member, intr);
    answer_here(part, intr, and_out, rest);
    if (and_ && and_out.count()) o.and_out = std::move(and_out);
    if (rest.count()) settle(rest, cell, o);
}

// One piece's outcome applied in `cell`: its AND and NOT emitted there, its
// lifted copies queued in their parents' pools; `o` left empty.
void Lift::apply(Outcome& o, i32 cell) {
    if (o.and_out.count()) emit(true, o.and_out, cell);
    if (o.not_out.count()) emit(false, o.not_out, cell);
    for (const auto& [parent, piece] : o.lifted) pool_[static_cast<std::size_t>(parent)].add(piece);
    o = Outcome{};
}

// THE OWN ANSWERS: every stored subject row of a reached cell, in its frame --
// in batches (each batch's outcomes applied in row order before the next).
void Lift::own_answers(const std::vector<i32>& top_down, const std::function<void(std::function<void()>)>& guarded,
                       std::exception_ptr& failure) {
    std::vector<i32> rows;
    for (i32 cell : top_down) {
        if (!reached_[static_cast<std::size_t>(cell)]) continue;
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 t = subj_.cell_off[c]; t < subj_.cell_off[c + 1]; ++t) rows.push_back(subj_.cell_rows[static_cast<std::size_t>(t)]);
    }
    auto piece_of = [&](i32 row) {
        Piece p;
        const i64 v0 = subj_.voff[static_cast<std::size_t>(row)], v1 = subj_.voff[static_cast<std::size_t>(row) + 1];
        for (i64 v = v0; v < v1; ++v) {
            p.rings.x.push_back(subj_.vx(v));
            p.rings.y.push_back(subj_.vy(v));
        }
        p.rings.sizes.push_back(v1 - v0);
        return p;
    };
    auto cell_of = [&](i32 row) { return static_cast<i32>(subj_.rows.cell[row]); };
    for (std::size_t first = 0; first < rows.size(); first += kOwnBatch) {
        const std::size_t n = std::min(kOwnBatch, rows.size() - first);
        std::vector<Piece> pieces(n);
        std::vector<i32> cells(n);
        for (std::size_t k = 0; k < n; ++k) {
            pieces[k] = piece_of(rows[first + k]);
            cells[k] = cell_of(rows[first + k]);
        }
        std::vector<Outcome> outcomes(n);
        answer_batch(pieces, cells, outcomes, guarded, failure);
        std::vector<Piece>().swap(pieces);
        for (std::size_t k = 0; k < n; ++k) apply(outcomes[k], cells[k]);
    }
}

// A BATCH of pieces: the small ones across the team; then the large ones (over
// big_vertices_ intruder vertices) in tiles, every tile of every large piece
// one task across the team, each piece's tile outcomes joined in tile order
// (so the answer does not depend on the threads).
void Lift::answer_batch(const std::vector<Piece>& pieces, const std::vector<i32>& cells, std::vector<Outcome>& got,
                        const std::function<void(std::function<void()>)>& guarded, std::exception_ptr& failure) {
    const std::size_t n = pieces.size();
    std::vector<i64> cost(n, 0);
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 8)
    for (i64 k = 0; k < static_cast<i64>(n); ++k) {
        guarded([&] {
            const Piece& p = pieces[static_cast<std::size_t>(k)];
            Box b;
            std::size_t at = 0;
            for (std::size_t r = 0; r < p.rings.count(); ++r) {
                b.add(ring_box(p.rings, at, p.rings.sizes[r]));
                at += static_cast<std::size_t>(p.rings.sizes[r]);
            }
            const i64 c = intruder_vertices(cells[static_cast<std::size_t>(k)], b);
            if (c > big_vertices_) {
                cost[static_cast<std::size_t>(k)] = c;
                return;
            }
            answer_piece(p, cells[static_cast<std::size_t>(k)], got[static_cast<std::size_t>(k)]);
        });
    }
    if (failure) std::rethrow_exception(failure);
    std::vector<std::size_t> large;
    for (std::size_t k = 0; k < n; ++k) {
        if (cost[k] == 0) continue;
        large.push_back(k);
        large_rows_ += 1;
        large_cost_ += cost[k];
        large_max_ = std::max(large_max_, cost[k]);
    }
    if (large.empty()) return;
    const auto large_from = std::chrono::steady_clock::now();
    // IN CHUNKS of a few large pieces per thread, so the merged pieces and the
    // tile outcomes in flight stay bounded however many large pieces a batch
    // holds: per chunk the tilings (each merges its
    // piece once), then one task per tile, `first[j]` the chunk's piece j's
    // first task
    const std::size_t chunk = static_cast<std::size_t>(std::max(16, 4 * threads_));
    for (std::size_t from = 0; from < large.size(); from += chunk) {
        const std::size_t m = std::min(chunk, large.size() - from);
        std::vector<Tiling> plans(m);
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
        for (i64 j = 0; j < static_cast<i64>(m); ++j) {
            guarded([&] {
                const std::size_t k = large[from + static_cast<std::size_t>(j)];
                plans[static_cast<std::size_t>(j)] = tiling(pieces[k], cost[k]);
            });
        }
        if (failure) std::rethrow_exception(failure);
        std::vector<i64> first(m + 1, 0);
        for (std::size_t j = 0; j < m; ++j) first[j + 1] = first[j] + plans[j].tiles();
        std::vector<Outcome> tile_out(static_cast<std::size_t>(first.back()));
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
        for (i64 task = 0; task < first.back(); ++task) {
            guarded([&] {
                const std::size_t j =
                    static_cast<std::size_t>(std::upper_bound(first.begin(), first.end(), task) - first.begin()) - 1;
                const std::size_t k = large[from + j];
                answer_tile(pieces[k], plans[j], task - first[j], cells[k], tile_out[static_cast<std::size_t>(task)]);
            });
        }
        if (failure) std::rethrow_exception(failure);
        std::vector<Tiling>().swap(plans);
        for (std::size_t j = 0; j < m; ++j) {
            Outcome& o = got[large[from + j]];
            for (i64 task = first[j]; task < first[j + 1]; ++task) {
                Outcome& g = tile_out[static_cast<std::size_t>(task)];
                append_rings(o.and_out, g.and_out);
                append_rings(o.not_out, g.not_out);
                for (auto& lifted : g.lifted) o.lifted.push_back(std::move(lifted));
                g = Outcome{};
            }
        }
    }
    large_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - large_from).count();
}

// THE LIFT: the own answers top down in batches, then each cell's pool bottom
// up (a pool is complete once every child ran), the contexts dropped as their
// cells finish; the answer written into `out` in a fixed order, whatever the
// threads. With DAVINCI_LIFT_PROFILE, where the time and the memory went, on
// stderr.
void Lift::run(LiftAnswer& out) {
    out_ = &out;
    // study and test switches, read once per lift (unset: the constants)
    const bool study = std::getenv("DAVINCI_LIFT_PROFILE") != nullptr;
    exact_only_ = std::getenv("DAVINCI_LIFT_EXACT") != nullptr;
    if (const char* v = std::getenv("DAVINCI_LIFT_BIG")) big_vertices_ = std::max<i64>(8, std::atoll(v));
    if (const char* v = std::getenv("DAVINCI_LIFT_TILE")) tile_vertices_ = std::max<i64>(8, std::atoll(v));
    build_parents();
    std::vector<i32> top_down = index_.bottom_up_order();
    std::reverse(top_down.begin(), top_down.end());
    const std::size_t n_cells = static_cast<std::size_t>(index_.cell_count());
    ctx_.assign(n_cells, {});
    ctx_grid_.assign(n_cells, BoxGrid{});
    ctx_once_ = std::make_unique<std::once_flag[]>(n_cells);
    pool_.assign(n_cells, {});
    std::exception_ptr failure;
    std::mutex failure_lock;
    const std::function<void(std::function<void()>)> guarded = [&](std::function<void()> work) {
        try {
            work();
        } catch (...) {
            std::lock_guard<std::mutex> hold(failure_lock);
            if (!failure) failure = std::current_exception();
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    prebuild_contexts(top_down, guarded, failure);
    ctx_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    own_answers(top_down, guarded, failure);
    const auto t1 = std::chrono::steady_clock::now();
    own_s_ = std::chrono::duration<double>(t1 - t0).count() - ctx_s_;
    hwm_own_ = peak_mib();
    // THE LIFT, bottom up: a cell's pool is complete once all its children ran;
    // its context is not read again once its pool is answered. A pool is
    // answered in batches of kOwnBatch pieces, each batch's outcomes applied
    // (in order) before the next: applying one lifts into the PARENTS' pools,
    // never this one, so the batches see the same pool and the answer is the
    // one-batch answer; the outcomes in flight stay bounded.
    std::vector<i32> bottom_up(top_down.rbegin(), top_down.rend());
    for (i32 cell : bottom_up) {
        Pool pool;
        std::swap(pool, pool_[static_cast<std::size_t>(cell)]);
        pool_peak_ = std::max(pool_peak_, pool.count());
        std::size_t vertex = 0;
        for (std::size_t from = 0; from < pool.count(); from += kOwnBatch) {
            const std::size_t n = std::min(kOwnBatch, pool.count() - from);
            std::vector<Piece> pieces = pool.take(from, n, vertex);
            std::vector<Outcome> got(n);
            answer_batch(pieces, std::vector<i32>(n, cell), got, guarded, failure);
            std::vector<Piece>().swap(pieces);
            for (Outcome& o : got) apply(o, cell);
        }
        release_context(cell);
    }
    lift_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    hwm_lift_ = peak_mib();
    if (study) {
        std::fprintf(stderr,
                     "lift: contexts first %.2f s (each build's wall summed %.2f s), own pass %.2f s (large pieces %lld, "
                     "%.2f s, intruder vertices %lld, at most %lld), lift pass %.2f s; process peak after the own "
                     "pass %.0f MiB, after the lift %.0f MiB; exact booleans %lld\n",
                     ctx_s_, static_cast<double>(ctx_ns_.load()) * 1e-9, own_s_, static_cast<long long>(large_rows_),
                     large_s_, static_cast<long long>(large_cost_), static_cast<long long>(large_max_), lift_s_,
                     hwm_own_, hwm_lift_, static_cast<long long>(exact_calls_.load()));
        // where the lift's memory goes
        std::fprintf(stderr,
                     "lift: index %.1f MiB, contexts built %lld, boxes %lld (at most %lld alive, %.1f MiB), "
                     "largest pool %zu pieces, answer %zu + %zu rings\n",
                     static_cast<double>(index_.bytes()) / 1048576.0, static_cast<long long>(ctx_built_.load()),
                     static_cast<long long>(ctx_boxes_.load()), static_cast<long long>(ctx_peak_.load()),
                     static_cast<double>(ctx_peak_.load()) * sizeof(Box) / 1048576.0, pool_peak_,
                     out_->and_rings.sizes.size(), out_->not_rings.sizes.size());
    }
}

}  // namespace

void lift_clip(const HierarchyView& h, const RowsView& subject, const RowsView& intruder, i64 top, bool want_and,
               bool want_not, std::uint32_t layer_key, int threads, SharedPlacements placements, LiftAnswer& out) {
    out = LiftAnswer{};
    const bool study = std::getenv("DAVINCI_LIFT_PROFILE") != nullptr;
    const double at_entry = study ? peak_mib() : 0;
    Index index(h, {subject, intruder}, 0, false, std::move(placements));
    if (study) std::fprintf(stderr, "lift: process peak at entry %.0f MiB, after the index %.0f MiB\n", at_entry, peak_mib());
    Lift lift(index, top, want_and, want_not, layer_key, threads);
    lift.run(out);
}

}  // namespace davinci::hier
