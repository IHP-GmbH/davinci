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
#include "connectivity/net_components.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <omp.h>

#include "checks/lane/lane.hpp"
#include "checks/parallel.hpp"

namespace davinci::connectivity {
namespace {

using checks::detail::kTeamGrain;
using checks::detail::threads_for;

// Passes of a layer's preparation long enough for a team (tests): a pass
// takes threads_for(items, kTeamGrain, threads) threads -- the engine's grain
// for a light per-item pass -- so a small layer opens none. Counted by the
// grain alone, whatever threads the process has.
std::atomic<uint64_t> prepare_team_regions{0};

// Exact turn tests multiply two coordinate differences; with coordinates
// within +-kCoordinateLimit a difference fits int64 and the product needs
// 128 bits.
using Wide = __int128;

// The largest |coordinate| taken, the geometry core's range: a difference of
// two coordinates is then at most 2^61 and a ring's box height at most
// 2^61 + 1, so no int64 step below can wrap. A coordinate past it is
// refused (std::overflow_error) when its layer is prepared.
constexpr int64_t kCoordinateLimit = int64_t{1} << 60;

// Rings with more vertices than kIndexedRingVertices (the header's constant)
// get an edge index; below it a pair of rings is tested edge against edge (at
// most 32 x 32 segment tests).

// The most vertices an indexed ring may have: its index lists edge numbers
// and up to 8 slots per edge in uint32.
constexpr uint64_t kMaxIndexedRingVertices = std::numeric_limits<uint32_t>::max() / 8;

// Children per node of the packed box tree.
constexpr size_t kFanout = 16;

struct Point {
    int64_t x;
    int64_t y;
};

struct Box {
    int64_t x0;
    int64_t y0;
    int64_t x1;
    int64_t y1;
};

// The box of a ring of an int32 layer, as the box tree keeps it: 16 B a leaf
// instead of 32. Compared with a Box through promotion.
struct Box32 {
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
};

// Whether two closed boxes share at least one point (touching counts).
template <class A, class B>
inline bool boxes_meet(const A& a, const B& b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

// The closed box of segment ab.
inline Box segment_box(const Point& a, const Point& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x), std::max(a.y, b.y)};
}

// Reads vertex i of one layer's coordinate buffers, int32 or int64, as int64.
// The buffers are the caller's; nothing is copied.
class VertexReader {
public:
    VertexReader() = default;

    // Bind to a span's buffers; the width is the span's.
    explicit VertexReader(const RingSpan& span) {
        if (span.wide) {
            x64_ = static_cast<const int64_t*>(span.x);
            y64_ = static_cast<const int64_t*>(span.y);
        } else {
            x32_ = static_cast<const int32_t*>(span.x);
            y32_ = static_cast<const int32_t*>(span.y);
        }
    }

    // Vertex i (precondition: i < the span's vertex count).
    Point at(uint64_t i) const {
        if (x64_ != nullptr) {
            return {x64_[i], y64_[i]};
        }
        return {x32_[i], y32_[i]};
    }

private:
    const int32_t* x32_ = nullptr;
    const int32_t* y32_ = nullptr;
    const int64_t* x64_ = nullptr;
    const int64_t* y64_ = nullptr;
};

// The sign of the turn a -> b -> c, exactly: +1 left, -1 right, 0 collinear.
inline int turn_sign(const Point& a, const Point& b, const Point& c) {
    const Wide v = Wide(b.x - a.x) * Wide(c.y - a.y) - Wide(b.y - a.y) * Wide(c.x - a.x);
    return (v > 0) - (v < 0);
}

// For c collinear with segment ab: whether c lies on the segment.
inline bool on_collinear_segment(const Point& a, const Point& b, const Point& c) {
    return std::min(a.x, b.x) <= c.x && c.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= c.y &&
           c.y <= std::max(a.y, b.y);
}

// Whether the closed segments ab and cd share a point. Exact; a segment of
// zero length is a point and is handled by the same tests.
inline bool segments_meet(const Point& a, const Point& b, const Point& c, const Point& d) {
    const int s1 = turn_sign(a, b, c);
    const int s2 = turn_sign(a, b, d);
    const int s3 = turn_sign(c, d, a);
    const int s4 = turn_sign(c, d, b);
    if (s1 * s2 < 0 && s3 * s4 < 0) {
        return true;
    }
    return (s1 == 0 && on_collinear_segment(a, b, c)) || (s2 == 0 && on_collinear_segment(a, b, d)) ||
           (s3 == 0 && on_collinear_segment(c, d, a)) || (s4 == 0 && on_collinear_segment(c, d, b));
}

// The edges of one large ring, grouped by the horizontal bands of its box
// they cross: an edge is listed in every band its y-range overlaps, so the
// edges near a box are the ones in that box's bands, and the edges a
// horizontal line y crosses are all in y's band.
struct EdgeBands {
    int64_t y0 = 0;        // the ring's lowest y
    Wide height = 1;       // its y extent plus one (128 bits: exact for any int64 box)
    uint32_t bands = 1;
    std::vector<uint32_t> start;  // bands + 1 offsets into `edges`
    std::vector<uint32_t> edges;  // edge e runs from vertex e to vertex e + 1

    // The band holding y, clamped into [0, bands). The offset is taken in
    // 128 bits, so the answer is in range for every int64 y and box, even
    // past the coordinate limit the preparation enforces.
    uint32_t band_of(int64_t y) const {
        const Wide offset = Wide(y) - Wide(y0);
        if (offset <= 0) {
            return 0;
        }
        if (offset >= height) {
            return bands - 1;
        }
        return static_cast<uint32_t>((offset * bands) / height);
    }
};

// One ring of a prepared layer: where its vertices are, its box, its index.
struct RingView {
    const VertexReader* vertices;
    uint64_t first;
    uint64_t count;
    Box box;
    const EdgeBands* bands;  // null for a ring below kIndexedRingVertices

    // Vertex k of the ring (k < count).
    Point at(uint64_t k) const { return vertices->at(first + k); }

    // The far end of edge k (the ring closes on its first vertex).
    Point edge_end(uint64_t k) const { return vertices->at(first + (k + 1 == count ? 0 : k + 1)); }
};

// Band the edges of one ring (`count` > 0 vertices from `first`).
// Picks the band count: about one band per four edges, at most 4,096, halved
// until no more than 8 slots per edge are written (long vertical edges are
// listed once per band they cross). Cost: O(count) per trial, at most 13 trials.
// Precondition: count <= kMaxIndexedRingVertices (the slots fit uint32).
EdgeBands band_edges(const VertexReader& vertices, uint64_t first, uint64_t count, const Box& box) {
    EdgeBands out;
    out.y0 = box.y0;
    out.height = Wide(box.y1) - Wide(box.y0) + 1;
    const auto edge_y = [&](uint64_t e, int64_t& lo, int64_t& hi) {
        const int64_t ya = vertices.at(first + e).y;
        const int64_t yb = vertices.at(first + (e + 1 == count ? 0 : e + 1)).y;
        lo = std::min(ya, yb);
        hi = std::max(ya, yb);
    };
    uint32_t bands = static_cast<uint32_t>(std::clamp<uint64_t>(count / 4, 1, 4096));
    for (;;) {
        out.bands = bands;
        uint64_t slots = 0;
        for (uint64_t e = 0; e < count; ++e) {
            int64_t lo = 0, hi = 0;
            edge_y(e, lo, hi);
            slots += out.band_of(hi) - out.band_of(lo) + 1;
        }
        if (slots <= 8 * count || bands == 1) {
            break;
        }
        bands = std::max<uint32_t>(1, bands / 2);
    }
    out.start.assign(static_cast<size_t>(out.bands) + 1, 0);
    for (uint64_t e = 0; e < count; ++e) {
        int64_t lo = 0, hi = 0;
        edge_y(e, lo, hi);
        for (uint32_t b = out.band_of(lo), last = out.band_of(hi); b <= last; ++b) {
            ++out.start[b + 1];
        }
    }
    for (uint32_t b = 0; b < out.bands; ++b) {
        out.start[b + 1] += out.start[b];
    }
    out.edges.resize(out.start[out.bands]);
    std::vector<uint32_t> fill(out.start.begin(), out.start.end() - 1);
    for (uint64_t e = 0; e < count; ++e) {
        int64_t lo = 0, hi = 0;
        edge_y(e, lo, hi);
        for (uint32_t b = out.band_of(lo), last = out.band_of(hi); b <= last; ++b) {
            out.edges[fill[b]++] = static_cast<uint32_t>(e);
        }
    }
    return out;
}

// Whether the ray from p towards +x crosses ring edge k an odd number of
// times' worth: the half-open rule (an edge counts when exactly one end is
// above p.y), exact. Precondition: p is not on the edge.
inline bool ray_crosses(const RingView& ring, uint64_t k, const Point& p) {
    const Point a = ring.at(k);
    const Point b = ring.edge_end(k);
    if ((a.y > p.y) == (b.y > p.y)) {
        return false;
    }
    // the crossing is right of p exactly when p is left of the upward edge
    const int side = turn_sign(a, b, p);
    return b.y > a.y ? side > 0 : side < 0;
}

// Whether point p is inside the ring (even-odd). Precondition: p is not on
// the ring's outline -- the caller has already found the outlines apart.
bool ring_holds_point(const RingView& ring, const Point& p) {
    if (p.x < ring.box.x0 || p.x > ring.box.x1 || p.y < ring.box.y0 || p.y > ring.box.y1) {
        return false;
    }
    bool inside = false;
    if (ring.bands != nullptr) {
        const EdgeBands& ix = *ring.bands;
        const uint32_t b = ix.band_of(p.y);
        for (uint32_t s = ix.start[b]; s < ix.start[b + 1]; ++s) {
            inside ^= ray_crosses(ring, ix.edges[s], p);
        }
        return inside;
    }
    for (uint64_t k = 0; k < ring.count; ++k) {
        inside ^= ray_crosses(ring, k, p);
    }
    return inside;
}

// Whether any edge of `walk` meets any edge of `other`. Only walk's edges
// whose box meets `clip` (the two rings' common box) can meet anything; of
// `other` only the edges in the bands such an edge spans are tested when it
// has an index, every edge otherwise.
bool outlines_meet(const RingView& walk, const RingView& other, const Box& clip) {
    for (uint64_t k = 0; k < walk.count; ++k) {
        const Point a = walk.at(k);
        const Point b = walk.edge_end(k);
        const Box eb = segment_box(a, b);
        if (!boxes_meet(eb, clip)) {
            continue;
        }
        if (other.bands != nullptr) {
            const EdgeBands& ix = *other.bands;
            const uint32_t last = ix.band_of(eb.y1);
            for (uint32_t band = ix.band_of(eb.y0); band <= last; ++band) {
                for (uint32_t s = ix.start[band]; s < ix.start[band + 1]; ++s) {
                    const uint64_t e = ix.edges[s];
                    const Point c = other.at(e);
                    const Point d = other.edge_end(e);
                    if (boxes_meet(eb, segment_box(c, d)) && segments_meet(a, b, c, d)) {
                        return true;
                    }
                }
            }
            continue;
        }
        for (uint64_t e = 0; e < other.count; ++e) {
            const Point c = other.at(e);
            const Point d = other.edge_end(e);
            if (boxes_meet(eb, segment_box(c, d)) && segments_meet(a, b, c, d)) {
                return true;
            }
        }
    }
    return false;
}

// Whether two rings whose boxes meet share at least one point: their
// outlines meet, or (outlines apart) one holds the other's first vertex.
bool rings_meet(const RingView& p, const RingView& q) {
    if (p.count == 0 || q.count == 0) {
        return false;
    }
    const Box clip{std::max(p.box.x0, q.box.x0), std::max(p.box.y0, q.box.y0), std::min(p.box.x1, q.box.x1),
                   std::min(p.box.y1, q.box.y1)};
    // walk the ring with fewer edges, look the other one's up
    const bool p_walks = p.count <= q.count;
    const RingView& walk = p_walks ? p : q;
    const RingView& other = p_walks ? q : p;
    if (outlines_meet(walk, other, clip)) {
        return true;
    }
    return ring_holds_point(other, walk.at(0)) || ring_holds_point(walk, other.at(0));
}

// HOW two rings whose boxes meet share a point, as rings_meet decides it: kOutlinesMeet when
// their outlines meet (then nothing else is asked: a first vertex on the other's outline is
// such a meeting); otherwise kSecondHoldsFirst when q holds p's first vertex and
// kFirstHoldsSecond when p holds q's first vertex, both possible at once only for rings that
// cross without an edge meeting, which merged rings never do. 0: apart. O(as rings_meet).
uint8_t rings_meeting_class(const RingView& p, const RingView& q) {
    if (p.count == 0 || q.count == 0) {
        return 0;
    }
    const Box clip{std::max(p.box.x0, q.box.x0), std::max(p.box.y0, q.box.y0), std::min(p.box.x1, q.box.x1),
                   std::min(p.box.y1, q.box.y1)};
    const bool p_walks = p.count <= q.count;
    if (outlines_meet(p_walks ? p : q, p_walks ? q : p, clip)) {
        return kOutlinesMeet;
    }
    return static_cast<uint8_t>((ring_holds_point(q, p.at(0)) ? kSecondHoldsFirst : 0) |
                                (ring_holds_point(p, q.at(0)) ? kFirstHoldsSecond : 0));
}

// One layer's rings, prepared once for every join that reads it: vertex
// offsets, a packed box tree (sort-tile-recursive, kFanout children a node)
// and an edge index per large ring. Memory per ring: 32 B (box, in tree
// order; 16 B on an int32 layer, Box32) + 8 B (vertex offset) + 4 + 4 B
// (slot <-> ring) + 4 B (index slot) + ~2.3 B of tree nodes, ~54 B in all
// (measured on a 900,350-ring stack; ~38 B on an int32 layer); per indexed
// edge at most 8 slots of 4 B. A build holds the boxes once (they become the
// leaves) and the sorts' keys (at most 16 B a ring) until the tree is packed.
void sort_by_key(std::vector<uint32_t>& order, const std::vector<int64_t>& key);

class PreparedRings {
public:
    // Prepare a span's rings. With `searchable` false the rings can only ASK
    // a join, not answer one: only the vertex offsets and the large rings'
    // edge indexes are kept (12 B a ring instead of about 54), no box tree
    // is built (its sort and its box arrays), and a ring's box is taken
    // from its vertices when it asks -- for a layer that is never the
    // searched side: the larger layer of a cross join that has no self join
    // here (an extension's earlier layer, the IHP antenna deck's contacts in
    // its Metal1 stage: 43 M rings on greyhound_ihp_top).
    // Throws std::invalid_argument when a size is negative or the sizes do
    // not add up to the vertex count, and std::overflow_error for a
    // coordinate past +-kCoordinateLimit or an indexed ring past
    // kMaxIndexedRingVertices. Every check runs before any vertex is read
    // through the offsets it validates.
    void prepare(const RingSpan& span, bool searchable, int threads) {
        vertices_ = VertexReader(span);
        const size_t n = span.rings;
        rings_ = n;
        // THE THREADS ASKED, BY THE GRAIN: a team only for a layer of
        // kTeamGrain rings a thread. The cell-frame certificate prepares a
        // cell's rows per call (a few hundred rings): five team regions of
        // ~0.04 ms each, 1,685 on GF180 caravel's comp table, where these
        // loops ignored the threads argument and took the whole team.
        threads_ = threads > 0 ? threads : omp_get_max_threads();
        team_ = threads_for(static_cast<int64_t>(n), kTeamGrain, threads_);
        searchable_ = searchable;
        narrow_ = !span.wide;
        first_.resize(n + 1);
        first_[0] = 0;
        for (size_t i = 0; i < n; ++i) {
            if (span.sizes[i] < 0) {
                throw std::invalid_argument("net extraction: a negative ring size");
            }
            // compared with what is left, so a sum past 2^64 cannot wrap back
            // onto the vertex count
            if (static_cast<uint64_t>(span.sizes[i]) > span.vertices - first_[i]) {
                throw std::invalid_argument("net extraction: ring sizes add up past the vertex count");
            }
            first_[i + 1] = first_[i] + static_cast<uint64_t>(span.sizes[i]);
        }
        if (first_[n] != span.vertices) {
            throw std::invalid_argument("net extraction: ring sizes do not add up to the vertex count");
        }
        if (narrow_) {
            // int32 coordinates are inside the geometry core's range
            if (searchable) {
                build_tree(ring_boxes<Box32>(), leaf_box32_);
            }
            build_indexes();
            return;
        }
        std::vector<Box> boxes = ring_boxes<Box>();
        for (const Box& b : boxes) {
            if (b.x0 <= b.x1 && (b.x0 < -kCoordinateLimit || b.y0 < -kCoordinateLimit || b.x1 > kCoordinateLimit ||
                                 b.y1 > kCoordinateLimit)) {
                throw std::overflow_error("net extraction: a coordinate beyond +-2^60, the geometry core's range");
            }
        }
        if (searchable) {
            build_tree(std::move(boxes), leaf_box_);
        }
        build_indexes();
    }

    size_t size() const { return rings_; }

    // Whether query() may be asked: the box tree was built (or there is no
    // ring to find).
    bool searchable() const { return searchable_ || rings_ == 0; }

    // Ring i (i < size()).
    RingView ring(uint32_t i) const {
        const uint32_t ix = index_of_[i];
        return {&vertices_, first_[i], first_[i + 1] - first_[i], box_of(i),
                ix == kNoIndex ? nullptr : &indexes_[ix]};
    }

    // Call visit(ring) for every ring whose box meets q. Depth-first over the
    // tree; the stack holds at most kFanout nodes per level.
    template <class Visit>
    void query(const Box& q, Visit&& visit) const {
        if (ring_at_.empty()) {
            return;
        }
        std::array<std::pair<uint32_t, uint32_t>, 256> stack;
        size_t depth = 0;
        const uint32_t top = static_cast<uint32_t>(levels_.size() - 1);
        for (uint32_t i = 0; i < levels_[top].size(); ++i) {
            stack[depth++] = {top, i};
        }
        while (depth > 0) {
            const auto [level, node] = stack[--depth];
            if (!boxes_meet(levels_[level][node], q)) {
                continue;
            }
            const size_t lo = static_cast<size_t>(node) * kFanout;
            if (level == 0) {
                const size_t hi = std::min(lo + kFanout, ring_at_.size());
                if (narrow_) {
                    for (size_t s = lo; s < hi; ++s) {
                        if (boxes_meet(leaf_box32_[s], q)) {
                            visit(ring_at_[s]);
                        }
                    }
                } else {
                    for (size_t s = lo; s < hi; ++s) {
                        if (boxes_meet(leaf_box_[s], q)) {
                            visit(ring_at_[s]);
                        }
                    }
                }
                continue;
            }
            const size_t hi = std::min(lo + kFanout, levels_[level - 1].size());
            for (size_t c = lo; c < hi; ++c) {
                stack[depth++] = {level - 1, static_cast<uint32_t>(c)};
            }
        }
    }

    uint64_t indexed_rings() const { return indexes_.size(); }

    uint64_t index_entries() const {
        uint64_t total = 0;
        for (const EdgeBands& ix : indexes_) {
            total += ix.edges.size();
        }
        return total;
    }

    // Bytes this preparation holds (its own containers, not the vertices).
    uint64_t bytes() const {
        uint64_t total = first_.capacity() * sizeof(uint64_t) + leaf_box_.capacity() * sizeof(Box) +
                         leaf_box32_.capacity() * sizeof(Box32) +
                         (ring_at_.capacity() + slot_of_.capacity()) * sizeof(uint32_t) +
                         index_of_.capacity() * sizeof(uint32_t) + indexes_.capacity() * sizeof(EdgeBands);
        for (const auto& level : levels_) {
            total += level.capacity() * sizeof(Box);
        }
        for (const EdgeBands& ix : indexes_) {
            total += (ix.start.capacity() + ix.edges.capacity()) * sizeof(uint32_t);
        }
        return total;
    }

    // Drop everything; the layer's last join has run.
    void release() { *this = PreparedRings(); }

    // Drop the box tree alone; no later join searches this layer, it only
    // asks. The vertex offsets and the edge indexes stay, and a ring's box
    // is taken from its vertices when it asks, as on a layer prepared
    // without the tree: about 12 B a ring instead of 54. A layer whose self
    // join is its only searched join (the IHP nwell stack's 70.9 M contacts
    // on basilisk, which then ask eight more joins) holds 3.8 GB less from
    // its second join on. query() must not be called after this.
    void drop_tree() {
        std::vector<Box>().swap(leaf_box_);
        std::vector<Box32>().swap(leaf_box32_);
        std::vector<uint32_t>().swap(ring_at_);
        std::vector<uint32_t>().swap(slot_of_);
        std::vector<std::vector<Box>>().swap(levels_);
        searchable_ = false;
    }

    // Build the box tree of a layer prepared without it, for the one join
    // that searches it: an asker-only layer's self join, which runs after
    // its cross joins (join_order), so the tree lives for that join alone
    // and beside no partner's. The boxes are taken from the vertices again.
    // O(rings log rings) on the layer's team; query() may follow.
    void make_searchable() {
        if (searchable_ || rings_ == 0) {
            return;
        }
        if (narrow_) {
            build_tree(ring_boxes<Box32>(), leaf_box32_);
        } else {
            build_tree(ring_boxes<Box>(), leaf_box_);
        }
        searchable_ = true;
    }

private:
    // index_of_'s mark for a ring without an edge index.
    static constexpr uint32_t kNoIndex = std::numeric_limits<uint32_t>::max();

    // An inverted box that meets no box at all: its x0 is above every x1 and
    // its x1 below every x0.
    static constexpr Box kEmptyBox{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
                                   std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
    static constexpr Box32 kEmptyBox32{std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                                       std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min()};

    // A ring's box at the leaf width: Box as it is; Box32 by narrowing (an
    // int32 layer's coordinates fit), the empty box staying empty.
    template <class B>
    static B leaf_of(const Box& b) {
        if constexpr (std::is_same_v<B, Box>) {
            return b;
        } else {
            if (b.x0 > b.x1) {
                return kEmptyBox32;
            }
            return {static_cast<int32_t>(b.x0), static_cast<int32_t>(b.y0), static_cast<int32_t>(b.x1),
                    static_cast<int32_t>(b.y1)};
        }
    }

    static Box widen(const Box32& b) { return {b.x0, b.y0, b.x1, b.y1}; }

    // Every ring's box, in ring order, at the leaf width, on the layer's team.
    template <class B>
    std::vector<B> ring_boxes() const {
        const size_t n = rings_;
        std::vector<B> boxes(n);
        if (rings_ >= 2 * static_cast<size_t>(kTeamGrain)) prepare_team_regions.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(static) num_threads(team_) if (team_ > 1)
        for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
            boxes[i] = leaf_of<B>(ring_box(first_[i], first_[i + 1] - first_[i]));
        }
        return boxes;
    }

    // The closed box of the ring of `count` vertices from vertex `first`; an
    // empty ring gets kEmptyBox, so no query visits it.
    Box ring_box(uint64_t first, uint64_t count) const {
        if (count == 0) {
            return kEmptyBox;
        }
        Box b{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
              std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
        for (uint64_t k = first; k < first + count; ++k) {
            const Point p = vertices_.at(k);
            b.x0 = std::min(b.x0, p.x);
            b.y0 = std::min(b.y0, p.y);
            b.x1 = std::max(b.x1, p.x);
            b.y1 = std::max(b.y1, p.y);
        }
        return b;
    }

    // Ring i's box: the tree's copy on a searchable layer, else taken from
    // its vertices (O(ring size); an asking ring asks once per join).
    Box box_of(size_t i) const {
        if (!searchable_) {
            return ring_box(first_[i], first_[i + 1] - first_[i]);
        }
        return narrow_ ? widen(leaf_box32_[slot_of_[i]]) : leaf_box_[slot_of_[i]];
    }

    // Sort-tile-recursive packing: rings by box centre x into vertical
    // slices of about sqrt(leaves) leaves, each slice by centre y, then
    // kFanout consecutive slots a leaf node and kFanout nodes a parent until
    // one level holds at most kFanout nodes. O(n log n); ties by ring number,
    // so the tree does not depend on the sort's stability or on how a
    // parallel sort splits the work.
    //
    // THE SORTS READ KEYS, NOT BOXES: the whole layer by a contiguous column
    // of centre x on the team (`sort_by_key`), and each slice, on one thread,
    // as (centre y, ring) pairs written once for the slice. Sorting ring
    // numbers by a comparator that looked the boxes up jumped through memory
    // twice a comparison: on a 26-layer IHP stack of 33.9 M rings
    // (OpenTestChip_R1's nwell nets) the preparation was about 40 % of the
    // extraction.
    template <class B>
    void build_tree(std::vector<B>&& boxes, std::vector<B>& leaf) {
        const size_t n = boxes.size();
        // The boxes become the leaf boxes: in ring order until the slots are
        // known, then permuted in place (below), so the build holds one copy
        // of them (32 B a ring, 16 on an int32 layer) and not two -- the
        // 70.9 M contacts of the IHP deck's stacks on basilisk built their
        // tree 2.3 GB lighter, and hold it 1.1 GB lighter as Box32.
        leaf = std::move(boxes);
        ring_at_.resize(n);
        std::iota(ring_at_.begin(), ring_at_.end(), 0u);
        {
            std::vector<int64_t> centre_x(n);
            if (rings_ >= 2 * static_cast<size_t>(kTeamGrain)) prepare_team_regions.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(static) num_threads(team_) if (team_ > 1)
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                centre_x[i] = static_cast<int64_t>(leaf[i].x0) / 2 + static_cast<int64_t>(leaf[i].x1) / 2;
            }
            sort_by_key(ring_at_, centre_x);
        }
        const size_t leaves = (n + kFanout - 1) / kFanout;
        size_t slices = 1;
        while (slices * slices < leaves) {
            ++slices;
        }
        const size_t per_slice = ((leaves + slices - 1) / std::max<size_t>(slices, 1)) * kFanout;
        const int64_t n_slices = per_slice == 0 ? 0 : static_cast<int64_t>((n + per_slice - 1) / per_slice);
        if (rings_ >= 2 * static_cast<size_t>(kTeamGrain)) prepare_team_regions.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic, 1) num_threads(team_) if (team_ > 1)
        for (int64_t s = 0; s < n_slices; ++s) {
            const size_t lo = static_cast<size_t>(s) * per_slice;
            const size_t hi = std::min(lo + per_slice, n);
            std::vector<std::pair<int64_t, uint32_t>> keyed(hi - lo);  // (centre y, ring)
            for (size_t k = lo; k < hi; ++k) {
                const B& b = leaf[ring_at_[k]];
                keyed[k - lo] = {static_cast<int64_t>(b.y0) / 2 + static_cast<int64_t>(b.y1) / 2, ring_at_[k]};
            }
            std::sort(keyed.begin(), keyed.end());
            for (size_t k = lo; k < hi; ++k) {
                ring_at_[k] = keyed[k - lo].second;
            }
        }
        // slot s takes ring ring_at_[s]'s box: along each cycle of the
        // permutation, every box read before its slot is overwritten
        slot_of_.resize(n);
        std::vector<bool> placed(n, false);
        for (size_t s = 0; s < n; ++s) {
            slot_of_[ring_at_[s]] = static_cast<uint32_t>(s);
            if (placed[s]) {
                continue;
            }
            const B held = leaf[s];
            size_t at = s;
            for (;;) {
                const size_t from = ring_at_[at];
                placed[at] = true;
                if (from == s) {
                    leaf[at] = held;
                    break;
                }
                leaf[at] = leaf[from];
                at = from;
            }
        }
        levels_.clear();
        levels_.push_back(parents_of(leaf));
        while (levels_.back().size() > kFanout) {
            levels_.push_back(parents_of(levels_.back()));
        }
    }

    // One level of the tree over `below`: kFanout consecutive boxes a node,
    // the node's box their union (an empty box joins nothing).
    template <class B>
    static std::vector<Box> parents_of(const std::vector<B>& below) {
        std::vector<Box> level((below.size() + kFanout - 1) / kFanout);
        for (size_t i = 0; i < level.size(); ++i) {
            Box b = kEmptyBox;
            bool any = false;
            for (size_t c = i * kFanout; c < std::min((i + 1) * kFanout, below.size()); ++c) {
                const B& cb = below[c];
                if (cb.x0 > cb.x1) {
                    continue;  // an empty ring's box meets nothing
                }
                b = any ? Box{std::min<int64_t>(b.x0, cb.x0), std::min<int64_t>(b.y0, cb.y0),
                              std::max<int64_t>(b.x1, cb.x1), std::max<int64_t>(b.y1, cb.y1)}
                        : Box{cb.x0, cb.y0, cb.x1, cb.y1};
                any = true;
            }
            level[i] = b;
        }
        return level;
    }

    // An edge index for every ring above kIndexedRingVertices, built in
    // parallel (each ring's index is its own). Throws std::overflow_error for
    // a ring past kMaxIndexedRingVertices, whose slots would not fit uint32.
    void build_indexes() {
        const size_t n = size();
        index_of_.assign(n, kNoIndex);
        std::vector<uint32_t> large;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t count = first_[i + 1] - first_[i];
            if (count > kIndexedRingVertices) {
                if (count > kMaxIndexedRingVertices) {
                    throw std::overflow_error("net extraction: a ring of " + std::to_string(count) +
                                              " vertices, past what one edge index takes");
                }
                index_of_[i] = static_cast<uint32_t>(large.size());
                large.push_back(static_cast<uint32_t>(i));
            }
        }
        indexes_.resize(large.size());
        // An indexed ring is heavy (past kIndexedRingVertices): the grain is
        // the vertices to index, not the rings.
        uint64_t large_vertices = 0;
        for (uint32_t i : large) large_vertices += first_[i + 1] - first_[i];
        const int index_team = threads_for(static_cast<int64_t>(large_vertices), kTeamGrain, threads_);
        if (large_vertices >= 2 * static_cast<uint64_t>(kTeamGrain)) prepare_team_regions.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic, 16) num_threads(index_team) if (index_team > 1)
        for (int64_t k = 0; k < static_cast<int64_t>(large.size()); ++k) {
            const uint32_t i = large[k];
            indexes_[k] = band_edges(vertices_, first_[i], first_[i + 1] - first_[i], box_of(i));
        }
    }

    size_t rings_ = 0;
    int threads_ = 1;  // the threads the caller asked for
    int team_ = 1;     // threads_for(rings_, kTeamGrain, threads_)
    bool searchable_ = true;  // the box tree (the leaf boxes, ring_at_, slot_of_, levels_) is built
    bool narrow_ = false;     // an int32 layer: the leaves are leaf_box32_, else leaf_box_
    VertexReader vertices_;
    std::vector<uint64_t> first_;
    std::vector<Box> leaf_box_;
    std::vector<Box32> leaf_box32_;
    std::vector<uint32_t> ring_at_;
    std::vector<uint32_t> slot_of_;
    std::vector<std::vector<Box>> levels_;
    std::vector<uint32_t> index_of_;  // per ring: its slot in indexes_, or kNoIndex
    std::vector<EdgeBands> indexes_;
};

// Below this many items a sort runs on one thread: the team's start-up and
// the merge rounds would cost more than they save.
constexpr size_t kParallelSortItems = static_cast<size_t>(kTeamGrain);

// Sort `order` (ring numbers) by (key[ring], ring) -- a strict total order,
// so the result is exactly the one a serial sort gives. The team sorts equal
// chunks, then neighbouring sorted runs are merged pairwise, the run length
// doubling each round (the merges of one round run in parallel; the last
// round is one merge of the whole array, O(n) on one thread). O(n log n)
// work over the team; holds a second index array (4 B an item) while it
// runs. The keys are read from one contiguous column.
void sort_by_key(std::vector<uint32_t>& order, const std::vector<int64_t>& key) {
    const auto less = [&](uint32_t a, uint32_t b) { return key[a] != key[b] ? key[a] < key[b] : a < b; };
    const size_t n = order.size();
    const size_t team = static_cast<size_t>(std::max(1, omp_get_max_threads()));
    if (team == 1 || n < kParallelSortItems) {
        std::sort(order.begin(), order.end(), less);
        return;
    }
    size_t run = (n + team - 1) / team;
    const int64_t chunks = static_cast<int64_t>((n + run - 1) / run);
#pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < chunks; ++c) {
        const size_t lo = static_cast<size_t>(c) * run;
        const size_t hi = std::min(lo + run, n);
        std::sort(order.begin() + lo, order.begin() + hi, less);
    }
    std::vector<uint32_t> merged(n);
    for (; run < n; run *= 2) {
        const int64_t merges = static_cast<int64_t>((n + 2 * run - 1) / (2 * run));
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t m = 0; m < merges; ++m) {
            const size_t lo = static_cast<size_t>(m) * 2 * run;
            const size_t mid = std::min(lo + run, n);
            const size_t hi = std::min(lo + 2 * run, n);
            std::merge(order.begin() + lo, order.begin() + mid, order.begin() + mid, order.begin() + hi,
                       merged.begin() + lo, less);
        }
        order.swap(merged);
    }
}

// A disjoint-set forest over global ring numbers. Every link puts the larger
// root under the smaller, so parent[x] <= x always and a root is the smallest
// member of its set. The atomic parent replaces the ordinary parent: no
// per-thread forest or pair buffer. On the supported hosts it is 4 B per ring.
class DisjointSets {
public:
    explicit DisjointSets(size_t n) : parent_(n) {
        for (size_t x = 0; x < n; ++x) {
            parent_[x].store(static_cast<uint32_t>(x), std::memory_order_relaxed);
        }
    }

    // Safe while other workers unite. A returned root may subsequently gain
    // a smaller parent, but it remains in x's component. Equal roots therefore
    // prove connectivity even when the two walks overlap concurrent unions.
    uint32_t root_of(uint32_t x) const {
        for (;;) {
            const uint32_t p = parent_[x].load(std::memory_order_relaxed);
            if (p == x) {
                return x;
            }
            x = p;
        }
    }

    // Link only a root that is STILL a root. If another worker changed it,
    // retry from the current components; overwriting its new parent could
    // split a set. The smaller endpoint may have gained a parent meanwhile:
    // linking to it is safe, since its ancestry can only decrease. Relaxed
    // operations suffice: parents publish connectivity, not other memory.
    void unite(uint32_t a, uint32_t b) {
        for (;;) {
            a = find(a);
            b = find(b);
            if (a == b) {
                return;
            }
            if (a < b) {
                std::swap(a, b);
            }
            uint32_t expected = a;
            if (parent_[a].compare_exchange_weak(expected, b, std::memory_order_relaxed)) {
                return;
            }
        }
    }

    // Called only after the join's parallel region has ended. One ascending
    // pass suffices because a parent is never larger than its child: when x
    // is reached its parent already points at the root.
    void flatten() {
        for (size_t x = 0; x < parent_.size(); ++x) {
            const uint32_t p = parent_[x].load(std::memory_order_relaxed);
            parent_[x].store(parent_[p].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
    }

    uint32_t parent(size_t x) const { return parent_[x].load(std::memory_order_relaxed); }

private:
    uint32_t find(uint32_t x) {
        for (;;) {
            uint32_t p = parent_[x].load(std::memory_order_relaxed);
            if (p == x) {
                return x;
            }
            const uint32_t grandparent = parent_[p].load(std::memory_order_relaxed);
            // Do not overwrite a newer shortcut installed by another worker.
            parent_[x].compare_exchange_weak(p, grandparent, std::memory_order_relaxed);
            x = grandparent;
        }
    }

    std::vector<std::atomic<uint32_t>> parent_;
};

// One join of two prepared layers (or of a layer with itself when `same`).
// Every asking ring searches the other's box tree, tests candidates exactly,
// and unites each touch immediately. No touching-pair list is allocated: the
// scratch per worker is the tree traversal's fixed stack and scalar state,
// independent of how many pairs touch. The forest is shared and atomic.
//
// A candidate already connected is skipped, including connections just made
// in this join. The counters therefore describe work actually performed and
// can vary with scheduling; components and their smallest-member labels do
// not. In a self join each pair is visited only from its lower ring.
void unite_touching(const PreparedRings& query_side, uint32_t query_base,
                    const PreparedRings& tree_side, uint32_t tree_base,
                    bool same, DisjointSets& sets, int team, NetComponentStats& stats) {
    uint64_t candidates = 0, tests = 0, touching = 0;
    const int64_t n = static_cast<int64_t>(query_side.size());
#pragma omp parallel num_threads(team) reduction(+ : candidates, tests, touching)
    {
#pragma omp for schedule(dynamic, 256)
        for (int64_t i = 0; i < n; ++i) {
            const RingView p = query_side.ring(static_cast<uint32_t>(i));
            if (p.count == 0) {
                continue;
            }
            const uint32_t gi = query_base + static_cast<uint32_t>(i);
            uint32_t root_i = sets.root_of(gi);
            tree_side.query(p.box, [&](uint32_t j) {
                if (same && j <= static_cast<uint32_t>(i)) {
                    return;
                }
                ++candidates;
                const uint32_t gj = tree_base + j;
                // The cached ancestor stays in gi's set; follow any new links
                // so a dense query benefits from its own earlier unions too.
                root_i = sets.root_of(root_i);
                if (sets.root_of(gj) == root_i) {
                    return;
                }
                ++tests;
                if (rings_meet(p, tree_side.ring(j))) {
                    sets.unite(gi, gj);
                    ++touching;
                }
            });
        }
    }
    stats.box_candidates += candidates;
    stats.exact_tests += tests;
    stats.touching_pairs += touching;
}

// The order the joins run in, each declared layer pair once (as (low, high)).
// A layer is prepared just before its first join and released after its
// last (its box tree already after the last join that searches it), so the
// order sets how many layers are prepared at once: the cross
// joins run in stack order -- a declared stack is usually a chain (diffusion
// - contact - metal1 - via1 - ...), whose joins then hold two layers at a
// time instead of all of them -- and each layer's self join runs right
// before its first cross join, so its pieces are one set before a partner
// asks. A layer with no cross join has its self join at the end, alone.
// `self_after[k]` (empty: 0 for every layer) moves layer k's self join to
// after its first `self_after[k]` cross joins (at or past their count: right
// after its last) -- for a layer that only ASKS its cross joins, whose box
// tree serves its self join alone (self_join_slots, make_searchable). The
// net partition does not depend on this order. Throws std::out_of_range for
// a pair naming a layer past `n_layers`. O(P log P) for P pairs.
std::vector<std::pair<uint32_t, uint32_t>> join_order(const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                                                      size_t n_layers, const std::vector<uint32_t>& self_after) {
    std::vector<std::pair<uint32_t, uint32_t>> cross;
    std::vector<bool> self_declared(n_layers, false);
    for (auto [a, b] : pairs) {
        if (a >= n_layers || b >= n_layers) {
            throw std::out_of_range("net extraction: a connection names a layer past the stack");
        }
        if (a == b) {
            self_declared[a] = true;
        } else {
            cross.emplace_back(std::min(a, b), std::max(a, b));
        }
    }
    std::sort(cross.begin(), cross.end());
    cross.erase(std::unique(cross.begin(), cross.end()), cross.end());
    std::vector<uint32_t> cross_left(n_layers, 0);
    for (auto [a, b] : cross) {
        ++cross_left[a];
        ++cross_left[b];
    }
    std::vector<std::pair<uint32_t, uint32_t>> jobs;
    jobs.reserve(cross.size() + n_layers);
    std::vector<bool> self_queued(n_layers, false);
    const auto queue_self = [&](uint32_t k) {
        if (self_declared[k] && !self_queued[k]) {
            jobs.emplace_back(k, k);
            self_queued[k] = true;
        }
    };
    // a layer's self join once its first `after(k)` cross joins are behind it
    std::vector<uint32_t> cross_done(n_layers, 0);
    const auto after = [&](uint32_t k) {
        return self_after.size() == n_layers ? std::min(self_after[k], cross_left[k]) : 0u;
    };
    for (auto [a, b] : cross) {
        for (uint32_t k : {a, b}) {
            if (cross_done[k] >= after(k)) queue_self(k);
        }
        jobs.emplace_back(a, b);
        for (uint32_t k : {a, b}) {
            if (++cross_done[k] >= after(k)) queue_self(k);
        }
    }
    for (uint32_t k = 0; k < n_layers; ++k) {
        queue_self(k);
    }
    return jobs;
}

// For each layer in `own_tree` (one that only asks its cross joins, whose box
// tree is built for its self join alone), the number of its cross joins to
// run before that self join: the slot -- before its first cross join, between
// two of them, or after its last -- where the fewest bytes of OTHER layers
// are live, each live layer counted as its expanded copies (8 B a vertex, 16 B
// a ring) plus what it holds prepared (54 B a ring while its tree stands, 12
// after; 8 B a banded edge), so that the tree and the build's own transient
// (the boxes, 32 B a ring) land where they add the least. The two IHP stacks
// on basilisk differ: the antenna deck's contacts (70.9 M rings) first meet
// poly and gate, both searched later and both live until their own cross
// joins are done, so their self join goes LAST (17.4 -> 14.4 GB); the deck's
// full connectivity brings the contacts their eight partners in turn with the
// smallest first and metal1 (36.6 M rings, live on into the via1 join) last,
// so there the self join goes FIRST, before any partner is expanded. Layers
// not in `own_tree` get 0 (their self join before their first cross join).
std::vector<uint32_t> self_join_slots(const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                                     const std::vector<LayerSummary>& summaries, const std::vector<bool>& own_tree,
                                     const std::vector<bool>& searched) {
    const size_t n = summaries.size();
    std::vector<std::pair<uint32_t, uint32_t>> cross;
    for (auto [a, b] : pairs) {
        if (a != b) cross.emplace_back(std::min(a, b), std::max(a, b));
    }
    std::sort(cross.begin(), cross.end());
    cross.erase(std::unique(cross.begin(), cross.end()), cross.end());
    const auto asker = [&](uint32_t a, uint32_t b) { return summaries[a].rings >= summaries[b].rings ? a : b; };
    // per layer: its first and last cross job, and the last one that searches it
    std::vector<int64_t> first(n, -1), last(n, -1), searched_to(n, -1);
    for (size_t j = 0; j < cross.size(); ++j) {
        const auto [a, b] = cross[j];
        for (uint32_t k : {a, b}) {
            if (first[k] < 0) first[k] = static_cast<int64_t>(j);
            last[k] = static_cast<int64_t>(j);
        }
        searched_to[asker(a, b) == a ? b : a] = static_cast<int64_t>(j);
    }
    // bytes live for layer l at the slot right before cross job s: its copies and
    // what it holds prepared, with its tree while a later cross job still searches it
    const auto live_bytes = [&](size_t l, int64_t s) -> uint64_t {
        if (first[l] < 0 || first[l] >= s || s > last[l]) return 0;
        const bool tree = searched[l] && !own_tree[l] && searched_to[l] >= s;
        return summaries[l].vertices * 8 + summaries[l].rings * (16 + (tree ? 54 : 12)) + summaries[l].banded_edges * 8;
    };
    std::vector<uint32_t> slots(n, 0);
    for (size_t k = 0; k < n; ++k) {
        if (!own_tree[k] || first[k] < 0) continue;
        uint64_t best = std::numeric_limits<uint64_t>::max();
        uint32_t passed = 0, chosen = 0;
        for (int64_t s = first[k]; s <= last[k] + 1; ++s) {
            uint64_t live = 0;
            for (size_t l = 0; l < n; ++l) {
                if (l != k) live += live_bytes(l, s);
            }
            if (live < best) {
                best = live;
                chosen = passed;
            }
            if (s <= last[k] && (cross[static_cast<size_t>(s)].first == k || cross[static_cast<size_t>(s)].second == k)) ++passed;
        }
        slots[k] = chosen;
    }
    return slots;
}

// THE TWO PATHS' HOST MEMORY, estimated from the ring sizes alone before anything is built,
// for the device's admission (NetSession::admit: an automatic run gives the device only an
// extraction whose device path holds no more host memory than the host join -- the owner's
// optimization curve, W222: at the same speed no more memory).
// - The host join holds a layer's PreparedRings from its first join to its last: about 54 B
//   a ring while its box tree stands -- from the job in `tree_from` to the one in `tree_to`,
//   per layer, when the caller knows them: a searched layer's first job to the last job that
//   searches it (the tree is dropped then), an asker-only layer's self join alone (built for
//   it, after its cross joins) -- and 12 B a ring otherwise, plus its large rings' edge bands
//   (counted at 8 B per edge of a ring past kIndexedRingVertices). Its peak is the largest
//   sum over the layers live at one join.
// - The device path holds, for the whole extraction, every layer's ring columns (first
//   vertex, count, box, band slot: 28 B a ring), the bands twice (kept and flattened), the
//   touching pairs read back (counted at one 8 B pair a ring), and the host join's layers of
//   the joins too small for the device (`min_join_rings`).
// O(rings) over the sizes, O(jobs x layers) over the joins.
struct HostBytes {
    uint64_t device = 0, host = 0;
};
HostBytes estimate_host_bytes(const std::vector<LayerSummary>& layers,
                              const std::vector<std::pair<uint32_t, uint32_t>>& jobs,
                              const std::vector<bool>& searched, int64_t min_join_rings,
                              const std::vector<int64_t>* tree_from = nullptr,
                              const std::vector<int64_t>* tree_to = nullptr) {
    const size_t n = layers.size();
    std::vector<uint64_t> layer_bytes(n, 0), asking_bytes(n, 0);
    std::vector<int64_t> first(n, -1), last(n, -1);
    for (size_t j = 0; j < jobs.size(); ++j) {
        for (const uint32_t k : {jobs[j].first, jobs[j].second}) {
            if (first[k] < 0) first[k] = static_cast<int64_t>(j);
            last[k] = static_cast<int64_t>(j);
        }
    }
    HostBytes bytes;
    for (size_t k = 0; k < n; ++k) {
        // the summary's banded edges: the vertices of the rings past kIndexedRingVertices
        const uint64_t bands = 8 * layers[k].banded_edges;
        layer_bytes[k] = layers[k].rings * (searched[k] ? 54 : 12) + bands;
        asking_bytes[k] = layers[k].rings * 12 + bands;
        bytes.device += layers[k].rings * (28 + 8) + 2 * bands;
    }
    uint64_t small_joins = 0;
    for (size_t j = 0; j < jobs.size(); ++j) {
        uint64_t live = 0;
        for (size_t k = 0; k < n; ++k) {
            if (first[k] >= 0 && first[k] <= static_cast<int64_t>(j) && static_cast<int64_t>(j) <= last[k]) {
                const bool tree = tree_from == nullptr || tree_to == nullptr ||
                                  ((*tree_from)[k] <= static_cast<int64_t>(j) && static_cast<int64_t>(j) <= (*tree_to)[k]);
                live += tree ? layer_bytes[k] : asking_bytes[k];
            }
        }
        bytes.host = std::max(bytes.host, live);
        const auto [a, b] = jobs[j];
        if (layers[a].rings + layers[b].rings < static_cast<size_t>(std::max<int64_t>(min_join_rings, 0))) {
            small_joins = std::max(small_joins, layer_bytes[a] + (a == b ? 0 : layer_bytes[b]));
        }
    }
    bytes.device += small_joins;
    return bytes;
}

// THE DEVICE'S PART (checks/lane/lane.hpp, NetSession): the stack's rings as the device join
// reads them -- per ring its first vertex over the whole stack, its vertex count and its box
// in int32 (24 B per ring on the host while the extraction runs; the vertices are narrowed
// into the lane's pinned buffers a chunk at a time, never copied whole) -- and the session
// that holds the device. The host decides what the device leaves to it with this file's own
// exact code, through RingViews built from the same columns.
class DeviceStack {
public:
    // Builds the columns and opens the session. False (nothing held) when the stack is
    // smaller than `lane.min_rings`, the lane is not configured or would not take it (asked
    // before any column is built), a coordinate lies outside the device's +-2^29 window, or
    // the session declines; the extraction then runs here. Validates the sizes as
    // PreparedRings::prepare does, before any vertex is read. O(vertices) on `team` threads.
    bool open(const std::vector<RingSpan>& layers, const std::vector<uint64_t>& ring_base,
              const std::vector<std::pair<uint32_t, uint32_t>>& jobs, const std::vector<bool>& searched,
              const NetLaneOptions& lane, int team, std::string& why) {
        std::vector<LayerSummary> summaries(layers.size());
        for (size_t k = 0; k < layers.size(); ++k) {
            summaries[k] = summarize(layers[k]);
        }
        return admit(summaries, ring_base, jobs, searched, lane, why) && build(layers, ring_base, lane, team, why);
    }

    // The run's admission (host memory, the measured payback, the device's lock), from the
    // layers' summaries alone: a stack the lane would not take builds no column and reads no
    // ring (a source stack is not even acquired), and runs the extraction on the host.
    bool admit(const std::vector<LayerSummary>& layers, const std::vector<uint64_t>& ring_base,
               const std::vector<std::pair<uint32_t, uint32_t>>& jobs, const std::vector<bool>& searched,
               const NetLaneOptions& lane, std::string& why, const std::vector<int64_t>* tree_from = nullptr,
               const std::vector<int64_t>* tree_to = nullptr) {
        const uint64_t total = ring_base.back();
        if (lane.min_rings <= 0 || total < static_cast<uint64_t>(lane.min_rings) || !checks::lane::ready()) {
            why = "the device is not asked";
            return false;
        }
        uint64_t vertices = 0;
        for (const LayerSummary& layer : layers) {
            vertices += layer.vertices;
        }
        if (vertices >= (uint64_t{1} << 31)) {
            why = "the stack is past 2^31 vertices";
            return false;
        }
        HostBytes bytes = estimate_host_bytes(layers, jobs, searched, lane.min_join_rings, tree_from, tree_to);
        if (lane.host_path_bytes >= 0) {
            bytes.host = static_cast<uint64_t>(lane.host_path_bytes);
        }
        bytes.device += static_cast<uint64_t>(std::max<int64_t>(lane.caller_device_bytes, 0));
        return session.admit(total, bytes.device, bytes.host, why);
    }

    // The columns and the session, after `admit`: false (the session not opened) when a
    // coordinate lies outside the device's window or the session declines.
    bool build(const std::vector<RingSpan>& layers, const std::vector<uint64_t>& ring_base,
               const NetLaneOptions& lane, int team, std::string& why) {
        const uint64_t total = ring_base.back();
        readers_.clear();
        vertex_base_.assign(layers.size() + 1, 0);
        for (size_t k = 0; k < layers.size(); ++k) {
            readers_.emplace_back(layers[k]);
            vertex_base_[k + 1] = vertex_base_[k] + layers[k].vertices;
        }
        ring_base_ = ring_base;
        if (vertex_base_.back() >= (uint64_t{1} << 31)) {
            why = "the stack is past 2^31 vertices";
            return false;
        }
        first_.resize(total);
        count_.resize(total);
        boxes_.resize(4 * total);
        bool inside = true;
        for (size_t k = 0; k < layers.size(); ++k) {
            const RingSpan& span = layers[k];
            uint64_t at = 0;
            for (size_t i = 0; i < span.rings; ++i) {
                if (span.sizes[i] < 0) {
                    throw std::invalid_argument("net extraction: a negative ring size");
                }
                if (static_cast<uint64_t>(span.sizes[i]) > span.vertices - at) {
                    throw std::invalid_argument("net extraction: ring sizes add up past the vertex count");
                }
                first_[ring_base[k] + i] = static_cast<uint32_t>(vertex_base_[k] + at);
                count_[ring_base[k] + i] = static_cast<uint32_t>(span.sizes[i]);
                at += static_cast<uint64_t>(span.sizes[i]);
            }
            if (at != span.vertices) {
                throw std::invalid_argument("net extraction: ring sizes do not add up to the vertex count");
            }
            const VertexReader& reader = readers_[k];
            const uint64_t local_base = vertex_base_[k];
#pragma omp parallel for num_threads(team) schedule(static) reduction(&& : inside) if (span.rings > static_cast<size_t>(kTeamGrain))
            for (int64_t i = 0; i < static_cast<int64_t>(span.rings); ++i) {
                const uint64_t g = ring_base[k] + static_cast<uint64_t>(i);
                const uint64_t from = first_[g] - local_base, n = count_[g];
                int64_t x0 = std::numeric_limits<int64_t>::max(), y0 = x0;
                int64_t x1 = std::numeric_limits<int64_t>::min(), y1 = x1;
                for (uint64_t v = from; v < from + n; ++v) {
                    const Point p = reader.at(v);
                    x0 = std::min(x0, p.x);
                    y0 = std::min(y0, p.y);
                    x1 = std::max(x1, p.x);
                    y1 = std::max(y1, p.y);
                }
                int32_t* b = &boxes_[4 * g];
                if (n == 0) {
                    b[0] = 1, b[1] = 1, b[2] = 0, b[3] = 0;  // empty: meets nothing
                    continue;
                }
                inside = inside && x0 > -kWindow && y0 > -kWindow && x1 < kWindow && y1 < kWindow;
                b[0] = static_cast<int32_t>(x0), b[1] = static_cast<int32_t>(y0);
                b[2] = static_cast<int32_t>(x1), b[3] = static_cast<int32_t>(y1);
            }
        }
        if (!inside) {
            why = "a coordinate lies outside the device's +-2^29 window";
            return false;
        }
        build_bands(team);
        stack_.band_slot = band_slot_.data();
        stack_.banded = bands_.size();
        stack_.band_meta = band_meta_.data();
        stack_.band_height = band_height_.data();
        stack_.band_start_count = band_starts_.size();
        stack_.band_starts = band_starts_.data();
        stack_.band_edge_count = band_edges_.size();
        stack_.band_edges = band_edges_.data();
        stack_.vertices = vertex_base_.back();
        stack_.rings = total;
        stack_.first = first_.data();
        stack_.count = count_.data();
        stack_.boxes = boxes_.data();
        stack_.budget_bytes = lane.budget_bytes;
        stack_.fill_vertices = [this, team](uint64_t begin, uint64_t end, int32_t* xy) {
            fill_vertices(begin, end, xy, team);
        };
        return session.open(stack_, why);
    }

    // Ring g (a global ring number) as the host's exact tests read it: a ring past
    // kIndexedRingVertices with its edge bands, as PreparedRings gives it.
    RingView view(uint32_t g) const {
        const size_t k = layer_of(g);
        const int32_t* b = &boxes_[4 * static_cast<size_t>(g)];
        const EdgeBands* bands = band_slot_[g] >= 0 ? &bands_[static_cast<size_t>(band_slot_[g])] : nullptr;
        return {&readers_[k], first_[g] - vertex_base_[k], count_[g], Box{b[0], b[1], b[2], b[3]}, bands};
    }

    checks::lane::NetSession session;

private:
    // THE EDGE BANDS of every ring past kIndexedRingVertices (band_edges, as PreparedRings
    // builds them), for the device's exact tests and the host's: kept per ring (`bands_`) and
    // flattened for the upload -- per banded ring (first band start, first listed edge, band
    // count, lowest y) and its y extent plus one, then the band starts and the listed edges.
    // Memory: 20 B per banded ring, 4 B per band start and per listed edge (at most 8 per
    // edge), twice (kept and flattened) while the session is open. O(edges of large rings).
    void build_bands(int team) {
        band_slot_.assign(count_.size(), -1);
        std::vector<uint32_t> large;
        for (size_t g = 0; g < count_.size(); ++g) {
            if (count_[g] > kIndexedRingVertices) {
                if (count_[g] > kMaxIndexedRingVertices) {
                    throw std::overflow_error("net extraction: a ring of " + std::to_string(count_[g]) +
                                              " vertices, past what one edge index takes");
                }
                band_slot_[g] = static_cast<int32_t>(large.size());
                large.push_back(static_cast<uint32_t>(g));
            }
        }
        bands_.assign(large.size(), EdgeBands());
#pragma omp parallel for num_threads(team) schedule(dynamic, 16)
        for (int64_t k = 0; k < static_cast<int64_t>(large.size()); ++k) {
            const uint32_t g = large[static_cast<size_t>(k)];
            const size_t layer = layer_of(g);
            const int32_t* b = &boxes_[4 * static_cast<size_t>(g)];
            bands_[static_cast<size_t>(k)] = band_edges(readers_[layer], first_[g] - vertex_base_[layer], count_[g],
                                                        Box{b[0], b[1], b[2], b[3]});
        }
        band_meta_.assign(4 * bands_.size(), 0);
        band_height_.assign(bands_.size(), 0);
        size_t starts = 0, edges = 0;
        for (size_t k = 0; k < bands_.size(); ++k) {
            starts += bands_[k].start.size();
            edges += bands_[k].edges.size();
        }
        band_starts_.resize(starts);
        band_edges_.resize(edges);
        starts = edges = 0;
        for (size_t k = 0; k < bands_.size(); ++k) {
            const EdgeBands& ix = bands_[k];
            band_meta_[4 * k] = static_cast<int32_t>(starts);
            band_meta_[4 * k + 1] = static_cast<int32_t>(edges);
            band_meta_[4 * k + 2] = static_cast<int32_t>(ix.bands);
            band_meta_[4 * k + 3] = static_cast<int32_t>(ix.y0);
            band_height_[k] = static_cast<int32_t>(ix.height);  // inside the window: below 2^30 + 1
            std::copy(ix.start.begin(), ix.start.end(), band_starts_.begin() + static_cast<std::ptrdiff_t>(starts));
            std::copy(ix.edges.begin(), ix.edges.end(), band_edges_.begin() + static_cast<std::ptrdiff_t>(edges));
            starts += ix.start.size();
            edges += ix.edges.size();
        }
    }

    std::vector<EdgeBands> bands_;
    std::vector<int32_t> band_slot_, band_meta_, band_height_, band_starts_, band_edges_;

    // The coordinate window the device's integer tests are exact in (lane/net_kernel_source.cpp).
    static constexpr int64_t kWindow = int64_t{1} << 29;

    size_t layer_of(uint32_t g) const {
        return static_cast<size_t>(std::upper_bound(ring_base_.begin(), ring_base_.end(), g) - ring_base_.begin()) - 1;
    }

    // Vertices [begin, end) of the stack as int32 x, y pairs (every coordinate inside the window).
    void fill_vertices(uint64_t begin, uint64_t end, int32_t* xy, int team) const {
        for (size_t k = 0; k < readers_.size(); ++k) {
            const uint64_t lo = std::max(begin, vertex_base_[k]), hi = std::min(end, vertex_base_[k + 1]);
            if (lo >= hi) {
                continue;
            }
            const VertexReader& reader = readers_[k];
#pragma omp parallel for num_threads(team) schedule(static) if (hi - lo > kTeamGrain)
            for (int64_t v = static_cast<int64_t>(lo); v < static_cast<int64_t>(hi); ++v) {
                const Point p = reader.at(static_cast<uint64_t>(v) - vertex_base_[k]);
                xy[2 * (v - static_cast<int64_t>(begin))] = static_cast<int32_t>(p.x);
                xy[2 * (v - static_cast<int64_t>(begin)) + 1] = static_cast<int32_t>(p.y);
            }
        }
    }

    std::vector<VertexReader> readers_;
    std::vector<uint64_t> vertex_base_;
    std::vector<uint64_t> ring_base_;
    std::vector<uint32_t> first_, count_;
    std::vector<int32_t> boxes_;
    checks::lane::NetStack stack_;
};

// The host's share of one device join: the ring pairs the device left undecided, tested with
// this file's exact code (large rings through the stack's edge bands), and the query rings the
// device left whole, searched in the tree side's box tree (`tree`, prepared by the caller; null
// when there are none). Returns the touching pairs found; adds the tests to `stats`. Parallel
// over the pairs and the rings; O(tests).
std::vector<std::pair<uint32_t, uint32_t>> finish_device_join(const DeviceStack& device,
                                                              const checks::lane::NetJoinAnswer& answer,
                                                              const PreparedRings* tree, uint32_t query_base,
                                                              uint32_t tree_base, bool same, int team,
                                                              NetComponentStats& stats) {
    auto view = [&](uint32_t g) { return device.view(g); };
    std::vector<std::pair<uint32_t, uint32_t>> found;
    uint64_t candidates = 0, tests = 0;
#pragma omp parallel num_threads(team) reduction(+ : candidates, tests)
    {
        std::vector<std::pair<uint32_t, uint32_t>> mine;
#pragma omp for schedule(dynamic, 64) nowait
        for (int64_t k = 0; k < static_cast<int64_t>(answer.undecided.size()); ++k) {
            const auto [gi, gj] = answer.undecided[static_cast<size_t>(k)];
            ++tests;
            if (rings_meet(view(gi), view(gj))) {
                mine.emplace_back(gi, gj);
            }
        }
#pragma omp for schedule(dynamic, 1) nowait
        for (int64_t k = 0; k < static_cast<int64_t>(answer.host_queries.size()); ++k) {
            const uint32_t gi = answer.host_queries[static_cast<size_t>(k)];
            const RingView p = view(gi);
            const uint32_t i = gi - query_base;
            tree->query(p.box, [&](uint32_t j) {
                if (same && j <= i) {
                    return;
                }
                ++candidates;
                ++tests;
                if (rings_meet(p, tree->ring(j))) {
                    mine.emplace_back(gi, tree_base + j);
                }
            });
        }
#pragma omp critical(davinci_net_device_pairs)
        found.insert(found.end(), mine.begin(), mine.end());
    }
    stats.box_candidates += candidates;
    stats.exact_tests += tests;
    return found;
}

}  // namespace

uint64_t prepare_team_regions_count() { return prepare_team_regions.load(std::memory_order_relaxed); }

namespace {

// The spans of a source stack, acquired on first use and released when this
// leaves, however it leaves (an exception included): no span outlives the call.
class AcquiredSpans {
public:
    explicit AcquiredSpans(const LayerSource& source)
        : source_(source), spans_(source.layers), held_(source.layers, false) {}
    AcquiredSpans(const AcquiredSpans&) = delete;
    AcquiredSpans& operator=(const AcquiredSpans&) = delete;
    ~AcquiredSpans() {
        for (size_t k = 0; k < spans_.size(); ++k) {
            drop(static_cast<uint32_t>(k));
        }
    }

    // Layer k's span, acquired now if not yet. A source that cannot read the
    // layer throws std::runtime_error; a span of other than the summary's rings
    // std::invalid_argument (released again either way).
    const RingSpan& take(uint32_t k) {
        if (!held_[k]) {
            if (!source_.acquire(source_.ctx, k, &spans_[k])) {
                throw std::runtime_error("net extraction: layer " + std::to_string(k) + " could not be read");
            }
            held_[k] = true;
            if (spans_[k].rings != source_.summaries[k].rings) {
                throw std::invalid_argument("net extraction: layer " + std::to_string(k) + " holds " +
                                            std::to_string(spans_[k].rings) + " rings, its summary " +
                                            std::to_string(source_.summaries[k].rings));
            }
        }
        return spans_[k];
    }

    // Every layer's span (the device path uploads the whole stack at once).
    const std::vector<RingSpan>& all() {
        for (size_t k = 0; k < spans_.size(); ++k) {
            take(static_cast<uint32_t>(k));
        }
        return spans_;
    }

    void drop(uint32_t k) {
        if (held_[k]) {
            held_[k] = false;
            spans_[k] = RingSpan{};
            source_.release(source_.ctx, k);
        }
    }

private:
    const LayerSource& source_;
    std::vector<RingSpan> spans_;
    std::vector<bool> held_;
};

bool span_source_acquire(void* ctx, uint32_t k, RingSpan* out) {
    *out = (*static_cast<const std::vector<RingSpan>*>(ctx))[k];
    return true;
}

void span_source_release(void*, uint32_t) {}

}  // namespace

LayerSummary summarize(const RingSpan& span) {
    LayerSummary out;
    out.rings = span.rings;
    out.vertices = span.vertices;
    const int64_t* sizes = span.sizes;
    const int64_t rings = static_cast<int64_t>(span.rings);
    uint64_t banded_edges = 0;
#pragma omp parallel for reduction(+ : banded_edges) schedule(static) if (rings > kTeamGrain)
    for (int64_t i = 0; i < rings; ++i) {
        if (sizes[i] > static_cast<int64_t>(kIndexedRingVertices)) banded_edges += static_cast<uint64_t>(sizes[i]);
    }
    out.banded_edges = banded_edges;
    return out;
}

void net_components(const std::vector<RingSpan>& layers, const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                    int threads, int64_t* component, NetComponentStats& stats, const NetLaneOptions& lane) {
    std::vector<LayerSummary> summaries(layers.size());
    for (size_t k = 0; k < layers.size(); ++k) {
        summaries[k] = summarize(layers[k]);
    }
    LayerSource source;
    source.ctx = const_cast<void*>(static_cast<const void*>(&layers));
    source.summaries = summaries.data();
    source.layers = layers.size();
    source.acquire = &span_source_acquire;
    source.release = &span_source_release;
    net_components(source, pairs, threads, component, stats, lane);
}

void net_components(const LayerSource& source, const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                    int threads, int64_t* component, NetComponentStats& stats, const NetLaneOptions& lane) {
    stats = NetComponentStats{};
    const size_t n = source.layers;
    const std::vector<LayerSummary> summaries(source.summaries, source.summaries + n);
    std::vector<uint64_t> base(n + 1, 0);
    for (size_t k = 0; k < n; ++k) {
        base[k + 1] = base[k] + summaries[k].rings;
    }
    const uint64_t total = base.back();
    if (total >= std::numeric_limits<uint32_t>::max()) {
        throw std::length_error("net extraction: " + std::to_string(total) + " rings, past the 2^32 a run labels");
    }
    // The layer with more rings asks: many small queries share out well. A
    // layer is searched in a self join and wherever it is the smaller side;
    // one that only ever asks is prepared without its box tree.
    const auto asker = [&](uint32_t a, uint32_t b) {
        return (a == b || summaries[a].rings >= summaries[b].rings) ? a : b;
    };
    // A layer that asks every cross join it has (and has a self join) gets its
    // box tree for its self join alone (make_searchable), and that self join
    // where the fewest bytes of other layers are live (self_join_slots,
    // join_order): before its first cross join, between two, or after its last.
    std::vector<bool> has_self(n, false), has_cross(n, false), cross_searched(n, false);
    for (auto [a, b] : pairs) {
        if (a >= n || b >= n) {
            throw std::out_of_range("net extraction: a connection names a layer past the stack");
        }
        if (a == b) {
            has_self[a] = true;
        } else {
            has_cross[a] = has_cross[b] = true;
            cross_searched[asker(a, b) == a ? b : a] = true;
        }
    }
    std::vector<bool> self_last(n, false);
    for (uint32_t k = 0; k < n; ++k) {
        self_last[k] = has_self[k] && has_cross[k] && !cross_searched[k];
    }
    const std::vector<std::pair<uint32_t, uint32_t>> jobs =
        join_order(pairs, n, self_join_slots(pairs, summaries, self_last, cross_searched));
    std::vector<int64_t> first_job(n, -1), last_job(n, -1);
    for (size_t j = 0; j < jobs.size(); ++j) {
        for (uint32_t k : {jobs[j].first, jobs[j].second}) {
            if (first_job[k] < 0) first_job[k] = static_cast<int64_t>(j);
            last_job[k] = static_cast<int64_t>(j);
        }
    }
    std::vector<bool> searched(n, false);
    // per layer, the jobs its box tree stands for: a searched layer's from
    // its first job to the last job that searches it (the tree goes after
    // that one), an asker-only layer's (self_last) its self join alone
    std::vector<int64_t> tree_from(n, -1), tree_to(n, -1);
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto [a, b] = jobs[j];
        const uint32_t t = asker(a, b) == a ? b : a;
        searched[t] = true;
        tree_to[t] = static_cast<int64_t>(j);
        if (tree_from[t] < 0) tree_from[t] = self_last[t] ? static_cast<int64_t>(j) : first_job[t];
    }
    const std::vector<int64_t>& last_searched = tree_to;

    const int team = threads > 0 ? threads : omp_get_max_threads();
    std::vector<PreparedRings> prepared(n);
    std::vector<bool> ready(n, false);
    DisjointSets sets(static_cast<size_t>(total));
    uint64_t held = 0;
    using Clock = std::chrono::steady_clock;
    const auto call_began = Clock::now();
    const auto seconds_since = [](Clock::time_point from) {
        return std::chrono::duration<double>(Clock::now() - from).count();
    };
    // THE SPANS ARE ACQUIRED AS THE JOINS NEED THEM: a layer's span just
    // before its first join (`prepare`), released after its last, so a chain
    // stack holds two or three layers' spans at a time (`spans` is declared
    // before `device`: the device, which reads every span, goes first).
    AcquiredSpans spans(source);
    // Prepare layer k once, with its box tree only when some join searches it; the time
    // goes to prepare_seconds.
    auto prepare = [&](uint32_t k) {
        const Clock::time_point mark = Clock::now();
        if (!ready[k]) {
            prepared[k].prepare(spans.take(k), searched[k] && !self_last[k], team);
            ready[k] = true;
            held += prepared[k].bytes();
            stats.indexed_rings += prepared[k].indexed_rings();
            stats.index_entries += prepared[k].index_entries();
        }
        stats.peak_prepared_bytes = std::max(stats.peak_prepared_bytes, held);
        stats.prepare_seconds += seconds_since(mark);
    };
    // The box tree of an asker-only layer (self_last), built for its self join alone.
    auto ensure_tree = [&](uint32_t k) {
        if (prepared[k].searchable()) {
            return;
        }
        if (!self_last[k]) {
            throw std::logic_error("net extraction: a join searches a layer prepared without its box tree");
        }
        const Clock::time_point mark = Clock::now();
        held -= prepared[k].bytes();
        prepared[k].make_searchable();
        held += prepared[k].bytes();
        stats.peak_prepared_bytes = std::max(stats.peak_prepared_bytes, held);
        stats.prepare_seconds += seconds_since(mark);
    };
    // THE DEVICE, when asked and able: admitted from the summaries (nothing acquired for a
    // stack it declines), then the whole stack acquired and uploaded once, each join tried
    // there first; a join it declines runs here as before
    std::unique_ptr<DeviceStack> device;
    if (lane.min_rings > 0) {
        const Clock::time_point opening = Clock::now();
        device = std::make_unique<DeviceStack>();
        std::string why;
        if (!device->admit(summaries, base, jobs, searched, lane, why, &tree_from, &tree_to) ||
            !device->build(spans.all(), base, lane, team, why)) {
            device.reset();
        }
        stats.device_stack_seconds = seconds_since(opening);
    }
    const Clock::time_point joining = Clock::now();
    bool forest_flat = true;  // every ring points at its root (a fresh forest does)
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto [a, b] = jobs[j];
        // the layer with more rings asks (`asker`; on the device, its work-items, and the
        // tree side's grid is the smaller); the other side is searched
        const uint32_t q = asker(a, b);
        const uint32_t t = q == a ? b : a;
        std::vector<std::pair<uint32_t, uint32_t>> found;
        checks::lane::NetJoinAnswer answer;
        std::string why;
        const bool large_join = summaries[q].rings + summaries[t].rings >=
                                static_cast<uint64_t>(std::max<int64_t>(lane.min_join_rings, 0));
        if (device && large_join &&
            device->session.join(static_cast<uint32_t>(base[q]), static_cast<uint32_t>(summaries[q].rings),
                                 static_cast<uint32_t>(base[t]), static_cast<uint32_t>(summaries[t].rings), a == b,
                                 answer, why)) {
            ++stats.device_joins;
            stats.device_join_seconds += answer.seconds;
            if (!answer.host_queries.empty()) {
                prepare(t);
                ensure_tree(t);
            }
            const Clock::time_point finishing = Clock::now();
            found = finish_device_join(*device, answer, answer.host_queries.empty() ? nullptr : &prepared[t],
                                       static_cast<uint32_t>(base[q]), static_cast<uint32_t>(base[t]), a == b, team,
                                       stats);
            // DAVINCI_NETS_LANE_TRACE (development only): one line per device join
            static const bool traced = std::getenv("DAVINCI_NETS_LANE_TRACE") != nullptr;
            if (traced) {
                std::fprintf(stderr,
                             "nets lane: join %u/%u rings %llu/%llu grid %.4f candidates %.4f (%llu) decide %.4f read "
                             "%.4f s; pairs %zu, host: %zu undecided + %zu queries in %.4f s\n",
                             q, t, static_cast<unsigned long long>(summaries[q].rings),
                             static_cast<unsigned long long>(summaries[t].rings), answer.grid_s, answer.candidates_s,
                             static_cast<unsigned long long>(answer.candidates), answer.decide_s, answer.read_s,
                             answer.touching.size(), answer.undecided.size(), answer.host_queries.size(),
                             seconds_since(finishing));
            }
            stats.touching_pairs += answer.touching.size() + found.size();
            for (const auto& [gi, gj] : answer.touching) {
                sets.unite(gi, gj);
            }
            for (const auto& [gi, gj] : found) {
                sets.unite(gi, gj);
            }
            // the device never reads the forest: it is flattened only before a host join
            // reads it, and before the labels
            forest_flat = false;
        } else {
            prepare(a);
            prepare(b);
            ensure_tree(t);
            Clock::time_point mark = Clock::now();
            if (!forest_flat) {
                sets.flatten();
            }
            stats.unite_seconds += seconds_since(mark);
            mark = Clock::now();
            // Search and union now share the parallel phase; join_seconds
            // includes both, unite_seconds only the serial flattening.
            unite_touching(prepared[q], static_cast<uint32_t>(base[q]), prepared[t],
                           static_cast<uint32_t>(base[t]), a == b, sets, team, stats);
            stats.join_seconds += seconds_since(mark);
            mark = Clock::now();
            sets.flatten();
            stats.unite_seconds += seconds_since(mark);
            forest_flat = true;
        }
        // Release before the next job can prepare either of its layers.
        // The parallel join has ended, so no query still reads this index.
        // The span goes with it unless the device holds the stack (its
        // exact tests read every span until the labels are written). A
        // layer that stays for later joins only to ask drops its box tree
        // now (the asking side takes a ring's box from its vertices).
        for (uint32_t k : {a, b}) {
            if (!ready[k]) {
                continue;
            }
            if (last_job[k] == static_cast<int64_t>(j)) {
                held -= prepared[k].bytes();
                prepared[k].release();
                ready[k] = false;
                if (!device) {
                    spans.drop(k);
                }
            } else if (last_searched[k] == static_cast<int64_t>(j) && prepared[k].searchable()) {
                held -= prepared[k].bytes();
                prepared[k].drop_tree();
                held += prepared[k].bytes();
            }
        }
    }
    if (!forest_flat) {
        sets.flatten();
    }
    stats.host_join_seconds = seconds_since(joining) - stats.device_join_seconds;
    // dense labels in one ascending pass: a ring that is its own root starts
    // the next net; any other ring's root is smaller, so already labelled
    int64_t nets = 0;
    for (uint64_t g = 0; g < total; ++g) {
        const uint32_t root = sets.parent(static_cast<size_t>(g));
        component[g] = root == g ? nets++ : component[root];
    }
    stats.nets = static_cast<uint64_t>(nets);
    const auto prediction = device ? device->session.prediction : checks::lane::CallPrediction{};
    device.reset(); // release the operation lock before acquiring the run-ledger lock
    checks::lane::finish_run_call(checks::lane::Op::Nets, {}, total, 0, seconds_since(call_began),
                                  stats.device_joins > 0, prediction);
}

bool device_meeting_pairs(const RingSpan& first, const RingSpan& second, int threads, const NetLaneOptions& lane,
                          std::vector<std::pair<uint32_t, uint32_t>>& pairs, NetComponentStats& stats,
                          std::vector<uint8_t>* classes) {
    stats = NetComponentStats{};
    pairs.clear();
    if (classes != nullptr) classes->clear();
    const uint64_t total = static_cast<uint64_t>(first.rings) + static_cast<uint64_t>(second.rings);
    if (lane.min_rings <= 0 || first.rings == 0 || second.rings == 0 ||
        total < static_cast<uint64_t>(std::max<int64_t>({lane.min_rings, lane.min_join_rings, 0})) ||
        total >= std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    using Clock = std::chrono::steady_clock;
    const auto seconds_since = [](Clock::time_point from) {
        return std::chrono::duration<double>(Clock::now() - from).count();
    };
    // the layer with more rings asks (the device's work-items; the searched side's grid is the
    // smaller), as in the extraction's joins
    const bool first_asks = first.rings >= second.rings;
    const std::vector<RingSpan> layers{first_asks ? first : second, first_asks ? second : first};
    const std::vector<uint64_t> base{0, layers[0].rings, total};
    const std::vector<std::pair<uint32_t, uint32_t>> jobs{{0, 1}};
    const std::vector<bool> searched{false, true};
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const Clock::time_point opening = Clock::now();
    DeviceStack device;
    std::string why;
    if (!device.open(layers, base, jobs, searched, lane, team, why)) {
        return false;
    }
    stats.device_stack_seconds = seconds_since(opening);
    stats.device_startup_seconds = device.session.prediction.startup_seconds;
    checks::lane::NetJoinAnswer answer;
    const uint32_t tree_base = static_cast<uint32_t>(base[1]);
    if (!device.session.join(0, static_cast<uint32_t>(layers[0].rings), tree_base, static_cast<uint32_t>(layers[1].rings),
                             false, answer, why)) {
        return false;
    }
    stats.device_joins = 1;
    stats.device_join_seconds = answer.seconds;
    // the host's share: the pairs the device left undecided, the query rings it left whole
    PreparedRings tree;
    if (!answer.host_queries.empty()) {
        tree.prepare(layers[1], true, team);
    }
    const std::vector<std::pair<uint32_t, uint32_t>> found =
        finish_device_join(device, answer, answer.host_queries.empty() ? nullptr : &tree, 0, tree_base, false, team, stats);
    // EVERY PAIR THE DEVICE DECIDED, re-derived here with the host's exact test (one ring of each
    // layer, sharing a point): one wrong pair and the whole answer goes back to the CPU. The
    // test's verdict is kept as the pair's class where the caller asks for it.
    const auto& touching = answer.touching;
    std::vector<uint8_t> kinds(classes != nullptr ? touching.size() + found.size() : 0, 0);
    bool confirmed = true;
#pragma omp parallel for num_threads(team) schedule(dynamic, 256) reduction(&& : confirmed)
    for (int64_t k = 0; k < static_cast<int64_t>(touching.size()); ++k) {
        const uint32_t lo = std::min(touching[static_cast<size_t>(k)].first, touching[static_cast<size_t>(k)].second);
        const uint32_t hi = std::max(touching[static_cast<size_t>(k)].first, touching[static_cast<size_t>(k)].second);
        const bool placed = lo < tree_base && hi >= tree_base && hi < total;
        const uint8_t kind = placed ? rings_meeting_class(device.view(lo), device.view(hi)) : 0;
        confirmed = confirmed && kind != 0;
        if (classes != nullptr) kinds[static_cast<size_t>(k)] = kind;
    }
    stats.exact_tests += touching.size();
    if (classes != nullptr) {
        // the host's own pairs are classified too (the host's test found them meeting)
#pragma omp parallel for num_threads(team) schedule(dynamic, 256) if (found.size() > 4096)
        for (int64_t k = 0; k < static_cast<int64_t>(found.size()); ++k) {
            const uint32_t lo = std::min(found[static_cast<size_t>(k)].first, found[static_cast<size_t>(k)].second);
            const uint32_t hi = std::max(found[static_cast<size_t>(k)].first, found[static_cast<size_t>(k)].second);
            kinds[touching.size() + static_cast<size_t>(k)] = rings_meeting_class(device.view(lo), device.view(hi));
        }
    }
    device.session.close();
    if (!confirmed) {
        checks::lane::reject_answer(checks::lane::Op::Nets, "relation join", static_cast<int64_t>(touching.size()), 1);
        return false;
    }
    // each pair as (ring of `first`, ring of `second`), in layer numbering; a class's held-vertex
    // bits follow the pair's orientation (the asking layer was the class's `p`)
    pairs.reserve(touching.size() + found.size());
    const auto local = [&](uint32_t a, uint32_t b) {
        const uint32_t asking = std::min(a, b);
        const uint32_t searched_ring = std::max(a, b) - tree_base;
        return first_asks ? std::make_pair(asking, searched_ring) : std::make_pair(searched_ring, asking);
    };
    for (const auto& [a, b] : touching) {
        pairs.push_back(local(a, b));
    }
    for (const auto& [a, b] : found) {
        pairs.push_back(local(a, b));
    }
    if (classes != nullptr) {
        if (!first_asks) {
            for (uint8_t& kind : kinds) {
                const uint8_t held = static_cast<uint8_t>(((kind & kSecondHoldsFirst) ? kFirstHoldsSecond : 0) |
                                                          ((kind & kFirstHoldsSecond) ? kSecondHoldsFirst : 0));
                kind = static_cast<uint8_t>((kind & kOutlinesMeet) | held);
            }
        }
        *classes = std::move(kinds);
    }
    stats.touching_pairs = pairs.size();
    return true;
}

int64_t edge_components(size_t nodes, const int64_t* a, const int64_t* b,
                        size_t edges, int64_t offset_b, bool active_only,
                        bool dense, int threads, int64_t* labels) {
    if (nodes >= std::numeric_limits<uint32_t>::max())
        throw std::length_error("components: node count exceeds the forest range");
    if (threads < 0) throw std::invalid_argument("components: negative thread count");
    for (size_t i = 0; i < edges; ++i) {
        const Wide target = Wide(b[i]) + offset_b;
        if (a[i] < 0 || static_cast<uint64_t>(a[i]) >= nodes ||
            target < 0 || target >= Wide(nodes))
            throw std::invalid_argument("components: endpoint out of range");
    }
    const int team = threads > 0 ? threads : omp_get_max_threads();
    DisjointSets sets(nodes);
    std::vector<uint8_t> present(active_only ? nodes : 0, 0);
    if (active_only) {
        for (size_t i = 0; i < edges; ++i) {
            present[a[i]] = 1;
            present[static_cast<size_t>(b[i] + offset_b)] = 1;
        }
    }
#pragma omp parallel for num_threads(team) schedule(static)
    for (size_t i = 0; i < edges; ++i)
        sets.unite(static_cast<uint32_t>(a[i]), static_cast<uint32_t>(b[i] + offset_b));
    sets.flatten();
    int64_t count = 0;
    for (size_t i = 0; i < nodes; ++i) {
        if (active_only && !present[i]) { labels[i] = -1; continue; }
        const uint32_t r = sets.parent(i);
        if (r == i) { labels[i] = dense ? count : static_cast<int64_t>(i); ++count; }
        else labels[i] = labels[r];
    }
    return count;
}

}  // namespace davinci::connectivity
