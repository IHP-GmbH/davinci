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

#include "hier/hier_merge.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "api/polygon_set.hpp"
#include "bridge/exact.hpp"
#include "bridge/rings.hpp"

namespace davinci::hier {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// A cell whose own rows hold more vertices than this is merged alone, with
// the span merge's own threads; smaller cells are merged side by side, one
// per thread (the span merge then runs on that one thread).
constexpr i64 kAloneVertices = i64{1} << 16;

// The most member offsets of one array searched by offset; past it the
// array is searched member by member (the constellation memo still folds
// the repeated member pairs).
constexpr i64 kMaxLatticeOffsets = i64{1} << 16;

// Below this many candidate pairs two lists are compared pair by pair;
// above it the second list is sorted by its left side and swept.
constexpr std::size_t kBrutePairs = 4096;

// What a hash map spends on one entry besides its value, for the byte bound
// the two memos share (half each): the node's link, its cached hash, the
// allocator's header of the node, and the entry's bucket.
constexpr std::size_t kHashEntryBytes = 4 * sizeof(void*);
// The allocator's header of one heap block.
constexpr std::size_t kHeapBlockBytes = 2 * sizeof(void*);

constexpr int kShards = 64;

// A constellation whose larger child holds more placed polygons than this
// is not listed under its common box on both sides: the smaller side's
// pieces probe the other by a classified descent instead.
constexpr i64 kListedSubtree = i64{1} << 14;

// A subtree lying wholly inside a polygon of another instance is recorded
// polygon by polygon up to this many placed polygons; a larger one as its
// cell's whole content (one item, in every placement of the cell).
constexpr i64 kListedCover = 16;

// Twice the signed area of ring [v0, v1) of `x`, `y`, exact in 128 bits.
__int128 doubled_area(const i64* x, const i64* y, std::size_t n) {
    __int128 sum = 0;
    for (std::size_t v = 0; v < n; ++v) {
        const std::size_t w = v + 1 < n ? v + 1 : 0;
        sum += static_cast<__int128>(x[v]) * y[w] - static_cast<__int128>(x[w]) * y[v];
    }
    return sum;
}

// The sign of the cross product (b - a) x (c - a): 1, 0 or -1. 128-bit, so
// any two 2^62 coordinates are exact.
int orientation(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return v > 0 ? 1 : (v < 0 ? -1 : 0);
}

// Whether (px, py), collinear with segment a-b, lies on it (closed).
bool on_segment(i64 ax, i64 ay, i64 bx, i64 by, i64 px, i64 py) {
    return std::min(ax, bx) <= px && px <= std::max(ax, bx) && std::min(ay, by) <= py && py <= std::max(ay, by);
}

// One directed edge of a placed polygon, with its box.
struct Edge {
    i64 x0, y0, x1, y1;
    Box box() const { return Box{std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)}; }
};

// Whether two closed segments share a point.
bool segments_meet(const Edge& a, const Edge& b) {
    const int o1 = orientation(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0);
    const int o2 = orientation(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1);
    const int o3 = orientation(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0);
    const int o4 = orientation(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && on_segment(a.x0, a.y0, a.x1, a.y1, b.x0, b.y0)) return true;
    if (o2 == 0 && on_segment(a.x0, a.y0, a.x1, a.y1, b.x1, b.y1)) return true;
    if (o3 == 0 && on_segment(b.x0, b.y0, b.x1, b.y1, a.x0, a.y0)) return true;
    if (o4 == 0 && on_segment(b.x0, b.y0, b.x1, b.y1, a.x1, a.y1)) return true;
    return false;
}

// Every pair (i, j) of two box lists whose closed boxes touch: f(i, j);
// returns early when f returns true. Pair by pair for short lists, else the
// second list sorted by its left side and swept per item of the first.
template <class BoxOfA, class BoxOfB, class F>
void touching_pairs(std::size_t na, BoxOfA&& box_a, std::size_t nb, BoxOfB&& box_b, F&& f) {
    if (na == 0 || nb == 0) return;
    if (na * nb <= kBrutePairs) {
        for (std::size_t i = 0; i < na; ++i) {
            const Box a = box_a(i);
            for (std::size_t j = 0; j < nb; ++j) {
                if (a.touches(box_b(j)) && f(i, j)) return;
            }
        }
        return;
    }
    std::vector<std::size_t> order(nb);
    for (std::size_t j = 0; j < nb; ++j) order[j] = j;
    std::vector<i64> left(nb);
    for (std::size_t j = 0; j < nb; ++j) left[j] = box_b(j).x0;
    std::sort(order.begin(), order.end(), [&](std::size_t p, std::size_t q) { return left[p] < left[q]; });
    // the widest box of the second list bounds how far left a touching one starts
    i64 widest = 0;
    for (std::size_t j = 0; j < nb; ++j) {
        const Box b = box_b(j);
        widest = std::max(widest, b.x1 - b.x0);
    }
    for (std::size_t i = 0; i < na; ++i) {
        const Box a = box_a(i);
        const i64 from = a.x0 - widest;
        auto it = std::lower_bound(order.begin(), order.end(), from,
                                   [&](std::size_t j, i64 v) { return left[j] < v; });
        for (; it != order.end() && left[*it] <= a.x1; ++it) {
            if (a.touches(box_b(*it)) && f(i, *it)) return;
        }
    }
}

// A merged polygon placed into a refinement's frame: its rings' vertices
// (hull first), ring offsets, its edges.
struct PlacedPolygon {
    std::vector<i64> x, y;
    std::vector<std::size_t> ring_off;   // ring r is [ring_off[r], ring_off[r + 1])
    Box box;

    // The edges of every ring whose box touches `clip`.
    void edges_touching(const Box& clip, std::vector<Edge>& out) const {
        out.clear();
        for (std::size_t r = 0; r + 1 < ring_off.size(); ++r) {
            const std::size_t v0 = ring_off[r], v1 = ring_off[r + 1];
            for (std::size_t v = v0; v < v1; ++v) {
                const std::size_t w = v + 1 < v1 ? v + 1 : v0;
                const Edge e{x[v], y[v], x[w], y[w]};
                if (e.box().touches(clip)) out.push_back(e);
            }
        }
    }

    // Whether (px, py) -- known to be on no edge -- lies inside: even-odd
    // over every ring, so a point in a hole is outside.
    bool holds(i64 px, i64 py) const {
        bool inside = false;
        for (std::size_t r = 0; r + 1 < ring_off.size(); ++r) {
            const std::size_t v0 = ring_off[r], v1 = ring_off[r + 1];
            for (std::size_t v = v0; v < v1; ++v) {
                const std::size_t w = v + 1 < v1 ? v + 1 : v0;
                if ((y[v] > py) == (y[w] > py)) continue;
                // the edge crosses the horizontal through py: is the crossing right of px?
                const __int128 lhs = static_cast<__int128>(px - x[v]) * (y[w] - y[v]);
                const __int128 rhs = static_cast<__int128>(x[w] - x[v]) * (py - y[v]);
                if (y[w] > y[v] ? lhs < rhs : lhs > rhs) inside = !inside;
            }
        }
        return inside;
    }
};

// Whether two placed polygons touch or share area. Any common boundary
// point lies in both boxes, so only the edges reaching the common box are
// paired; with no boundary point in common the two are nested or apart,
// and one vertex of each, tested against the other, decides.
bool polygons_interact(const PlacedPolygon& a, const PlacedPolygon& b, std::vector<Edge>& ea,
                       std::vector<Edge>& eb) {
    const Box clip = a.box.clipped(b.box);
    if (clip.empty()) return false;
    a.edges_touching(clip, ea);
    b.edges_touching(clip, eb);
    bool meet = false;
    touching_pairs(
        ea.size(), [&](std::size_t i) { return ea[i].box(); }, eb.size(),
        [&](std::size_t j) { return eb[j].box(); },
        [&](std::size_t i, std::size_t j) {
            meet = segments_meet(ea[i], eb[j]);
            return meet;
        });
    if (meet) return true;
    return b.holds(a.x[0], a.y[0]) || a.holds(b.x[0], b.y[0]);
}

// The edges of one placed polygon, sorted by their left side, for the one
// question a classified descent asks of a box: does any edge reach it?
// 40 B an edge, built once per probing polygon.
class EdgeIndex {
public:
    explicit EdgeIndex(const PlacedPolygon& p) {
        p.edges_touching(p.box, edges_);
        std::sort(edges_.begin(), edges_.end(),
                  [](const Edge& a, const Edge& b) { return std::min(a.x0, a.x1) < std::min(b.x0, b.x1); });
        left_.reserve(edges_.size());
        for (const Edge& e : edges_) {
            left_.push_back(std::min(e.x0, e.x1));
            widest_ = std::max(widest_, std::max(e.x0, e.x1) - left_.back());
        }
    }

    // Whether the closed box of some edge touches `b`. O(log E + edges
    // whose left side lies within the widest edge of b's left side).
    bool reaches(const Box& b) const {
        auto it = std::lower_bound(left_.begin(), left_.end(), b.x0 - widest_);
        for (std::size_t k = static_cast<std::size_t>(it - left_.begin()); k < left_.size() && left_[k] <= b.x1;
             ++k) {
            if (edges_[k].box().touches(b)) return true;
        }
        return false;
    }

private:
    std::vector<Edge> edges_;
    std::vector<i64> left_;
    i64 widest_ = 0;
};

// One merged polygon of some cell, placed by `t` into a refinement's frame,
// and its placement path from the cell the refinement descended from.
struct Piece {
    i32 poly;
    Trans t;
    Box box;
    i32 path;
};

// A descent's answer in the child's own frame: the polygon, its transform
// into the child and its placement path from the child.
struct PieceRef {
    i32 poly;
    Trans t;
    i32 path;
};

// One step of a recorded placement path.
struct PathNode {
    i32 parent;    // the path without this step; -1 the empty path
    i32 place;     // the placement record
    i64 member;    // its member
    bool operator==(const PathNode& o) const {
        return parent == o.parent && place == o.place && member == o.member;
    }
};

std::size_t mix(std::size_t h, std::uint64_t v);

struct PathNodeHash {
    std::size_t operator()(const PathNode& n) const {
        std::size_t h = mix(0, static_cast<std::uint64_t>(n.parent));
        h = mix(h, static_cast<std::uint64_t>(n.place));
        return mix(h, static_cast<std::uint64_t>(n.member));
    }
};

// The placement paths the search records, each interned once: a path is
// its last step and the id of the path before it, so a path of any depth
// is one 32-bit id. Written by every thread during the search (sharded
// locks), read after it. About 60 B a distinct path.
class PathTrie {
public:
    i32 intern(i32 parent, i32 place, i64 member) {
        const PathNode key{parent, place, member};
        const std::size_t shard = PathNodeHash{}(key) % kShards;
        Shard& s = shards_[shard];
        std::lock_guard<std::mutex> hold(s.lock);
        auto it = s.ids.find(key);
        if (it != s.ids.end()) return it->second;
        const std::size_t local = s.nodes.size();
        if (local >= static_cast<std::size_t>(std::numeric_limits<i32>::max() / kShards)) {
            throw std::length_error("hier merge: too many placement paths");
        }
        const i32 id = static_cast<i32>(local * kShards + shard);
        s.nodes.push_back(key);
        s.ids.emplace(key, id);
        return id;
    }
    // After the search only.
    const PathNode& node(i32 id) const {
        return shards_[static_cast<std::size_t>(id) % kShards].nodes[static_cast<std::size_t>(id) / kShards];
    }
    // The steps of path `id`, outermost first.
    void steps(i32 id, std::vector<PathNode>& out) const {
        out.clear();
        for (; id >= 0; id = node(id).parent) out.push_back(node(id));
        std::reverse(out.begin(), out.end());
    }
    std::size_t size() const {
        std::size_t n = 0;
        for (const Shard& s : shards_) n += s.nodes.size();
        return n;
    }
    // After the search: the interning map is not read again.
    void forget_ids() {
        for (Shard& s : shards_) decltype(s.ids)().swap(s.ids);
    }
    void clear() {
        for (Shard& s : shards_) {
            decltype(s.ids)().swap(s.ids);
            std::vector<PathNode>().swap(s.nodes);
        }
    }

private:
    struct Shard {
        std::mutex lock;
        std::vector<PathNode> nodes;
        std::unordered_map<PathNode, i32, PathNodeHash> ids;
    };
    Shard shards_[kShards];
};

// One side of a recorded touch: the placement path from the cell the
// search stood in, and at its end a merged polygon (what >= 0) or the whole
// content of the cell the path ends at (what = -1 - cell).
struct Endpoint {
    i32 path;
    i32 what;
};

// A touching pair of a constellation, each side in its own child's frame
// (a: the key's first child, b: its second).
struct PairRecord {
    i32 constellation;
    Endpoint a, b;
};

// A member pair of `cell` that repeats a constellation: the member holding
// the key's first child and the one holding its second.
struct HitRecord {
    i32 constellation;
    i32 cell;
    i32 place_first, place_second;
    i64 member_first, member_second;
};

// An array offset (columns, rows) of placement `place` in `cell`: every
// member pair (c, r), (c + da, r + db) repeats the constellation; with
// `swapped` the key's first child is the second member.
struct LatticeRecord {
    i32 constellation;
    i32 cell;
    i32 place;
    bool swapped;
    i64 da, db;
};

// An own polygon of `cell` touching something of a member's subtree.
struct DirectRecord {
    i32 cell;
    i32 poly;
    Endpoint other;
};

// The constellation key: two children and the second's transform seen from
// the first, ordered so a pair and its mirror image share one key.
struct ConstellationKey {
    i32 a, b;
    int code;
    i64 dx, dy;
    bool operator==(const ConstellationKey& o) const {
        return a == o.a && b == o.b && code == o.code && dx == o.dx && dy == o.dy;
    }
    bool operator<(const ConstellationKey& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        if (code != o.code) return code < o.code;
        if (dx != o.dx) return dx < o.dx;
        return dy < o.dy;
    }
};

// The window key: a child and a box in its frame.
struct WindowKey {
    i32 cell;
    Box w;
    bool operator==(const WindowKey& o) const { return cell == o.cell && w == o.w; }
};

std::size_t mix(std::size_t h, std::uint64_t v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return h * 0x9E3779B97F4A7C15ULL + static_cast<std::size_t>(v);
}

struct ConstellationHash {
    std::size_t operator()(const ConstellationKey& k) const {
        std::size_t h = mix(0, static_cast<std::uint64_t>(k.a));
        h = mix(h, static_cast<std::uint64_t>(k.b));
        h = mix(h, static_cast<std::uint64_t>(k.code));
        h = mix(h, static_cast<std::uint64_t>(k.dx));
        return mix(h, static_cast<std::uint64_t>(k.dy));
    }
};

struct WindowHash {
    std::size_t operator()(const WindowKey& k) const {
        std::size_t h = mix(0, static_cast<std::uint64_t>(k.cell));
        h = mix(h, static_cast<std::uint64_t>(k.w.x0));
        h = mix(h, static_cast<std::uint64_t>(k.w.y0));
        h = mix(h, static_cast<std::uint64_t>(k.w.x1));
        return mix(h, static_cast<std::uint64_t>(k.w.y1));
    }
};

// The constellations searched so far, shared by every thread: claim()
// gives the constellation's id and whether the caller is the first to ask
// (and must refine it, recording its pairs under that id). Past `cap_bytes`
// a new constellation is not kept: it gets a fresh id each time, so it is
// refined again, which only costs time.
class ConstellationMemo {
public:
    // What one entry holds: its hash node (key and id) and its bucket.
    static constexpr std::size_t kEntryBytes = kHashEntryBytes + sizeof(std::pair<const ConstellationKey, i32>);
    explicit ConstellationMemo(std::size_t cap_bytes) : cap_(cap_bytes / kEntryBytes) {}
    i32 claim(const ConstellationKey& k, bool& first) {
        Shard& s = shards_[ConstellationHash{}(k) % kShards];
        std::lock_guard<std::mutex> hold(s.lock);
        auto it = s.ids.find(k);
        if (it != s.ids.end()) {
            first = false;
            return it->second;
        }
        first = true;
        const i64 id = next_.fetch_add(1, std::memory_order_relaxed);
        if (id >= std::numeric_limits<i32>::max()) throw std::length_error("hier merge: too many constellations");
        if (size_.load(std::memory_order_relaxed) < cap_) {
            s.ids.emplace(k, static_cast<i32>(id));
            size_.fetch_add(1, std::memory_order_relaxed);
        }
        return static_cast<i32>(id);
    }
    std::size_t size() const { return size_.load(); }
    std::size_t bytes() const { return size() * kEntryBytes; }
    i64 ids() const { return next_.load(); }

private:
    struct Shard {
        std::mutex lock;
        std::unordered_map<ConstellationKey, i32, ConstellationHash> ids;
    };
    Shard shards_[kShards];
    std::size_t cap_;
    std::atomic<std::size_t> size_{0};
    std::atomic<i64> next_{0};
};

// The descents answered so far, per (child, window), up to `cap_bytes` in
// all. Every kept answer is counted, an empty one too: its entry costs the
// same whatever it holds.
class WindowMemo {
public:
    using Answer = std::shared_ptr<const std::vector<PieceRef>>;
    // What one entry holds besides its references: its hash node (key and
    // shared pointer) and bucket, and the answer's own block (the shared
    // control block with the vector in it) and the header of the vector's
    // buffer.
    static constexpr std::size_t kEntryBytes = kHashEntryBytes + sizeof(std::pair<const WindowKey, Answer>) +
                                               kHeapBlockBytes + 2 * sizeof(void*) +
                                               sizeof(std::vector<PieceRef>) + kHeapBlockBytes;
    // The buffer is counted by its capacity: an answer grown by push_back
    // holds up to twice the references it lists.
    static std::size_t cost(const Answer& a) { return kEntryBytes + a->capacity() * sizeof(PieceRef); }
    explicit WindowMemo(std::size_t cap_bytes) : cap_(cap_bytes) {}
    Answer find(const WindowKey& k) {
        Shard& s = shards_[WindowHash{}(k) % kShards];
        std::lock_guard<std::mutex> hold(s.lock);
        auto it = s.map.find(k);
        return it == s.map.end() ? nullptr : it->second;
    }
    // Keeps `a` under `k` unless that takes the memo past its bound. The
    // bound is claimed before the entry is made, so threads racing for the
    // last bytes never pass it together.
    void keep(const WindowKey& k, Answer a) {
        const std::size_t c = cost(a);
        std::size_t held = bytes_.load(std::memory_order_relaxed);
        do {
            if (held + c > cap_) return;
        } while (!bytes_.compare_exchange_weak(held, held + c, std::memory_order_relaxed));
        Shard& s = shards_[WindowHash{}(k) % kShards];
        std::lock_guard<std::mutex> hold(s.lock);
        if (s.map.emplace(k, a).second) {
            refs_.fetch_add(a->size(), std::memory_order_relaxed);
            entries_.fetch_add(1, std::memory_order_relaxed);
        } else {
            bytes_.fetch_sub(c, std::memory_order_relaxed);
        }
    }
    std::size_t entries() const { return entries_.load(); }
    std::size_t refs() const { return refs_.load(); }
    std::size_t bytes() const { return bytes_.load(); }

private:
    struct Shard {
        std::mutex lock;
        std::unordered_map<WindowKey, Answer, WindowHash> map;
    };
    Shard shards_[kShards];
    std::size_t cap_;
    std::atomic<std::size_t> bytes_{0};
    std::atomic<std::size_t> refs_{0};
    std::atomic<std::size_t> entries_{0};
};

// A union-find over item ids (path halving, union by smaller id so a
// cluster's representative is its first item).
i32 find_root(std::vector<i32>& parent, i32 a) {
    while (parent[static_cast<std::size_t>(a)] != a) {
        const i32 up = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
        parent[static_cast<std::size_t>(a)] = up;
        a = up;
    }
    return a;
}

void unite(std::vector<i32>& parent, i32 a, i32 b) {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a == b) return;
    if (a < b) std::swap(a, b);
    parent[static_cast<std::size_t>(a)] = b;
}

// The image of a child item made in a parent: the placement member and
// the child item.
struct ImageKey {
    i32 place;
    i32 child;
    i64 member;
    bool operator==(const ImageKey& o) const { return place == o.place && child == o.child && member == o.member; }
};

struct ImageHash {
    std::size_t operator()(const ImageKey& k) const {
        std::size_t h = mix(0, static_cast<std::uint64_t>(k.place));
        h = mix(h, static_cast<std::uint64_t>(k.child));
        return mix(h, static_cast<std::uint64_t>(k.member));
    }
};

// The range of k with |k * step| <= extent, within [0, n - 1].
i64 offset_reach(i64 step, i64 extent, i64 n) {
    if (step == 0) return n - 1;
    const i64 k = extent / (step < 0 ? -step : step);
    return k < n - 1 ? k : n - 1;
}

bool same_record(const Placement& a, const Placement& b) {
    return a.child == b.child && a.code == b.code && a.dx == b.dx && a.dy == b.dy && a.cols == b.cols &&
           a.rows == b.rows && a.cx == b.cx && a.cy == b.cy && a.rx == b.rx && a.ry == b.ry;
}

}  // namespace

// The per-thread search of the interaction pass (one cell at a time).
class InteractionSearch {
public:
    InteractionSearch(HierMerge& m, ConstellationMemo& memo, WindowMemo& windows, PathTrie& paths)
        : m_(m), index_(*m.index_), li_(index_.layer(0)), memo_(memo), windows_(windows), paths_(paths) {}

    HierMergeStats tally;
    // What this thread found (merged into the search's records at the end).
    std::vector<PairRecord> pairs;
    std::vector<HitRecord> hits;
    std::vector<LatticeRecord> lattices;
    std::vector<DirectRecord> directs;

    // Search cell `cell`: own polygons against the members they touch,
    // placements against each other, each array against its own members.
    void run(i32 cell) {
        own_against_placements(cell);
        placements_against_placements(cell);
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const Placement& pl = index_.placement(static_cast<i32>(p));
            if (pl.members() > 1) members_against_members(cell, static_cast<i32>(p), pl);
        }
    }

private:
    HierMerge& m_;
    const Index& index_;
    const LayerIndex& li_;
    ConstellationMemo& memo_;
    WindowMemo& windows_;
    PathTrie& paths_;
    std::vector<Edge> ea_, eb_;
    std::vector<i32> local_parent_;
    std::vector<PieceRef> covered_;

    const Box& sub_box(i32 cell) const { return li_.sub_bb[static_cast<std::size_t>(cell)]; }
    const Box& poly_box(i32 poly) const { return li_.bbox[static_cast<std::size_t>(poly)]; }
    void mark(i32 poly) { m_.mark_[static_cast<std::size_t>(poly)].store(1, std::memory_order_relaxed); }

    // Every polygon of `cell`'s subtree whose box touches `q` (cell's
    // frame), with its transform into the root of the descent (`to`) and
    // its placement path from that root (`path` the path to `cell`).
    void descend(i32 cell, const Box& q, const Trans& to, i32 path, int depth, std::vector<PieceRef>& out) {
        if (depth >= kMaxDepth) throw std::length_error("hier: a placement path deeper than the depth guard");
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li_.own_bb[c].touches(q)) {
            if (li_.grid[c].built()) {
                li_.grid[c].query(q, [&](i32 row) { out.push_back(PieceRef{row, to, path}); });
            } else {
                for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
                    const i32 row = li_.cell_rows[static_cast<std::size_t>(k)];
                    if (poly_box(row).touches(q)) out.push_back(PieceRef{row, to, path});
                }
            }
        }
        index_.placements_touching(cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans t = pl.member(mem);
                const Box cq = inverse(t).apply(q);
                if (!child.touches(cq)) return;
                descend(pl.child, cq, compose(to, t), paths_.intern(path, p, mem), depth + 1, out);
            });
        });
    }

    // The polygons of `cell`'s subtree whose boxes touch `w` (the cell's
    // frame), each with its transform into the cell and its path from it:
    // answered once per (cell, window).
    WindowMemo::Answer under(i32 cell, const Box& w) {
        ++tally.window_queries;
        const WindowKey key{cell, w};
        if (WindowMemo::Answer got = windows_.find(key)) {
            ++tally.window_hits;
            return got;
        }
        auto found = std::make_shared<std::vector<PieceRef>>();
        descend(cell, w, Trans{}, -1, 0, *found);
        tally.largest_descent = std::max(tally.largest_descent, static_cast<i64>(found->size()));
        WindowMemo::Answer answer = std::move(found);
        windows_.keep(key, answer);
        return answer;
    }

    // The pieces of `cell`'s subtree placed by `t` whose boxes touch `w`
    // (the placed frame), their paths from `cell`.
    void pieces_under(i32 cell, const Trans& t, const Box& w, std::vector<Piece>& out) {
        out.clear();
        const WindowMemo::Answer refs = under(cell, inverse(t).apply(w));
        out.reserve(refs->size());
        for (const PieceRef& r : *refs) {
            const Trans placed = compose(t, r.t);
            out.push_back(Piece{r.poly, placed, placed.apply(poly_box(r.poly)), r.path});
        }
    }

    // A merged polygon's rings placed by `t`; a mirroring transform keeps
    // the vertex order (only point membership is asked of it).
    void place(const Piece& p, PlacedPolygon& out) const {
        out.x.clear();
        out.y.clear();
        out.ring_off.assign(1, 0);
        auto add_ring = [&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1) {
            for (i64 v = v0; v < v1; ++v) {
                i64 px, py;
                p.t.apply(xs[static_cast<std::size_t>(v)], ys[static_cast<std::size_t>(v)], px, py);
                out.x.push_back(px);
                out.y.push_back(py);
            }
            out.ring_off.push_back(out.x.size());
        };
        const std::size_t k = static_cast<std::size_t>(p.poly);
        add_ring(m_.hx_, m_.hy_, m_.hvoff_[k], m_.hvoff_[k + 1]);
        for (i64 h = m_.hole_off_[k]; h < m_.hole_off_[k + 1]; ++h) {
            const std::size_t hh = static_cast<std::size_t>(h);
            add_ring(m_.ox_, m_.oy_, m_.ovoff_[hh], m_.ovoff_[hh + 1]);
        }
        out.box = p.box;
    }

    // Every pair of pieces of the two sides whose boxes touch, tested
    // exactly; both polygons of a touching pair are marked and the pair is
    // recorded under `constellation`. A pair whose pieces are joined already
    // through pairs of this refinement is not tested: the clusters need the
    // pieces' connection, not every edge of it.
    void refine(const std::vector<Piece>& a, const std::vector<Piece>& b, i32 constellation) {
        std::vector<PlacedPolygon> placed_a(a.size()), placed_b(b.size());
        std::vector<std::uint8_t> ready_a(a.size(), 0), ready_b(b.size(), 0);
        local_parent_.resize(a.size() + b.size());
        for (std::size_t k = 0; k < local_parent_.size(); ++k) local_parent_[k] = static_cast<i32>(k);
        const i32 nb_base = static_cast<i32>(a.size());
        touching_pairs(
            a.size(), [&](std::size_t i) { return a[i].box; }, b.size(), [&](std::size_t j) { return b[j].box; },
            [&](std::size_t i, std::size_t j) {
                const i32 li = static_cast<i32>(i), lj = nb_base + static_cast<i32>(j);
                if (find_root(local_parent_, li) == find_root(local_parent_, lj)) return false;
                if (!ready_a[i]) {
                    place(a[i], placed_a[i]);
                    ready_a[i] = 1;
                }
                if (!ready_b[j]) {
                    place(b[j], placed_b[j]);
                    ready_b[j] = 1;
                }
                ++tally.polygon_pairs;
                if (polygons_interact(placed_a[i], placed_b[j], ea_, eb_)) {
                    ++tally.touching_pairs;
                    mark(a[i].poly);
                    mark(b[j].poly);
                    unite(local_parent_, li, lj);
                    pairs.push_back(PairRecord{constellation, Endpoint{a[i].path, a[i].poly},
                                               Endpoint{b[j].path, b[j].poly}});
                }
                return false;
            });
    }

    // Every polygon of `cell`'s subtree marked, once per cell (a subtree
    // lying wholly inside another instance's polygon).
    void mark_subtree(i32 cell) {
        if (m_.subtree_marked_[static_cast<std::size_t>(cell)].exchange(1)) return;
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) mark(li_.cell_rows[static_cast<std::size_t>(k)]);
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const i32 child = index_.placement(static_cast<i32>(p)).child;
            if (!sub_box(child).empty()) mark_subtree(child);
        }
    }

    // Polygon `a` (placed, its edges in `edges`) against the subtree of
    // `cell` placed by `t` into a's frame, CLASSIFIED by a's boundary: a
    // subtree box no edge of a reaches lies wholly inside a (every polygon
    // of it interacts: marked) or wholly outside (pruned); only boxes a's
    // boundary crosses are descended. So the work is bounded by what lies
    // along a's edges, not by a's box -- a ring around a block never lists
    // the block. A polygon whose box no edge reaches is inside or apart:
    // one of its vertices decides. Every hit is handed to `found` as an
    // endpoint: its path from the descent's root (`path`: the path to
    // `cell`) and the polygon, or the whole content of a subtree inside a.
    template <class Found>
    void classified_descent(i32 a_poly, const PlacedPolygon& a, const EdgeIndex& edges, i32 cell,
                            const Trans& t, i32 path, int depth, PlacedPolygon& scratch, Found& found) {
        if (depth >= kMaxDepth) throw std::length_error("hier: a placement path deeper than the depth guard");
        const std::size_t c = static_cast<std::size_t>(cell);
        const Box q = inverse(t).apply(a.box);
        auto own = [&](i32 r) {
            const Box rb = t.apply(poly_box(r));
            if (!rb.touches(a.box)) return;
            ++tally.polygon_pairs;
            bool hit;
            if (!edges.reaches(rb)) {
                const std::size_t v = static_cast<std::size_t>(m_.hvoff_[static_cast<std::size_t>(r)]);
                i64 px, py;
                t.apply(m_.hx_[v], m_.hy_[v], px, py);
                hit = a.holds(px, py);
            } else {
                place(Piece{r, t, rb}, scratch);
                hit = polygons_interact(a, scratch, ea_, eb_);
            }
            if (hit) {
                ++tally.touching_pairs;
                mark(a_poly);
                mark(r);
                found(Endpoint{path, r});
            }
        };
        if (li_.grid[c].built()) {
            li_.grid[c].query(q, own);
        } else {
            for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
                const i32 r = li_.cell_rows[static_cast<std::size_t>(k)];
                if (poly_box(r).touches(q)) own(r);
            }
        }
        index_.placements_touching(cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans tm = compose(t, pl.member(mem));
                const Box s = tm.apply(child);
                if (!s.touches(a.box)) return;
                if (!edges.reaches(s)) {
                    // no boundary point of a in s: s is inside a or apart from it
                    if (a.holds(s.x0, s.y0)) {
                        ++tally.touching_pairs;
                        mark(a_poly);
                        mark_subtree(pl.child);
                        const i32 to_child = paths_.intern(path, p, mem);
                        if (m_.flat_count_[static_cast<std::size_t>(pl.child)] > kListedCover) {
                            found(Endpoint{to_child, -1 - pl.child});
                            return;
                        }
                        // a small subtree: its polygons one by one, so its cell keeps its clusters
                        covered_.clear();
                        descend(pl.child, child, tm, to_child, depth + 1, covered_);
                        for (const PieceRef& piece : covered_) found(Endpoint{piece.path, piece.poly});
                    }
                    return;
                }
                classified_descent(a_poly, a, edges, pl.child, tm, paths_.intern(path, p, mem), depth + 1, scratch,
                                   found);
            });
        });
    }

    // Every own polygon of `cell` against the subtrees of the members its
    // box touches, by a classified descent (the polygon's edges indexed once).
    void own_against_placements(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        PlacedPolygon placed, scratch;
        for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) {
            const i32 poly = li_.cell_rows[static_cast<std::size_t>(k)];
            const Box& pb = poly_box(poly);
            bool any = false;
            index_.placements_touching(cell, pb, [&](i32) { any = true; });
            if (!any) continue;
            place(Piece{poly, Trans{}, pb, -1}, placed);
            const EdgeIndex edges(placed);
            auto record = [&](const Endpoint& e) { directs.push_back(DirectRecord{cell, poly, e}); };
            index_.placements_touching(cell, pb, [&](i32 p) {
                const Placement& pl = index_.placement(p);
                const Box& child = sub_box(pl.child);
                for_lattice_members(pl, child, pb, [&](i64 mem) {
                    const Trans t = pl.member(mem);
                    if (!t.apply(child).touches(pb)) return;
                    ++tally.item_pairs;
                    classified_descent(poly, placed, edges, pl.child, t, paths_.intern(-1, p, mem), 1, scratch,
                                       record);
                });
            });
        }
    }

    // The pieces of one side probed one by one into the other side's
    // subtree (`cell` placed by `t`), each by a classified descent: what a
    // constellation of two large subtrees costs is the smaller side's
    // pieces, never the other side's listing. `side_first`: the probing
    // side holds the constellation's first child.
    void probe_pieces(const std::vector<Piece>& side, i32 cell, const Trans& t, i32 path, int depth,
                      i32 constellation, bool side_first) {
        PlacedPolygon placed, scratch;
        for (const Piece& s : side) {
            place(s, placed);
            const EdgeIndex edges(placed);
            const Endpoint mine{s.path, s.poly};
            auto record = [&](const Endpoint& e) {
                pairs.push_back(side_first ? PairRecord{constellation, mine, e} : PairRecord{constellation, e, mine});
            };
            classified_descent(s.poly, placed, edges, cell, t, path, depth, scratch, record);
        }
    }

    // The pieces of `cell`'s subtree placed by `t` (path `path` from its
    // side's root) whose boxes touch `w`, listed directly (no window memo:
    // the paths carry this node's prefix).
    void pieces_at(i32 cell, const Trans& t, i32 path, int depth, const Box& w, std::vector<Piece>& out) {
        std::vector<PieceRef> refs;
        descend(cell, inverse(t).apply(w), t, path, depth, refs);
        out.clear();
        out.reserve(refs.size());
        for (const PieceRef& r : refs) out.push_back(Piece{r.poly, r.t, r.t.apply(poly_box(r.poly)), r.path});
    }

    // One subtree node of a constellation's side: a cell placed by `t`
    // into the first child's frame, its path from its side's root.
    struct Node {
        i32 cell;
        Trans t;
        i32 path;
        int depth;
    };

    // Two subtrees of a constellation (`a` on the first child's side, `b`
    // on the second's), refined inside `w` (the first child's frame) with
    // the work bounded by where they meet: two small ones are listed and
    // paired; a small one against a large one probes it piece by piece
    // (classified descents); two large ones split the larger -- its own
    // polygons under w probe the other, each of its members that reaches w
    // and the other's box is refined against the other in the narrower
    // window. Nothing is listed past kListedSubtree polygons on a side.
    void dual_refine(const Node& a, const Node& b, const Box& w, i32 constellation) {
        if (w.empty()) return;
        if (std::max(a.depth, b.depth) >= kMaxDepth) {
            throw std::length_error("hier: a placement path deeper than the depth guard");
        }
        const i64 na = m_.flat_count_[static_cast<std::size_t>(a.cell)];
        const i64 nb = m_.flat_count_[static_cast<std::size_t>(b.cell)];
        std::vector<Piece> side_a, side_b;
        if (std::max(na, nb) <= kListedSubtree) {
            pieces_at(a.cell, a.t, a.path, a.depth, w, side_a);
            pieces_at(b.cell, b.t, b.path, b.depth, w, side_b);
            refine(side_a, side_b, constellation);
            return;
        }
        if (std::min(na, nb) <= kListedSubtree) {
            if (na <= nb) {
                pieces_at(a.cell, a.t, a.path, a.depth, w, side_a);
                probe_pieces(side_a, b.cell, b.t, b.path, b.depth, constellation, true);
            } else {
                pieces_at(b.cell, b.t, b.path, b.depth, w, side_b);
                probe_pieces(side_b, a.cell, a.t, a.path, a.depth, constellation, false);
            }
            return;
        }
        const bool split_a = na >= nb;
        const Node& big = split_a ? a : b;
        const Node& other = split_a ? b : a;
        const Box other_box = other.t.apply(sub_box(other.cell));
        // the big side's own polygons under w, probing the other side
        const std::size_t c = static_cast<std::size_t>(big.cell);
        const Box q = inverse(big.t).apply(w);
        std::vector<Piece> own;
        if (li_.own_bb[c].touches(q)) {
            auto take = [&](i32 row) {
                const Box pb = big.t.apply(poly_box(row));
                if (pb.touches(w)) own.push_back(Piece{row, big.t, pb, big.path});
            };
            if (li_.grid[c].built()) {
                li_.grid[c].query(q, take);
            } else {
                for (i64 k = li_.cell_off[c]; k < li_.cell_off[c + 1]; ++k) take(li_.cell_rows[static_cast<std::size_t>(k)]);
            }
        }
        if (!own.empty()) probe_pieces(own, other.cell, other.t, other.path, other.depth, constellation, split_a);
        // its members, each against the other side in the narrower window
        index_.placements_touching(big.cell, q, [&](i32 p) {
            const Placement& pl = index_.placement(p);
            const Box& child = sub_box(pl.child);
            if (child.empty()) return;
            for_lattice_members(pl, child, q, [&](i64 mem) {
                const Trans tm = compose(big.t, pl.member(mem));
                const Box narrower = w.clipped(tm.apply(child)).clipped(other_box);
                if (narrower.empty()) return;
                const Node part{pl.child, tm, paths_.intern(big.path, p, mem), big.depth + 1};
                if (split_a) {
                    dual_refine(part, other, narrower, constellation);
                } else {
                    dual_refine(other, part, narrower, constellation);
                }
            });
        });
    }

    // One member against another, by their constellation: the second
    // child's transform seen from the first, normalised with its mirror
    // image. Returns the constellation's id, or -1 when the two subtrees do
    // not reach each other; `swapped`: the key's first child is the SECOND
    // member's. The first to ask refines it and records its pairs.
    i32 constellation_of(const Placement& pa, const Trans& ta, const Placement& pb, const Trans& tb,
                         bool& swapped) {
        swapped = false;
        const Box a = ta.apply(sub_box(pa.child));
        const Box b = tb.apply(sub_box(pb.child));
        if (!a.touches(b)) return -1;
        ++tally.item_pairs;
        i32 ca = pa.child, cb = pb.child;
        Trans rel = compose(inverse(ta), tb);
        const Trans back = inverse(rel);
        ConstellationKey key{ca, cb, rel.code, rel.dx, rel.dy};
        const ConstellationKey mirror{cb, ca, back.code, back.dx, back.dy};
        if (mirror < key) {
            key = mirror;
            std::swap(ca, cb);
            rel = back;
            swapped = true;
        }
        bool first = false;
        const i32 id = memo_.claim(key, first);
        if (!first) {
            ++tally.memo_hits;
            return id;
        }
        ++tally.constellations;
        // searched in the first child's frame
        const Box w = sub_box(ca).clipped(rel.apply(sub_box(cb)));
        if (w.empty()) return id;
        std::vector<Piece> side_a, side_b;
        const i64 na = m_.flat_count_[static_cast<std::size_t>(ca)];
        const i64 nb = m_.flat_count_[static_cast<std::size_t>(cb)];
        if (std::max(na, nb) <= kListedSubtree) {
            pieces_under(ca, Trans{}, w, side_a);
            pieces_under(cb, rel, w, side_b);
            refine(side_a, side_b, id);
        } else if (std::min(na, nb) > kListedSubtree) {
            ++tally.dual_descents;
            dual_refine(Node{ca, Trans{}, -1, 0}, Node{cb, rel, -1, 0}, w, id);
        } else if (na <= nb) {
            pieces_under(ca, Trans{}, w, side_a);
            probe_pieces(side_a, cb, rel, -1, 0, id, true);
        } else {
            pieces_under(cb, rel, w, side_b);
            probe_pieces(side_b, ca, Trans{}, -1, 0, id, false);
        }
        return id;
    }

    // A member pair of `cell` (placement ids and members), recorded as a
    // hit of its constellation.
    void member_against_member(i32 cell, i32 pa_id, i64 ma, i32 pb_id, i64 mb) {
        const Placement& pa = index_.placement(pa_id);
        const Placement& pb = index_.placement(pb_id);
        bool swapped = false;
        const i32 id = constellation_of(pa, pa.member(ma), pb, pb.member(mb), swapped);
        if (id < 0) return;
        hits.push_back(swapped ? HitRecord{id, cell, pb_id, pa_id, mb, ma} : HitRecord{id, cell, pa_id, pb_id, ma, mb});
    }

    // Every pair of distinct placements of `cell` whose boxes touch, each
    // pair once, member by member where the boxes reach. Identical records
    // (ties) are searched too: every polygon lies on its own copy there, and
    // the flat merge folds the two copies into one, so both must leave the
    // cell -- one constellation (the identity) per child, by the memo.
    void placements_against_placements(i32 cell) {
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell); ++p) {
            const i32 pid = static_cast<i32>(p);
            const Placement& pa = index_.placement(pid);
            const Box& achild = sub_box(pa.child);
            if (achild.empty()) continue;
            index_.placements_touching(cell, index_.placement_box(pid), [&](i32 q) {
                if (q <= pid) return;
                const Placement& pb = index_.placement(q);
                const Box& bchild = sub_box(pb.child);
                if (bchild.empty()) return;
                if (same_record(pa, pb)) ++tally.ties;
                for_lattice_members(pa, achild, index_.placement_box(q), [&](i64 ma) {
                    const Trans ta = pa.member(ma);
                    for_lattice_members(pb, bchild, ta.apply(achild),
                                        [&](i64 mb) { member_against_member(cell, pid, ma, q, mb); });
                });
            });
        }
    }

    // The members of one array against each other. Member (c, r) and
    // (c + a, r + b) are one constellation, whatever (c, r), so each offset
    // whose shifted boxes touch is searched once, on the first member pair
    // it has, and recorded once for all its member pairs. An offset of no
    // shift places a member on itself: a copy, which touches it everywhere
    // -- the copy is searched like any other.
    void members_against_members(i32 cell, i32 place, const Placement& pl) {
        const Box child = sub_box(pl.child);
        if (child.empty()) return;
        Trans turn;
        turn.code = pl.code;
        const Box b0 = turn.apply(child);
        const i64 w = b0.x1 - b0.x0, h = b0.y1 - b0.y0;
        i64 a_max, b_max;
        if (pl.cy == 0 && pl.rx == 0) {
            a_max = offset_reach(pl.cx, w, pl.cols);
            b_max = offset_reach(pl.ry, h, pl.rows);
        } else if (pl.cx == 0 && pl.ry == 0) {
            a_max = offset_reach(pl.cy, h, pl.cols);
            b_max = offset_reach(pl.rx, w, pl.rows);
        } else {
            a_max = pl.cols - 1;
            b_max = pl.rows - 1;
        }
        if (static_cast<__int128>(a_max + 1) * (2 * static_cast<__int128>(b_max) + 1) > kMaxLatticeOffsets) {
            // too many offsets to try: member by member, the memo folding repeats
            for (i64 ma = 0; ma < pl.members(); ++ma) {
                const Trans ta = pl.member(ma);
                for_lattice_members(pl, child, ta.apply(child), [&](i64 mb) {
                    if (mb > ma) member_against_member(cell, place, ma, place, mb);
                });
            }
            return;
        }
        for (i64 a = 0; a <= a_max; ++a) {
            for (i64 b = -b_max; b <= b_max; ++b) {
                if (a == 0 && b <= 0) continue;
                const __int128 sx = static_cast<__int128>(a) * pl.cx + static_cast<__int128>(b) * pl.rx;
                const __int128 sy = static_cast<__int128>(a) * pl.cy + static_cast<__int128>(b) * pl.ry;
                if ((sx < 0 ? -sx : sx) > w || (sy < 0 ? -sy : sy) > h) continue;
                ++tally.lattice_offsets;
                const i64 r1 = b < 0 ? -b : 0;
                bool swapped = false;
                const i32 id = constellation_of(pl, pl.member(r1), pl, pl.member(a * pl.rows + (r1 + b)), swapped);
                if (id >= 0) lattices.push_back(LatticeRecord{id, cell, place, swapped, a, b});
            }
        }
    }
};

// ------------------------------------------------------------------ the merge

// What the search records for the clusters: the paths, the pairs of every
// constellation refined, its hits, the array offsets, the own polygons'
// touches. 20 B a pair, 40 B a hit, 40 B an offset, 16 B a direct touch.
struct HierMerge::Found {
    PathTrie paths;
    std::vector<PairRecord> pairs;
    std::vector<HitRecord> hits;
    std::vector<LatticeRecord> lattices;
    std::vector<DirectRecord> directs;
    i64 constellations = 0;   // ids handed out: [0, constellations)
};

// The items of every cell, their clusters and the clusters' geometry.
// Items [0, merged polygons) are the merged polygons themselves; then the
// cells' whole-content items and the images made. A cluster is named by
// its representative item (the union-find root). A GEOMETRY is a part
// placed by a transform: parts [0, merged polygons) are the merged
// polygons, the rest the unions in `unions`. Per item ~70 B (its columns,
// the image map's node); per union its rings at 24 B a vertex.
struct HierMerge::Resolved {
    std::vector<i32> item_cell;
    std::vector<i32> item_child;        // -1 a merged polygon, -2 a whole content, else the imaged child item
    std::vector<i32> item_place;
    std::vector<i64> item_member;
    std::vector<i32> parent;            // union-find over items
    std::vector<std::uint8_t> leaves;   // the item is imaged into a parent: it leaves its cell
    std::vector<i32> content_item;      // per cell, -1
    std::vector<std::uint8_t> whole;    // per cell: its whole content is one item
    std::unordered_map<ImageKey, i32, ImageHash> images;
    // per cluster, at its representative
    std::vector<i32> geo_part;
    std::vector<Trans> geo_t;
    std::vector<i64> pieces;            // placed merged polygons it holds (saturating)
    std::vector<std::uint8_t> unioned;  // made by a union of two or more items
    std::vector<bridge::RingStream> unions;
    std::vector<i64> union_hulls;       // polygons per union
    // per cell: its root clusters and its leaving clusters
    std::vector<i64> root_off, leave_off;
    std::vector<i32> roots, leaving;
    // the images made, keyed by (placement, child cluster, member)
    std::unordered_set<ImageKey, ImageHash> made;
    std::vector<std::uint8_t> has_images;  // per cell

    i64 polygons_of(i32 part, std::size_t merged) const {
        return static_cast<std::size_t>(part) < merged ? 1 : union_hulls[static_cast<std::size_t>(part) - merged];
    }
};

HierMerge::HierMerge(const HierarchyView& h, const RowsView& rows, uint32_t layer_key, int threads,
                     SharedPlacements placements, i64 memo_bytes)
    : layer_key_(layer_key),
      threads_(threads > 0 ? threads : omp_get_max_threads()),
      memo_bytes_(memo_bytes > 0 ? memo_bytes : 0) {
    stats_.stored_rows = rows.n;
    auto t0 = Clock::now();
    merge_cells(rows);
    stats_.t_merge = seconds_since(t0);
    t0 = Clock::now();
    const RowsView hulls{hx_.data(), hy_.data(), true, hsizes_.data(), hcell_.data(),
                         static_cast<i64>(hsizes_.size())};
    index_ = std::make_shared<Index>(h, std::vector<RowsView>{hulls}, 0, false, std::move(placements));
    stats_.t_index = seconds_since(t0);
    t0 = Clock::now();
    auto found = std::make_unique<Found>();
    search(*found);
    stats_.t_search = seconds_since(t0);
    t0 = Clock::now();
    resolve(*found);
    stats_.t_resolve = seconds_since(t0) - stats_.t_union;
}

HierMerge::~HierMerge() = default;

// Merge every cell's own rows in the cell's frame; the answers are kept
// cell after cell, hulls and holes apart, holes grouped by polygon.
void HierMerge::merge_cells(const RowsView& rows) {
    const i64 n = rows.n;
    auto vx = [&](i64 v) {
        return rows.coords64 ? static_cast<const i64*>(rows.x)[v] : static_cast<i64>(static_cast<const i32*>(rows.x)[v]);
    };
    auto vy = [&](i64 v) {
        return rows.coords64 ? static_cast<const i64*>(rows.y)[v] : static_cast<i64>(static_cast<const i32*>(rows.y)[v]);
    };
    std::vector<i64> voff(static_cast<std::size_t>(n) + 1, 0);
    for (i64 r = 0; r < n; ++r) voff[static_cast<std::size_t>(r) + 1] = voff[static_cast<std::size_t>(r)] + rows.sizes[r];
    // the rows of each cell, in row order
    i64 cell_max = -1;
    for (i64 r = 0; r < n; ++r) cell_max = std::max(cell_max, rows.cell[r]);
    const std::size_t nc = static_cast<std::size_t>(cell_max + 1);
    std::vector<i64> off(nc + 1, 0), verts(nc, 0);
    for (i64 r = 0; r < n; ++r) {
        ++off[static_cast<std::size_t>(rows.cell[r]) + 1];
        verts[static_cast<std::size_t>(rows.cell[r])] += rows.sizes[r];
    }
    for (std::size_t c = 0; c < nc; ++c) off[c + 1] += off[c];
    std::vector<i64> by_cell(static_cast<std::size_t>(n));
    {
        std::vector<i64> fill(off.begin(), off.end() - 1);
        for (i64 r = 0; r < n; ++r) by_cell[static_cast<std::size_t>(fill[static_cast<std::size_t>(rows.cell[r])]++)] = r;
    }
    std::vector<i64> cells;
    for (std::size_t c = 0; c < nc; ++c) {
        if (off[c + 1] > off[c]) cells.push_back(static_cast<i64>(c));
    }
    stats_.carrying_cells = static_cast<i64>(cells.size());
    // biggest first
    std::sort(cells.begin(), cells.end(), [&](i64 a, i64 b) {
        return verts[static_cast<std::size_t>(a)] != verts[static_cast<std::size_t>(b)]
                   ? verts[static_cast<std::size_t>(a)] > verts[static_cast<std::size_t>(b)]
                   : a < b;
    });
    std::vector<bridge::RingStream> merged(cells.size());
    auto merge_one = [&](std::size_t k) {
        const std::size_t c = static_cast<std::size_t>(cells[k]);
        std::vector<i64> x, y, sizes;
        x.reserve(static_cast<std::size_t>(verts[c]));
        y.reserve(static_cast<std::size_t>(verts[c]));
        for (i64 t = off[c]; t < off[c + 1]; ++t) {
            const i64 r = by_cell[static_cast<std::size_t>(t)];
            for (i64 v = voff[static_cast<std::size_t>(r)]; v < voff[static_cast<std::size_t>(r) + 1]; ++v) {
                x.push_back(vx(v));
                y.push_back(vy(v));
            }
            sizes.push_back(rows.sizes[r]);
        }
        bridge::RingSpans<int64_t> spans;
        spans.x = x.data();
        spans.y = y.data();
        spans.sizes = sizes.data();
        spans.ring_count = sizes.size();
        spans.vertex_count = x.size();
        spans.clockwise = false;
        api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key_));
        bridge::hull_and_hole_rings_from_polygon_set(set, merged[k]);
    };
    std::size_t first_shared = 0;
    while (first_shared < cells.size() && verts[static_cast<std::size_t>(cells[first_shared])] > kAloneVertices) {
        merge_one(first_shared++);
    }
    std::exception_ptr failure;
    std::mutex failure_lock;
    const std::ptrdiff_t ns = static_cast<std::ptrdiff_t>(cells.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_)
    for (std::ptrdiff_t k = static_cast<std::ptrdiff_t>(first_shared); k < ns; ++k) {
        try {
            merge_one(static_cast<std::size_t>(k));
        } catch (...) {
            std::lock_guard<std::mutex> hold(failure_lock);
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    // kept in cell order: hulls with their cell, holes with their polygon
    std::vector<std::size_t> by_id(cells.size());
    for (std::size_t k = 0; k < cells.size(); ++k) by_id[k] = k;
    std::sort(by_id.begin(), by_id.end(), [&](std::size_t a, std::size_t b) { return cells[a] < cells[b]; });
    hvoff_.assign(1, 0);
    ovoff_.assign(1, 0);
    hole_off_.assign(1, 0);
    for (std::size_t k : by_id) {
        bridge::RingStream& rs = merged[k];
        std::size_t v = 0;
        for (std::size_t r = 0; r < rs.sizes.size(); ++r) {
            const std::size_t len = static_cast<std::size_t>(rs.sizes[r]);
            // hulls come clockwise (negative area), holes counter-clockwise
            const bool hull = doubled_area(rs.x.data() + v, rs.y.data() + v, len) < 0;
            if (hull) {
                if (!hcell_.empty()) hole_off_.push_back(static_cast<i64>(osizes_.size()));
                hx_.insert(hx_.end(), rs.x.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.x.begin() + static_cast<std::ptrdiff_t>(v + len));
                hy_.insert(hy_.end(), rs.y.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.y.begin() + static_cast<std::ptrdiff_t>(v + len));
                hsizes_.push_back(static_cast<i64>(len));
                hcell_.push_back(cells[k]);
                hvoff_.push_back(static_cast<i64>(hx_.size()));
            } else {
                if (hcell_.empty()) throw std::logic_error("hier merge: a hole before any hull");
                ox_.insert(ox_.end(), rs.x.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.x.begin() + static_cast<std::ptrdiff_t>(v + len));
                oy_.insert(oy_.end(), rs.y.begin() + static_cast<std::ptrdiff_t>(v),
                           rs.y.begin() + static_cast<std::ptrdiff_t>(v + len));
                osizes_.push_back(static_cast<i64>(len));
                oowner_.push_back(static_cast<i64>(hcell_.size()) - 1);
                ovoff_.push_back(static_cast<i64>(ox_.size()));
            }
            v += len;
        }
        std::vector<i64>().swap(rs.x);
        std::vector<i64>().swap(rs.y);
        std::vector<i64>().swap(rs.sizes);
    }
    if (!hcell_.empty()) hole_off_.push_back(static_cast<i64>(osizes_.size()));
    stats_.merged_polygons = static_cast<i64>(hsizes_.size());
    stats_.merged_holes = static_cast<i64>(osizes_.size());
    if (stats_.merged_polygons > std::numeric_limits<i32>::max()) {
        throw std::invalid_argument("hier merge: too many merged polygons");
    }
}

// Every cell the top reaches whose subtree holds the layer, searched once,
// in parallel over cells; the marks are written by every thread, the
// records gathered into `found` at the end.
void HierMerge::search(Found& found) {
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    mark_.reset(new std::atomic<std::uint8_t>[np]);
    for (std::size_t p = 0; p < np; ++p) mark_[p].store(0, std::memory_order_relaxed);
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(index.cell_count()), 0);
    std::vector<i32> stack;
    for (i64 t : index.tops()) {
        if (!seen[static_cast<std::size_t>(t)]) {
            seen[static_cast<std::size_t>(t)] = 1;
            stack.push_back(static_cast<i32>(t));
        }
    }
    reached_.clear();
    while (!stack.empty()) {
        const i32 c = stack.back();
        stack.pop_back();
        if (li.sub_bb[static_cast<std::size_t>(c)].empty()) continue;
        reached_.push_back(c);
        for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
            const i32 ch = index.placement(static_cast<i32>(p)).child;
            if (!seen[static_cast<std::size_t>(ch)]) {
                seen[static_cast<std::size_t>(ch)] = 1;
                stack.push_back(ch);
            }
        }
    }
    std::sort(reached_.begin(), reached_.end());
    stats_.reached_cells = static_cast<i64>(reached_.size());
    // per cell, how many placed polygons its subtree holds (children first;
    // saturating -- it only chooses how a constellation is refined)
    const std::size_t nc = static_cast<std::size_t>(index.cell_count());
    constexpr i64 kSaturated = std::numeric_limits<i64>::max() / 4;
    flat_count_.assign(nc, 0);
    for (i32 c : index.bottom_up_order()) {
        const std::size_t cc = static_cast<std::size_t>(c);
        i64 n = li.cell_off[cc + 1] - li.cell_off[cc];
        for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const i64 per = flat_count_[static_cast<std::size_t>(pl.child)];
            const i64 add = per > 0 && pl.members() > kSaturated / per ? kSaturated : per * pl.members();
            n = std::min(kSaturated, n + add);
        }
        flat_count_[cc] = n;
    }
    subtree_marked_.reset(new std::atomic<std::uint8_t>[nc]);
    for (std::size_t c = 0; c < nc; ++c) subtree_marked_[c].store(0, std::memory_order_relaxed);
    const std::size_t half = static_cast<std::size_t>(memo_bytes_) / 2;
    ConstellationMemo memo(half);
    WindowMemo windows(half);
    std::exception_ptr failure;
    std::mutex lock;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(reached_.size());
#pragma omp parallel num_threads(threads_)
    {
        InteractionSearch searcher(*this, memo, windows, found.paths);
#pragma omp for schedule(dynamic, 1)
        for (std::ptrdiff_t k = 0; k < n; ++k) {
            try {
                searcher.run(reached_[static_cast<std::size_t>(k)]);
            } catch (...) {
                std::lock_guard<std::mutex> hold(lock);
                if (!failure) failure = std::current_exception();
            }
        }
        std::lock_guard<std::mutex> hold(lock);
        const HierMergeStats& t = searcher.tally;
        stats_.item_pairs += t.item_pairs;
        stats_.constellations += t.constellations;
        stats_.memo_hits += t.memo_hits;
        stats_.lattice_offsets += t.lattice_offsets;
        stats_.dual_descents += t.dual_descents;
        stats_.ties += t.ties;
        stats_.window_queries += t.window_queries;
        stats_.window_hits += t.window_hits;
        stats_.largest_descent = std::max(stats_.largest_descent, t.largest_descent);
        stats_.polygon_pairs += t.polygon_pairs;
        stats_.touching_pairs += t.touching_pairs;
        found.pairs.insert(found.pairs.end(), searcher.pairs.begin(), searcher.pairs.end());
        found.hits.insert(found.hits.end(), searcher.hits.begin(), searcher.hits.end());
        found.lattices.insert(found.lattices.end(), searcher.lattices.begin(), searcher.lattices.end());
        found.directs.insert(found.directs.end(), searcher.directs.begin(), searcher.directs.end());
    }
    if (failure) std::rethrow_exception(failure);
    i64 marked = 0;
    for (std::size_t p = 0; p < np; ++p) marked += mark_[p].load(std::memory_order_relaxed);
    stats_.marked_polygons = marked;
    stats_.memo_constellations = static_cast<i64>(memo.size());
    stats_.memo_windows = static_cast<i64>(windows.entries());
    stats_.memo_window_refs = static_cast<i64>(windows.refs());
    stats_.memo_bytes_held = static_cast<i64>(memo.bytes() + windows.bytes());
    found.constellations = memo.ids();
    stats_.path_nodes = static_cast<i64>(found.paths.size());
    found.paths.forget_ids();
    stats_.pair_records = static_cast<i64>(found.pairs.size());
    stats_.hit_records = static_cast<i64>(found.hits.size());
    stats_.lattice_records = static_cast<i64>(found.lattices.size());
}

namespace {

// One ring of `xs`, `ys` [v0, v1) placed by `t` onto the end of a stream; a
// mirroring transform reverses it, so a hull stays clockwise.
void put_ring(const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t,
              std::vector<i64>& ox, std::vector<i64>& oy, std::vector<i64>& os) {
    const std::size_t at = ox.size();
    for (i64 v = v0; v < v1; ++v) {
        i64 tx, ty;
        t.apply(xs[static_cast<std::size_t>(v)], ys[static_cast<std::size_t>(v)], tx, ty);
        ox.push_back(tx);
        oy.push_back(ty);
    }
    if (t.mirrors()) {
        std::reverse(ox.begin() + static_cast<std::ptrdiff_t>(at), ox.end());
        std::reverse(oy.begin() + static_cast<std::ptrdiff_t>(at), oy.end());
    }
    os.push_back(v1 - v0);
}

// The union of a clockwise ring stream (hulls clockwise, holes against
// them), as hull and hole rings.
void union_rings(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes, uint32_t layer_key,
                 bridge::RingStream& out) {
    bridge::RingSpans<int64_t> spans;
    spans.x = x.data();
    spans.y = y.data();
    spans.sizes = sizes.data();
    spans.ring_count = sizes.size();
    spans.vertex_count = x.size();
    spans.clockwise = true;
    api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key));
    bridge::hull_and_hole_rings_from_polygon_set(set, out);
}

i64 hulls_in(const bridge::RingStream& rs) {
    i64 n = 0;
    std::size_t v = 0;
    for (i64 len : rs.sizes) {
        if (doubled_area(rs.x.data() + v, rs.y.data() + v, static_cast<std::size_t>(len)) < 0) ++n;
        v += static_cast<std::size_t>(len);
    }
    return n;
}

i64 saturating_add(i64 a, i64 b) {
    constexpr i64 kCap = std::numeric_limits<i64>::max() / 4;
    return a > kCap - b ? kCap : a + b;
}

}  // namespace

// The clusters: every recorded touch joins the two items holding its
// sides in the cell where it was found, every item on a side's path below
// that cell leaving its own; then, children before parents, each cell's
// images of one child cluster through one member are joined, its clusters
// formed, their leaving decided and their geometry made (a reference, or
// a union). O(records x path depth) hash steps plus the unions.
void HierMerge::resolve(Found& f) {
    resolved_ = std::make_unique<Resolved>();
    Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    const std::size_t nc = static_cast<std::size_t>(index.cell_count());
    r.item_cell.resize(np);
    for (std::size_t p = 0; p < np; ++p) r.item_cell[p] = static_cast<i32>(hcell_[p]);
    r.item_child.assign(np, -1);
    r.item_place.assign(np, -1);
    r.item_member.assign(np, 0);
    r.leaves.assign(np, 0);
    r.parent.resize(np);
    for (std::size_t p = 0; p < np; ++p) r.parent[p] = static_cast<i32>(p);
    r.content_item.assign(nc, -1);
    r.whole.assign(nc, 0);
    auto new_item = [&](i32 cell, i32 child, i32 place, i64 member) {
        if (r.item_cell.size() >= static_cast<std::size_t>(std::numeric_limits<i32>::max())) {
            throw std::length_error("hier merge: too many items");
        }
        const i32 id = static_cast<i32>(r.item_cell.size());
        r.item_cell.push_back(cell);
        r.item_child.push_back(child);
        r.item_place.push_back(place);
        r.item_member.push_back(member);
        r.leaves.push_back(0);
        r.parent.push_back(id);
        return id;
    };
    // the cells whose whole content is one item
    auto note_whole = [&](const Endpoint& e) {
        if (e.what < 0) r.whole[static_cast<std::size_t>(-1 - e.what)] = 1;
    };
    for (const PairRecord& p : f.pairs) {
        note_whole(p.a);
        note_whole(p.b);
    }
    for (const DirectRecord& d : f.directs) note_whole(d.other);
    for (std::size_t c = 0; c < nc; ++c) {
        if (!r.whole[c]) continue;
        r.content_item[c] = new_item(static_cast<i32>(c), -2, -1, 0);
        ++stats_.content_cells;
    }
    // the image of child item `child` in `cell` through (place, member): it leaves its cell
    auto image = [&](i32 cell, i32 place, i64 member, i32 child) {
        r.leaves[static_cast<std::size_t>(child)] = 1;
        const ImageKey key{place, child, member};
        auto it = r.images.find(key);
        if (it != r.images.end()) return it->second;
        const i32 id = new_item(cell, child, place, member);
        r.images.emplace(key, id);
        return id;
    };
    // the item of `root` holding the endpoint at the end of `path` (from
    // root): every item below root on the path imaged into its parent; a
    // cell of whole content on the way stands for everything under it
    std::vector<PathNode> steps;
    std::vector<i32> chain;
    auto lift = [&](i32 root, i32 path, i32 what, bool root_may_be_whole) {
        if (root_may_be_whole && r.whole[static_cast<std::size_t>(root)]) {
            return r.content_item[static_cast<std::size_t>(root)];
        }
        f.paths.steps(path, steps);
        chain.assign(1, root);
        for (const PathNode& s : steps) chain.push_back(index.placement(s.place).child);
        std::size_t k = steps.size();
        i32 item = what >= 0 ? what : r.content_item[static_cast<std::size_t>(-1 - what)];
        for (std::size_t j = 1; j <= steps.size(); ++j) {
            if (r.whole[static_cast<std::size_t>(chain[j])]) {
                k = j;
                item = r.content_item[static_cast<std::size_t>(chain[j])];
                break;
            }
        }
        for (std::size_t j = k; j-- > 0;) item = image(chain[j], steps[j].place, steps[j].member, item);
        return item;
    };
    // the pairs of each constellation together; each side lifted into its
    // child once, at the first hit
    const std::size_t ncon = static_cast<std::size_t>(f.constellations);
    std::vector<i64> con_off(ncon + 1, 0);
    for (const PairRecord& p : f.pairs) ++con_off[static_cast<std::size_t>(p.constellation) + 1];
    for (std::size_t c = 0; c < ncon; ++c) con_off[c + 1] += con_off[c];
    std::vector<PairRecord> by_con(f.pairs.size());
    {
        std::vector<i64> fill(con_off.begin(), con_off.end() - 1);
        for (const PairRecord& p : f.pairs) {
            by_con[static_cast<std::size_t>(fill[static_cast<std::size_t>(p.constellation)]++)] = p;
        }
    }
    std::vector<PairRecord>().swap(f.pairs);
    std::vector<i32> lifted_a(by_con.size(), -1), lifted_b(by_con.size(), -1);
    auto replay = [&](i32 con, i32 cell, i32 place_first, i64 member_first, i32 place_second, i64 member_second) {
        const std::size_t c = static_cast<std::size_t>(con);
        if (con_off[c] == con_off[c + 1]) return;
        const i32 child_first = index.placement(place_first).child;
        const i32 child_second = index.placement(place_second).child;
        for (i64 k = con_off[c]; k < con_off[c + 1]; ++k) {
            const std::size_t kk = static_cast<std::size_t>(k);
            if (lifted_a[kk] < 0) lifted_a[kk] = lift(child_first, by_con[kk].a.path, by_con[kk].a.what, true);
            if (lifted_b[kk] < 0) lifted_b[kk] = lift(child_second, by_con[kk].b.path, by_con[kk].b.what, true);
            const i32 ia = image(cell, place_first, member_first, lifted_a[kk]);
            const i32 ib = image(cell, place_second, member_second, lifted_b[kk]);
            unite(r.parent, ia, ib);
        }
    };
    for (const HitRecord& h : f.hits) {
        replay(h.constellation, h.cell, h.place_first, h.member_first, h.place_second, h.member_second);
    }
    for (const LatticeRecord& lr : f.lattices) {
        const Placement& pl = index.placement(lr.place);
        const i64 r0 = lr.db < 0 ? -lr.db : 0;
        const i64 r1 = lr.db > 0 ? pl.rows - lr.db : pl.rows;
        for (i64 c = 0; c + lr.da < pl.cols; ++c) {
            for (i64 row = r0; row < r1; ++row) {
                const i64 m1 = c * pl.rows + row;
                const i64 m2 = (c + lr.da) * pl.rows + (row + lr.db);
                if (lr.swapped) {
                    replay(lr.constellation, lr.cell, lr.place, m2, lr.place, m1);
                } else {
                    replay(lr.constellation, lr.cell, lr.place, m1, lr.place, m2);
                }
            }
        }
    }
    for (const DirectRecord& d : f.directs) {
        const i32 other = lift(d.cell, d.other.path, d.other.what, false);
        unite(r.parent, d.poly, other);
    }
    // the records, the paths and the image map are spent: freed before the unions
    std::vector<PairRecord>().swap(by_con);
    std::vector<i32>().swap(lifted_a);
    std::vector<i32>().swap(lifted_b);
    std::vector<HitRecord>().swap(f.hits);
    std::vector<LatticeRecord>().swap(f.lattices);
    std::vector<DirectRecord>().swap(f.directs);
    f.paths.clear();
    stats_.image_items = static_cast<i64>(r.images.size());
    decltype(r.images)().swap(r.images);
    // the items of each cell
    const std::size_t ni = r.item_cell.size();
    std::vector<i64> item_off(nc + 1, 0);
    for (std::size_t i = 0; i < ni; ++i) ++item_off[static_cast<std::size_t>(r.item_cell[i]) + 1];
    for (std::size_t c = 0; c < nc; ++c) item_off[c + 1] += item_off[c];
    std::vector<i32> by_cell(ni);
    {
        std::vector<i64> fill(item_off.begin(), item_off.end() - 1);
        for (std::size_t i = 0; i < ni; ++i) {
            by_cell[static_cast<std::size_t>(fill[static_cast<std::size_t>(r.item_cell[i])]++)] = static_cast<i32>(i);
        }
    }
    r.geo_part.assign(ni, -1);
    r.geo_t.assign(ni, Trans{});
    r.pieces.assign(ni, 0);
    r.unioned.assign(ni, 0);
    r.has_images.assign(nc, 0);
    r.root_off.assign(nc + 1, 0);
    r.leave_off.assign(nc + 1, 0);
    std::vector<std::uint8_t> reached(nc, 0);
    for (i32 c : reached_) reached[static_cast<std::size_t>(c)] = 1;
    // children before parents
    std::vector<std::vector<i32>> roots_of(nc), leaving_of(nc);
    struct Member {
        i32 part;
        Trans t;
        i64 pieces;
        i32 place;      // -1: not an image
        i64 member;
        i32 child;      // the child cluster imaged
    };
    struct Job {
        i32 rep;
        std::vector<Member> members;
        i64 vertices;
    };
    double t_union = 0;
    for (i32 cell : index.bottom_up_order()) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (!reached[c] || li.sub_bb[c].empty()) continue;
        const i64 b0 = item_off[c], b1 = item_off[c + 1];
        // images of one child cluster through one member are one item
        std::vector<std::pair<ImageKey, i32>> imgs;
        for (i64 k = b0; k < b1; ++k) {
            const i32 it = by_cell[static_cast<std::size_t>(k)];
            const i32 child = r.item_child[static_cast<std::size_t>(it)];
            if (child < 0) continue;
            imgs.emplace_back(ImageKey{r.item_place[static_cast<std::size_t>(it)], find_root(r.parent, child),
                                       r.item_member[static_cast<std::size_t>(it)]},
                              it);
        }
        std::sort(imgs.begin(), imgs.end(), [](const auto& a, const auto& b) {
            if (a.first.place != b.first.place) return a.first.place < b.first.place;
            if (a.first.member != b.first.member) return a.first.member < b.first.member;
            return a.first.child < b.first.child;
        });
        for (std::size_t k = 1; k < imgs.size(); ++k) {
            if (imgs[k].first == imgs[k - 1].first) unite(r.parent, imgs[k].second, imgs[k - 1].second);
        }
        if (!imgs.empty()) r.has_images[c] = 1;
        for (const auto& im : imgs) r.made.insert(im.first);
        if (r.whole[c]) {
            const auto t0 = Clock::now();
            content_of(cell);
            t_union += seconds_since(t0);
            continue;
        }
        // the clusters of this cell
        std::vector<std::pair<i32, i32>> by_root;   // (representative, item)
        by_root.reserve(static_cast<std::size_t>(b1 - b0));
        for (i64 k = b0; k < b1; ++k) {
            const i32 it = by_cell[static_cast<std::size_t>(k)];
            by_root.emplace_back(find_root(r.parent, it), it);
        }
        std::sort(by_root.begin(), by_root.end());
        std::vector<Job> jobs;
        for (std::size_t s = 0; s < by_root.size();) {
            std::size_t e = s;
            const i32 rep = by_root[s].first;
            bool leaves = false;
            std::vector<Member> members;
            for (; e < by_root.size() && by_root[e].first == rep; ++e) {
                const std::size_t it = static_cast<std::size_t>(by_root[e].second);
                leaves = leaves || r.leaves[it];
                const i32 child = r.item_child[it];
                if (child == -1) {
                    members.push_back(Member{static_cast<i32>(it), Trans{}, 1, -1, 0, -1});
                } else if (child >= 0) {
                    const i32 cr = find_root(r.parent, child);
                    const Placement& pl = index.placement(r.item_place[it]);
                    const std::size_t cc = static_cast<std::size_t>(cr);
                    members.push_back(Member{r.geo_part[cc], compose(pl.member(r.item_member[it]), r.geo_t[cc]),
                                             r.pieces[cc], r.item_place[it], r.item_member[it], cr});
                }
            }
            // an image of one child cluster through one member is one member
            std::sort(members.begin(), members.end(), [](const Member& a, const Member& b) {
                if (a.place != b.place) return a.place < b.place;
                if (a.member != b.member) return a.member < b.member;
                if (a.child != b.child) return a.child < b.child;
                return a.part < b.part;
            });
            members.erase(std::unique(members.begin(), members.end(),
                                      [](const Member& a, const Member& b) {
                                          return a.place >= 0 && a.place == b.place && a.member == b.member &&
                                                 a.child == b.child;
                                      }),
                          members.end());
            const std::size_t rr = static_cast<std::size_t>(rep);
            if (members.size() == 1) {
                r.geo_part[rr] = members[0].part;
                r.geo_t[rr] = members[0].t;
                r.pieces[rr] = members[0].pieces;
            } else {
                Job job{rep, std::move(members), 0};
                for (const Member& m : job.members) {
                    const std::size_t part = static_cast<std::size_t>(m.part);
                    job.vertices += part < np ? hvoff_[part + 1] - hvoff_[part]
                                              : static_cast<i64>(r.unions[part - np].x.size());
                    r.pieces[rr] = saturating_add(r.pieces[rr], m.pieces);
                }
                r.unioned[rr] = 1;
                jobs.push_back(std::move(job));
            }
            (leaves ? leaving_of : roots_of)[c].push_back(rep);
            s = e;
        }
        if (jobs.empty()) continue;
        // the unions, biggest first: the big ones alone with the span
        // merge's threads, the rest side by side
        const auto t0 = Clock::now();
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.vertices > b.vertices; });
        const std::size_t base = r.unions.size();
        r.unions.resize(base + jobs.size());
        r.union_hulls.resize(base + jobs.size());
        auto run = [&](std::size_t k) {
            std::vector<i64> x, y, sizes;
            for (const Member& m : jobs[k].members) {
                const std::size_t part = static_cast<std::size_t>(m.part);
                if (part < np) {
                    put_ring(hx_, hy_, hvoff_[part], hvoff_[part + 1], m.t, x, y, sizes);
                    for (i64 hh = hole_off_[part]; hh < hole_off_[part + 1]; ++hh) {
                        const std::size_t q = static_cast<std::size_t>(hh);
                        put_ring(ox_, oy_, ovoff_[q], ovoff_[q + 1], m.t, x, y, sizes);
                    }
                } else {
                    const bridge::RingStream& u = r.unions[part - np];
                    i64 v = 0;
                    for (i64 len : u.sizes) {
                        put_ring(u.x, u.y, v, v + len, m.t, x, y, sizes);
                        v += len;
                    }
                }
            }
            union_rings(x, y, sizes, layer_key_, r.unions[base + k]);
            r.union_hulls[base + k] = hulls_in(r.unions[base + k]);
        };
        std::size_t first_shared = 0;
        while (first_shared < jobs.size() && jobs[first_shared].vertices > kAloneVertices) run(first_shared++);
        std::exception_ptr failure;
        std::mutex failure_lock;
        const std::ptrdiff_t nj = static_cast<std::ptrdiff_t>(jobs.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_)
        for (std::ptrdiff_t k = static_cast<std::ptrdiff_t>(first_shared); k < nj; ++k) {
            try {
                run(static_cast<std::size_t>(k));
            } catch (...) {
                std::lock_guard<std::mutex> hold(failure_lock);
                if (!failure) failure = std::current_exception();
            }
        }
        if (failure) std::rethrow_exception(failure);
        for (std::size_t k = 0; k < jobs.size(); ++k) {
            const std::size_t rr = static_cast<std::size_t>(jobs[k].rep);
            r.geo_part[rr] = static_cast<i32>(np + base + k);
            r.geo_t[rr] = Trans{};
            stats_.union_rings += static_cast<i64>(jobs[k].members.size());
        }
        stats_.clusters_unioned += static_cast<i64>(jobs.size());
        t_union += seconds_since(t0);
    }
    for (std::size_t c = 0; c < nc; ++c) {
        r.root_off[c + 1] = r.root_off[c] + static_cast<i64>(roots_of[c].size());
        r.leave_off[c + 1] = r.leave_off[c] + static_cast<i64>(leaving_of[c].size());
    }
    r.roots.reserve(static_cast<std::size_t>(r.root_off[nc]));
    r.leaving.reserve(static_cast<std::size_t>(r.leave_off[nc]));
    for (std::size_t c = 0; c < nc; ++c) {
        r.roots.insert(r.roots.end(), roots_of[c].begin(), roots_of[c].end());
        r.leaving.insert(r.leaving.end(), leaving_of[c].begin(), leaving_of[c].end());
    }
    stats_.t_union = t_union;
    count_shapes();
    // what only the clusters' formation read
    std::vector<i32>().swap(r.item_cell);
    std::vector<i32>().swap(r.item_child);
    std::vector<i32>().swap(r.item_place);
    std::vector<i64>().swap(r.item_member);
    std::vector<i32>().swap(r.parent);
    std::vector<std::uint8_t>().swap(r.leaves);
    std::vector<i64>().swap(r.pieces);
    std::vector<std::uint8_t>().swap(r.unioned);
}

// The whole content of `cell` as one union: every merged polygon of its
// subtree placed (every occurrence under it), unioned once.
void HierMerge::content_of(i32 cell) {
    Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    std::vector<i64> x, y, sizes;
    std::vector<std::pair<i32, Trans>> stack{{cell, Trans{}}};
    while (!stack.empty()) {
        const auto [at, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(at);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = li.cell_off[c]; k < li.cell_off[c + 1]; ++k) {
            const std::size_t p = static_cast<std::size_t>(li.cell_rows[static_cast<std::size_t>(k)]);
            put_ring(hx_, hy_, hvoff_[p], hvoff_[p + 1], t, x, y, sizes);
            for (i64 hh = hole_off_[p]; hh < hole_off_[p + 1]; ++hh) {
                const std::size_t q = static_cast<std::size_t>(hh);
                put_ring(ox_, oy_, ovoff_[q], ovoff_[q + 1], t, x, y, sizes);
            }
        }
        for (i64 p = index.placements_begin(at); p < index.placements_end(at); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            if (li.sub_bb[static_cast<std::size_t>(pl.child)].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) stack.emplace_back(pl.child, compose(t, pl.member(m)));
        }
    }
    const std::size_t item = static_cast<std::size_t>(r.content_item[static_cast<std::size_t>(cell)]);
    r.unions.emplace_back();
    union_rings(x, y, sizes, layer_key_, r.unions.back());
    r.union_hulls.push_back(hulls_in(r.unions.back()));
    r.geo_part[item] = static_cast<i32>(hsizes_.size() + r.unions.size() - 1);
    r.geo_t[item] = Trans{};
    r.pieces[item] = flat_count_[static_cast<std::size_t>(cell)];
    r.unioned[item] = 1;
    stats_.union_rings += static_cast<i64>(sizes.size());
    ++stats_.clusters_unioned;
}

// The answer's size per cell: its root clusters' polygons and the implicit
// images of its children's leaving clusters; the top cells' share, and how
// many placed polygons a top cell's unions hold.
void HierMerge::count_shapes() {
    const Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    std::vector<std::uint8_t> is_top(static_cast<std::size_t>(index.cell_count()), 0);
    for (i64 t : index.tops()) {
        is_top[static_cast<std::size_t>(t)] = 1;
        stats_.placed_polygons = saturating_add(stats_.placed_polygons, flat_count_[static_cast<std::size_t>(t)]);
    }
    for (i32 cell : reached_) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (r.whole[c]) continue;
        i64 shapes = 0;
        for (i64 k = r.root_off[c]; k < r.root_off[c + 1]; ++k) {
            const std::size_t rep = static_cast<std::size_t>(r.roots[static_cast<std::size_t>(k)]);
            shapes += r.polygons_of(r.geo_part[rep], np);
            if (is_top[c] && r.unioned[rep]) stats_.top_pooled = saturating_add(stats_.top_pooled, r.pieces[rep]);
        }
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const std::size_t e = static_cast<std::size_t>(pl.child);
            if (li.sub_bb[e].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) {
                auto implicit = [&](i32 rep) {
                    if (r.has_images[c] && r.made.count(ImageKey{static_cast<i32>(p), rep, m})) return;
                    shapes += r.polygons_of(r.geo_part[static_cast<std::size_t>(rep)], np);
                };
                if (r.whole[e]) {
                    implicit(r.content_item[e]);
                } else {
                    for (i64 k = r.leave_off[e]; k < r.leave_off[e + 1]; ++k) implicit(r.leaving[static_cast<std::size_t>(k)]);
                }
            }
        }
        stats_.hier_shapes += shapes;
        if (is_top[c]) stats_.top_shapes += shapes;
    }
}

std::vector<std::uint8_t> HierMerge::marks() const {
    std::vector<std::uint8_t> out(hsizes_.size());
    for (std::size_t p = 0; p < out.size(); ++p) out[p] = mark_[p].load(std::memory_order_relaxed);
    return out;
}

// Every occurrence of every cell, from the top down (members expanded,
// subtrees without the layer skipped, a cell of whole content placed as
// its one union): its root clusters, and the images of its children's
// leaving clusters that no touch reached (the made ones are inside one of
// its clusters). Output O(the flat answer); nothing is merged here.
void HierMerge::flat_view(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                          FlatViewMode mode) const {
    if (mode != FlatViewMode::kClusters) {
        flat_view_top_pool(x, y, sizes, mode == FlatViewMode::kEveryResident);
        return;
    }
    x.clear();
    y.clear();
    sizes.clear();
    emit_clusters([&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t) {
        put_ring(xs, ys, v0, v1, t, x, y, sizes);
    });
}

// The engine's paths are wound against the product's rings (a hull
// counter-clockwise): a ring placed by a transform that does not mirror is
// read back to front, a mirrored one front to back. 16 B a vertex, the
// answer's own size; nothing else is held between the clusters and the set.
// Each polygon comes hull first, then its holes, so the holes' owners are
// known as the paths are written (a hull is the ring of negative product
// area); only islands are searched for.
std::unique_ptr<api::PolygonSet> HierMerge::flat_region() const {
    Clipper2Lib::Paths64 paths;
    std::vector<int32_t> hull_of;
    int32_t hull = -1;
    emit_clusters([&](const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t) {
        const std::size_t n = static_cast<std::size_t>(v1 - v0);
        const bool is_hull = doubled_area(xs.data() + v0, ys.data() + v0, n) < 0;
        if (paths.size() >= static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::length_error("hier merge: more than 2^31 rings in the view");
        }
        if (is_hull) hull = static_cast<int32_t>(paths.size());
        if (hull < 0) throw std::logic_error("hier merge: a hole before any hull in the view");
        hull_of.push_back(is_hull ? -1 : hull);
        Clipper2Lib::Path64& path = paths.emplace_back();
        path.reserve(n);
        const bool forward = t.mirrors();
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t v = static_cast<std::size_t>(forward ? v0 + static_cast<i64>(k) : v1 - 1 - static_cast<i64>(k));
            i64 px, py;
            t.apply(xs[v], ys[v], px, py);
            path.emplace_back(px, py);
        }
    });
    // the set keeps the outer vector as it is: no growth slack held for its life
    paths.shrink_to_fit();
    hull_of.shrink_to_fit();
    return bridge::polygon_set_from_merged_polygons(layer_key_, std::move(paths), std::move(hull_of));
}

void HierMerge::emit_clusters(const std::function<void(const std::vector<i64>&, const std::vector<i64>&, i64, i64,
                                                       const Trans&)>& ring) const {
    const Resolved& r = *resolved_;
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    const std::size_t np = hsizes_.size();
    auto put = [&](i32 rep, const Trans& t) {
        const std::size_t k = static_cast<std::size_t>(rep);
        const std::size_t part = static_cast<std::size_t>(r.geo_part[k]);
        const Trans placed = compose(t, r.geo_t[k]);
        if (part < np) {
            ring(hx_, hy_, hvoff_[part], hvoff_[part + 1], placed);
            for (i64 h = hole_off_[part]; h < hole_off_[part + 1]; ++h) {
                const std::size_t hh = static_cast<std::size_t>(h);
                ring(ox_, oy_, ovoff_[hh], ovoff_[hh + 1], placed);
            }
            return;
        }
        const bridge::RingStream& u = r.unions[part - np];
        i64 v = 0;
        for (i64 len : u.sizes) {
            ring(u.x, u.y, v, v + len, placed);
            v += len;
        }
    };
    std::vector<std::pair<i32, Trans>> stack;
    for (i64 t : index.tops()) stack.emplace_back(static_cast<i32>(t), Trans{});
    while (!stack.empty()) {
        const auto [cell, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = r.root_off[c]; k < r.root_off[c + 1]; ++k) put(r.roots[static_cast<std::size_t>(k)], t);
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            const std::size_t e = static_cast<std::size_t>(pl.child);
            if (li.sub_bb[e].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) {
                const Trans tm = compose(t, pl.member(m));
                auto implicit = [&](i32 rep) {
                    if (r.has_images[c] && r.made.count(ImageKey{static_cast<i32>(p), rep, m})) return;
                    put(rep, tm);
                };
                if (r.whole[e]) {
                    implicit(r.content_item[e]);
                    continue;
                }
                for (i64 k = r.leave_off[e]; k < r.leave_off[e + 1]; ++k) implicit(r.leaving[static_cast<std::size_t>(k)]);
                stack.emplace_back(pl.child, tm);
            }
        }
    }
}

// The first stage's view: every occurrence of every cell, from the top down
// (members expanded, subtrees without the layer skipped): the unmarked
// polygons placed into the answer, the marked ones into the pool, which is
// merged once at the end.
void HierMerge::flat_view_top_pool(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                                   bool every_polygon_resident) const {
    const Index& index = *index_;
    const LayerIndex& li = index.layer(0);
    x.clear();
    y.clear();
    sizes.clear();
    std::vector<i64> px, py, psizes;
    auto put_polygon = [&](i32 poly, const Trans& t) {
        const std::size_t k = static_cast<std::size_t>(poly);
        const bool pooled = !every_polygon_resident && mark_[k].load(std::memory_order_relaxed);
        std::vector<i64>& ox = pooled ? px : x;
        std::vector<i64>& oy = pooled ? py : y;
        std::vector<i64>& os = pooled ? psizes : sizes;
        put_ring(hx_, hy_, hvoff_[k], hvoff_[k + 1], t, ox, oy, os);
        for (i64 h = hole_off_[k]; h < hole_off_[k + 1]; ++h) {
            const std::size_t hh = static_cast<std::size_t>(h);
            put_ring(ox_, oy_, ovoff_[hh], ovoff_[hh + 1], t, ox, oy, os);
        }
    };
    std::vector<std::pair<i32, Trans>> stack;
    for (i64 t : index.tops()) stack.emplace_back(static_cast<i32>(t), Trans{});
    while (!stack.empty()) {
        const auto [cell, t] = stack.back();
        stack.pop_back();
        const std::size_t c = static_cast<std::size_t>(cell);
        if (li.sub_bb[c].empty()) continue;
        for (i64 k = li.cell_off[c]; k < li.cell_off[c + 1]; ++k) put_polygon(li.cell_rows[static_cast<std::size_t>(k)], t);
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            const Placement& pl = index.placement(static_cast<i32>(p));
            if (li.sub_bb[static_cast<std::size_t>(pl.child)].empty()) continue;
            for (i64 m = 0; m < pl.members(); ++m) stack.emplace_back(pl.child, compose(t, pl.member(m)));
        }
    }
    if (psizes.empty()) return;
    bridge::RingSpans<int64_t> spans;
    spans.x = px.data();
    spans.y = py.data();
    spans.sizes = psizes.data();
    spans.ring_count = psizes.size();
    spans.vertex_count = px.size();
    spans.clockwise = true;
    api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key_));
    std::vector<i64>().swap(px);
    std::vector<i64>().swap(py);
    std::vector<i64>().swap(psizes);
    bridge::RingStream pool;
    bridge::hull_and_hole_rings_from_polygon_set(set, pool);
    x.insert(x.end(), pool.x.begin(), pool.x.end());
    y.insert(y.end(), pool.y.begin(), pool.y.end());
    sizes.insert(sizes.end(), pool.sizes.begin(), pool.sizes.end());
}

}  // namespace davinci::hier
