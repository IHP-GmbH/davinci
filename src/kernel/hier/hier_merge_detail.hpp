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

// What the parts of hier_merge.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: hier_merge.cpp, hier_merge_search.cpp, hier_merge_resolve.cpp,
// hier_merge_views.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "hier/hier_merge.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "api/polygon_set.hpp"
#include "bridge/exact.hpp"
#include "bridge/rings.hpp"

namespace davinci::hier {

namespace hier_merge_detail {}
using namespace hier_merge_detail;

namespace hier_merge_detail {

using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0) {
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
inline __int128 doubled_area(const i64* x, const i64* y, std::size_t n) {
    __int128 sum = 0;
    for (std::size_t v = 0; v < n; ++v) {
        const std::size_t w = v + 1 < n ? v + 1 : 0;
        sum += static_cast<__int128>(x[v]) * y[w] - static_cast<__int128>(x[w]) * y[v];
    }
    return sum;
}

// The sign of the cross product (b - a) x (c - a): 1, 0 or -1. 128-bit, so
// any two 2^62 coordinates are exact.
inline int orientation(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return v > 0 ? 1 : (v < 0 ? -1 : 0);
}

// Whether (px, py), collinear with segment a-b, lies on it (closed).
inline bool on_segment(i64 ax, i64 ay, i64 bx, i64 by, i64 px, i64 py) {
    return std::min(ax, bx) <= px && px <= std::max(ax, bx) && std::min(ay, by) <= py && py <= std::max(ay, by);
}

// One directed edge of a placed polygon, with its box.
struct Edge {
    i64 x0, y0, x1, y1;
    Box box() const { return Box{std::min(x0, x1), std::min(y0, y1), std::max(x0, x1), std::max(y0, y1)}; }
};

// Whether two closed segments share a point.
inline bool segments_meet(const Edge& a, const Edge& b) {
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
inline bool polygons_interact(const PlacedPolygon& a, const PlacedPolygon& b, std::vector<Edge>& ea,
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

inline std::size_t mix(std::size_t h, std::uint64_t v) {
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
inline i32 find_root(std::vector<i32>& parent, i32 a) {
    while (parent[static_cast<std::size_t>(a)] != a) {
        const i32 up = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
        parent[static_cast<std::size_t>(a)] = up;
        a = up;
    }
    return a;
}

inline void unite(std::vector<i32>& parent, i32 a, i32 b) {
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
inline i64 offset_reach(i64 step, i64 extent, i64 n) {
    if (step == 0) return n - 1;
    const i64 k = extent / (step < 0 ? -step : step);
    return k < n - 1 ? k : n - 1;
}

inline bool same_record(const Placement& a, const Placement& b) {
    return a.child == b.child && a.code == b.code && a.dx == b.dx && a.dy == b.dy && a.cols == b.cols &&
           a.rows == b.rows && a.cx == b.cx && a.cy == b.cy && a.rx == b.rx && a.ry == b.ry;
}

}  // namespace hier_merge_detail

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

namespace hier_merge_detail {

// One ring of `xs`, `ys` [v0, v1) placed by `t` onto the end of a stream; a
// mirroring transform reverses it, so a hull stays clockwise.
inline void put_ring(const std::vector<i64>& xs, const std::vector<i64>& ys, i64 v0, i64 v1, const Trans& t,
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
inline void union_rings(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes, uint32_t layer_key,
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

inline i64 hulls_in(const bridge::RingStream& rs) {
    i64 n = 0;
    std::size_t v = 0;
    for (i64 len : rs.sizes) {
        if (doubled_area(rs.x.data() + v, rs.y.data() + v, static_cast<std::size_t>(len)) < 0) ++n;
        v += static_cast<std::size_t>(len);
    }
    return n;
}

inline i64 saturating_add(i64 a, i64 b) {
    constexpr i64 kCap = std::numeric_limits<i64>::max() / 4;
    return a > kCap - b ? kCap : a + b;
}

}  // namespace hier_merge_detail

}  // namespace davinci::hier
