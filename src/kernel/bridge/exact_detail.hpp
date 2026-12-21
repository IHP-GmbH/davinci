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

// What the parts of exact.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: exact.cpp, exact_walks.cpp, exact_tasks.cpp, exact_split.cpp,
// exact_crossings.cpp, exact_reach_spans.cpp, exact_merge_spans32.cpp, exact_merge_spans64.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "bridge/exact.hpp"
#include "geometry/merge_snap.hpp"
#include "geometry/precise_clipper_union.hpp"

#include <malloc.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bridge/box_grid.hpp"
#include "bridge/manhattan_union.hpp"
#include "bridge/piece_sort.hpp"
#include "checks/lane/lane.hpp"
#include "bridge/region_probe.hpp"
#include "bridge/rings.hpp"
#include "bridge/strange.hpp"
#include "api/polygon_set.hpp"
#include "common/grid_math.hpp"
#include "geometry/polygon_merger.hpp"
#include "geometry/topology.hpp"
#include "geometry/vertex_index.hpp"

#include <omp.h>

namespace davinci::bridge {

namespace exact_detail {

using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;

// The failure kept is the one with the lowest work-item position of its phase
// (a ring, band, strip, seam or cluster number, each rethrown before the
// next phase starts), never the first to arrive. The lock is touched only on
// failure; readers run after the team joins.
class MergeFailure {
public:
    void capture(uint64_t input) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!failure_ || input < input_) {
            input_ = input;
            failure_ = std::current_exception();
        }
    }
    void rethrow() const {
        if (failure_) std::rethrow_exception(failure_);
    }
private:
    std::mutex mutex_;
    uint64_t input_ = 0;
    std::exception_ptr failure_;
};

struct Box {
    int64_t x0, y0, x1, y1;
};

// Bound cancellation latency while scanning a contour.
inline Box box_of(const Path64& path, Cancellation cancel = {}) {
    size_t visited = 0;
    if (path.empty()) {
        return Box{0, 0, 0, 0};
    }
    Box b{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
          std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
    for (const auto& p : path) {
        if ((visited++ & 16383) == 0) cancel.checkpoint();
        b.x0 = std::min(b.x0, p.x);
        b.y0 = std::min(b.y0, p.y);
        b.x1 = std::max(b.x1, p.x);
        b.y1 = std::max(b.y1, p.y);
    }
    return b;
}

inline bool touch(const Box& a, const Box& b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

// ONE POLYGON of an operand: its outer path and its holes (or, for a set
// without topology, one path), and the box of the outer.
struct Item {
    bool from_b;
    std::vector<int32_t> paths;
    Box box;
};

void add_items(const geometry::LayerPolygons& set, bool from_b,
               std::vector<Item>& items, const std::vector<uint8_t>* sorted = nullptr, Cancellation cancel = {});

// Minimum-index union-find shared by the cluster passes. Parents only decrease,
// so a successful root CAS never forms a cycle; relaxed atomics suffice because
// a parent publishes no other data. Storage: 4 B per box, reused as the result.
struct ClusterRoots {
    std::vector<int32_t> parent;
    // Initialize n singleton labels; n must fit int32_t. O(n).
    explicit ClusterRoots(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    // Read and shorten one decreasing chain, returning its current root. O(depth).
    int32_t find(int32_t x) {
        for (;;) {
            std::atomic_ref<int32_t> link(parent[x]);
            int32_t next = link.load(std::memory_order_relaxed);
            if (next == x) return x;
            const int32_t grand = std::atomic_ref<int32_t>(parent[next]).load(std::memory_order_relaxed);
            if (grand != next) link.compare_exchange_weak(next, grand, std::memory_order_relaxed);
            x = next;
        }
    }
    // Join two components at the smaller root, retrying a competing join.
    // Inputs name existing boxes; O(chain depths plus competing successful joins).
    void unite(int32_t a, int32_t b) {
        for (;;) {
            a = find(a);
            b = find(b);
            if (a == b) return;
            if (a < b) std::swap(a, b);
            int32_t expected = a;
            if (std::atomic_ref<int32_t>(parent[a]).compare_exchange_weak(
                    expected, b, std::memory_order_relaxed)) return;
        }
    }
};

// Boxes below which cluster_boxes runs on the calling thread: the same line
// merge_spans draws for its own team regions (`ring_count > 2048`). Every merge
// and every split boolean clusters its rings here, most of them a handful; a
// thread team per region of such a call costs far more than the work (measured:
// a 16-ring merge took 31 us on one thread, 183 us with a 12-thread team at each
// of the six regions, 487 us with four such processes co-running).
constexpr size_t kClusterTeamBoxes = 2048;

// Calls of cluster_boxes on a team, and the team regions they opened (tests).
inline std::atomic<uint64_t> cluster_team_calls{0};
inline std::atomic<uint64_t> cluster_team_regions{0};
// Box pairs cluster_boxes tested within its grid's cells (tests: W324).
inline std::atomic<uint64_t> cluster_cell_pair_tests{0};

// THE SAME LABELS FROM THE DEVICE (from device_cluster_min_boxes() boxes, where the nets' lane
// is open; checks/lane/lane.hpp, MergeWork and merge_clusters): the boxes narrowed to int32 --
// every coordinate inside +-2^29, so the
// device's grid offsets stay inside int -- and labelled on the nets' lane. False (the CPU
// clusters them) for a box outside that range or one the lane does not take. Memory: 16 B
// per box for the narrowed copy. O(n) here, the clustering on the device.
template <typename BoxAt>
bool device_cluster_labels(size_t n, const BoxAt& box_at, std::vector<int32_t>& labels) {
    constexpr int64_t kLimit = int64_t{1} << 29;
    std::vector<int32_t> narrow(4 * n);
    bool fits = true;
    const auto count = static_cast<int64_t>(n);
#pragma omp parallel for schedule(static) reduction(&& : fits) if (count > 65536)
    for (int64_t k = 0; k < count; ++k) {
        const Box& b = box_at(static_cast<size_t>(k));
        fits = fits && b.x0 <= b.x1 && b.y0 <= b.y1 && b.x0 > -kLimit && b.y0 > -kLimit && b.x1 < kLimit &&
               b.y1 < kLimit;
        int32_t* to = narrow.data() + 4 * k;
        to[0] = static_cast<int32_t>(b.x0);
        to[1] = static_cast<int32_t>(b.y0);
        to[2] = static_cast<int32_t>(b.x1);
        to[3] = static_cast<int32_t>(b.y1);
    }
    if (!fits) return false;
    labels.resize(n);
    std::string reason;
    return checks::lane::merge_clusters(count, narrow.data(), labels.data(), reason);
}

// Minimum-index labels of closed touching boxes, unchanged by team size.
// box_at must return a stable valid box without throwing; n fits int32_t.
// Above kClusterTeamBoxes boxes the passes run on the team; below it serially.
// Compressed grid buckets replace vector capacities: 16 B per cell during
// construction, 4 B per stamp, 8 B per box (roots and wide ids). Pair tests
// are parallel, with no candidate-pair storage. Work: O(n + stamps + cell
// pairs + wide-wide pairs + stamps in wide boxes), plus union-find walks. Cancellation
// is checked outside the team; workers only read its nonthrowing stop flag.
//
// ONE TEAM FOR ALL SIX PASSES (bounds, stamp counts, bucket fill, cell pairs,
// wide boxes, compression): the passes are work-shared loops of one region,
// the serial steps between them (grid size, prefix offsets) single-threaded
// inside it. Each pass used to open its own region, six per call, and on
// GF180 caravel's comp table these calls opened 684 of the 2,748 team
// regions the run opened beyond 1.2.0's. Same labels: every pass is the same
// loop, scheduled the same way.
template <typename BoxAt>
std::vector<int32_t> cluster_boxes(size_t n, const BoxAt& box_at, Cancellation cancel = {}) {
    cancel.checkpoint();
    if (n < 2) return std::vector<int32_t>(n, 0);
    if (n >= device_cluster_min_boxes() && checks::lane::merge_work_taken(checks::lane::MergeWork::Clusters)) {
        std::vector<int32_t> labels;
        if (device_cluster_labels(n, box_at, labels)) {
            cancel.checkpoint();
            return labels;
        }
    }
    ClusterRoots roots(n);
    const bool team = n > kClusterTeamBoxes;
    if (team) cluster_team_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t x0 = box_at(0).x0, y0 = box_at(0).y0;
    int64_t x1 = box_at(0).x1, y1 = box_at(0).y1;
    using davinci::common::coordinate_offset;
    constexpr int64_t kBig = 1024;
    // The grid, sized once the bounds are known (in the region's first single):
    // gx columns by gy rows.
    int64_t gx = 1, gy = 1;
    uint64_t cw = 1, ch = 1;
    const auto cell_of = [&](int64_t value, int64_t origin, uint64_t edge, int64_t count) {
        return static_cast<int64_t>(std::min<uint64_t>(static_cast<uint64_t>(count) - 1,
                                                      coordinate_offset(value, origin) / edge));
    };
    const auto span = [&](const Box& b, int64_t& i0, int64_t& i1, int64_t& j0, int64_t& j1) {
        i0 = cell_of(b.x0, x0, cw, gx); i1 = cell_of(b.x1, x0, cw, gx);
        j0 = cell_of(b.y0, y0, ch, gy); j1 = cell_of(b.y1, y0, ch, gy);
    };
    std::vector<size_t> starts, cursor;
    std::vector<int32_t> big(n), ids;
    size_t big_count = 0;
    bool halted = false;
    uint64_t cell_pairs = 0;
#pragma omp parallel if (team)
    {
#pragma omp master
        if (team) cluster_team_regions.fetch_add(1, std::memory_order_relaxed);
#pragma omp for schedule(static) reduction(min:x0,y0) reduction(max:x1,y1)
        for (size_t k = 0; k < n; ++k) {
            const Box& b = box_at(k);
            x0 = std::min(x0, b.x0); y0 = std::min(y0, b.y0);
            x1 = std::max(x1, b.x1); y1 = std::max(y1, b.y1);
        }
#pragma omp single
        {
            // CELLS ABOUT SQUARE ON THE LAYOUT, not a square count of cells.
            // The budget is the one the grid always had -- n / 2 cells, at
            // most 2048 x 2048 -- now split between the axes as their extents
            // ask (gx columns, gy rows). A g x g grid over a long thin extent
            // (boxes in one row, 330 mm by 150 dbu) made each cell a sliver as
            // tall as the row, holding n / g boxes, every pair of which was
            // tested: on 1.1 M disjoint pairs of overlapping boxes, 10.8 of the
            // merge's 11.1 s. Same labels: they are the minimum index of each
            // component of touching boxes, whatever the grid.
            const double cells = std::clamp(static_cast<double>(n) / 2.0, 1.0, 2048.0 * 2048.0);
            const double fx = static_cast<double>(coordinate_offset(x1, x0)) + 1.0;
            const double fy = static_cast<double>(coordinate_offset(y1, y0)) + 1.0;
            const double edge = std::sqrt(fx * fy / cells);
            gx = static_cast<int64_t>(std::clamp(std::ceil(fx / edge), 1.0, cells));
            gy = static_cast<int64_t>(std::clamp(std::floor(cells / static_cast<double>(gx)), 1.0,
                                                 std::max(1.0, std::ceil(fy / edge))));
            const auto cell_edge = [&](uint64_t extent, int64_t count) {
                const uint64_t steps = extent / static_cast<uint64_t>(count);
                return steps == std::numeric_limits<uint64_t>::max() ? steps : steps + 1;
            };
            cw = cell_edge(coordinate_offset(x1, x0), gx);
            ch = cell_edge(coordinate_offset(y1, y0), gy);
            starts.assign(static_cast<size_t>(gx * gy) + 1, 0);
        }
#pragma omp for schedule(static)
        for (size_t k = 0; k < n; ++k) {
            if (cancel.stopped()) continue;
            int64_t i0, i1, j0, j1;
            span(box_at(k), i0, i1, j0, j1);
            if ((i1-i0+1)*(j1-j0+1) > kBig) {
                const size_t at = std::atomic_ref<size_t>(big_count).fetch_add(1, std::memory_order_relaxed);
                big[at] = static_cast<int32_t>(k);
                continue;
            }
            for (int64_t i = i0; i <= i1; ++i)
                for (int64_t j = j0; j <= j1; ++j)
                    std::atomic_ref<size_t>(starts[i*gy+j+1]).fetch_add(1, std::memory_order_relaxed);
        }
        // Prefix offsets are serial: linear in the bounded grid, with no geometry.
#pragma omp single
        {
            // A STOP IS FINAL HERE: once a stamp count skipped a box, no
            // later pass runs (the fill would place a box the counts never
            // made room for); the checkpoint after the region throws. Read
            // once, behind the single's barrier, so every thread agrees.
            halted = cancel.stopped();
            if (!halted) {
                big.resize(big_count);
                std::partial_sum(starts.begin(), starts.end(), starts.begin());
                ids.resize(starts.back());
                cursor.assign(starts.begin(), starts.end()-1);
            }
        }
        if (!halted) {
#pragma omp for schedule(static)
        for (size_t k = 0; k < n; ++k) {
            if (cancel.stopped()) continue;
            int64_t i0, i1, j0, j1;
            span(box_at(k), i0, i1, j0, j1);
            if ((i1-i0+1)*(j1-j0+1) > kBig) continue;
            for (int64_t i = i0; i <= i1; ++i)
                for (int64_t j = j0; j <= j1; ++j) {
                    const size_t at = std::atomic_ref<size_t>(cursor[i*gy+j]).fetch_add(1, std::memory_order_relaxed);
                    ids[at] = static_cast<int32_t>(k);
                }
        }
#pragma omp for schedule(dynamic, 1) reduction(+:cell_pairs)
        for (size_t c = 0; c < starts.size()-1; ++c) {
            const uint64_t in_cell = starts[c+1] - starts[c];
            cell_pairs += in_cell * (in_cell > 0 ? in_cell - 1 : 0) / 2;
            for (size_t p = starts[c]; p < starts[c+1] && !cancel.stopped(); ++p)
                for (size_t q = p+1; q < starts[c+1]; ++q) {
                    if ((q & 16383) == 0 && cancel.stopped()) break;
                    if (touch(box_at(ids[p]), box_at(ids[q]))) roots.unite(ids[p], ids[q]);
                }
        }
        // Wide-wide tests and each wide box's occupied grid rows. The task
        // group ends before the next wide box: no candidate list and only a
        // team's worth of row tasks live even for many die-wide boxes.
#pragma omp for schedule(dynamic, 1)
        for (size_t bi = 0; bi < big.size(); ++bi) {
            for (size_t bj = bi+1; bj < big.size(); ++bj) {
                if ((bj & 16383) == 0 && cancel.stopped()) break;
                if (touch(box_at(big[bi]), box_at(big[bj]))) roots.unite(big[bi], big[bj]);
            }
        }
#pragma omp single
        for (size_t bi = 0; bi < big.size() && !ids.empty() && !cancel.stopped(); ++bi) {
            const int32_t k = big[bi];
            int64_t i0, i1, j0, j1;
            span(box_at(k), i0, i1, j0, j1);
#pragma omp taskloop num_tasks(omp_get_num_threads()) shared(roots, ids, starts, box_at)
            for (int64_t i = i0; i <= i1; ++i) {
                for (int64_t j = j0; j <= j1 && !cancel.stopped(); ++j) {
                    const size_t c = static_cast<size_t>(i*gy+j);
                    for (size_t at = starts[c]; at < starts[c+1]; ++at) {
                        if ((at & 16383) == 0 && cancel.stopped()) break;
                        if (touch(box_at(k), box_at(ids[at]))) roots.unite(k, ids[at]);
                    }
                }
            }
        }
        // No union remains (the single's barrier). Compress atomically.
#pragma omp for schedule(static)
        for (size_t k = 0; k < n; ++k) {
            const int32_t root = roots.find(static_cast<int32_t>(k));
            std::atomic_ref<int32_t>(roots.parent[k]).store(root, std::memory_order_relaxed);
        }
        }  // !halted
    }
    cluster_cell_pair_tests.fetch_add(cell_pairs, std::memory_order_relaxed);
    cancel.checkpoint();
    return std::move(roots.parent);
}

// The clusters of the operands' items, by their boxes.
inline std::vector<int32_t> cluster_of(const std::vector<Item>& items, Cancellation cancel = {}) {
    return cluster_boxes(items.size(), [&](size_t k) -> const Box& { return items[k].box; }, cancel);
}

// Whether `inner` lies inside `outer`, read at its first vertex OFF
// `outer`'s boundary. A ring all on the boundary coincides with it and is
// inside: a hole framed by pieces that meet at their corners (`plate &
// bars`) has every vertex on the outward loop it was split from.
// O(|inner| x |outer|) at worst; one PointInPolygon walk per vertex tried.
inline bool lies_inside(const Path64& inner, const Path64& outer) {
    for (const auto& v : inner) {
        const auto at = Clipper2Lib::PointInPolygon(v, outer);
        if (at != Clipper2Lib::PointInPolygonResult::IsOn) {
            return at == Clipper2Lib::PointInPolygonResult::IsInside;
        }
    }
    return true;
}

// Whether box `inner` lies inside box `outer`, edges included: the O(1)
// necessary condition tried before `lies_inside`, since a ring inside (or
// on) another ring has its box inside (or on) the other's.
inline bool box_holds(const Box& outer, const Box& inner) {
    return outer.x0 <= inner.x0 && inner.x1 <= outer.x1 &&
           outer.y0 <= inner.y0 && inner.y1 <= outer.y1;
}

// A ring of negative area in an outer's role that a tree reading set aside
// for place_stray_holes: the node, the index in `out` it would have had as
// its parent (-1 at the top), and the role inversion it was read with.
struct StrayHole {
    const Clipper2Lib::PolyPath64* node;
    int32_t parent;
    bool inverted;
};

// The stray rings of one tree reading, in the order it met them.
using StrayHoles = std::vector<StrayHole>;

// How many such rings were placed as holes and how many were dropped since
// the process began: a test reads them (stray_hole_counts).
inline std::atomic<uint64_t> stray_holes_placed{0};
inline std::atomic<uint64_t> stray_holes_dropped{0};

// Whether such rings are offered to place_stray_holes at all (true) or
// dropped as before it existed; a test switches it (set_stray_hole_placement)
// to compare the two answers on one build.
inline std::atomic<bool> stray_holes_offered{true};

// Whether a big `and` / `not` task may read the flat answer (run_task); a
// test switches it (set_flat_boolean_answers) to compare with the tree's.
// And how many tasks read it, and how many were taken again as a tree.
inline std::atomic<bool> flat_boolean_answers{true};
inline std::atomic<uint64_t> flat_boolean_taken{0};
inline std::atomic<uint64_t> flat_boolean_retried{0};

// The work of the exact tasks (run_task): how many tasks reached a
// Clipper2 pass other than a plain merge's, and how many vertices their
// passes were given (each pass counts its inputs; a sweep as drawn runs
// two). For tests: scaling is proven by counting this, not by timing.
inline std::atomic<uint64_t> boolean_tasks{0};
inline std::atomic<uint64_t> boolean_task_vertices{0};

void flatten_tree(const Clipper2Lib::PolyPath64& node, int32_t parent,
                  int32_t owner, geometry::LayerPolygons& out, bool inverted = false,
                  StrayHoles* strays = nullptr);

void place_stray_holes(const StrayHoles& found, geometry::LayerPolygons& out);

// Whether a path has an edge that is neither horizontal nor vertical (its
// closing edge included). O(vertices).
inline bool has_sloped_edge(const Path64& path) {
    for (size_t v = 0, n = path.size(); v < n; ++v) {
        const Point64& a = path[v];
        const Point64& b = path[(v + 1) % n];
        if (a.x != b.x && a.y != b.y) return true;
    }
    return false;
}

// Whether any path of a set of paths has a sloped edge. O(vertices).
inline bool any_sloped_edge(const Paths64& paths) {
    return std::any_of(paths.begin(), paths.end(), has_sloped_edge);
}

// Where a point lies against `ring`: 1 inside, 0 outside, -1 on it -- banded
// (BandedRing) for a ring of 64 vertices or more, else one walk per point.
// Defined after BandedRing. The answer holds a reference to `ring`.
std::function<int(const Point64&)> point_locator(const Path64& ring);

size_t put_hole_corners_on_their_outers(geometry::LayerPolygons& piece);

inline Clipper2Lib::ClipType clip_type(ExactOp op) {
    switch (op) {
        case ExactOp::And: return Clipper2Lib::ClipType::Intersection;
        case ExactOp::Not: return Clipper2Lib::ClipType::Difference;
        case ExactOp::Xor: return Clipper2Lib::ClipType::Xor;
        default: return Clipper2Lib::ClipType::Union;
    }
}

// Whether an op is one of the one-operand merges.
inline bool is_merge(ExactOp op) {
    return op == ExactOp::Merge || op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach;
}

// The fill rule of an op: NonZero for every operand of a boolean (each is
// merged, so its windings are 0 and 1), Positive for the sizer's swept
// rings, whose winding counts the strips covering a point and goes
// NEGATIVE inside a shrink's material where two inward strips overlap.
inline Clipper2Lib::FillRule fill_rule(ExactOp op) {
    return op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach
               ? Clipper2Lib::FillRule::Positive
               : Clipper2Lib::FillRule::NonZero;
}

// One unit of work: a set of A items and B items that may interact with
// each other and with nothing else.
struct Task {
    std::vector<int32_t> a;
    std::vector<int32_t> b;
};

// The hole indexes of the B polygons of one boolean: for item k of `items`,
// the boxes of its holes (id h is the item's path paths[h + 1]), or null for
// an item with few holes (hole_index_of). Slots start at the first B item --
// B's items follow A's in `items` -- so the vector costs 8 B per B item, not
// per item.
struct HoleIndexes {
    size_t first_item = 0;
    std::vector<std::unique_ptr<BoxGrid>> slots;

    // The index of item k, or null. O(1).
    const BoxGrid* of(size_t k) const {
        return k < first_item || k - first_item >= slots.size() ? nullptr : slots[k - first_item].get();
    }
};

struct Inputs {
    const geometry::LayerPolygons& a;
    const geometry::LayerPolygons* b;
    const std::vector<Item>& items;
    ExactOp op;
    // The B polygons' hole indexes, or null for none (b_paths_near).
    const HoleIndexes* holes = nullptr;
};

inline const Path64& path_of(const Inputs& in, const Item& it, int32_t p) {
    return it.from_b ? in.b->paths[p] : in.a.paths[p];
}

// A B polygon with more paths than this gets its holes indexed (hole_index_of).
constexpr size_t kIndexedHolePaths = 64;

// THE HOLES OF ONE BIG B POLYGON, indexed by their boxes, or null: an item
// of A, a polygon with at most kIndexedHolePaths paths, or more holes than
// a box grid holds. Built once per boolean and read by every task.
// O(vertices of the holes); 32 B per hole box plus the grid (box_grid.hpp).
inline std::unique_ptr<BoxGrid> hole_index_of(const geometry::LayerPolygons& b, const Item& it) {
    if (!it.from_b || it.paths.size() <= kIndexedHolePaths || !box_grid_fits(it.paths.size() - 1)) {
        return nullptr;
    }
    std::vector<GridBox> boxes;
    boxes.reserve(it.paths.size() - 1);
    for (size_t h = 1; h < it.paths.size(); ++h) {
        const Box box = box_of(b.paths[static_cast<size_t>(it.paths[h])]);
        boxes.push_back(GridBox{box.x0, box.y0, box.x1, box.y1});
    }
    return std::make_unique<BoxGrid>(std::move(boxes));
}

void b_paths_near(const Inputs& in, const Task& t, Paths64& clip);

// An item copied as it stands: it is a polygon of a MERGED operand, so it
// is already the answer for a cluster where nothing else meets it.
inline void copy_item(const Inputs& in, const Item& it, geometry::LayerPolygons& out) {
    const auto outer = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < it.paths.size(); ++k) {
        out.paths.push_back(path_of(in, it, it.paths[k]));
        out.parent_idx.push_back(k == 0 ? -1 : outer);
        out.owner_idx.push_back(outer);
    }
}

// Whether one path is a positive axis-aligned rectangle: four vertices,
// every edge horizontal or vertical, no point repeated.
inline bool is_positive_rectangle(const Path64& p) {
    if (p.size() != 4 || Clipper2Lib::Area(p) <= 0) return false;
    for (size_t k = 0; k < 4; ++k) {
        const auto& a = p[k];
        const auto& b = p[(k + 1) % 4];
        if ((a.x == b.x) == (a.y == b.y)) return false;  // not axis-aligned, or a repeated point
    }
    return true;
}

// Whether an item is one path that is a positive rectangle.
inline bool is_rectangle(const Inputs& in, const Item& it) {
    return it.paths.size() == 1 && is_positive_rectangle(path_of(in, it, it.paths[0]));
}

inline bool same_item(const Inputs& in, const Item& x, const Item& y) {
    if (x.paths.size() != y.paths.size()) return false;
    for (size_t k = 0; k < x.paths.size(); ++k) {
        if (path_of(in, x, x.paths[k]) != path_of(in, y, y.paths[k])) return false;
    }
    return true;
}

// Whether a path visits a vertex twice: it touches itself at a point. Two
// loops of three vertices each are the least that can.
inline bool self_touches(const Path64& path) {
    if (path.size() < 6) return false;
    std::vector<std::pair<int64_t, int64_t>> pts;
    pts.reserve(path.size());
    for (const auto& p : path) pts.emplace_back(p.x, p.y);
    std::sort(pts.begin(), pts.end());
    return std::adjacent_find(pts.begin(), pts.end()) != pts.end();
}

// The simple loops a self-touching path is made of, split at every vertex
// it visits twice: walking the path, a vertex seen before closes the loop
// since its first visit. Loops of no area are dropped.
inline void split_loops(const Path64& path, Paths64& out) {
    Path64 stack;
    std::map<std::pair<int64_t, int64_t>, size_t> at;
    for (const auto& v : path) {
        const auto key = std::make_pair(v.x, v.y);
        const auto it = at.find(key);
        if (it == at.end()) {
            at.emplace(key, stack.size());
            stack.push_back(v);
            continue;
        }
        const size_t from = it->second;
        Path64 loop(stack.begin() + static_cast<std::ptrdiff_t>(from), stack.end());
        for (size_t k = from + 1; k < stack.size(); ++k) at.erase({stack[k].x, stack[k].y});
        stack.resize(from + 1);
        if (loop.size() >= 3 && Clipper2Lib::Area(loop) != 0) out.push_back(std::move(loop));
    }
    if (stack.size() >= 3 && Clipper2Lib::Area(stack) != 0) out.push_back(std::move(stack));
}

// Rings below this many vertices go to a union as they stand
// (split_rings_that_revisit_vertices): measured on one plane of k x k holes
// stored as one keyhole ring with its cuts along rows, the union of the
// ring as it stands took 0.012 s at 824 vertices, 0.15 s at 3,244 and 39 s
// at 28,924 -- below a thousand vertices the cuts cost next to nothing, and
// the test for a revisited vertex (a sort of the ring's points) is skipped.
constexpr size_t kSplitRingVertices = 1024;

bool split_ring_at_revisited_vertices(const Path64& ring, Paths64& out);

// Every ring of a union's subject that split_ring_at_revisited_vertices
// splits replaced by its loops, in place, the other rings kept in order;
// nothing is copied when no ring is split.
inline void split_rings_that_revisit_vertices(Paths64& subject) {
    size_t first = 0;
    Paths64 loops;
    for (; first < subject.size(); ++first) {
        if (split_ring_at_revisited_vertices(subject[first], loops)) break;
    }
    if (first == subject.size()) return;
    Paths64 rebuilt;
    rebuilt.reserve(subject.size() + loops.size());
    for (size_t k = 0; k < first; ++k) rebuilt.push_back(std::move(subject[k]));
    for (auto& loop : loops) rebuilt.push_back(std::move(loop));
    for (size_t k = first + 1; k < subject.size(); ++k) {
        loops.clear();
        if (split_ring_at_revisited_vertices(subject[k], loops)) {
            for (auto& loop : loops) rebuilt.push_back(std::move(loop));
        } else {
            rebuilt.push_back(std::move(subject[k]));
        }
    }
    subject.swap(rebuilt);
}

// The points visited more than once -- by one path or by two: material
// touching material (or a hole) at a point -- into `shared`, sorted by
// (x, y), each once. O(V log V) over the vertices.
inline void shared_vertices(const Paths64& paths, std::vector<Point64>& shared) {
    std::vector<Point64> pts;
    for (const auto& p : paths) pts.insert(pts.end(), p.begin(), p.end());
    std::sort(pts.begin(), pts.end(), [](const Point64& u, const Point64& v) {
        return u.x != v.x ? u.x < v.x : u.y < v.y;
    });
    shared.clear();
    for (size_t k = 1; k < pts.size(); ++k) {
        if (pts[k] == pts[k - 1] && (shared.empty() || shared.back() != pts[k])) shared.push_back(pts[k]);
    }
}

// One directed boundary edge, material on its left.
struct DirectedEdge {
    Point64 from;
    Point64 to;
};

bool walk_edge_loops(const std::vector<DirectedEdge>& edges, Paths64& loops);

Paths64 walk_joined_boundary(const Paths64& paths, const std::vector<Point64>& shared);

// What the rings of an answer hold where they meet, as far as
// axis_parallel_contacts can tell from their edges alone.
enum class AxisContacts {
    kNone,            // no vertex visited twice, none inside an edge
    kSharedVertices,  // some vertex visited twice, none inside an edge
    kAsk,             // an edge overlaps another on its line, or the rings are not plain axis-parallel ones
};

AxisContacts axis_parallel_contacts(const Paths64& paths, std::vector<Point64>& shared);

// EDGES SPLIT WHERE A VERTEX LIES ON THEM, so every point touch is a shared
// vertex. A union may draw material touching at a point as the vertex of
// one ring lying inside an edge of another (or of itself): a diamond kissing
// a square hole at its four corners comes back as the square hole and the
// diamond as an island, or, with its rows in another order, as one hole
// running through the corners -- one point set, two forms. The walk that
// joins material touching at a point (walk_joined_boundary) reads a touch
// only at a shared vertex, so without this the answer's form would depend on
// how the union happened to draw the touch, and two merges of the same point
// set (the flat read merge and the hierarchical one) could count different
// polygons or holes. With every such vertex inserted into the edge it lies
// in, the walk reads one set of edges whatever form came in, and answers
// one form: material touching at a point joined, each empty region it
// encloses a hole of its own. `paths` is changed only where an edge is split
// (each path keeps its place, so a topology over them stays valid).
//
// `shared` receives the points the paths visit more than once afterwards,
// sorted by (x, y) -- what walk_joined_boundary needs, found on the way:
// an inserted vertex is always one that the paths visit elsewhere.
// Returns whether there is any.
//
// AN AXIS-PARALLEL ANSWER IS ANSWERED BY ONE SORT OF ITS EDGES
// (axis_parallel_contacts): where no edge overlaps another on its line,
// no vertex can lie inside an edge, and the sort tells whether a vertex is
// visited twice -- the walk's own question -- so nothing is split and the
// vertices are not sorted at all. Where an edge does overlap one (a union
// can leave two rings abutting along 1 dbu of their vertical sides), the
// exact pass below runs, and splits it.
//
// Exact. Work: for an axis-parallel answer O(V log V) for its V vertices
// (the sort of its edges by line); otherwise O(V) to index the vertices
// (geometry::VertexIndex, geometry/vertex_index.hpp) plus, per edge, the
// cells it passes through and the vertices in them. Memory 24 B an edge for
// the first, 15-16.5 B a vertex for the index on real designs (up to ~24 B
// where dense clusters sit in a wide frame), besides a copy of each path
// that is split.
template <typename Index>
void split_at_indexed_vertices(const Index& index, Paths64& paths, std::vector<Point64>& shared);

inline bool split_edges_at_vertices(Paths64& paths, std::vector<Point64>& shared) {
    size_t vertices = 0;
    for (const auto& p : paths) vertices += p.size();
    // A touch needs two rings of three vertices.
    if (vertices < 6) {
        shared_vertices(paths, shared);
        return !shared.empty();
    }
    switch (axis_parallel_contacts(paths, shared)) {
        case AxisContacts::kNone:
            return false;
        case AxisContacts::kSharedVertices:
            return true;
        case AxisContacts::kAsk:
            break;
    }
    geometry::with_vertex_index(paths, shared,
                                [&](const auto& index) { split_at_indexed_vertices(index, paths, shared); });
    auto before = [](const Point64& u, const Point64& v) { return u.x != v.x ? u.x < v.x : u.y < v.y; };
    std::sort(shared.begin(), shared.end(), before);
    shared.erase(std::unique(shared.begin(), shared.end()), shared.end());
    return !shared.empty();
}

// split_edges_at_vertices' pass over the edges once the vertices are
// indexed: every edge with vertices strictly inside it has them inserted
// in order, the path copied only once it grows; the inserted vertices are
// added to `shared`.
template <typename Index>
void split_at_indexed_vertices(const Index& index, Paths64& paths, std::vector<Point64>& shared) {
    std::vector<Point64> hits;
    Path64 grown;
    for (auto& p : paths) {
        const size_t n = p.size();
        size_t copied = 0;  // p[0, copied) is in `grown`
        grown.clear();
        for (size_t k = 0; k < n; ++k) {
            const Point64& a = p[k];
            const Point64& b = p[(k + 1) % n];
            if (a == b) continue;
            hits.clear();
            index.inside(a, b, hits);
            if (hits.empty()) continue;
            grown.insert(grown.end(), p.begin() + static_cast<std::ptrdiff_t>(copied),
                         p.begin() + static_cast<std::ptrdiff_t>(k + 1));
            grown.insert(grown.end(), hits.begin(), hits.end());
            shared.insert(shared.end(), hits.begin(), hits.end());
            copied = k + 1;
        }
        if (copied > 0) {
            grown.insert(grown.end(), p.begin() + static_cast<std::ptrdiff_t>(copied), p.end());
            p.swap(grown);
        }
    }
}

void drop_straight_vertices(Path64& loop);

// ------------------------------------------------------------------ boundary runs traced twice
//
// A MERGED ANSWER NEVER RUNS ALONG ONE STRETCH OF A LINE TWICE: its boundary
// parts material from empty space, so no two of its edges -- of one path or of
// two -- overlap over a positive length. Clipper2 2.0.1 can leave such an
// overlap. After its sweep it pairs the horizontal runs of its answer that
// overlap running opposite ways (a pair in one path splits it, a pair of two
// paths joins them), all pairs decided before any is applied. Where three runs
// overlap on one row the long run is paired twice: a keyhole ring -- a hole
// stitched to its hull by a cut lying on the hole's own top edge, the way a
// GDS file stores a hole -- has the cut out, the cut back and the hole's top
// edge on one row. Its first pair splits the hole off; its second, decided
// while hull and hole were one path, joins them again, and the answer is one
// path running out and back along the cut. A distance check then reads the
// cut's two runs as facing edges 0 dbu apart, and the hole is no hole.
// Measured: a hull with one hole, from 5 merged boxes, read turned by 180
// degrees (the order of the runs on that row decides it; the ring as drawn,
// and turned by 90 or 270 degrees or mirrored, comes back as hull and hole);
// on 6 random scenes of about 900 boxes each placed at 180 degrees, 1 to 27
// facing pairs of every ~1,400 a space check reported came from such cuts.
//
// The pairing is the one pass of the union that works on runs of the answer
// rather than on its input's edges, and it pairs horizontal runs only; but a
// vertical stretch traced twice reaches the answer too (below), so both axes
// are read. Overlapping edges of any other slope were not seen in an answer.

// AND THE SAME ON A COLUMN. The union's sweep does not always cancel a
// vertical stretch traced out and back either: two stored GDS rings of one
// cell -- a polygon whose cut lies on its hole's top edge, and the polygon
// grown and cut around it (the two operands of a join) -- merged together
// after a turn by 90 degrees (or a mirror about the diagonal), where that cut
// is vertical, came back with the cut's stretch run down and up again: a
// zero-width slit a width check read as a pair of facing edges (1 of 87 pairs
// of a join's width on one random scene; the other six orientations clean).
// So every doubled run is mended on both axes, the columns as the rows.

// Which coordinate a run lies along: a ROW is horizontal (it lies along x, at
// one y), a COLUMN vertical (along y, at one x).
enum class RunAxis { Row, Column };

// The coordinate a point has along the runs of `axis`, and across them.
inline int64_t along(const Point64& p, RunAxis axis) { return axis == RunAxis::Row ? p.x : p.y; }
inline int64_t across(const Point64& p, RunAxis axis) { return axis == RunAxis::Row ? p.y : p.x; }

bool untrace_doubled_lines(Paths64& paths, RunAxis axis);

// Every stretch an answer traces twice, mended on the rows and then on the
// columns (untrace_doubled_lines on each axis). True when the paths were
// replaced (their topology must then be rebuilt); false, `paths` untouched,
// when neither axis has a line traced twice. Work: two passes over the edges
// and the sorts of the horizontal and of the vertical ones.
inline bool untrace_doubled_runs(Paths64& paths) {
    const bool rows = untrace_doubled_lines(paths, RunAxis::Row);
    const bool columns = untrace_doubled_lines(paths, RunAxis::Column);
    return rows || columns;
}

// The merged view of merged pieces: pieces touching at a point joined into
// one polygon (the geometry core's stitch), every edge split where a vertex
// lies on it (split_edges_at_vertices), then, where the rings visit a vertex
// twice, the boundary walked again so an empty region the joined material
// encloses is a hole (walk_joined_boundary).
inline Paths64 join_at_points(Paths64 paths) {
    Paths64 joined = geometry::PolygonMerger::stitch_point_touching_paths(std::move(paths));
    std::vector<Point64> shared;
    if (!split_edges_at_vertices(joined, shared)) return joined;
    return walk_joined_boundary(joined, shared);
}

// THE MERGE OF ONE CLUSTER: one exact union of its paths (non-zero rule,
// collinear joints dropped), appended to `out` with its topology. This is
// ExactOp::Merge only -- the drawn-layer merge of run_task and of
// merge_spans; the sizer's MergePositive / MergePositiveEach (Positive
// rule, rows kept apart at a kissing point, flat answer when big) take the
// boolean path of run_task.
//
// THE MERGE JOINS POLYGONS THAT TOUCH AT A POINT, as KLayout's merge
// answers by default: two rows kissing at one corner are one merged
// polygon (product oracle `interacting` "chain": seven rows selected are
// six). Clipper2 leaves them two, so the geometry core's own stitch -- the
// step its reader's merge applies after the union -- joins them, and the
// topology is rebuilt from the paths; where the joined rings then visit a
// vertex twice, the boundary is walked again (join_at_points), so an empty
// region the joined material encloses is a hole.
//
// ONE POLYGON IS TAKEN AS IT STANDS, unless Clipper2 drew material touching
// itself at a point as one path through that point twice (four bars kissing
// at their corners): then its boundary is walked again too, so the hole it
// runs round is a hole (G8). Every merge -- run_task's per task and
// merge_spans' per cluster -- answers through here, so each keeps that hole.
//
// ONE FORM PER POINT SET AT A POINT TOUCH. Before either walk, every edge
// that a vertex lies inside is split there (split_edges_at_vertices), so a
// touch Clipper2 drew as a vertex on an edge is walked like one drawn as a
// shared vertex. Without it the form depended on the order of the rows: a
// diamond kissing a square hole at its corners was two polygons (the frame
// and an island) in one order and one polygon with a hole running through
// the corners in another; it is now always one polygon with four triangular
// holes, as KLayout 0.30.9's merge answers it.
//
// MEMORY: what the union no longer needs is released before the answer is
// copied out of it -- the engine's vertex lists (about 40 B per input
// vertex, kept by Clipper2 until it is cleared) once the tree is built, the
// tree once flattened, and, for the rvalue form, the subject itself once the
// engine holds it (16 B per input vertex). For the largest union of a merge
// (greyhound Metal1's banded last pass) this end is the merge's peak.
void merge_added(Clipper2Lib::Clipper64& clipper, geometry::LayerPolygons& out);
void merge_added_precise(Paths64&& subject, geometry::LayerPolygons& out);

// THE MERGE SNAPS LIKE THE REFERENCE (geometry/merge_snap.hpp): before a
// cluster's union its rings are cut where a vertex or a crossing lies within
// half a dbu of a sloped edge. Every union of the exact route passes here.
inline void merge_cluster(Paths64&& subject, geometry::LayerPolygons& out, Clipper2Lib::Clipper64& clipper) {
    geometry::snap_rings_for_merge(subject);
    if (geometry::paths_have_sloped_edges(subject)) {
        merge_added_precise(std::move(subject), out);
        return;
    }
    clipper.PreserveCollinear(false);
    clipper.AddSubject(subject);
    Paths64().swap(subject);
    merge_added(clipper, out);
}

inline void merge_cluster(const Paths64& subject, geometry::LayerPolygons& out) {
    Clipper2Lib::Clipper64 clipper;
    merge_cluster(Paths64(subject), out, clipper);
}

inline void merge_cluster(Paths64&& subject, geometry::LayerPolygons& out) {
    Clipper2Lib::Clipper64 clipper;
    merge_cluster(std::move(subject), out, clipper);
}

// A RING'S POINT-IN-POLYGON BY ROW BAND: the ring's edges listed per band
// of its y range, so a ring tested against thousands of points (the hull
// of a growth that fused a layer, holding 22,201 holes) scans one band's
// edges per point instead of every edge. Winding number on the exact
// integer orientation of each edge; a point ON an edge is reported apart.
class BandedRing {
public:
    // Indexes `ring` into about sqrt(edges) bands.
    explicit BandedRing(const Path64& ring) : ring_(ring) {
        int64_t y1 = std::numeric_limits<int64_t>::min();
        for (const auto& p : ring) {
            y0_ = std::min(y0_, p.y);
            y1 = std::max(y1, p.y);
        }
        const size_t n = ring.size();
        const auto bands = static_cast<int64_t>(std::max<size_t>(1, static_cast<size_t>(std::sqrt(static_cast<double>(n)))));
        height_ = std::max<int64_t>(1, (y1 - y0_) / bands + 1);
        rows_.resize(static_cast<size_t>(bands) + 1);
        for (size_t i = 0; i < n; ++i) {
            const Point64& a = ring[i];
            const Point64& b = ring[(i + 1) % n];
            for (size_t r = band(std::min(a.y, b.y)); r <= band(std::max(a.y, b.y)); ++r) {
                rows_[r].push_back(static_cast<uint32_t>(i));
            }
        }
    }

    // 1 inside, 0 outside, -1 on the ring.
    int locate(const Point64& p) const {
        if (p.y < y0_ || band(p.y) >= rows_.size()) return 0;
        const size_t n = ring_.size();
        int winding = 0;
        for (uint32_t i : rows_[band(p.y)]) {
            const Point64& a = ring_[i];
            const Point64& b = ring_[(i + 1) % n];
            const __int128 side = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                                  static_cast<__int128>(b.y - a.y) * (p.x - a.x);
            if (side == 0 && std::min(a.x, b.x) <= p.x && p.x <= std::max(a.x, b.x) &&
                std::min(a.y, b.y) <= p.y && p.y <= std::max(a.y, b.y)) {
                return -1;
            }
            if (a.y <= p.y) {
                if (b.y > p.y && side > 0) ++winding;
            } else if (b.y <= p.y && side < 0) {
                --winding;
            }
        }
        return winding != 0 ? 1 : 0;
    }

private:
    size_t band(int64_t y) const { return static_cast<size_t>((y - y0_) / height_); }

    const Path64& ring_;
    int64_t y0_ = std::numeric_limits<int64_t>::max();
    int64_t height_ = 1;
    std::vector<std::vector<uint32_t>> rows_;
};

inline std::function<int(const Point64&)> point_locator(const Path64& ring) {
    if (ring.size() >= 64) {
        auto banded = std::make_shared<BandedRing>(ring);
        return [banded](const Point64& p) { return banded->locate(p); };
    }
    return [&ring](const Point64& p) {
        const auto at = Clipper2Lib::PointInPolygon(p, ring);
        return at == Clipper2Lib::PointInPolygonResult::IsOn       ? -1
               : at == Clipper2Lib::PointInPolygonResult::IsInside ? 1
                                                                   : 0;
    };
}

void topology_from_rings(Paths64&& paths, geometry::LayerPolygons& out);

// Defined with the self-crossing tests below.
void resolve_rings_wound_against_their_task(Paths64& subject);

bool run_task(const Inputs& in, const Task& t, geometry::LayerPolygons& out,
              std::unique_ptr<geometry::LayerPolygons>* view, bool original_contours = false);

void merge_positive_in_bands(const Inputs& in, const Task& t, geometry::LayerPolygons& out);

// The vertices of item `it` over all its paths. O(paths of the item).
inline int64_t vertices_of(const Inputs& in, const Item& it) {
    int64_t n = 0;
    for (int32_t p : it.paths) n += static_cast<int64_t>(path_of(in, it, p).size());
    return n;
}

void tasks_of(const Inputs& in, const std::vector<int32_t>& members, bool a_polygons,
              std::vector<Task>& out);

std::vector<int32_t> pair_identical(const Inputs& in, std::vector<uint8_t>& gone);

geometry::LayerPolygons assemble(
    std::vector<geometry::LayerPolygons>& parts,
    std::vector<std::unique_ptr<geometry::LayerPolygons>>* pick,
    uint32_t layer_key, bool keep, Cancellation cancel = {});

void interleave_sorted(const geometry::LayerPolygons& a, const std::vector<uint8_t>& sorted,
                       PieceVerdict kept, const std::vector<Item>& items,
                       const std::vector<std::vector<int32_t>>& members,
                       const std::vector<size_t>& cluster_tasks,
                       std::vector<geometry::LayerPolygons>& parts,
                       std::vector<std::unique_ptr<geometry::LayerPolygons>>& views);

// From this many input vertices (4 Mi) on, merge_spans' cluster loop and
// exact_boolean_split's task loop return their free pages to the system when
// they end; a smaller call leaves too little behind to pay for the walk over
// every arena of the process.
constexpr uint64_t kTrimFreedPagesVertices = uint64_t{1} << 22;

// THE LARGE ITEMS OF A LOOP, HANDED OUT UNDER A VERTEX BUDGET: merge_spans'
// large unions and exact_boolean_split's heavy tasks.
// A union's working set (the subject paths, the sweep's vertices and edges,
// the output tree) grows with its input vertices, so a thread count's worth of
// large unions at once multiplies the merge's peak while the time is set by
// the longest single union: greyhound's Metal1 holds 127 clusters of 20,000
// rings or more and one last pass of 276,158 paths. The items are taken in
// the caller's order (largest first), each only while the input vertices of
// the large unions running plus its own stay within the budget -- or when
// none runs, so an item larger than the budget still runs, alone. The order
// never changes, so which item runs when depends on the timing only, and
// every item is answered by the same code from the same input.
//
// Thread-safe; take / finish / wait_for_room under one mutex, a few hundred
// calls per merge. Memory: 8 B per item.
class LargeUnionQueue {
public:
    // `cost[k]` is item k's input vertex count; `budget` the vertices that may
    // run at once.
    LargeUnionQueue(std::vector<uint64_t> cost, uint64_t budget) : cost_(std::move(cost)), budget_(budget) {}

    // The next item, reserved, when it fits now; -1 when it does not or when
    // none is left (`left` tells which).
    int64_t take(bool& left) {
        std::lock_guard<std::mutex> lock(mutex_);
        left = next_ < cost_.size();
        if (!left) return -1;
        const uint64_t cost = cost_[next_];
        if (running_ > 0 && running_ + cost > budget_) return -1;
        running_ += cost;
        return static_cast<int64_t>(next_++);
    }

    // Item k has ended (answered or failed): its vertices are free again.
    void finish(int64_t item) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            running_ -= cost_[static_cast<size_t>(item)];
            ++finished_;
        }
        room_.notify_all();
    }

    // Blocks until an item ends, unless nothing is left to wait for: no item
    // left to take, or none running (the next one then fits).
    void wait_for_room() {
        std::unique_lock<std::mutex> lock(mutex_);
        const uint64_t seen = finished_;
        room_.wait(lock, [&] { return next_ >= cost_.size() || running_ == 0 || finished_ != seen; });
    }

private:
    std::vector<uint64_t> cost_;
    const uint64_t budget_;
    size_t next_ = 0;
    uint64_t running_ = 0;
    uint64_t finished_ = 0;
    std::mutex mutex_;
    std::condition_variable room_;
};

// THE HEAVY TASKS OF exact_boolean_split: how many listed vertices they may
// hold at once, and how many threads (the first of the team) take them.
// A task's transient memory -- its own copy of the paths it lists, the
// sweep's vertices, edges and output points, the pieces before they are
// packed -- grows with the vertices it lists (150-270 B a vertex alone on a
// thread, measured on the tasks below). Two things raise a call's peak when
// heavy tasks spread over every thread: those running together, and those
// that ran on other threads before, because a thread's freed memory stays in
// its own allocator arena, where the next heavy task -- on another thread --
// cannot reuse it. A photonics submission whose placed cells are packed into
// one merge (Fjw_04 of the 2024 openEBL set, layer 1/0: 24 tasks, five of
// about 2 M vertices) peaked about 1 GiB higher with its heavy tasks on all
// 12 threads (2.5 GiB) than with them on one; one at a time, but on any
// thread, still 0.7 GiB higher. Its wall is set by how many of the five run
// at once, and so is its peak: at 12 threads, budget / heavy threads 4 Mi / 2
// gave 1.75 GiB in twice the wall, 8 Mi / 2 1.8 GiB in 1.6x, 8 Mi / 4 2.0
// GiB in 1.25x, 16 Mi / 4 2.3 GiB in 1.05x. The default is 16 Mi on 4
// threads (the span merge's count): speed first, 0.2 GiB off the peak. Tests
// change both (set_heavy_task_vertex_budget, set_heavy_task_threads).
inline std::atomic<uint64_t> heavy_task_vertex_budget{uint64_t{16} << 20};
inline std::atomic<uint32_t> heavy_task_threads{4};

// ================================================================ spans
// The geometry core's coordinate range (rings.cpp holds the same bound): within
// +-2^60 every span, cell offset and cross-product factor stays in int64.
constexpr int64_t kSpanCoordinateLimit = int64_t{1} << 60;

// One ring of a span stream as the geometry core holds it, counter-clockwise,
// into `out` (resized, so a thread's scratch path is reused without
// allocating). A product ring is clockwise, so it is read back to front --
// exactly the path polygon_set_from_rings builds -- unless `forward` says the
// ring ran the other way and must be read as it lies.
template <typename Coord>
void span_path(const RingSpans<Coord>& rings, uint64_t first, int64_t count, bool forward,
               Path64& out) {
    out.resize(static_cast<size_t>(count));
    for (int64_t v = 0; v < count; ++v) {
        const uint64_t at = forward ? first + static_cast<uint64_t>(v)
                                    : first + static_cast<uint64_t>(count - 1 - v);
        out[static_cast<size_t>(v)] =
            Point64(static_cast<int64_t>(rings.x[at]), static_cast<int64_t>(rings.y[at]));
    }
}

// The box of one span ring, as box_of() boxes its path (an empty ring is the
// box at the origin); false when a coordinate leaves the geometry core's range.
template <typename Coord>
bool span_box(const RingSpans<Coord>& rings, uint64_t first, int64_t count, Box& box) {
    if (count <= 0) {
        box = Box{0, 0, 0, 0};
        return true;
    }
    box = Box{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
              std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
    bool inside = true;
    for (int64_t v = 0; v < count; ++v) {
        const int64_t x = rings.x[first + static_cast<uint64_t>(v)];
        const int64_t y = rings.y[first + static_cast<uint64_t>(v)];
        inside &= x >= -kSpanCoordinateLimit && x <= kSpanCoordinateLimit &&
                  y >= -kSpanCoordinateLimit && y <= kSpanCoordinateLimit;
        box.x0 = std::min(box.x0, x);
        box.y0 = std::min(box.y0, y);
        box.x1 = std::max(box.x1, x);
        box.y1 = std::max(box.y1, y);
    }
    return inside;
}

// Whether one span ring runs counter-clockwise as stored (twice its signed
// area, y up, is positive): in a clockwise stream, a hole given as a ring of
// its own. The area is summed in long double about the ring's first vertex;
// only its sign is read, and a merged ring's area is never within rounding
// of zero. O(count).
template <typename Coord>
bool span_runs_counter_clockwise(const RingSpans<Coord>& rings, uint64_t first, int64_t count) {
    if (count < 3) return false;
    const long double x0 = static_cast<long double>(rings.x[first]);
    const long double y0 = static_cast<long double>(rings.y[first]);
    long double twice = 0;
    for (int64_t v = 0; v < count; ++v) {
        const uint64_t a = first + static_cast<uint64_t>(v);
        const uint64_t b = first + static_cast<uint64_t>((v + 1) % count);
        twice += (static_cast<long double>(rings.x[a]) - x0) * (static_cast<long double>(rings.y[b]) - y0) -
                 (static_cast<long double>(rings.x[b]) - x0) * (static_cast<long double>(rings.y[a]) - y0);
    }
    return twice > 0;
}

// The side of the line p -> q that r lies on: +1 left, -1 right, 0 on it.
// Exact for coordinates within +-2^60 (the products need 123 bits).
inline int side_of_line(const Point64& p, const Point64& q, const Point64& r) {
    const __int128 cross = static_cast<__int128>(q.x - p.x) * (r.y - p.y) -
                           static_cast<__int128>(q.y - p.y) * (r.x - p.x);
    return (cross > 0) - (cross < 0);
}

// The scratch of ring_crosses_itself, kept by each thread across rings.
struct SelfCrossingScratch {
    Path64 ring;                   // the ring without repeated points, when it had any
    std::vector<uint32_t> order;   // edges by lowest x
    std::vector<std::pair<Point64, uint32_t>> contacts;  // (point, pass code)
};

bool ring_crosses_itself(const Path64& input, SelfCrossingScratch& scratch);

// A ring that meets itself, as pieces that do not: its own NonZero union
// (outers counter-clockwise, holes clockwise), so every point winds 0 or +1
// and the ring's footprint is the set of points it winds around at all.
inline void resolve_ring(const Path64& ring, Paths64& pieces) {
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(Paths64{ring});
    clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, pieces);
}

// WHETHER A SELF-CROSSING RING MUST BE RESOLVED BY ITSELF before its
// cluster's union: whether it winds against some other ring of the cluster
// over a common area. Every other ring is read with the sign its area gives
// it; where the ring winds the opposite way over that ring's inside, the
// cluster's NonZero union would cancel the two (a hole the reference, which
// fills each polygon by itself, does not have). Anywhere else the one union
// over the ring as it stands already answers the ring's own footprint
// joined to the rest -- and then it must be that one union: resolving the
// ring first rounds its own crossings in a separate pass, where the edges
// of the other rings passing through those crossings' pixels are not seen
// (a spike whose crossing a triangle's edge runs past lost a region tens of
// dbu wide under sizing).
// Inputs: the ring as the union reads it; its cluster's `count` rings as
// callbacks (`box_at(m)`, `read(m, path)`), the ring itself at position
// `self`, which is skipped. Work: two one-ring unions (the ring's
// positively and negatively wound parts), then a box test per other ring
// of the cluster and one intersection per ring whose box meets the opposite
// part's; nothing is allocated per ring of the cluster. Only rings that
// cross themselves and share a cluster come here (OpenTestChip: at most
// 0.11 % of a layer's rings).
template <typename BoxAt, typename Read>
bool winds_against_its_cluster(const Path64& ring, uint32_t count, uint32_t self, const BoxAt& box_at,
                               const Read& read) {
    Paths64 wound_positive, wound_negative;
    {
        Clipper2Lib::Clipper64 clipper;
        clipper.AddSubject(Paths64{ring});
        clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::Positive, wound_positive);
    }
    {
        Clipper2Lib::Clipper64 clipper;
        clipper.AddSubject(Paths64{ring});
        clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::Negative, wound_negative);
    }
    // wound one way only: every other ring is read with that same sign
    if (wound_positive.empty() || wound_negative.empty()) return false;
    auto bounds = [](const Paths64& paths) {
        Box all = box_of(paths.front());
        for (const Path64& p : paths) {
            const Box b = box_of(p);
            all = Box{std::min(all.x0, b.x0), std::min(all.y0, b.y0), std::max(all.x1, b.x1),
                      std::max(all.y1, b.y1)};
        }
        return all;
    };
    const Box positive_box = bounds(wound_positive);
    const Box negative_box = bounds(wound_negative);
    auto boxes_meet = [](const Box& a, const Box& b) {
        return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
    };
    Path64 other;
    for (uint32_t m = 0; m < count; ++m) {
        if (m == self) continue;
        const Box& other_box = box_at(m);
        if (!boxes_meet(other_box, positive_box) && !boxes_meet(other_box, negative_box)) continue;
        read(m, other);
        // the part of the ring wound against the other ring's sign
        const bool other_positive = Clipper2Lib::Area(other) > 0;
        const Paths64& against = other_positive ? wound_negative : wound_positive;
        if (!boxes_meet(other_box, other_positive ? negative_box : positive_box)) continue;
        Clipper2Lib::Clipper64 clipper;
        clipper.AddSubject(against);
        clipper.AddClip(Paths64{other});
        Paths64 common;
        clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, common);
        if (Clipper2Lib::Area(common) != 0) return true;
    }
    return false;
}

// A CLUSTER THAT ONE OF ITS RECTANGLES COVERS needs no union: when every
// member is a positive axis-aligned rectangle and one member's box holds the
// boxes of all the others, the union of the members is that member. Each
// member winds +1 on its own box and 0 outside it, so a point winds
// positively exactly where some member covers it, and every member lies in
// the covering one. A member that is not such a rectangle -- one wound the
// other way, or one crossing itself -- could take area away under the
// nonzero rule, so the cluster is left to the union.
//
// It is the cluster a via layer makes: on OpenTestChip each of Via2..Via4
// projects to about 5.4 M squares, a million of them the same square placed
// twice by stacked via cells, and each such pair was its own Clipper2 union.
//
// Input: the cluster's member count and `read(m, path)`, which writes member
// m's ring as the union would read it. Output: the position of the covering
// member, or -1. Two passes over the members' four vertices; `scratch` is
// the only storage.
template <typename Read>
int64_t covering_rectangle(uint32_t count, const Read& read, Path64& scratch) {
    Box all{};
    for (uint32_t m = 0; m < count; ++m) {
        read(m, scratch);
        if (!is_positive_rectangle(scratch)) return -1;
        const Box own = box_of(scratch);
        all = m == 0 ? own
                     : Box{std::min(all.x0, own.x0), std::min(all.y0, own.y0),
                           std::max(all.x1, own.x1), std::max(all.y1, own.y1)};
    }
    for (uint32_t m = 0; m < count; ++m) {
        read(m, scratch);
        const Box own = box_of(scratch);
        if (own.x0 == all.x0 && own.y0 == all.y0 && own.x1 == all.x1 && own.y1 == all.y1) {
            return m;
        }
    }
    return -1;
}

void coalesce_rectangles(std::vector<Box>& boxes);

// A cluster of at least this many rings, every one a positive rectangle, is
// coalesced (coalesce_rectangles) before its union. A smaller one's union is
// cheap already -- on basilisk's Metal1 pin the 1,990 clusters of 17 to 256
// rectangles took 0.3 thread-seconds -- and every coalesced cluster may start
// its rings at another vertex (end_at_lowest_leftmost), so only the clusters
// where the union's cost lies are coalesced. A test changes it
// (set_coalesced_cluster_rings) to reach small scenes, or raises it past every
// cluster to compare the answer with the members' own union.
inline std::atomic<uint32_t> coalesced_cluster_rings{256};

// Clusters of at least this many rings use the existing vertex-budgeted
// queue; smaller clusters share a queue with chunks sized by vertex work.
constexpr uint32_t kSingleClusterRings = 1024;

// The input vertices merge_spans' large unions (the clusters handed out one
// at a time and the giants' last passes) may hold at once; a test changes it
// (set_large_union_vertex_budget) to reach the waits with a small scene.
inline std::atomic<uint64_t> large_union_vertex_budget{uint64_t{4} << 20};

// Every worker may take a large union; the measured vertex cost and budget
// bound concurrent input. Tests may restrict the first workers explicitly.
// The maximum value means the whole team, independent of its size.
inline std::atomic<uint32_t> large_union_threads{std::numeric_limits<uint32_t>::max()};

// THE UNION'S INPUT FOR A RECTANGLE CLUSTER: when every member is a positive
// rectangle, `subject` is set to the coalesced rectangles as counter-clockwise
// paths; otherwise it is left empty and the caller reads the members as they
// are. Input as covering_rectangle (`read(m, path)` writes member m as the
// union reads it; `scratch` is reused). Memory: 32 B per member for the boxes,
// then the coalesced paths. O(count log count).
// The coalesced rectangles alone are `boxes` (left empty when a member is not a positive
// rectangle); `subject` is made from them.
template <typename Read>
void coalesced_rectangles(uint32_t count, const Read& read, Path64& scratch, std::vector<Box>& boxes) {
    boxes.assign(count, Box{});
    for (uint32_t m = 0; m < count; ++m) {
        read(m, scratch);
        if (!is_positive_rectangle(scratch)) {
            boxes.clear();
            return;
        }
        boxes[m] = box_of(scratch);
    }
    coalesce_rectangles(boxes);
}

inline void rectangle_subject(const std::vector<Box>& boxes, Paths64& subject) {
    subject.reserve(boxes.size());
    for (const Box& b : boxes) {
        subject.push_back(Path64{Point64(b.x0, b.y0), Point64(b.x1, b.y0), Point64(b.x1, b.y1), Point64(b.x0, b.y1)});
    }
}

void end_at_lowest_leftmost(geometry::LayerPolygons& part, size_t from);

// Clusters of at least banded_cluster_rings rings are merged in bands
// (merge_rings_in_bands), one band per band_rings rings. Below it the last
// pass over the bands' answers can cost as much as the one union it
// replaces: a cluster that barely shrinks (OpenTestChip's Metal1, 42,837
// rings) gains nothing from the bands and pays the pass again. With the
// strips' size below this one (strip_merge_rings), the bands merge only a
// cluster whose sloped edges leave the strips too few seams. A test lowers
// both (set_band_merge_rings) to reach the bands with a small scene.
inline std::atomic<uint32_t> banded_cluster_rings{131072};
inline std::atomic<uint32_t> band_rings{16384};

// How many clusters were merged in two bands or more, and how many band
// cuts were moved off their even ring count to keep a polygon's rings in one
// band: a test reads them (band_merge_counts).
inline std::atomic<uint64_t> band_merges{0};
inline std::atomic<uint64_t> band_cuts_moved{0};

// ONE GIANT CLUSTER, MERGED IN BANDS. A read whose rows touch across the chip
// is one connected cluster, and one Clipper2 union of it ran on one thread
// while the others idled: on OpenTestChip, Activ's flat projection holds a
// cluster of 503,810 rings (2.0 M vertices), GatPoly two of 251,350, pSD two
// of 148 k / 141 k rings that overlap 19 M box pairs. Here the rings are
// ordered by their boxes' centre x, cut into bands of about band_rings
// rings, each band is unioned on its own thread, and the bands' answers are
// merged once more (merge_cluster, which also joins what touches at a point).
//
// A POLYGON'S RINGS STAY IN ONE BAND. A stream may carry a polygon as its
// hull followed by its holes, each a ring of its own wound against the hull
// (hull_and_hole_rings_from_polygon_set): a ring of negative area as read
// belongs to the ring before it. Such a group is ordered by its first ring's
// centre and never cut: a hole unioned in a band without its hull would wind
// -1 there -- material under the non-zero rule -- and the hull, unioned
// alone, would come back filled. A cut is moved forward to the next group's
// start. A stream of positive rings is cut exactly as before (one group per
// ring).
//
// EXACT: every group winds 0 or +1 everywhere as `add_ring` gives it (a ring
// that crosses itself arrives as its own union, resolve_ring, its pieces
// together in one band; a hole lies inside its hull), so a band's union is
// the set of points some group of the band covers, its answer winds +1
// inside and 0 in its holes; summed over the bands, a point winds positively
// exactly where some group covers it -- the cluster's union, the same as one
// union of the cluster. The band count and the cuts follow from the rings
// alone, so the answer does not depend on the thread count.
//
// Inputs: `count` rings; `ring_at(m, path)` writing ring m as it lies (its
// x range orders it, its sign groups it) and `add_ring(m, subject)`
// appending ring m as the union reads it: one path, or a resolved ring's
// pieces. Both thread-safe. Memory: 9 B per ring while the groups are found,
// then 16 B per group for the order (a group per ring for a stream without
// holes, as the 16 B per ring before groups), each band's rings as Paths64 while it is unioned (at most one band
// per thread at a time), and the bands' answers until the last pass.
//
// The bands are band_answers (across the threads); the last pass is the
// one merge_cluster of their answers, on the calling thread.
template <typename RingAt, typename AddRing>
Paths64 band_answers(uint32_t count, const RingAt& ring_at, const AddRing& add_ring);

template <typename RingAt, typename AddRing>
void merge_rings_in_bands(uint32_t count, const RingAt& ring_at, const AddRing& add_ring,
                          geometry::LayerPolygons& out) {
    merge_cluster(band_answers(count, ring_at, add_ring), out);
}

// THE BANDS OF merge_rings_in_bands WITHOUT ITS LAST PASS: one giant
// cluster's rings cut into bands, each band unioned across the threads, and
// every band's answer paths returned in band order -- what the last pass
// (merge_cluster) unions. Inputs and memory as merge_rings_in_bands; the
// answer holds the bands' paths (16 B per vertex).
template <typename RingAt, typename AddRing>
Paths64 band_answers(uint32_t count, const RingAt& ring_at, const AddRing& add_ring) {
    struct Group {
        int64_t centre;
        uint32_t first, end;  // rings [first, end)
    };
    std::vector<int64_t> centre(count);
    std::vector<uint8_t> starts_group(count, 0);
    MergeFailure failure;
#pragma omp parallel
    {
        Path64 scratch;
#pragma omp for schedule(static)
        for (int64_t m = 0; m < static_cast<int64_t>(count); ++m) {
            // CAUGHT HERE, as in the band loop: an exception leaving an
            // OpenMP region ends the process
            try {
                ring_at(static_cast<uint32_t>(m), scratch);
                int64_t lo = std::numeric_limits<int64_t>::max();
                int64_t hi = std::numeric_limits<int64_t>::min();
                for (const auto& p : scratch) {
                    lo = std::min(lo, p.x);
                    hi = std::max(hi, p.x);
                }
                centre[static_cast<size_t>(m)] = lo / 2 + hi / 2;
                starts_group[static_cast<size_t>(m)] = m == 0 || Clipper2Lib::Area(scratch) >= 0 ? 1 : 0;
            } catch (...) {
                failure.capture(static_cast<uint64_t>(m));
            }
        }
    }
    failure.rethrow();
    std::vector<Group> groups;
    for (uint32_t m = 0; m < count; ++m) {
        if (starts_group[m]) {
            groups.push_back({centre[m], m, m + 1});
        } else {
            groups.back().end = m + 1;
        }
    }
    std::vector<int64_t>().swap(centre);
    std::vector<uint8_t>().swap(starts_group);
    std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        return a.centre < b.centre || (a.centre == b.centre && a.first < b.first);
    });
    const uint32_t per_band = std::max<uint32_t>(band_rings.load(std::memory_order_relaxed), 1);
    const size_t bands = (count + per_band - 1) / per_band;
    // band b holds groups [band_first[b], band_first[b + 1]): it starts at the
    // first group that begins at or after its even share of the rings
    std::vector<size_t> band_first(bands + 1, groups.size());
    {
        size_t b = 0;
        uint64_t done = 0;
        for (size_t g = 0; g < groups.size() && b < bands; ++g) {
            while (b < bands && done >= static_cast<uint64_t>(count) * b / bands) {
                if (done != static_cast<uint64_t>(count) * b / bands) {
                    band_cuts_moved.fetch_add(1, std::memory_order_relaxed);
                }
                band_first[b++] = g;
            }
            done += groups[g].end - groups[g].first;
        }
    }
    if (bands > 1) band_merges.fetch_add(1, std::memory_order_relaxed);
    std::vector<Paths64> band_out(bands);
#pragma omp parallel
    {
        Clipper2Lib::Clipper64 clipper;
        clipper.PreserveCollinear(false);
#pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < static_cast<int64_t>(bands); ++b) {
            try {
                const size_t lo = band_first[static_cast<size_t>(b)];
                const size_t hi = band_first[static_cast<size_t>(b) + 1];
                if (lo == hi) continue;
                Paths64 subject;
                subject.reserve(hi - lo);
                for (size_t g = lo; g < hi; ++g) {
                    for (uint32_t r = groups[g].first; r < groups[g].end; ++r) add_ring(r, subject);
                }
                geometry::snap_rings_for_merge(subject);  // within the band (merge_snap.hpp)
                if (geometry::paths_have_sloped_edges(subject)) {
                    band_out[static_cast<size_t>(b)] = geometry::precise_union_paths(subject);
                    Paths64().swap(subject);
                } else {
                    clipper.AddSubject(subject);
                    Paths64().swap(subject);
                    clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero,
                                    band_out[static_cast<size_t>(b)]);
                    clipper.Clear();
                }
            } catch (...) {
                clipper.Clear();
                failure.capture(static_cast<uint64_t>(b));
            }
        }
    }
    failure.rethrow();
    std::vector<Group>().swap(groups);
    std::vector<size_t>().swap(band_first);
    Paths64 all;
    std::vector<size_t> offsets(bands + 1, 0);
    for (size_t b = 0; b < bands; ++b) offsets[b + 1] = offsets[b] + band_out[b].size();
    all.resize(offsets.back());
#pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < static_cast<int64_t>(bands); ++b) {
        auto& part = band_out[b];
        std::move(part.begin(), part.end(), all.begin() + offsets[b]);
        Paths64().swap(part);
    }
    return all;
}

// Clusters of at least this many rings are merged in strips
// (merge_rings_in_strips) instead of bands or one union; a test lowers it
// (set_strip_merge_rings) to reach the strips with a small scene.
//
// WHY THIS LOW: below it a cluster is one union on one thread, and from
// banded_cluster_rings the bands end in one union of the whole cluster's
// width -- as slow as the union they split. The strips have no such pass.
// Measured (12 threads, the same polygons, xor empty): caravel_180014fb's
// metal1 (GF180, 1.71 M flat rings; two clusters of 131 k rings or more,
// five more of 32 k or more) merged in 41.5 s from 2^21 rings, 15.0 s from
// 2^17 and 7.5 s from 2^15; OpenTestChip's Metal1 (IHP, 1.18 M rings, two
// clusters of 32 k or more) in 1.6 s and 0.9 s.
inline std::atomic<uint32_t> strip_merge_rings{uint32_t{1} << 15};

// A strip merge needs at least this many seams; with fewer (sloped edges
// covering the cluster's width leave no x for a seam) the cluster goes to
// the bands, whose passes run in parallel, rather than to one union of all
// its rings over a strip or two.
constexpr size_t kFewestStripSeams = 4;

// How many clusters were cut in strips: a test reads it (strip_merges_cut)
// to tell the strips from the bands' fallback.
inline std::atomic<uint64_t> strip_merges_cut{0};

// How many clusters the strips could not glue and the bands merged
// instead (the safety net of merge_spans), and their rings in all; the
// Python entry points read both around each merge to warn, and a test
// reads them (strip_merge_fallbacks_count, strip_merge_fallback_rings_count).
// Zero on every input known so far.
inline std::atomic<uint64_t> strip_merge_fallbacks{0};
inline std::atomic<uint64_t> strip_merge_fallback_rings{0};

// FOR TESTS ONLY (set_strip_seam_fault): the glue refuses every cluster,
// so that a test reaches the safety net.
inline std::atomic<bool> strip_seam_fault{false};

// The strips' glue could not close the seams into loops. merge_spans
// catches exactly this and merges the cluster in bands instead; any other
// failure of the strip merge propagates.
struct StripSeamsOpen : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// One edge of a strip's polygon lying on a seam, and which strip it came
// from: `from_left` when the strip lies west of the seam.
struct SeamEdge {
    Point64 from;
    Point64 to;
    bool from_left;
};

void glue_seam(int64_t x, const std::vector<SeamEdge>& on_seam, std::vector<int64_t>& points,
               std::vector<DirectedEdge>& out);

std::vector<int64_t> seam_lines(std::vector<int64_t>& centres, std::vector<std::pair<int64_t, int64_t>>& sloped,
                                size_t wanted, int64_t x_low, int64_t x_high);

// ONE GIANT CLUSTER MERGED IN STRIPS WITH EXACT SEAMS. A power mesh ties a
// layer's rings into one cluster as wide as the chip, and every union of it
// -- the bands' last pass included -- sweeps the whole width at once on one
// thread: basilisk's Metal1 (deep, 36.6 M flat rings) took most of an hour.
// Here space is cut instead of the ring list:
//   1. vertical seam lines between the rings' box centres, each placed
//      where no sloped edge crosses it (seam_lines), so cutting at a seam
//      makes only integer vertices -- no rounding;
//   2. each strip is the union of the rings its x range meets, intersected
//      with the strip (one Clipper2 call per strip, the strips in
//      parallel), then joined where it touches itself at points
//      (join_at_points), as merge_cluster joins its answer; a polygon
//      touching no seam is final;
//   3. the polygons touching a seam are glued (glue_seam): on each seam,
//      the part of a seam edge that the other side also covers is interior
//      and dropped (each side's cover the winding of its own strip's edges
//      on the seam); the
//      remaining edges, split at every vertex on the seam so that a point
//      touch across it is a shared vertex, are walked into loops
//      (walk_edge_loops: material touching at a point is joined) and their
//      straight-through vertices dropped (drop_straight_vertices);
//   4. holes go to their outers (topology_from_rings).
// A cluster left with fewer than kFewestStripSeams seams is merged in bands
// instead (merge_rings_in_bands).
// The answer covers the cluster's union -- the strips partition the plane,
// and each strip's union is the cluster's union there; exactly where edges
// cross at grid points, within a dbu where a sloped edge crosses another
// (each union rounds that crossing inside its own scanbeams) -- with the
// polygons and holes the one union gives; the order of the polygons and
// the vertex each starts at may differ.
// Inputs as merge_rings_in_bands. Memory: 40 B per ring for the boxes and
// strip lists (a ring is listed in every strip its box spans), each strip's
// rings as Paths64 while it is cut, and the seam-touching polygons' edges
// (32 B each) while they are glued.
template <typename RingAt, typename AddRing>
void merge_rings_in_strips(uint32_t count, const RingAt& ring_at, const AddRing& add_ring,
                           geometry::LayerPolygons& out) {
    struct Span {
        int64_t x0, x1, y0, y1;
    };
    std::vector<Span> spans(count);
    std::vector<int64_t> centres(count);
    const int threads = std::max(1, omp_get_max_threads());
    std::vector<std::vector<std::pair<int64_t, int64_t>>> sloped_of(static_cast<size_t>(threads));
    MergeFailure failure;
#pragma omp parallel
    {
        Path64 scratch;
        auto& sloped = sloped_of[static_cast<size_t>(omp_get_thread_num())];
#pragma omp for schedule(static)
        for (int64_t m = 0; m < static_cast<int64_t>(count); ++m) {
            try {
                ring_at(static_cast<uint32_t>(m), scratch);
                Span s{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min(),
                       std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()};
                for (size_t k = 0; k < scratch.size(); ++k) {
                    const Point64& a = scratch[k];
                    const Point64& b = scratch[(k + 1) % scratch.size()];
                    s = Span{std::min(s.x0, a.x), std::max(s.x1, a.x), std::min(s.y0, a.y), std::max(s.y1, a.y)};
                    // a resolved ring's pieces round its crossings by a dbu
                    if (a.x != b.x && a.y != b.y) sloped.emplace_back(std::min(a.x, b.x) - 1, std::max(a.x, b.x) + 1);
                }
                spans[static_cast<size_t>(m)] = s;
                centres[static_cast<size_t>(m)] = s.x0 / 2 + s.x1 / 2;
            } catch (...) {
                failure.capture(static_cast<uint64_t>(m));
            }
        }
    }
    failure.rethrow();
    int64_t x_low = std::numeric_limits<int64_t>::max(), x_high = std::numeric_limits<int64_t>::min();
    int64_t y_low = std::numeric_limits<int64_t>::max(), y_high = std::numeric_limits<int64_t>::min();
    for (const Span& s : spans) {
        x_low = std::min(x_low, s.x0);
        x_high = std::max(x_high, s.x1);
        y_low = std::min(y_low, s.y0);
        y_high = std::max(y_high, s.y1);
    }
    std::vector<std::pair<int64_t, int64_t>> sloped;
    for (auto& part : sloped_of) {
        sloped.insert(sloped.end(), part.begin(), part.end());
        std::vector<std::pair<int64_t, int64_t>>().swap(part);
    }
    // About 32 k rings per strip and at least four strips per thread: the
    // ring count alone decides, so the answer does not depend on threads.
    const size_t wanted = std::clamp<size_t>(count / 32768, 64, 4096);
    const std::vector<int64_t> seams = seam_lines(centres, sloped, wanted, x_low, x_high);
    std::vector<int64_t>().swap(centres);
    std::vector<std::pair<int64_t, int64_t>>().swap(sloped);
    if (seams.size() < kFewestStripSeams) {
        // TOO FEW SEAMS SURVIVE the sloped edges: a strip would hold most of
        // the cluster, a union as wide as the bands' last pass, and on one
        // thread from the start
        std::vector<Span>().swap(spans);
        merge_rings_in_bands(count, ring_at, add_ring, out);
        return;
    }
    strip_merges_cut.fetch_add(1, std::memory_order_relaxed);
    const size_t strips = seams.size() + 1;
    // strip s spans [left(s), right(s)]; the outer two reach the cluster's box
    auto left = [&](size_t s) { return s == 0 ? x_low : seams[s - 1]; };
    auto right = [&](size_t s) { return s + 1 == strips ? x_high : seams[s]; };
    // the strips each ring's box meets, as compressed lists (a box ending ON
    // a seam meets the strips on both sides)
    std::vector<uint64_t> list_start(strips + 1, 0);
    auto first_strip = [&](const Span& s) {
        return static_cast<size_t>(std::lower_bound(seams.begin(), seams.end(), s.x0) - seams.begin());
    };
    auto last_strip = [&](const Span& s) {
        return static_cast<size_t>(std::upper_bound(seams.begin(), seams.end(), s.x1) - seams.begin());
    };
    for (const Span& s : spans) {
        for (size_t k = first_strip(s); k <= std::min(last_strip(s), strips - 1); ++k) ++list_start[k + 1];
    }
    for (size_t k = 0; k < strips; ++k) list_start[k + 1] += list_start[k];
    std::vector<uint32_t> listed(list_start[strips]);
    {
        std::vector<uint64_t> cursor(list_start.begin(), list_start.end() - 1);
        for (uint32_t m = 0; m < count; ++m) {
            for (size_t k = first_strip(spans[m]); k <= std::min(last_strip(spans[m]), strips - 1); ++k) {
                listed[cursor[k]++] = m;
            }
        }
    }
    std::vector<Span>().swap(spans);
    // 2. every strip cut in parallel: final polygons, and those on a seam
    std::vector<Paths64> final_of(strips), seamed_of(strips);
#pragma omp parallel
    {
        Clipper2Lib::Clipper64 clipper;
        clipper.PreserveCollinear(false);
#pragma omp for schedule(dynamic, 1)
        for (int64_t k = 0; k < static_cast<int64_t>(strips); ++k) {
            try {
                const auto s = static_cast<size_t>(k);
                Paths64 subject;
                subject.reserve(list_start[s + 1] - list_start[s]);
                for (uint64_t at = list_start[s]; at < list_start[s + 1]; ++at) add_ring(listed[at], subject);
                geometry::snap_rings_for_merge(subject);  // within the strip (merge_snap.hpp)
                const int64_t x0 = left(s), x1 = right(s);
                Paths64 clip{Path64{Point64(x0, y_low - 1), Point64(x1, y_low - 1), Point64(x1, y_high + 1),
                                    Point64(x0, y_high + 1)}};
                Paths64 cut;
                if (geometry::paths_have_sloped_edges(subject)) {
                    cut = geometry::precise_boolean_paths(subject, clip, Clipper2Lib::ClipType::Intersection);
                    Paths64().swap(subject);
                } else {
                    clipper.AddSubject(subject);
                    Paths64().swap(subject);
                    clipper.AddClip(clip);
                    clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, cut);
                    clipper.Clear();
                }
                untrace_doubled_runs(cut);
                cut = join_at_points(std::move(cut));
                for (auto& path : cut) {
                    const Box b = box_of(path);
                    const bool on_seam = (s > 0 && b.x0 <= x0) || (s + 1 < strips && b.x1 >= x1);
                    (on_seam ? seamed_of[s] : final_of[s]).push_back(std::move(path));
                }
            } catch (...) {
                clipper.Clear();
                failure.capture(static_cast<uint64_t>(k));
            }
        }
    }
    failure.rethrow();
    std::vector<uint32_t>().swap(listed);
    // 3. the glue: every edge of a seam polygon; the edges lying ON a seam
    // are kept per seam, with the side of the seam their strip lies on
    std::vector<DirectedEdge> edges;
    std::vector<std::vector<SeamEdge>> on_seam(seams.size());
    std::vector<std::vector<int64_t>> seam_points(seams.size());
    auto seam_index = [&](int64_t x) -> int64_t {
        const auto at = std::lower_bound(seams.begin(), seams.end(), x);
        return at != seams.end() && *at == x ? at - seams.begin() : -1;
    };
    for (size_t s = 0; s < strips; ++s) {
        for (const Path64& p : seamed_of[s]) {
            for (size_t k = 0; k < p.size(); ++k) {
                const Point64& a = p[k];
                const Point64& b = p[(k + 1) % p.size()];
                const int64_t at = seam_index(a.x);
                if (at >= 0) seam_points[static_cast<size_t>(at)].push_back(a.y);
                if (a == b) continue;
                if (a.x == b.x && at >= 0) {
                    // seam j is strip j's right side and strip j + 1's left
                    on_seam[static_cast<size_t>(at)].push_back({a, b, static_cast<size_t>(at) == s});
                } else {
                    edges.push_back({a, b});
                }
            }
        }
        Paths64().swap(seamed_of[s]);
    }
    if (strip_seam_fault.load(std::memory_order_relaxed)) {
        throw StripSeamsOpen("bridge: the strip merge's seams left an open boundary (a test's fault)");
    }
    // A seam depends only on its two neighbours. Keep its edges in a slot,
    // then append slots in seam order so the boundary walk is unchanged.
    std::vector<std::vector<DirectedEdge>> seam_edges(seams.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t j = 0; j < static_cast<int64_t>(seams.size()); ++j) {
        try {
            glue_seam(seams[j], on_seam[j], seam_points[j], seam_edges[j]);
            std::vector<SeamEdge>().swap(on_seam[j]);
            std::vector<int64_t>().swap(seam_points[j]);
        } catch (...) {
            failure.capture(static_cast<uint64_t>(j));
        }
    }
    failure.rethrow();
    std::vector<size_t> edge_start(seams.size() + 1, edges.size());
    for (size_t j = 0; j < seams.size(); ++j) edge_start[j + 1] = edge_start[j] + seam_edges[j].size();
    edges.resize(edge_start.back());
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < static_cast<int64_t>(seams.size()); ++j) {
        std::copy(seam_edges[j].begin(), seam_edges[j].end(), edges.begin() + edge_start[j]);
        std::vector<DirectedEdge>().swap(seam_edges[j]);
    }
    // a non-seam edge ending on a seam keeps that vertex, so seam segments
    // and the edges meeting them share their endpoints
    Paths64 glued;
    if (!walk_edge_loops(edges, glued)) {
        throw StripSeamsOpen("bridge: the strip merge's seams left an open boundary");
    }
    std::vector<DirectedEdge>().swap(edges);
    for (auto& loop : glued) drop_straight_vertices(loop);
    // 4. one set, holes to their outers
    Paths64 all;
    size_t total = glued.size();
    for (const auto& part : final_of) total += part.size();
    all.reserve(total);
    for (auto& part : final_of) {
        for (auto& p : part) all.push_back(std::move(p));
        Paths64().swap(part);
    }
    for (auto& p : glued) {
        if (!p.empty()) all.push_back(std::move(p));
    }
    Paths64().swap(glued);
    topology_from_rings(std::move(all), out);
}

// THE MERGE OF A RING STREAM READ WHERE IT LIES. Steps, and what each holds:
//   1. where each ring starts (8 B per ring), its box (32 B) and -- only for
//      a stream whose winding is not settled -- which way to read it (1 B);
//   2. the clusters of touching boxes (cluster_boxes; 8 B per ring), in
//      order of first appearance, as one member list (4 B per ring); every
//      ring of a cluster of two or more that crosses itself
//      (ring_crosses_itself; 1 B per ring while they are found) resolved by
//      itself (resolve_ring), its pieces held until the merge ends -- the
//      only rings copied, and a foundry's rules allow none (a keyhole only
//      touches itself and is not one);
//   3. a cluster of strip_merge_rings rings or more merged in strips
//      (merge_rings_in_strips; should its glue leave a seam open, that
//      cluster alone in bands, counted in strip_merge_fallbacks), or of
//      banded_cluster_rings rings or more in bands, each across the threads
//      (band_answers), its last pass left to the cluster loop, one after
//      another; then every other cluster in parallel, the large unions (the
//      last passes, clusters of kSingleClusterRings or more) on
//      large_union_threads threads under a vertex budget (LargeUnionQueue,
//      8 B per large item): a lone positive rectangle is its own merge and
//      keeps NO intermediate copy; anything else is unioned (merge_cluster)
//      onto its worker's answer buffer with a reusable sweep, its range recorded
//      (12 B per cluster) -- a cluster of rectangles coalesced first
//      (rectangle_subject, 32 B per member while it runs); only a giant
//      keeps a part of its own;
//   4. the answer assembled in cluster order, in parallel, each rectangle
//      formed straight into its final path.
// The rings are never held as Paths64 beside the stream: a path exists only
// inside a cluster's union or as the answer.
template <typename Coord>
geometry::LayerPolygons merge_spans(const RingSpans<Coord>& rings, uint32_t layer_key) {
    const size_t n = rings.ring_count;
    if (n >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 rings in one merge");
    }
    // 1. Starts, checked: the caller's sizes must tile its vertex columns
    // exactly, or a ring would be read past them.
    std::vector<uint64_t> first(n);
    uint64_t at = 0;
    for (size_t r = 0; r < n; ++r) {
        if (rings.sizes[r] < 0) {
            throw std::invalid_argument("bridge: a ring size is negative");
        }
        first[r] = at;
        if (__builtin_add_overflow(at, static_cast<uint64_t>(rings.sizes[r]), &at)) {
            throw std::invalid_argument("bridge: ring sizes overflow");
        }
    }
    if (at != rings.vertex_count) {
        throw std::invalid_argument("bridge: ring sizes add up to " + std::to_string(at) +
                                    " vertices, the columns hold " +
                                    std::to_string(rings.vertex_count));
    }
    std::vector<Box> boxes(n);
    std::vector<uint8_t> forward(rings.clockwise ? 0 : n, 0);
    const auto ring_count = static_cast<int64_t>(n);
    // The range test covers EVERY ring before any area is taken: Clipper2's
    // Area forms coordinate differences in int64, which overflow for a
    // coordinate past the range, so no ring's area may run until all are in.
    bool in_range = true;
#pragma omp parallel for schedule(static) reduction(&& : in_range) if (ring_count > 2048)
    for (int64_t r = 0; r < ring_count; ++r) {
        in_range = span_box(rings, first[r], rings.sizes[r], boxes[r]) && in_range;
    }
    if (!in_range) {
        throw std::overflow_error(
            "bridge: a ring coordinate is beyond +-2^60, the geometry core's range");
    }
    // NOT SETTLED (a flat layer's stored rows): the reversed ring must come
    // out positive, as polygon_set_from_rings makes it.
    if (!rings.clockwise) {
        MergeFailure failure;
#pragma omp parallel if (ring_count > 2048)
        {
            Path64 scratch;
#pragma omp for schedule(static)
            for (int64_t r = 0; r < ring_count; ++r) {
                try {
                    span_path(rings, first[r], rings.sizes[r], false, scratch);
                    forward[r] = Clipper2Lib::Area(scratch) < 0 ? 1 : 0;
                } catch (...) {
                    failure.capture(static_cast<uint64_t>(r));
                }
            }
        }
        failure.rethrow();
    }
    auto is_forward = [&](uint32_t ring) { return !rings.clockwise && forward[ring] != 0; };
    // 2. Clusters, numbered by their first ring, so the answer's order is the
    // operands' merge's and the same at every thread count.
    std::vector<int32_t> cluster = cluster_boxes(n, [&](size_t k) -> const Box& { return boxes[k]; });
    size_t cluster_count = 0;
    {
        std::vector<int32_t> id_of_root(n, -1);
        for (size_t k = 0; k < n; ++k) {
            int32_t& id = id_of_root[static_cast<size_t>(cluster[k])];
            if (id < 0) id = static_cast<int32_t>(cluster_count++);
            cluster[k] = id;
        }
    }
    std::vector<uint32_t> member_start(cluster_count + 1, 0);
    for (size_t k = 0; k < n; ++k) ++member_start[static_cast<size_t>(cluster[k]) + 1];
    for (size_t c = 0; c < cluster_count; ++c) member_start[c + 1] += member_start[c];
    std::vector<uint32_t> members(n);
    {
        std::vector<uint32_t> cursor(member_start.begin(), member_start.end() - 1);
        for (size_t k = 0; k < n; ++k) members[cursor[static_cast<size_t>(cluster[k])]++] = static_cast<uint32_t>(k);
    }
    // RESOLVED BY ITSELF FIRST WHERE IT MUST BE, so the union fills what each
    // ring covers: a ring that crosses itself (ring_crosses_itself) AND
    // winds against another ring of its cluster over a common area
    // (winds_against_its_cluster) is replaced by the pieces of its own union
    // (the only copies held; every other ring stays in the stream), keyed by
    // ring in ascending order. Any other ring stays as it stands, so its
    // crossings are rounded in the one union with everything near them. Only
    // a ring that shares its cluster with another is tested: a lone ring's
    // cluster union IS its own union. The ring boxes (32 B per ring) are
    // kept until this step ends, for the other rings' box tests.
    std::vector<uint8_t> crosses_itself(n, 0);
    {
        MergeFailure failure;
#pragma omp parallel if (ring_count > 2048)
        {
            Path64 scratch;
            SelfCrossingScratch crossing_scratch;
#pragma omp for schedule(dynamic, 1024)
            for (int64_t r = 0; r < ring_count; ++r) {
                const auto c = static_cast<size_t>(cluster[static_cast<size_t>(r)]);
                if (member_start[c + 1] - member_start[c] < 2) continue;
                try {
                    span_path(rings, first[r], rings.sizes[r], false, scratch);
                    crosses_itself[r] = ring_crosses_itself(scratch, crossing_scratch) ? 1 : 0;
                } catch (...) {
                    failure.capture(static_cast<uint64_t>(r));
                }
            }
        }
        failure.rethrow();
    }
    std::vector<uint32_t> resolved_ring;
    for (size_t r = 0; r < n; ++r) {
        if (crosses_itself[r]) resolved_ring.push_back(static_cast<uint32_t>(r));
    }
    std::vector<uint8_t>().swap(crosses_itself);
    std::vector<Paths64> resolved_pieces(resolved_ring.size());
    std::vector<uint8_t> must_resolve(resolved_ring.size(), 0);
    {
        const auto resolved_count = static_cast<int64_t>(resolved_ring.size());
        MergeFailure failure;
#pragma omp parallel if (resolved_count > 64)
        {
            Path64 scratch;
#pragma omp for schedule(dynamic, 16)
            for (int64_t k = 0; k < resolved_count; ++k) {
                try {
                    const uint32_t ring = resolved_ring[static_cast<size_t>(k)];
                    span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), scratch);
                    // the cluster's rings, read as the union reads them; the
                    // members are listed in ring order, so the ring's own
                    // place among them is found by bisection and skipped
                    const auto c = static_cast<size_t>(cluster[ring]);
                    const uint32_t* member = members.data() + member_start[c];
                    const uint32_t count = member_start[c + 1] - member_start[c];
                    const auto self = static_cast<uint32_t>(
                        std::lower_bound(member, member + count, ring) - member);
                    const bool against = winds_against_its_cluster(
                        scratch, count, self, [&](uint32_t m) -> const Box& { return boxes[member[m]]; },
                        [&](uint32_t m, Path64& path) {
                            span_path(rings, first[member[m]], rings.sizes[member[m]], is_forward(member[m]), path);
                        });
                    if (against) {
                        resolve_ring(scratch, resolved_pieces[static_cast<size_t>(k)]);
                        must_resolve[static_cast<size_t>(k)] = 1;
                    }
                } catch (...) {
                    failure.capture(static_cast<uint64_t>(k));
                }
            }
        }
        failure.rethrow();
    }
    {
        // only the rings resolved by themselves stay listed, still ascending
        size_t kept = 0;
        for (size_t k = 0; k < resolved_ring.size(); ++k) {
            if (!must_resolve[k]) continue;
            // never moved onto itself: a vector moved onto itself is left empty
            if (kept != k) {
                resolved_ring[kept] = resolved_ring[k];
                resolved_pieces[kept] = std::move(resolved_pieces[k]);
            }
            ++kept;
        }
        resolved_ring.resize(kept);
        resolved_pieces.resize(kept);
    }
    std::vector<uint8_t>().swap(must_resolve);
    std::vector<Box>().swap(boxes);
    // One ring as a union reads it, appended to `subject`: its path, its
    // resolved pieces, or, for a large ring that revisits a vertex, its loops
    // (split_ring_at_revisited_vertices: the union never sees its cuts).
    auto add_ring = [&](uint32_t ring, Paths64& subject) {
        if (!resolved_ring.empty()) {
            const auto at = std::lower_bound(resolved_ring.begin(), resolved_ring.end(), ring);
            if (at != resolved_ring.end() && *at == ring) {
                const Paths64& pieces = resolved_pieces[static_cast<size_t>(at - resolved_ring.begin())];
                subject.insert(subject.end(), pieces.begin(), pieces.end());
                return;
            }
        }
        subject.emplace_back();
        span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), subject.back());
        if (subject.back().size() >= kSplitRingVertices) {
            Path64 whole = std::move(subject.back());
            subject.pop_back();
            if (!split_ring_at_revisited_vertices(whole, subject)) subject.push_back(std::move(whole));
        }
    };
    std::vector<int32_t>().swap(cluster);

    // 3. Clusters in parallel, biggest first (the same schedule as the
    // operands' merge); a part only where a union ran.
    std::vector<uint32_t> order(cluster_count);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return member_start[a + 1] - member_start[a] > member_start[b + 1] - member_start[b];
    });
    std::vector<std::unique_ptr<geometry::LayerPolygons>> parts(cluster_count);
    MergeFailure failure;
    const auto clusters = static_cast<int64_t>(cluster_count);
    // The giant clusters first (the biggest lead `order`): one of millions of
    // rings in strips, here; a smaller giant's bands here, across the
    // threads, and its LAST PASS -- one union of the bands' answers, on one
    // thread -- deferred to the loop below, so that it runs beside the other
    // clusters instead of before them with the other threads idle (greyhound's
    // Metal1: a last pass of 276,158 paths as long as all 2 M other clusters
    // together). The loop skips every cluster answered here.
    std::vector<std::pair<uint32_t, Paths64>> last_passes;
    std::vector<uint8_t> giant(cluster_count, 0);
    for (int64_t t = 0; t < clusters; ++t) {
        const uint32_t c = order[t];
        const uint32_t begin = member_start[c], end = member_start[c + 1];
        const uint32_t strips_from = strip_merge_rings.load(std::memory_order_relaxed);
        const uint32_t bands_from = banded_cluster_rings.load(std::memory_order_relaxed);
        if (end - begin < std::min(bands_from, strips_from)) break;
        giant[c] = 1;
        try {
            parts[c] = std::make_unique<geometry::LayerPolygons>();
            auto ring_at = [&](uint32_t m, Path64& path) {
                const uint32_t ring = members[begin + m];
                span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), path);
            };
            auto add_member = [&](uint32_t m, Paths64& subject) { add_ring(members[begin + m], subject); };
            // A cluster of millions of rings is cut in space (strips), a smaller
            // giant in ring order (bands): the bands' last pass is one union of
            // the whole cluster's width.
            if (end - begin >= strips_from) {
                try {
                    // A blocked seam's bands are joined here at once, not
                    // queued: held until every giant was prepared, their
                    // answers would add up unbounded.
                    merge_rings_in_strips(end - begin, ring_at, add_member, *parts[c]);
                } catch (const StripSeamsOpen&) {
                    // THE SAFETY NET: no input known leaves a seam open, but a
                    // deck run must not end on one -- that cluster is merged in
                    // bands instead, and counted (with its rings) so that the
                    // run warns and a test sees it. The glue throws before it
                    // writes to the part.
                    strip_merge_fallbacks.fetch_add(1, std::memory_order_relaxed);
                    strip_merge_fallback_rings.fetch_add(end - begin, std::memory_order_relaxed);
                    parts[c] = std::make_unique<geometry::LayerPolygons>();
                    merge_rings_in_bands(end - begin, ring_at, add_member, *parts[c]);
                }
            } else {
                last_passes.emplace_back(c, band_answers(end - begin, ring_at, add_member));
            }
        } catch (...) {
            failure.capture(c);
        }
    }
    // THE LARGEST CLUSTERS ARE HANDED OUT ONE AT A TIME under the vertex
    // budget. Smaller clusters use guided chunks of remaining vertex work.
    // The schedule changes only which worker answers each cluster.
    int64_t singly_end = 0;
    while (singly_end < clusters &&
           member_start[order[singly_end] + 1] - member_start[order[singly_end]] >= kSingleClusterRings) {
        ++singly_end;
    }
    // ONE ANSWER BUFFER PER THREAD for every cluster below the giants: a
    // cluster's union is appended to the buffer of the thread that ran it and
    // its range recorded (12 B per cluster), where a part of its own cost a
    // LayerPolygons and three vectors per cluster -- about 330 B each for
    // greyhound Metal1's 1,961,575 unions, all held until step 4. The paths
    // are the same; step 4 moves them in cluster order.
    struct Placed {
        int32_t thread = -1;  // -1: no union ran here (a giant's part, or its own merge)
        uint32_t first = 0, count = 0;
    };
    std::vector<Placed> placed(cluster_count);
    std::vector<geometry::LayerPolygons> answers_of(static_cast<size_t>(std::max(1, omp_get_max_threads())));
    // One cluster's union, appended to `mine` (thread `thread`'s buffer), or
    // none: a lone positive rectangle, or a cluster one of its rings covers,
    // is its own merge.
    auto merge_one = [&](int64_t t, Path64& scratch, geometry::LayerPolygons& mine,
                         int32_t thread, Clipper2Lib::Clipper64& clipper) {
        const uint32_t c = order[t];
        const uint32_t begin = member_start[c], end = member_start[c + 1];
        if (giant[c]) return;  // banded or stripped above
        if (end - begin == 1) {
            const uint32_t ring = members[begin];
            span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), scratch);
            if (is_positive_rectangle(scratch)) return;  // its own merge
        } else {
            const int64_t cover = covering_rectangle(end - begin, [&](uint32_t m, Path64& path) {
                const uint32_t ring = members[begin + m];
                span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), path);
            }, scratch);
            if (cover >= 0) {
                // the covering ring answers for the cluster: step 4
                // writes a cluster with no part as its first member
                std::swap(members[begin], members[begin + static_cast<uint32_t>(cover)]);
                return;
            }
        }
        Paths64 subject;
        if (end - begin >= coalesced_cluster_rings.load(std::memory_order_relaxed)) {
            std::vector<Box> rectangles;
            coalesced_rectangles(end - begin, [&](uint32_t m, Path64& path) {
                const uint32_t ring = members[begin + m];
                span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), path);
            }, scratch, rectangles);
            // THE MANHATTAN UNION (where the nets' lane is open, or DAVINCI_GPU_ROUTE names
            // "union"; bridge/manhattan_union.hpp): where the coalesced cluster's union is
            // canonical, the device's answer is the one the union below would give, already
            // turned to end at the lowest-leftmost vertex
            static_assert(sizeof(Box) == 4 * sizeof(int64_t), "a box is four int64");
            const size_t from = mine.paths.size();
            if (!rectangles.empty() && checks::lane::merge_work_taken(checks::lane::MergeWork::Union) &&
                manhattan_union(reinterpret_cast<const int64_t*>(rectangles.data()), rectangles.size(), mine)) {
                if (mine.paths.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                    throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
                }
                placed[c] = {thread, static_cast<uint32_t>(from), static_cast<uint32_t>(mine.paths.size() - from)};
                return;
            }
            rectangle_subject(rectangles, subject);
        }
        const bool coalesced = !subject.empty();
        if (!coalesced) {
            subject.reserve(end - begin);
            for (uint32_t m = begin; m < end; ++m) add_ring(members[m], subject);
        }
        const size_t from = mine.paths.size();
        try {
            merge_cluster(std::move(subject), mine, clipper);
            if (mine.paths.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
            }
            if (coalesced) end_at_lowest_leftmost(mine, from);
            placed[c] = {thread, static_cast<uint32_t>(from), static_cast<uint32_t>(mine.paths.size() - from)};
        } catch (...) {
            // A failed append may have grown only some of the three arrays.
            // Restore the worker buffer before it takes another cluster.
            mine.paths.resize(from);
            mine.parent_idx.resize(from);
            mine.owner_idx.resize(from);
            throw;
        }
    };
    // The large items -- each giant's last pass, then the clusters handed out
    // singly -- on the first large_union_threads threads only, under the
    // vertex budget (LargeUnionQueue); a thread that finds no room takes
    // a share of the small clusters meanwhile, and waits only when none is
    // left. The other threads merge small clusters and stop when none is left.
    const auto deferred = static_cast<int64_t>(last_passes.size());
    std::vector<uint64_t> large_cost(static_cast<size_t>(deferred + singly_end), 0);
    for (int64_t d = 0; d < deferred; ++d) {
        for (const Path64& path : last_passes[static_cast<size_t>(d)].second) {
            large_cost[static_cast<size_t>(d)] += path.size();
        }
    }
    for (int64_t t = 0; t < singly_end; ++t) {
        const uint32_t c = order[t];
        if (giant[c]) continue;  // stripped above: nothing left to run
        uint64_t vertices = 0;
        for (uint32_t m = member_start[c]; m < member_start[c + 1]; ++m) {
            vertices += static_cast<uint64_t>(rings.sizes[members[m]]);  // checked non-negative in step 1
        }
        large_cost[static_cast<size_t>(deferred + t)] = vertices;
    }
    LargeUnionQueue large(std::move(large_cost), large_union_vertex_budget.load(std::memory_order_relaxed));
    // Prefix work gives every worker a share of vertices, even when a few
    // mid clusters precede millions of tiny ones. Empty rings still cost a
    // dispatch. No thread-count-dependent geometry partition is introduced.
    std::vector<uint64_t> small_work(static_cast<size_t>(clusters) + 1, 0);
    for (int64_t t = singly_end; t < clusters; ++t) {
        const uint32_t c = order[t];
        uint64_t vertices = 0;
        for (uint32_t m = member_start[c]; m < member_start[c + 1]; ++m) {
            vertices += static_cast<uint64_t>(rings.sizes[members[m]]);
        }
        small_work[t + 1] = small_work[t] + std::max<uint64_t>(1, vertices);
    }
    std::atomic<int64_t> next_small{singly_end};
    const uint32_t large_threads = std::max<uint32_t>(large_union_threads.load(std::memory_order_relaxed), 1);
    // A team for a layer of 2,048 rings or fewer costs more than it saves.
#pragma omp parallel if (clusters > 1 && ring_count > 2048)
    {
        Path64 scratch;
        // Kept across the small clusters only (their capacity stays small);
        // a large union runs on an engine of its own, freed after it.
        Clipper2Lib::Clipper64 clipper;
        const int32_t thread = omp_get_thread_num();
        geometry::LayerPolygons& mine = answers_of[static_cast<size_t>(thread)];
        // thread 0 always exists, so some thread takes the large unions
        const bool takes_large = static_cast<uint32_t>(thread) < large_threads;
        for (;;) {
            bool large_left = false;
            const int64_t item = takes_large ? large.take(large_left) : -1;
            if (item >= 0) {
                try {
                    Clipper2Lib::Clipper64 own;
                    if (item < deferred) {
                        auto& [c, answers] = last_passes[static_cast<size_t>(item)];
                        merge_cluster(std::move(answers), *parts[c], own);
                    } else {
                        merge_one(item - deferred, scratch, mine, thread, own);
                    }
                } catch (...) {
                    failure.capture(item < deferred ? last_passes[item].first : order[item - deferred]);
                }
                large.finish(item);
                continue;
            }
            // Guided chunks use the remaining work and the actual team.
            // A fixed 64 gave a layer of 96 mid clusters to just two workers;
            // a chunk of a whole team share left the team idle behind the
            // last few chunks (vertices only estimate a union's cost: on
            // greyhound's Activ the merge took 1.4x longer). So a chunk is an
            // eighth of a worker's share of what remains.
            constexpr uint64_t kChunksPerShare = 8;
            int64_t first_small = next_small.load(std::memory_order_relaxed), end_small;
            do {
                const uint64_t target = small_work[first_small] +
                    (small_work.back() - small_work[first_small]) /
                        (kChunksPerShare * static_cast<uint64_t>(omp_get_num_threads()));
                end_small = std::upper_bound(small_work.begin() + first_small, small_work.end(), target) -
                            small_work.begin() - 1;
                end_small = std::min(clusters, std::max(first_small + 1, end_small));
            } while (!next_small.compare_exchange_weak(first_small, end_small, std::memory_order_relaxed));
            if (first_small < clusters) {
                for (int64_t t = first_small; t < end_small; ++t) {
                    try {
                        merge_one(t, scratch, mine, thread, clipper);
                    } catch (...) {
                        clipper.Clear();
                        failure.capture(order[t]);
                    }
                }
                continue;
            }
            if (!large_left) break;  // never set on a thread that takes no large union
            large.wait_for_room();
        }
    }
    failure.rethrow();
    std::vector<uint32_t>().swap(order);
    std::vector<uint64_t>().swap(small_work);
    std::vector<uint8_t>().swap(giant);
    // THE CLUSTER LOOP'S FREED PAGES GO BACK BEFORE THE ANSWER IS MADE: its
    // unions leave the threads' arenas holding free fragments, and the
    // answer's arrays below are each one block the size of the answer, which
    // those fragments cannot hold -- so they came from new pages while the
    // fragments stayed resident (greyhound's Metal1 at 16 threads: the same
    // heap in use as before the threaded schedule, 100-150 MiB more of it
    // free, the merge's peak). Only for a large merge: the trim walks every
    // arena of the process, whatever this merge took.
    if (rings.vertex_count >= kTrimFreedPagesVertices) malloc_trim(0);

    // 4. The answer in cluster order: positions first, then every cluster
    // writes its own range -- a giant from its part, any other union from
    // its thread's buffer, a cluster with neither as its first member.
    geometry::LayerPolygons out;
    out.layer_key = layer_key;
    std::vector<uint64_t> out_start(cluster_count + 1, 0);
    for (size_t c = 0; c < cluster_count; ++c) {
        const uint64_t count = parts[c] ? parts[c]->paths.size() : placed[c].thread >= 0 ? placed[c].count : 1u;
        out_start[c + 1] = out_start[c] + count;
    }
    const uint64_t total = out_start[cluster_count];
    if (total >= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 paths in one merged answer");
    }
    out.paths.resize(total);
    out.parent_idx.resize(total);
    out.owner_idx.resize(total);
    // The buffers' clusters, buffer by buffer (4 B per union), so each
    // buffer is released as soon as its paths have moved: the answer's
    // arrays are made while the buffers still hold every path, and the
    // buffers' own arrays (24 B per path and two indices, with the slack
    // of their growth) would otherwise stay to the end -- the merge's peak
    // once the large unions are bounded.
    const size_t buffers = answers_of.size();
    std::vector<uint32_t> buffer_start(buffers + 1, 0);
    for (size_t c = 0; c < cluster_count; ++c) {
        if (placed[c].thread >= 0) ++buffer_start[static_cast<size_t>(placed[c].thread) + 1];
    }
    for (size_t b = 0; b < buffers; ++b) buffer_start[b + 1] += buffer_start[b];
    std::vector<uint32_t> buffer_clusters(buffer_start[buffers]);
    {
        std::vector<uint32_t> cursor(buffer_start.begin(), buffer_start.end() - 1);
        for (size_t c = 0; c < cluster_count; ++c) {
            if (placed[c].thread >= 0) {
                buffer_clusters[cursor[static_cast<size_t>(placed[c].thread)]++] = static_cast<uint32_t>(c);
            }
        }
    }
#pragma omp parallel for schedule(dynamic, 1) if (ring_count > 2048)
    for (int64_t b = 0; b < static_cast<int64_t>(buffers); ++b) {
        geometry::LayerPolygons& buffer = answers_of[static_cast<size_t>(b)];
        for (uint32_t i = buffer_start[b]; i < buffer_start[b + 1]; ++i) {
            const uint32_t c = buffer_clusters[i];
            const auto base = static_cast<int32_t>(out_start[c]);
            // the buffer's indices are its own: shifted by where the
            // cluster's range starts there and where it lands here
            const auto from = static_cast<int32_t>(placed[c].first);
            for (uint32_t k = 0; k < placed[c].count; ++k) {
                const size_t at = static_cast<size_t>(from) + k;
                out.paths[base + k] = std::move(buffer.paths[at]);
                out.parent_idx[base + k] = buffer.parent_idx[at] < 0 ? -1 : buffer.parent_idx[at] - from + base;
                out.owner_idx[base + k] = buffer.owner_idx[at] < 0 ? -1 : buffer.owner_idx[at] - from + base;
            }
        }
        buffer = geometry::LayerPolygons();  // its arrays released here, not at the end
    }
    std::vector<uint32_t>().swap(buffer_clusters);
#pragma omp parallel for schedule(dynamic, 256) if (ring_count > 2048)
    for (int64_t c = 0; c < clusters; ++c) {
        const auto base = static_cast<int32_t>(out_start[c]);
        if (placed[c].thread >= 0) continue;  // moved from its buffer above
        if (!parts[c]) {
            const uint32_t ring = members[member_start[c]];
            try {
                span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), out.paths[base]);
            } catch (...) {
                failure.capture(static_cast<uint64_t>(c));
            }
            out.parent_idx[base] = -1;
            out.owner_idx[base] = base;
            continue;
        }
        geometry::LayerPolygons& part = *parts[c];
        for (size_t k = 0; k < part.paths.size(); ++k) {
            out.paths[base + k] = std::move(part.paths[k]);
            out.parent_idx[base + k] = part.parent_idx[k] < 0 ? -1 : part.parent_idx[k] + base;
            out.owner_idx[base + k] = part.owner_idx[k] < 0 ? -1 : part.owner_idx[k] + base;
        }
        parts[c].reset();
    }
    failure.rethrow();
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

// Where a ring's box lies against a merged partner (RingPlace).
enum class RingPlace : uint8_t { Apart = 0, Across = 1, Within = 2 };

// Whether the closed segment p-q shares a point with the closed box `b`,
// given that the segment's own box meets `b`: then only the segment's line
// can still separate them, and it does when every box corner lies strictly
// on one side of it. Exact (side_of_line). O(1).
inline bool segment_meets_box(const Point64& p, const Point64& q, const Box& b) {
    const Point64 corners[4] = {Point64(b.x0, b.y0), Point64(b.x1, b.y0), Point64(b.x1, b.y1),
                                Point64(b.x0, b.y1)};
    bool left = false, right = false;
    for (const Point64& c : corners) {
        const int side = side_of_line(p, q, c);
        if (side == 0) return true;
        (side > 0 ? left : right) = true;
        if (left && right) return true;
    }
    return false;
}

// THE PARTNER'S OUTLINE, INDEXED: which rings of A lie wholly inside the
// merged partner B, wholly apart from it, or across its outline.
//
// Why: the box test of split_spans_by_reach calls every ring "reached" whose
// box meets the box of a polygon of B. A B that frames the whole design --
// a chip boundary, a seal ring with its die-sized hole -- then reaches every
// ring, and `A - B` / `A & B` merge all of A: the IHP sealring table does
// that for each of 286 layers, and nine times for the metals. A ring's box
// that no edge of B meets lies wholly on one side of B's outline, so one
// point of it says which: inside (it is all in `A & B`, nothing of it in
// `A - B`) or apart (the reverse). Only the rings across the outline need
// the merge.
//
// Inputs: B merged (hulls and holes as paths; no two paths cross), so a
// point on no edge is inside B exactly when an odd number of its paths
// contain it. Work per ring: the edges of B whose boxes meet its box, then
// one point-in-path walk per path of B whose box holds that point; a path
// of more than kMostWalkedVertices vertices is not walked and the ring is
// called Across (today's answer for it, the merge). Memory: 40 B per edge of
// B and 36 B per path (the two grids), built once and read by every thread.
class PartnerOutline {
public:
    // Indexes `partner`'s edges and its paths' boxes. usable() says whether
    // both indexes fit the box grid; when not, the caller classifies
    // nothing. O(vertices of B).
    explicit PartnerOutline(const geometry::LayerPolygons& partner) : partner_(partner) {
        std::vector<GridBox> edge_boxes, path_boxes;
        size_t vertices = 0;
        for (const Path64& path : partner.paths) vertices += path.size();
        if (!box_grid_fits(vertices) || !box_grid_fits(partner.paths.size())) return;
        edge_boxes.reserve(vertices);
        edges_.reserve(vertices);
        path_boxes.reserve(partner.paths.size());
        for (size_t k = 0; k < partner.paths.size(); ++k) {
            const Path64& path = partner.paths[k];
            const Box pb = box_of(path);
            path_boxes.push_back(GridBox{pb.x0, pb.y0, pb.x1, pb.y1});
            for (size_t i = 0; i < path.size(); ++i) {
                const Point64& p = path[i];
                const Point64& q = path[(i + 1) % path.size()];
                edge_boxes.push_back(GridBox{std::min(p.x, q.x), std::min(p.y, q.y), std::max(p.x, q.x),
                                             std::max(p.y, q.y)});
                edges_.emplace_back(static_cast<uint32_t>(k), static_cast<uint32_t>(i));
            }
        }
        edges_grid_ = std::make_unique<BoxGrid>(std::move(edge_boxes));
        paths_grid_ = std::make_unique<BoxGrid>(std::move(path_boxes));
    }

    bool usable() const { return edges_grid_ != nullptr; }

    // Where the closed box `b` lies against B: Across when an edge of B
    // meets it (or a path too long to walk holds its corner), otherwise
    // Within or Apart as its lower-left corner lies. Requires usable().
    // Thread-safe.
    RingPlace place(const Box& b) const {
        bool across = false;
        edges_grid_->for_each_meeting(GridBox{b.x0, b.y0, b.x1, b.y1}, [&](uint32_t e) {
            const Path64& path = partner_.paths[edges_[e].first];
            const size_t i = edges_[e].second;
            across = segment_meets_box(path[i], path[(i + 1) % path.size()], b);
            return !across;
        });
        if (across) return RingPlace::Across;
        const Point64 corner(b.x0, b.y0);
        bool inside = false;
        paths_grid_->for_each_meeting(GridBox{b.x0, b.y0, b.x0, b.y0}, [&](uint32_t k) {
            const Path64& path = partner_.paths[k];
            if (path.size() > kMostWalkedVertices) {
                across = true;
                return false;
            }
            const auto at = Clipper2Lib::PointInPolygon(corner, path);
            if (at == Clipper2Lib::PointInPolygonResult::IsOn) {
                across = true;  // not reached: no edge meets the box
                return false;
            }
            inside ^= at == Clipper2Lib::PointInPolygonResult::IsInside;
            return true;
        });
        if (across) return RingPlace::Across;
        return inside ? RingPlace::Within : RingPlace::Apart;
    }

private:
    // The longest path of B walked for one ring; a seal ring or a chip
    // boundary has tens of vertices, a merged power net millions.
    static constexpr size_t kMostWalkedVertices = 4096;

    const geometry::LayerPolygons& partner_;
    std::vector<std::pair<uint32_t, uint32_t>> edges_;  // (path, first vertex)
    std::unique_ptr<BoxGrid> edges_grid_, paths_grid_;
};

// A RING STREAM SPLIT BY WHAT A SMALL PARTNER REACHES: the rings whose box
// meets the box of one of the partner's polygons (the reached rings) are
// merged; every other ring (a far ring) is kept as it stands, one row each,
// turned positive the way the span merge reads it.
//
// Why: `A - B` and `A & B` with a B of a few polygons need the merge of A
// only where B is. A far ring's box meets no polygon of B, so the ring
// shares no point with B: it adds itself to `A - B` whole and nothing to
// `A & B`. On basilisk (deep) `metal1_drw - metal1_res` -- 36.6 M flat rings
// against ONE polygon -- merged the whole layer first, a power mesh's
// clusters included.
//
// Inputs: the stream as merge_spans takes it; the partner's polygons (its
// hulls are boxed; holes lie inside them); `most_reached`, the most rings
// the caller lets be reached. Outputs, when the split is taken (true):
// `far_rows`, the far rings in stream order, each its own polygon with no
// merge (not built when null: `A & B` has no use for them, and against a
// seal ring every ring of the die is far, so building them would copy the
// whole layer as paths only to drop it); `reached`, the merge of the
// reached rings (exact_merge_spans over that sub-stream: the point set the
// whole merge covers there, since a merged polygon is the union of its
// rings). False, with the outputs untouched, when more than `most_reached`
// rings are reached: the caller's
// whole merge is then the cheaper road.
//
// With `by_outline`, a ring whose box meets a partner box is placed against
// the partner's outline (PartnerOutline): one no partner edge meets is far
// when it lies apart from the partner, and goes to `within_rows`, as it
// stands, when it lies wholly inside (dropped when `within_rows` is null,
// for `A - B`) -- only the rings across the outline are reached (and
// counted against `most_reached`). Without it, every ring a partner box
// meets is reached, as `reached` then promises.
// Work: one box per ring (parallel), one grid query per ring over the
// partner's boxes (and, placed, one over its edges), the reached rings'
// merge. Memory: 33 B per ring while it runs; the far (when asked) and
// within rows' paths (16 B per vertex) and the reached sub-stream.
template <typename Coord>
bool split_spans_by_reach(const RingSpans<Coord>& rings, const geometry::LayerPolygons& partner,
                          uint64_t most_reached, uint32_t layer_key,
                          geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                          bool by_outline, geometry::LayerPolygons* within_rows) {
    const size_t n = rings.ring_count;
    if (n >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 rings in one split");
    }
    std::vector<uint64_t> first(n);
    uint64_t at = 0;
    for (size_t r = 0; r < n; ++r) {
        if (rings.sizes[r] < 0) throw std::invalid_argument("bridge: a ring size is negative");
        first[r] = at;
        if (__builtin_add_overflow(at, static_cast<uint64_t>(rings.sizes[r]), &at)) {
            throw std::invalid_argument("bridge: ring sizes overflow");
        }
    }
    if (at != rings.vertex_count) {
        throw std::invalid_argument("bridge: ring sizes add up to " + std::to_string(at) +
                                    " vertices, the columns hold " + std::to_string(rings.vertex_count));
    }
    // The partner's polygons by their hulls' boxes (a hole lies in its hull).
    std::vector<GridBox> partner_boxes;
    const size_t partner_paths = partner.paths.size();
    for (size_t k = 0; k < partner_paths; ++k) {
        const bool hull = !partner.has_valid_topology() ||
                          geometry::topology::normalize_owner_index(partner.owner_idx[k], partner_paths, k) ==
                              static_cast<int32_t>(k);
        if (!hull || partner.paths[k].empty()) continue;
        const Box b = box_of(partner.paths[k]);
        partner_boxes.push_back(GridBox{b.x0, b.y0, b.x1, b.y1});
    }
    if (!box_grid_fits(partner_boxes.size())) return false;
    const BoxGrid partner_grid(std::move(partner_boxes));
    // the outline, only when the caller places by it
    std::unique_ptr<PartnerOutline> outline;
    if (by_outline) {
        outline = std::make_unique<PartnerOutline>(partner);
        if (!outline->usable()) outline.reset();
    }
    const auto ring_count = static_cast<int64_t>(n);
    // each ring's RingPlace: Apart (far), Across (reached), Within
    std::vector<uint8_t> place(n, 0);
    bool in_range = true;
#pragma omp parallel for schedule(static) reduction(&& : in_range) if (ring_count > 2048)
    for (int64_t r = 0; r < ring_count; ++r) {
        Box b;
        in_range = span_box(rings, first[r], rings.sizes[r], b) && in_range;
        bool meets = false;
        partner_grid.for_each_meeting(GridBox{b.x0, b.y0, b.x1, b.y1}, [&](uint32_t) {
            meets = true;
            return false;
        });
        RingPlace at = meets ? RingPlace::Across : RingPlace::Apart;
        if (meets && outline) at = outline->place(b);
        place[static_cast<size_t>(r)] = static_cast<uint8_t>(at);
    }
    if (!in_range) {
        throw std::overflow_error("bridge: a ring coordinate is beyond +-2^60, the geometry core's range");
    }
    // A HOLE GIVEN AS A RING OF ITS OWN goes where its hull goes. In a
    // clockwise stream a polygon's holes follow its hull, counter-clockwise
    // (Region.hull_and_hole_rings, a projection's own-frame merges); a far
    // hole kept as a row of its own would be read as material, and a hole
    // reached without its hull merged as nothing. The hole lies in its hull,
    // so the hull's place is the polygon's.
    std::vector<uint8_t> is_hole(rings.clockwise ? n : 0, 0);
    if (rings.clockwise) {
#pragma omp parallel for schedule(static) if (ring_count > 2048)
        for (int64_t r = 0; r < ring_count; ++r) {
            is_hole[static_cast<size_t>(r)] = span_runs_counter_clockwise(rings, first[r], rings.sizes[r]) ? 1 : 0;
        }
        int64_t hull = -1;
        for (int64_t r = 0; r < ring_count; ++r) {
            if (!is_hole[static_cast<size_t>(r)]) {
                hull = r;
            } else if (hull >= 0) {
                place[static_cast<size_t>(r)] = place[static_cast<size_t>(hull)];
            }
        }
    }
    const auto across = static_cast<uint8_t>(RingPlace::Across);
    const uint64_t reached_count = static_cast<uint64_t>(std::count(place.begin(), place.end(), across));
    if (reached_count > most_reached) return false;
    // The reached rings as a sub-stream of their own, merged.
    std::vector<Coord> sub_x, sub_y;
    std::vector<int64_t> sub_sizes;
    sub_sizes.reserve(reached_count);
    for (size_t r = 0; r < n; ++r) {
        if (place[r] != across) continue;
        sub_sizes.push_back(rings.sizes[r]);
        sub_x.insert(sub_x.end(), rings.x + first[r], rings.x + first[r] + rings.sizes[r]);
        sub_y.insert(sub_y.end(), rings.y + first[r], rings.y + first[r] + rings.sizes[r]);
    }
    RingSpans<Coord> sub;
    sub.x = sub_x.data();
    sub.y = sub_y.data();
    sub.sizes = sub_sizes.data();
    sub.ring_count = sub_sizes.size();
    sub.vertex_count = sub_x.size();
    sub.clockwise = rings.clockwise;
    reached = merge_spans(sub, layer_key);
    std::vector<Coord>().swap(sub_x);
    std::vector<Coord>().swap(sub_y);
    // The far (and within) rings, one row each, positive: read back to
    // front (a product ring is clockwise) and turned again where that left
    // it negative -- the reading the span merge and polygon_set_from_rings
    // give the same ring.
    const auto rows_placed = [&](RingPlace wanted, geometry::LayerPolygons& out) {
        std::vector<uint64_t> index;
        for (size_t r = 0; r < n; ++r) {
            if (place[r] == static_cast<uint8_t>(wanted)) index.push_back(r);
        }
        out = geometry::LayerPolygons{};
        out.layer_key = layer_key;
        out.paths.resize(index.size());
        const auto count = static_cast<int64_t>(index.size());
#pragma omp parallel for schedule(static) if (count > 2048)
        for (int64_t k = 0; k < count; ++k) {
            const uint64_t r = index[static_cast<size_t>(k)];
            Path64& path = out.paths[static_cast<size_t>(k)];
            span_path(rings, first[r], rings.sizes[r], false, path);
            if (!rings.clockwise && Clipper2Lib::Area(path) < 0) std::reverse(path.begin(), path.end());
        }
        // EVERY RING ITS OWN POLYGON, as an unmerged read holds its rows --
        // but a hole is a path of the hull before it (read back to front it
        // is negative, as a hole path is).
        geometry::topology::assign_self_topology(out);
        int32_t hull = -1;
        for (int64_t k = 0; rings.clockwise && k < count; ++k) {
            if (!is_hole[static_cast<size_t>(index[static_cast<size_t>(k)])]) {
                hull = static_cast<int32_t>(k);
            } else if (hull >= 0) {
                out.parent_idx[static_cast<size_t>(k)] = hull;
                out.owner_idx[static_cast<size_t>(k)] = hull;
            }
        }
    };
    if (far_rows != nullptr) rows_placed(RingPlace::Apart, *far_rows);
    if (within_rows != nullptr) rows_placed(RingPlace::Within, *within_rows);
    return true;
}

}  // namespace exact_detail

}  // namespace davinci::bridge
