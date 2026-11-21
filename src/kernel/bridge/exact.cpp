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

#include "bridge/exact.hpp"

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
#include "bridge/piece_sort.hpp"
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

namespace {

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
Box box_of(const Path64& path, Cancellation cancel = {}) {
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

bool touch(const Box& a, const Box& b) {
    return a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1;
}

// ONE POLYGON of an operand: its outer path and its holes (or, for a set
// without topology, one path), and the box of the outer.
struct Item {
    bool from_b;
    std::vector<int32_t> paths;
    Box box;
};

// The items of one operand, appended to `items`. `sorted`, when given, is a
// verdict per path -- sort_rectangle_pieces' for a set with topology, or
// rectangles_inside_other_rows' flag (1, read as Inside) for raw rows: a
// polygon whose verdict is not Open is already answered and gets no item.
void add_items(const geometry::LayerPolygons& set, bool from_b,
               std::vector<Item>& items, const std::vector<uint8_t>* sorted = nullptr, Cancellation cancel = {}) {
    const size_t n = set.paths.size();
    if (!set.has_valid_topology()) {
        for (size_t k = 0; k < n; ++k) {
            if ((k & 16383) == 0) cancel.checkpoint();
            if (sorted != nullptr && (*sorted)[k] != static_cast<uint8_t>(PieceVerdict::Open)) continue;
            items.push_back(Item{from_b, {static_cast<int32_t>(k)}, box_of(set.paths[k], cancel)});
        }
        return;
    }
    std::vector<int32_t> slot(n, -1);
    const size_t first = items.size();
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        if (owner == k && sorted != nullptr &&
            (*sorted)[k] != static_cast<uint8_t>(PieceVerdict::Open)) {
            continue;
        }
        if (owner == k) {
            slot[k] = static_cast<int32_t>(items.size());
            items.push_back(Item{from_b, {static_cast<int32_t>(k)}, box_of(set.paths[k], cancel)});
        }
    }
    for (size_t k = 0; k < n; ++k) {
        if ((k & 16383) == 0) cancel.checkpoint();
        const auto owner = static_cast<size_t>(
            geometry::topology::normalize_owner_index(set.owner_idx[k], n, k));
        if (owner != k && slot[owner] >= 0) {
            items[static_cast<size_t>(slot[owner])].paths.push_back(static_cast<int32_t>(k));
        }
    }
    (void)first;
}

struct Dsu {
    std::vector<int32_t> parent;
    explicit Dsu(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int32_t find(int32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int32_t a, int32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[std::max(a, b)] = std::min(a, b);
        }
    }
};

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
std::atomic<uint64_t> cluster_team_calls{0};
std::atomic<uint64_t> cluster_team_regions{0};
// Box pairs cluster_boxes tested within its grid's cells (tests: W324).
std::atomic<uint64_t> cluster_cell_pair_tests{0};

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
std::vector<int32_t> cluster_of(const std::vector<Item>& items, Cancellation cancel = {}) {
    return cluster_boxes(items.size(), [&](size_t k) -> const Box& { return items[k].box; }, cancel);
}

// Whether a path's signed area is exactly zero: twice the area summed in
// 128-bit integers (each term a product of two coordinates), so a real
// sliver is never read as empty the way a floating-point sum of large
// coordinates could. O(n).
bool encloses_nothing(const Path64& path) {
    __int128_t twice_area = 0;
    for (size_t k = 0, n = path.size(); k < n; ++k) {
        const auto& a = path[k];
        const auto& b = path[(k + 1) % n];
        twice_area += static_cast<__int128_t>(a.x) * b.y - static_cast<__int128_t>(b.x) * a.y;
    }
    return twice_area == 0;
}

// Whether `inner` lies inside `outer`, read at its first vertex OFF
// `outer`'s boundary. A ring all on the boundary coincides with it and is
// inside: a hole framed by pieces that meet at their corners (`plate &
// bars`) has every vertex on the outward loop it was split from.
// O(|inner| x |outer|) at worst; one PointInPolygon walk per vertex tried.
bool lies_inside(const Path64& inner, const Path64& outer) {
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
bool box_holds(const Box& outer, const Box& inner) {
    return outer.x0 <= inner.x0 && inner.x1 <= outer.x1 &&
           outer.y0 <= inner.y0 && inner.y1 <= outer.y1;
}

// Whether a PolyTree node plays the role of a hole. Clipper2's IsHole() is
// the PARITY OF THE NODE'S DEPTH, which is the role everywhere except below
// an island Clipper2 filed one level too deep (flatten_outer_children):
// that island's holes, and everything nested in them, sit one level deeper
// than their role, so their roles are read `inverted`.
bool plays_hole(const Clipper2Lib::PolyPath64& node, bool inverted) {
    return node.IsHole() != inverted;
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

void flatten_outer_children(const Clipper2Lib::PolyPath64& outer, int32_t outer_at,
                            bool inverted, geometry::LayerPolygons& out,
                            StrayHoles* strays = nullptr);

// How many such rings were placed as holes and how many were dropped since
// the process began: a test reads them (stray_hole_counts).
std::atomic<uint64_t> stray_holes_placed{0};
std::atomic<uint64_t> stray_holes_dropped{0};

// Whether such rings are offered to place_stray_holes at all (true) or
// dropped as before it existed; a test switches it (set_stray_hole_placement)
// to compare the two answers on one build.
std::atomic<bool> stray_holes_offered{true};

// Whether a big `and` / `not` task may read the flat answer (run_task); a
// test switches it (set_flat_boolean_answers) to compare with the tree's.
// And how many tasks read it, and how many were taken again as a tree.
std::atomic<bool> flat_boolean_answers{true};
std::atomic<uint64_t> flat_boolean_taken{0};
std::atomic<uint64_t> flat_boolean_retried{0};

// The work of the exact tasks (run_task): how many tasks reached a
// Clipper2 pass other than a plain merge's, and how many vertices their
// passes were given (each pass counts its inputs; a sweep as drawn runs
// two). For tests: scaling is proven by counting this, not by timing.
std::atomic<uint64_t> boolean_tasks{0};
std::atomic<uint64_t> boolean_task_vertices{0};

// One polygon of a PolyTree and everything nested in it, appended to `out`
// as paths with their topology: a hole's parent and owner are its outer;
// an island in a hole owns itself and its parent is the hole.
//
// Inputs: `node`, the subtree; `parent` and `owner`, the indices in `out`
// its path is given if it is kept as a hole (an outer owns itself; -1 for a
// root); `inverted`, whether this subtree's roles are the opposite of
// Clipper2's depth parity (plays_hole). Output: `out` grows by the kept
// paths, in depth-first order. O(vertices) per node, plus the island scan
// of flatten_outer_children; recursion depth is the tree's depth.
//
// A PATH THE ROUNDING TURNED INSIDE OUT IS DROPPED. Clipper2 answers an
// outer positive and a hole negative, but it cuts the crossings it computes
// to the grid (F9), and on a sliver thinner than a dbu that can reverse the
// order of a loop's vertices -- measured on rings_doublebus PH.SZ3, an outer
// of three vertices and area -0.5. Kept, everything after read it by its
// orientation, as a hole, and gave it to a piece it only touched, which the
// export could not stitch: the whole report was lost (F7). The loop covers
// no area of its own; what is nested in it keeps its role.
//
// A PATH OF ZERO AREA IS DROPPED TOO, for the same reason: since the
// crossings are rounded to nearest (patch 0003), that sliver's three
// vertices land on one line -- (67136,197622) (67139,197626) (67142,197630)
// -- instead of reversing. It covers nothing and KLayout answers no such
// polygon.
//
// BUT A RING OF NEGATIVE AREA IN AN OUTER'S ROLE MAY BE A REAL HOLE. Where
// squares kiss at their corners, Clipper2 can file a hole whose corners all
// lie on its hull BESIDE that hull instead of under it: measured on a 3 x 3
// lattice of 100 dbu squares, the hole (200,100)-(300,200), area -10,000, a
// ROOT of the tree beside its hull and three corner squares; and on the
// same lattice standing as an island in a frame's hole, a hole of the
// lattice filed beside the lattice, under the frame's hole. Dropped, such a
// hole came back filled. So with `strays`, a ring in an outer's role of
// negative, non-zero area is not dropped here but set aside whole, subtree
// included, for place_stray_holes, which keeps it only as a hole of
// material that covers it -- the inside-out sliver lies beside material,
// never in it, and is still dropped there. Without `strays` it is dropped
// as before.
void flatten_tree(const Clipper2Lib::PolyPath64& node, int32_t parent,
                  int32_t owner, geometry::LayerPolygons& out, bool inverted = false,
                  StrayHoles* strays = nullptr) {
    const auto me = static_cast<int32_t>(out.paths.size());
    const bool hole = plays_hole(node, inverted);
    const double area = Clipper2Lib::Area(node.Polygon());
    const bool degenerate = encloses_nothing(node.Polygon());
    if (strays != nullptr && !hole && area < 0 && !degenerate &&
        stray_holes_offered.load(std::memory_order_relaxed)) {
        strays->push_back({&node, parent, inverted});
        return;
    }
    if (degenerate || (hole ? area > 0 : area < 0)) {
        for (size_t c = 0; c < node.Count(); ++c) {
            const auto& child = *node.Child(c);
            if (hole) {
                flatten_tree(child, parent, owner, out, inverted, strays);  // an island
            } else {
                for (size_t g = 0; g < child.Count(); ++g) {
                    flatten_tree(*child.Child(g), parent, -1, out, inverted, strays);  // islands
                }
            }
        }
        return;
    }
    out.paths.push_back(node.Polygon());
    out.parent_idx.push_back(parent);
    out.owner_idx.push_back(hole ? owner : me);
    if (hole) {
        for (size_t c = 0; c < node.Count(); ++c) {
            flatten_tree(*node.Child(c), me, owner, out, inverted, strays);
        }
        return;
    }
    flatten_outer_children(node, me, inverted, out, strays);
}

GridBox grid_box_of(const Box& b) { return GridBox{b.x0, b.y0, b.x1, b.y1}; }

// Boxes searched for the ones meeting a query box: a BoxGrid, or, past the
// grid's limit, one test per box. Box i keeps id i.
class BoxSearch {
public:
    // Takes `boxes` over. O(n + the grid's stamps).
    explicit BoxSearch(std::vector<GridBox> boxes) {
        if (box_grid_fits(boxes.size())) {
            grid_ = std::make_unique<BoxGrid>(std::move(boxes));
        } else {
            boxes_ = std::move(boxes);
        }
    }

    // Box `id` as it was given. O(1).
    const GridBox& box(size_t id) const { return grid_ ? grid_->box(id) : boxes_[id]; }

    // Calls `visit(id)` for every box meeting `query` (closed boxes), in no
    // particular order. Work: the grid's cells under the query plus its
    // wide list, or every box past the limit.
    template <typename Visit>
    void for_each_meeting(const GridBox& query, Visit&& visit) const {
        if (grid_) {
            grid_->for_each_meeting(query, [&](uint32_t id) {
                visit(id);
                return true;
            });
            return;
        }
        for (size_t id = 0; id < boxes_.size(); ++id) {
            if (grid_boxes_meet(boxes_[id], query)) visit(static_cast<uint32_t>(id));
        }
    }

private:
    std::unique_ptr<BoxGrid> grid_;
    std::vector<GridBox> boxes_;
};

// The holes of the kept outers of one tree reading -- the paths whose
// parent an outer is -- for the material tests of place_stray_holes.
//
// The paths of `out` below `paths` are grouped by parent once (a counting
// sort: 4 B per path for the offsets, 4 B per hole for the ids), so an
// outer's holes are found without a scan of `out`. An outer tried as a
// stray's owner gets a box index of its holes the first time it is tried
// (32 B per hole plus the grid's stamps), so each later test reads only the
// holes whose boxes meet the stray's. Holes placed after the grouping (the
// strays of the same round) are kept in a short list per outer and tested
// one by one.
class OuterHoles {
public:
    // Groups the holes of the outers among the first `paths` paths of
    // `out`, which must outlive this. O(paths).
    OuterHoles(const geometry::LayerPolygons& out, size_t paths) : out_(out), start_(paths + 1, 0) {
        auto is_hole_of_outer = [&](size_t k) {
            const int32_t p = out.parent_idx[k];
            return p >= 0 && static_cast<size_t>(p) != k && static_cast<size_t>(p) < paths &&
                   out.owner_idx[static_cast<size_t>(p)] == p;
        };
        for (size_t k = 0; k < paths; ++k) {
            if (is_hole_of_outer(k)) ++start_[static_cast<size_t>(out.parent_idx[k]) + 1];
        }
        for (size_t k = 0; k < paths; ++k) start_[k + 1] += start_[k];
        ids_.resize(start_[paths]);
        std::vector<uint32_t> cursor(start_.begin(), start_.end() - 1);
        for (size_t k = 0; k < paths; ++k) {
            if (is_hole_of_outer(k)) ids_[cursor[static_cast<size_t>(out.parent_idx[k])]++] = static_cast<int32_t>(k);
        }
    }

    // Records `hole`, placed in `outer` after the grouping. O(1).
    void add(size_t outer, int32_t hole) { added_[outer].push_back(hole); }

    // The holes of `outer` whose boxes meet `query`, in path order. Work:
    // the outer's box index (built on its first call), the added holes.
    std::vector<int32_t> meeting(size_t outer, const Box& query) {
        std::vector<int32_t> found;
        const GridBox q = grid_box_of(query);
        if (outer + 1 < start_.size() && start_[outer] < start_[outer + 1]) {
            const uint32_t first = start_[outer];
            auto index = indexes_.find(outer);
            if (index == indexes_.end()) {
                std::vector<GridBox> boxes;
                boxes.reserve(start_[outer + 1] - first);
                for (uint32_t h = first; h < start_[outer + 1]; ++h) {
                    boxes.push_back(grid_box_of(box_of(out_.paths[static_cast<size_t>(ids_[h])])));
                }
                index = indexes_.emplace(outer, std::make_unique<BoxSearch>(std::move(boxes))).first;
            }
            index->second->for_each_meeting(q, [&](uint32_t id) { found.push_back(ids_[first + id]); });
        }
        const auto more = added_.find(outer);
        if (more != added_.end()) {
            for (int32_t h : more->second) {
                if (grid_boxes_meet(grid_box_of(box_of(out_.paths[static_cast<size_t>(h)])), q)) found.push_back(h);
            }
        }
        std::sort(found.begin(), found.end());
        return found;
    }

private:
    const geometry::LayerPolygons& out_;
    std::vector<uint32_t> start_;  // holes of path p: ids_[start_[p], start_[p + 1])
    std::vector<int32_t> ids_;
    std::unordered_map<size_t, std::unique_ptr<BoxSearch>> indexes_;
    std::unordered_map<size_t, std::vector<int32_t>> added_;
};

// The area of `ring` (either winding; its box `ring_box`) that the material
// of the kept outer at `outer` in `out` covers: the outer minus its holes,
// intersected with the ring by one exact Clipper2 call. Only the holes whose
// boxes meet the ring's take part: a ring winds zero outside its own box, so
// the others change no winding inside the ring and the covered REGION is the
// same; a crossing of sloped edges may round up to 1 dbu differently, which
// cannot move a "more than half" decision of a real hole (it lies wholly
// inside its material) nor of an inside-out sliver (it lies outside).
// O((ring + outer + meeting holes) log) for the call.
double material_covering(const Path64& ring, const Box& ring_box, const geometry::LayerPolygons& out,
                         size_t outer, OuterHoles& holes) {
    Paths64 material{out.paths[outer]};
    for (int32_t h : holes.meeting(outer, ring_box)) material.push_back(out.paths[static_cast<size_t>(h)]);
    Path64 positive(ring.rbegin(), ring.rend());
    if (Clipper2Lib::Area(positive) < 0) positive.assign(ring.begin(), ring.end());
    Clipper2Lib::Clipper64 clipper;
    clipper.AddSubject(Paths64{positive});
    clipper.AddClip(material);
    Paths64 covered;
    clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, covered);
    double area = 0;
    for (const auto& p : covered) area += Clipper2Lib::Area(p);
    return area;
}

// Whether any path of `out` from index `from` on is a kept outer. O(new paths).
bool appended_an_outer(const geometry::LayerPolygons& out, size_t from) {
    for (size_t k = from; k < out.paths.size(); ++k) {
        if (out.owner_idx[k] == static_cast<int32_t>(k)) return true;
    }
    return false;
}

// THE RINGS OF NEGATIVE AREA IN AN OUTER'S ROLE flatten_tree set aside,
// placed: each becomes a hole of the smallest kept outer of `out` (a hull
// or an island) whose material covers more than half its area (in exact
// integer geometry a real hole lies wholly inside it), with its subtree
// nested in it as islands; a ring no material covers -- a loop the rounding
// of a crossing turned inside out, lying beside the material it touches --
// is dropped with its own holes, its islands kept as polygons where they
// stood, as flatten_tree drops one.
//
// MISFILED HOLES NEST. A lattice standing free in a placed stray (an island
// of the hole) can carry a misfiled hole of its own in the stray's subtree,
// and its owner, the lattice's hull, exists only once the stray is placed.
// So the placement runs in rounds: a placed stray's subtree (and a dropped
// one's islands) is read with a fresh stray list, whose strays form the
// next round, tried against every kept outer of `out` then; a stray no
// outer covers in a round that appended outers is tried again in the next,
// against the new outers only (an old outer's material only shrinks), and
// is dropped once a round appends none.
//
// Known limit: the strays dropped together in a round's last pass are not
// tried against one another's islands, which are kept only after that pass;
// so a misfiled hole whose owner is an island of a stray dropped in the same
// pass is dropped too. That needs an inside-out sliver holding islands, and
// no such case has been seen.
//
// Inputs: `found`, nodes of a PolyTree still alive; `out`, the tree's paths
// so far. Output: `out` grows. Work per round: one pass over `out` (the
// kept outers' boxes and areas, the holes grouped by outer); per stray, a
// grid query of the outers' boxes, then the outers whose box holds it,
// SMALLEST FIRST, until one covers it -- each one material_covering over the
// holes meeting the stray's box. A real hole's owner is the smallest outer
// whose material covers it, so the chip-sized hull holding it is never
// tried before the island that owns it. Rounds: one, plus one per level of
// misfiled holes nested in placed strays. Memory, only while a stray
// exists: per round 44 B per kept outer (box, area, index) plus the grid's
// stamps, and the hole grouping (4 B per path, 4 B per hole); per outer
// tried, 32 B per hole of it.
void place_stray_holes(const StrayHoles& found, geometry::LayerPolygons& out) {
    struct Pending {
        StrayHole stray;
        size_t new_from;  // only outers at or past this index of `out` are new to it
    };
    std::vector<Pending> pending;
    pending.reserve(found.size());
    for (const auto& stray : found) pending.push_back({stray, 0});
    std::vector<uint32_t> holding;
    while (!pending.empty()) {
        const size_t round_start = out.paths.size();
        std::vector<int32_t> outer_at;
        std::vector<double> outer_area;
        std::vector<GridBox> outer_box;
        for (size_t k = 0; k < round_start; ++k) {
            if (out.owner_idx[k] != static_cast<int32_t>(k)) continue;
            outer_at.push_back(static_cast<int32_t>(k));
            outer_area.push_back(Clipper2Lib::Area(out.paths[k]));
            outer_box.push_back(grid_box_of(box_of(out.paths[k])));
        }
        const BoxSearch outers(std::move(outer_box));
        OuterHoles holes(out, round_start);
        StrayHoles next;
        std::vector<Pending> unplaced;
        bool new_outers = false;
        for (const Pending& p : pending) {
            const StrayHole& stray = p.stray;
            const size_t new_from = p.new_from;
            const Clipper2Lib::PolyPath64* node = stray.node;
            const Path64& ring = node->Polygon();
            const double need = -Clipper2Lib::Area(ring);
            const Box ring_box = box_of(ring);
            holding.clear();
            outers.for_each_meeting(grid_box_of(ring_box), [&](uint32_t c) {
                const GridBox& b = outers.box(c);
                if (static_cast<size_t>(outer_at[c]) >= new_from && outer_area[c] > need &&
                    box_holds(Box{b.x0, b.y0, b.x1, b.y1}, ring_box)) {
                    holding.push_back(c);
                }
            });
            std::sort(holding.begin(), holding.end(), [&](uint32_t a, uint32_t b) {
                return outer_area[a] != outer_area[b] ? outer_area[a] < outer_area[b] : outer_at[a] < outer_at[b];
            });
            int32_t owner = -1;
            for (uint32_t c : holding) {
                const auto k = static_cast<size_t>(outer_at[c]);
                if (2 * material_covering(ring, ring_box, out, k, holes) > need) {
                    owner = outer_at[c];
                    break;
                }
            }
            if (owner < 0) {
                unplaced.push_back({stray, new_from});
                continue;
            }
            stray_holes_placed.fetch_add(1, std::memory_order_relaxed);
            const auto at = static_cast<int32_t>(out.paths.size());
            out.paths.push_back(ring);
            out.parent_idx.push_back(owner);
            out.owner_idx.push_back(owner);
            holes.add(static_cast<size_t>(owner), at);
            // The stray plays a hole where it was read as an outer, so its
            // subtree's roles are the opposite of how it was read: its
            // children are islands in it.
            const size_t before = out.paths.size();
            for (size_t c = 0; c < node->Count(); ++c) {
                flatten_tree(*node->Child(c), at, owner, out, !stray.inverted, &next);
            }
            new_outers = new_outers || appended_an_outer(out, before);
        }
        pending.clear();
        for (const Pending& p : unplaced) {
            const StrayHole& stray = p.stray;
            if (new_outers) {
                pending.push_back({stray, round_start});
                continue;
            }
            stray_holes_dropped.fetch_add(1, std::memory_order_relaxed);
            const Clipper2Lib::PolyPath64* node = stray.node;
            for (size_t c = 0; c < node->Count(); ++c) {
                const auto& child = *node->Child(c);
                for (size_t g = 0; g < child.Count(); ++g) {
                    flatten_tree(*child.Child(g), stray.parent, -1, out, stray.inverted, &next);  // islands
                }
            }
        }
        for (const auto& stray : next) pending.push_back({stray, 0});
    }
}

// Whether a path has an edge that is neither horizontal nor vertical (its
// closing edge included). O(vertices).
bool has_sloped_edge(const Path64& path) {
    for (size_t v = 0, n = path.size(); v < n; ++v) {
        const Point64& a = path[v];
        const Point64& b = path[(v + 1) % n];
        if (a.x != b.x && a.y != b.y) return true;
    }
    return false;
}

// Whether any path of a set of paths has a sloped edge. O(vertices).
bool any_sloped_edge(const Paths64& paths) {
    return std::any_of(paths.begin(), paths.end(), has_sloped_edge);
}

// Where a point lies against `ring`: 1 inside, 0 outside, -1 on it -- banded
// (BandedRing) for a ring of 64 vertices or more, else one walk per point.
// Defined after BandedRing. The answer holds a reference to `ring`.
std::function<int(const Point64&)> point_locator(const Path64& ring);

// The index of the edge of `ring` (edge e runs from vertex e to e + 1) that
// passes closer than one dbu to `v` -- within the segment, not only its line
// -- or -1 when none does. Exact: the squared distance compared in 128-bit
// integers (cross^2 < length^2 means a distance below 1). O(edges).
int64_t edge_within_a_dbu(const Path64& ring, const Point64& v) {
    for (size_t e = 0, n = ring.size(); e < n; ++e) {
        const Point64& p = ring[e];
        const Point64& q = ring[(e + 1) % n];
        const __int128 dx = q.x - p.x, dy = q.y - p.y;
        const __int128 vx = v.x - p.x, vy = v.y - p.y;
        const __int128 length2 = dx * dx + dy * dy;
        const __int128 along = dx * vx + dy * vy;
        if (length2 == 0 || along < 0 || along > length2) continue;
        const __int128 cross = dx * vy - dy * vx;
        if (cross * cross < length2) return static_cast<int64_t>(e);
    }
    return -1;
}

// A HOLE CORNER THE ROUNDING PUT OUTSIDE ITS OWN OUTER is put on the outer:
// the outer is bent through it, so the hole touches its outer at that
// corner instead of poking out of it. Measured on a random scene of sloped
// polygons against framed boxes, cut down to the pair that failed (the unit
// test's): A's sloped edge runs 0.4 dbu inside a corner of B's frame, so in exact
// geometry `A - B`'s border strip is cut there by a sliver thinner than a
// dbu; Clipper2 rounds both crossings onto the frame's corner and answers
// A's outline unchanged with the frame as its hole -- a hole whose corner
// lies outside its hull, which the keyhole export refuses ("a hole has no
// contour edge to its left"). With the corner on the outline the strip is
// pinched to that point, KLayout's answer (its area 4,181 dbu^2, ours 4,180
// before; the exact value 4,180.6).
//
// Only a corner strictly outside its outer and closer than one dbu to one of
// its edges is moved onto it: a rounded crossing lands within half a dbu of
// the true one, and anything farther is no rounding and is left as it is.
// Inputs: `piece`, paths with their topology (holes own nothing, their
// owner_idx names their outer). Output: the outers in `piece` gain those
// vertices. Work: per hole vertex one point-in-polygon test against its
// outer (banded past 64 vertices); per corner found, one pass over the
// outer's edges. Called only for answers with a sloped input edge -- a
// Manhattan answer has no rounded crossing.
// Returns the corners added.
size_t put_hole_corners_on_their_outers(geometry::LayerPolygons& piece) {
    const size_t n = piece.paths.size();
    std::vector<std::vector<int32_t>> holes_of(n);
    bool any_hole = false;
    for (size_t k = 0; k < n; ++k) {
        const int32_t owner = piece.owner_idx[k];
        if (owner < 0 || static_cast<size_t>(owner) == k || static_cast<size_t>(owner) >= n) continue;
        holes_of[static_cast<size_t>(owner)].push_back(static_cast<int32_t>(k));
        any_hole = true;
    }
    if (!any_hole) return 0;
    size_t added = 0;
    for (size_t o = 0; o < n; ++o) {
        if (holes_of[o].empty()) continue;
        Path64& outer = piece.paths[o];
        // (edge, vertex) pairs to insert, read before the outer changes
        std::vector<std::pair<int64_t, Point64>> corners;
        {
            const std::function<int(const Point64&)> locate = point_locator(outer);
            for (int32_t h : holes_of[o]) {
                for (const Point64& v : piece.paths[static_cast<size_t>(h)]) {
                    if (locate(v) != 0) continue;
                    const int64_t e = edge_within_a_dbu(outer, v);
                    if (e >= 0) corners.emplace_back(e, v);
                }
            }
        }
        if (corners.empty()) continue;
        // Inserted from the last edge back, and along one edge from its far
        // end back, so every recorded edge index stays valid.
        std::sort(corners.begin(), corners.end(), [&](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            const Point64& p = outer[static_cast<size_t>(x.first)];
            const __int128 dx = outer[(static_cast<size_t>(x.first) + 1) % outer.size()].x - p.x;
            const __int128 dy = outer[(static_cast<size_t>(x.first) + 1) % outer.size()].y - p.y;
            return dx * (x.second.x - p.x) + dy * (x.second.y - p.y) >
                   dx * (y.second.x - p.x) + dy * (y.second.y - p.y);
        });
        corners.erase(std::unique(corners.begin(), corners.end(),
                                  [](const auto& x, const auto& y) {
                                      return x.first == y.first && x.second == y.second;
                                  }),
                      corners.end());
        for (const auto& [e, v] : corners) {
            outer.insert(outer.begin() + e + 1, v);
            ++added;
        }
    }
    return added;
}

// The holes of a kept outer and everything nested in them, appended to
// `out`; the outer itself is already at `outer_at`. Its children play holes
// (plays_hole with `inverted`).
//
// AN ISLAND CLIPPER2 FILED AS A HOLE. Material inside a hole that touches
// the hole at its corners -- `plate - square ^ bar`, the bar's middle
// inside the square -- comes back as a SIBLING "hole" of the real hole,
// with the positive area of material. Read as a loop turned inside out
// it was dropped, and the xor lost 80,000 dbu^2 KLayout keeps. A positive "hole" lying inside a real sibling hole
// is that island: a polygon of its own, nested in the hole it sits in.
// Such a ring has all its vertices ON the hole's boundary (the corners it
// touches it at), so it is `lies_inside`'s all-on-boundary fallback that
// accepts it; a ring the rounding turned inside out with every vertex on a
// sibling hole's boundary would be kept the same way (not seen).
//
// THE ISLAND'S OWN HOLES SIT ONE LEVEL TOO DEEP. Clipper2 nests them under
// the mis-filed island, where the depth parity calls them outers: read so,
// a hole of negative area was dropped as an inside-out loop and the island
// kept whole -- `(plate - square) ^ (bar - dot)` answered 880,000 dbu^2
// where KLayout 0.30.9 answers 870,000. The island's subtree
// is read with its roles inverted, which keeps its holes, the islands in
// them, and any island mis-filed again inside them.
//
// Cost: the children once each, plus, only for the rare positive "hole",
// one box test per sibling hole (32 B per child for the boxes, made only
// for a node that has such a candidate) and a PointInPolygon walk where
// the box holds: O(candidates x holes) box tests per node.
void flatten_outer_children(const Clipper2Lib::PolyPath64& outer, int32_t outer_at,
                            bool inverted, geometry::LayerPolygons& out, StrayHoles* strays) {
    const size_t n = outer.Count();
    auto misfiled = [&](size_t c) {
        const auto& child = *outer.Child(c);
        return plays_hole(child, inverted) && Clipper2Lib::Area(child.Polygon()) > 0;
    };
    std::vector<int32_t> placed(n, -1);  // where a real hole landed as itself
    bool any_misfiled = false;
    for (size_t c = 0; c < n; ++c) {
        if (misfiled(c)) {
            any_misfiled = true;
            continue;
        }
        const auto& child = *outer.Child(c);
        placed[c] = static_cast<int32_t>(out.paths.size());
        flatten_tree(child, outer_at, outer_at, out, inverted, strays);
        if (static_cast<size_t>(placed[c]) == out.paths.size() ||
            out.paths[static_cast<size_t>(placed[c])] != child.Polygon()) {
            placed[c] = -1;  // the child was not kept as itself
        }
    }
    if (!any_misfiled) return;
    std::vector<Box> hole_box(n);
    for (size_t s = 0; s < n; ++s) {
        if (placed[s] >= 0) hole_box[s] = box_of(outer.Child(s)->Polygon());
    }
    for (size_t c = 0; c < n; ++c) {
        if (!misfiled(c)) continue;
        const auto& child = *outer.Child(c);
        const Box island_box = box_of(child.Polygon());
        int32_t around = -1;
        for (size_t s = 0; s < n && around < 0; ++s) {
            if (placed[s] >= 0 && box_holds(hole_box[s], island_box) &&
                lies_inside(child.Polygon(), outer.Child(s)->Polygon())) {
                around = placed[s];
            }
        }
        if (around < 0 || encloses_nothing(child.Polygon())) {
            // the inside-out loop: flatten_tree drops it, keeps its children
            flatten_tree(child, outer_at, outer_at, out, inverted, strays);
            continue;
        }
        const auto island = static_cast<int32_t>(out.paths.size());
        out.paths.push_back(child.Polygon());
        out.parent_idx.push_back(around);
        out.owner_idx.push_back(island);
        flatten_outer_children(child, island, !inverted, out, strays);
    }
}

Clipper2Lib::ClipType clip_type(ExactOp op) {
    switch (op) {
        case ExactOp::And: return Clipper2Lib::ClipType::Intersection;
        case ExactOp::Not: return Clipper2Lib::ClipType::Difference;
        case ExactOp::Xor: return Clipper2Lib::ClipType::Xor;
        default: return Clipper2Lib::ClipType::Union;
    }
}

// Whether an op is one of the one-operand merges.
bool is_merge(ExactOp op) {
    return op == ExactOp::Merge || op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach;
}

// The fill rule of an op: NonZero for every operand of a boolean (each is
// merged, so its windings are 0 and 1), Positive for the sizer's swept
// rings, whose winding counts the strips covering a point and goes
// NEGATIVE inside a shrink's material where two inward strips overlap.
Clipper2Lib::FillRule fill_rule(ExactOp op) {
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

const Path64& path_of(const Inputs& in, const Item& it, int32_t p) {
    return it.from_b ? in.b->paths[p] : in.a.paths[p];
}

// A B polygon with more paths than this gets its holes indexed (hole_index_of).
constexpr size_t kIndexedHolePaths = 64;

// THE HOLES OF ONE BIG B POLYGON, indexed by their boxes, or null: an item
// of A, a polygon with at most kIndexedHolePaths paths, or more holes than
// a box grid holds. Built once per boolean and read by every task.
// O(vertices of the holes); 32 B per hole box plus the grid (box_grid.hpp).
std::unique_ptr<BoxGrid> hole_index_of(const geometry::LayerPolygons& b, const Item& it) {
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

// An item copied as it stands: it is a polygon of a MERGED operand, so it
// is already the answer for a cluster where nothing else meets it.
void copy_item(const Inputs& in, const Item& it, geometry::LayerPolygons& out) {
    const auto outer = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < it.paths.size(); ++k) {
        out.paths.push_back(path_of(in, it, it.paths[k]));
        out.parent_idx.push_back(k == 0 ? -1 : outer);
        out.owner_idx.push_back(outer);
    }
}

// Whether one path is a positive axis-aligned rectangle: four vertices,
// every edge horizontal or vertical, no point repeated.
bool is_positive_rectangle(const Path64& p) {
    if (p.size() != 4 || Clipper2Lib::Area(p) <= 0) return false;
    for (size_t k = 0; k < 4; ++k) {
        const auto& a = p[k];
        const auto& b = p[(k + 1) % 4];
        if ((a.x == b.x) == (a.y == b.y)) return false;  // not axis-aligned, or a repeated point
    }
    return true;
}

// Whether an item is one path that is a positive rectangle.
bool is_rectangle(const Inputs& in, const Item& it) {
    return it.paths.size() == 1 && is_positive_rectangle(path_of(in, it, it.paths[0]));
}

bool same_item(const Inputs& in, const Item& x, const Item& y) {
    if (x.paths.size() != y.paths.size()) return false;
    for (size_t k = 0; k < x.paths.size(); ++k) {
        if (path_of(in, x, x.paths[k]) != path_of(in, y, y.paths[k])) return false;
    }
    return true;
}

// Whether a path visits a vertex twice: it touches itself at a point. Two
// loops of three vertices each are the least that can.
bool self_touches(const Path64& path) {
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
void split_loops(const Path64& path, Paths64& out) {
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

// Every ring of a union's subject that split_ring_at_revisited_vertices
// splits replaced by its loops, in place, the other rings kept in order;
// nothing is copied when no ring is split.
void split_rings_that_revisit_vertices(Paths64& subject) {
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
void shared_vertices(const Paths64& paths, std::vector<Point64>& shared) {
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

// One directed boundary edge, material on its left.
struct DirectedEdge {
    Point64 from;
    Point64 to;
};

bool walk_edge_loops(const std::vector<DirectedEdge>& edges, Paths64& loops);
void drop_shared_vertices_passed_straight(Path64& loop, const std::vector<Point64>& shared);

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

// What the rings of an answer hold where they meet, as far as
// axis_parallel_contacts can tell from their edges alone.
enum class AxisContacts {
    kNone,            // no vertex visited twice, none inside an edge
    kSharedVertices,  // some vertex visited twice, none inside an edge
    kAsk,             // an edge overlaps another on its line, or the rings are not plain axis-parallel ones
};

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

bool split_edges_at_vertices(Paths64& paths, std::vector<Point64>& shared) {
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

// Every stretch an answer traces twice, mended on the rows and then on the
// columns (untrace_doubled_lines on each axis). True when the paths were
// replaced (their topology must then be rebuilt); false, `paths` untouched,
// when neither axis has a line traced twice. Work: two passes over the edges
// and the sorts of the horizontal and of the vertical ones.
bool untrace_doubled_runs(Paths64& paths) {
    const bool rows = untrace_doubled_lines(paths, RunAxis::Row);
    const bool columns = untrace_doubled_lines(paths, RunAxis::Column);
    return rows || columns;
}

// The merged view of merged pieces: pieces touching at a point joined into
// one polygon (the geometry core's stitch), every edge split where a vertex
// lies on it (split_edges_at_vertices), then, where the rings visit a vertex
// twice, the boundary walked again so an empty region the joined material
// encloses is a hole (walk_joined_boundary).
Paths64 join_at_points(Paths64 paths) {
    Paths64 joined = geometry::PolygonMerger::stitch_point_touching_paths(std::move(paths));
    std::vector<Point64> shared;
    if (!split_edges_at_vertices(joined, shared)) return joined;
    return walk_joined_boundary(joined, shared);
}

// Paths with their topology rebuilt from the paths alone, appended.
//
// EVERY HOLE IS CHECKED AGAINST ITS OWNER. The geometry core's sidecar gives
// a negative path to the smallest larger positive path its FIRST vertex is
// in or on -- and a loop split at a repeated vertex starts at that vertex,
// which every loop of the same path touches. So a hole could go to a piece
// it only touched, which the export cannot stitch (F7). A hole its owner
// does not contain goes to the smallest positive path that does; a negative
// path inside none is no hole -- a loop the rounding of a crossing turned
// inside out -- and is dropped, as flatten_tree drops one.
void append_with_sidecar(Paths64&& paths, geometry::LayerPolygons& out) {
    std::vector<int32_t> parent, owner;
    geometry::topology::build_sidecar_from_paths(paths, parent, owner);
    const size_t n = paths.size();
    std::vector<double> area(n);
    for (size_t k = 0; k < n; ++k) area[k] = Clipper2Lib::Area(paths[k]);
    std::vector<uint8_t> keep(n, 1);
    std::vector<Box> boxes;  // made on the first hole that needs a search
    for (size_t k = 0; k < n; ++k) {
        if (area[k] >= 0) continue;
        const int32_t o = owner[k];
        if (o >= 0 && static_cast<size_t>(o) != k && area[o] > 0 &&
            lies_inside(paths[k], paths[o])) {
            continue;
        }
        if (boxes.empty()) {
            boxes.reserve(n);
            for (const auto& p : paths) boxes.push_back(box_of(p));
        }
        int32_t best = -1;
        for (size_t j = 0; j < n; ++j) {
            if (area[j] <= -area[k] || (best >= 0 && area[j] >= area[best]) ||
                !box_holds(boxes[j], boxes[k]) || !lies_inside(paths[k], paths[j])) {
                continue;
            }
            best = static_cast<int32_t>(j);
        }
        if (best < 0) {
            keep[k] = 0;
            continue;
        }
        owner[k] = best;
        parent[k] = best;
    }
    std::vector<int32_t> at(n, -1);
    auto next = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < n; ++k) {
        if (keep[k]) at[k] = next++;
    }
    for (size_t k = 0; k < n; ++k) {
        if (!keep[k]) continue;
        out.paths.push_back(std::move(paths[k]));
        out.parent_idx.push_back(parent[k] < 0 ? -1 : at[parent[k]]);
        out.owner_idx.push_back(owner[k] < 0 || at[owner[k]] < 0 ? at[k] : at[owner[k]]);
    }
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

void merge_cluster(const Paths64& subject, geometry::LayerPolygons& out) {
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(subject);
    merge_added(clipper, out);
}

void merge_cluster(Paths64&& subject, geometry::LayerPolygons& out, Clipper2Lib::Clipper64& clipper) {
    clipper.PreserveCollinear(false);
    clipper.AddSubject(subject);
    Paths64().swap(subject);
    merge_added(clipper, out);
}

void merge_cluster(Paths64&& subject, geometry::LayerPolygons& out) {
    Clipper2Lib::Clipper64 clipper;
    merge_cluster(std::move(subject), out, clipper);
}

// merge_cluster's union of what `clipper` holds as its subject, appended to
// `out`; the engine is cleared on the way.
void merge_added(Clipper2Lib::Clipper64& clipper, geometry::LayerPolygons& out) {
    Clipper2Lib::PolyTree64 tree;
    clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, tree);
    clipper.Clear();
    if (tree.Count() < 2) {
        geometry::LayerPolygons single;
        StrayHoles strays;
        for (size_t r = 0; r < tree.Count(); ++r) {
            flatten_tree(*tree.Child(r), -1, -1, single, false, &strays);
        }
        place_stray_holes(strays, single);
        tree.Clear();
        // a cut traced out and back (untrace_doubled_runs) comes back walked:
        // the hull and its hole, their topology rebuilt
        if (untrace_doubled_runs(single.paths)) {
            append_with_sidecar(std::move(single.paths), out);
            return;
        }
        // A touch drawn as a vertex inside an edge is made a shared vertex
        // first, so it is walked like any other (the paths keep their count
        // and order, so `single`'s topology stays valid).
        std::vector<Point64> shared;
        if (split_edges_at_vertices(single.paths, shared)) {
            append_with_sidecar(walk_joined_boundary(single.paths, shared), out);
            return;
        }
        // Appended with its topology shifted past what `out` already holds.
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < single.paths.size(); ++k) {
            out.paths.push_back(std::move(single.paths[k]));
            out.parent_idx.push_back(single.parent_idx[k] < 0 ? -1 : single.parent_idx[k] + base);
            out.owner_idx.push_back(single.owner_idx[k] < 0 ? -1 : single.owner_idx[k] + base);
        }
        return;
    }
    geometry::LayerPolygons piece;
    StrayHoles strays;
    for (size_t r = 0; r < tree.Count(); ++r) {
        flatten_tree(*tree.Child(r), -1, -1, piece, false, &strays);
    }
    place_stray_holes(strays, piece);
    tree.Clear();
    untrace_doubled_runs(piece.paths);  // the topology is rebuilt below either way
    append_with_sidecar(join_at_points(std::move(piece.paths)), out);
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

std::function<int(const Point64&)> point_locator(const Path64& ring) {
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

// THE TOPOLOGY OF A FLAT UNION ANSWER, built fast: Clipper2's tree output
// spends nearly all of a big positive merge placing holes (measured: the
// final pass of 22,500 grown octagons, 0.80 s as a tree, 0.08 s as flat
// paths). Here every hole goes to the SMALLEST outer containing it and
// every outer inside a hole (an island) has that hole as its parent and
// owns itself -- what the tree gives -- found through a uniform grid of the
// containers' boxes and, for a container of many vertices, its BandedRing.
// A path of zero area is dropped, and so is a hole no outer contains (a
// loop the rounding turned inside out), as flatten_tree drops them.
// Work: about O(paths + edges) plus one banded scan per contained ring.
void topology_from_rings(Paths64&& paths, geometry::LayerPolygons& out) {
    const size_t n = paths.size();
    std::vector<double> area(n);
    std::vector<Box> boxes(n);
    Box all{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(),
            std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min()};
    for (size_t k = 0; k < n; ++k) {
        area[k] = Clipper2Lib::Area(paths[k]);
        boxes[k] = box_of(paths[k]);
        all.x0 = std::min(all.x0, boxes[k].x0);
        all.y0 = std::min(all.y0, boxes[k].y0);
        all.x1 = std::max(all.x1, boxes[k].x1);
        all.y1 = std::max(all.y1, boxes[k].y1);
    }
    // The containers of each kind (outers hold holes, holes hold islands),
    // smallest first, on a grid of about one container per cell; a box over
    // more than kBigCells cells is kept in a list every query reads.
    constexpr int64_t kBigCells = 256;
    const int64_t side = std::max<int64_t>(
        1, static_cast<int64_t>(std::sqrt(static_cast<double>(n))) + 1);
    const int64_t cw = std::max<int64_t>(1, (all.x1 - all.x0) / side + 1);
    const int64_t ch = std::max<int64_t>(1, (all.y1 - all.y0) / side + 1);
    struct Grid {
        std::map<int64_t, std::vector<int32_t>> cells;
        std::vector<int32_t> big;
    };
    Grid grids[2];  // [0] outers, [1] holes
    std::vector<int32_t> by_size(n);
    std::iota(by_size.begin(), by_size.end(), 0);
    std::sort(by_size.begin(), by_size.end(),
              [&](int32_t x, int32_t y) { return std::fabs(area[x]) < std::fabs(area[y]); });
    for (int32_t k : by_size) {
        if (area[k] == 0) continue;
        Grid& g = grids[area[k] > 0 ? 0 : 1];
        const Box& b = boxes[k];
        const int64_t cx0 = (b.x0 - all.x0) / cw, cx1 = (b.x1 - all.x0) / cw;
        const int64_t cy0 = (b.y0 - all.y0) / ch, cy1 = (b.y1 - all.y0) / ch;
        if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kBigCells) {
            g.big.push_back(k);
            continue;
        }
        for (int64_t cx = cx0; cx <= cx1; ++cx) {
            for (int64_t cy = cy0; cy <= cy1; ++cy) g.cells[cx * (side + 1) + cy].push_back(k);
        }
    }
    std::vector<std::unique_ptr<BandedRing>> banded(n);
    auto locate = [&](int32_t ring, const Point64& p) -> int {
        if (paths[ring].size() < 64) {
            const auto at = Clipper2Lib::PointInPolygon(p, paths[ring]);
            return at == Clipper2Lib::PointInPolygonResult::IsOn ? -1
                   : at == Clipper2Lib::PointInPolygonResult::IsInside ? 1 : 0;
        }
        if (!banded[ring]) banded[ring] = std::make_unique<BandedRing>(paths[ring]);
        return banded[ring]->locate(p);
    };
    // The smallest container of `kind` holding ring k: tested at k's first
    // vertex not on the container's boundary.
    auto container = [&](size_t k, int kind) -> int32_t {
        const Grid& g = grids[kind];
        const Point64& v0 = paths[k][0];
        const int64_t cell = ((v0.x - all.x0) / cw) * (side + 1) + (v0.y - all.y0) / ch;
        std::vector<int32_t> candidates = g.big;
        const auto it = g.cells.find(cell);
        if (it != g.cells.end()) candidates.insert(candidates.end(), it->second.begin(), it->second.end());
        std::sort(candidates.begin(), candidates.end(),
                  [&](int32_t x, int32_t y) { return std::fabs(area[x]) < std::fabs(area[y]); });
        for (int32_t c : candidates) {
            if (static_cast<size_t>(c) == k || std::fabs(area[c]) <= std::fabs(area[k]) ||
                !box_holds(boxes[c], boxes[k])) {
                continue;
            }
            int at = -1;
            for (size_t v = 0; v < paths[k].size() && at == -1; ++v) at = locate(c, paths[k][v]);
            if (at != 0) return c;  // inside, or every vertex on it: coincident, inside
        }
        return -1;
    };
    std::vector<int32_t> parent(n, -1), owner(n, -1);
    std::vector<uint8_t> keep(n, 1);
    for (size_t k = 0; k < n; ++k) {
        if (area[k] == 0) {
            keep[k] = 0;
        } else if (area[k] > 0) {
            owner[k] = static_cast<int32_t>(k);
            parent[k] = container(k, 1);
        } else {
            owner[k] = parent[k] = container(k, 0);
            if (owner[k] < 0) keep[k] = 0;
        }
    }
    std::vector<int32_t> at(n, -1);
    auto next = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < n; ++k) {
        if (keep[k]) at[k] = next++;
    }
    for (size_t k = 0; k < n; ++k) {
        if (!keep[k]) continue;
        out.paths.push_back(std::move(paths[k]));
        out.parent_idx.push_back(parent[k] < 0 || at[parent[k]] < 0 ? -1 : at[parent[k]]);
        out.owner_idx.push_back(at[owner[k]]);
    }
}

// Defined with the self-crossing tests below.
void resolve_rings_wound_against_their_task(Paths64& subject);

// A crossing triangle collapses when one of its corners is routed through
// the opposite side's pixel, and both operands meet a newly computed corner.
// Test the output with its original edges: snapping every input vertex first
// also moves unrelated boundaries, which is not the boolean's contract.
bool crossing_triangle_collapses(const Path64& path, const Paths64& subject, const Paths64& clip) {
    if (path.size() != 3) return false;
    bool flat_pixel = false;
    for (size_t i = 0; i < 3; ++i)
        flat_pixel = flat_pixel || Clipper2Lib::SegmentPassesThroughPixel(
            path[(i + 1) % 3], path[(i + 2) % 3], path[i]);
    if (!flat_pixel) return false;
    for (const auto& corner : path) {
        bool input_vertex = false;
        bool subject_hit = false, clip_hit = false;
        for (const auto* operand : {&subject, &clip}) {
            bool& hit = operand == &subject ? subject_hit : clip_hit;
            for (const auto& ring : *operand) for (size_t i = 0; i < ring.size(); ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % ring.size()];
                input_vertex = input_vertex || corner == a;
                hit = hit || corner == a || corner == b || Clipper2Lib::SegmentPassesThroughPixel(a, b, corner);
            }
        }
        if (!input_vertex && subject_hit && clip_hit) return true;
    }
    return false;
}

// WHETHER TWO RINGS OF A BOOLEAN'S ANSWER SHARE A STRETCH OF EDGE -- a seam
// between abutting pieces, which the two rings run in opposite directions
// along one line. Every edge becomes one record: its line (the reduced
// direction, made canonical, and the line's offset across that direction),
// its extent along the line, and whether it runs with the canonical
// direction or against it. One sort brings the edges of each line together
// in order of their start; one scan of each line then keeps, per running
// direction, the furthest end seen so far, and an edge that starts before
// the furthest end of an edge running the other way overlaps it by a
// positive length. Rings that only touch at a point share no stretch;
// a hole and its outer never run along one another. Exact: 128-bit
// products. O(E log E) for E edges; 56 B per edge, transient.
bool pieces_share_an_edge(const Paths64& rings) {
    struct EdgeOnLine {
        int64_t dx, dy;          // reduced direction, canonical sign
        __int128 offset;         // the line: dx * y - dy * x of any point on it
        __int128 from, to;       // extent along the line: dx * x + dy * y
        bool forward;            // runs along (dx, dy)
    };
    std::vector<EdgeOnLine> edges;
    size_t total = 0;
    for (const auto& ring : rings) total += ring.size();
    edges.reserve(total);
    for (const auto& ring : rings) {
        for (size_t i = 0, n = ring.size(); i < n; ++i) {
            const Point64& a = ring[i];
            const Point64& b = ring[(i + 1) % n];
            int64_t dx = b.x - a.x, dy = b.y - a.y;
            if (dx == 0 && dy == 0) continue;
            const int64_t g = std::gcd(dx, dy);
            dx /= g;
            dy /= g;
            const bool forward = dx > 0 || (dx == 0 && dy > 0);
            if (!forward) {
                dx = -dx;
                dy = -dy;
            }
            const __int128 ta = static_cast<__int128>(dx) * a.x + static_cast<__int128>(dy) * a.y;
            const __int128 tb = static_cast<__int128>(dx) * b.x + static_cast<__int128>(dy) * b.y;
            edges.push_back(EdgeOnLine{dx, dy,
                                       static_cast<__int128>(dx) * a.y - static_cast<__int128>(dy) * a.x,
                                       std::min(ta, tb), std::max(ta, tb), forward});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeOnLine& p, const EdgeOnLine& q) {
        if (p.dx != q.dx) return p.dx < q.dx;
        if (p.dy != q.dy) return p.dy < q.dy;
        if (p.offset != q.offset) return p.offset < q.offset;
        return p.from < q.from;
    });
    bool seen[2] = {false, false};
    __int128 furthest[2] = {0, 0};
    for (size_t k = 0; k < edges.size(); ++k) {
        const EdgeOnLine& e = edges[k];
        if (k == 0 || e.dx != edges[k - 1].dx || e.dy != edges[k - 1].dy || e.offset != edges[k - 1].offset) {
            seen[0] = seen[1] = false;
        }
        const int other = e.forward ? 0 : 1;
        if (seen[other] && furthest[other] > e.from) return true;
        const int mine = e.forward ? 1 : 0;
        furthest[mine] = seen[mine] ? std::max(furthest[mine], e.to) : e.to;
        seen[mine] = true;
    }
    return false;
}

// THE ANSWER OF ONE TASK, fast paths first: a side that is absent, or the
// one pair of identical polygons a `layer - circles` (circles taken from
// the layer itself) is made of -- one Clipper call per such pair cost
// 17 s on trident's 359 k contacts. Everything else: one exact call.
//
// With `view`, a boolean also answers its MERGED VIEW where that differs:
// the pieces stitched where they touch at a point, as the merge stitches
// them, into a `*view` made for it, and true returned. A copied item and a
// lone piece are their own merged view, so only a clipped task can differ,
// and only a task that differs pays for a view (a slot is one pointer: a
// whole set per task measured +55 MB peak on trident's slice deck).
bool run_task(const Inputs& in, const Task& t, geometry::LayerPolygons& out,
              std::unique_ptr<geometry::LayerPolygons>* view, bool original_contours = false) {
    const ExactOp op = in.op;
    if (!is_merge(op) && (t.a.empty() || t.b.empty())) {
        const bool keep_a = t.b.empty() && op != ExactOp::And;
        const bool keep_b = t.a.empty() && (op == ExactOp::Or || op == ExactOp::Xor);
        for (int32_t k : (keep_a ? t.a : keep_b ? t.b : std::vector<int32_t>{})) {
            copy_item(in, in.items[k], out);
        }
        return false;
    }
    if (is_merge(op) && t.a.size() == 1 && is_rectangle(in, in.items[t.a[0]])) {
        // A LONE POSITIVE RECTANGLE is its own merge: filler squares and
        // contacts, mostly -- aes's 143 k activ fillers took 0.35 s through
        // one Clipper call each against the geometry core's 0.07 s shortcut.
        copy_item(in, in.items[t.a[0]], out);
        return false;
    }
    if (!is_merge(op) && !original_contours && t.a.size() == 1 && t.b.size() == 1 &&
        same_item(in, in.items[t.a[0]], in.items[t.b[0]])) {
        if (op == ExactOp::And || op == ExactOp::Or) copy_item(in, in.items[t.a[0]], out);
        return false;
    }
    Paths64 subject, clip;
    for (int32_t k : t.a) {
        for (int32_t p : in.items[k].paths) subject.push_back(path_of(in, in.items[k], p));
    }
    if (op == ExactOp::Merge) {
        resolve_rings_wound_against_their_task(subject);
        split_rings_that_revisit_vertices(subject);
        merge_cluster(subject, out);
        return false;
    }
    b_paths_near(in, t, clip);
    if (original_contours) {
        // Each source polygon fills either winding sign. A negative lobe
        // must not cancel another source polygon covering that same lobe.
        resolve_rings_wound_against_their_task(subject);
        resolve_rings_wound_against_their_task(clip);
    }
    const auto vertices_of = [](const Paths64& paths) {
        uint64_t total = 0;
        for (const auto& path : paths) total += path.size();
        return total;
    };
    const uint64_t inputs = vertices_of(subject) + vertices_of(clip);
    boolean_tasks.fetch_add(1, std::memory_order_relaxed);
    boolean_task_vertices.fetch_add(inputs, std::memory_order_relaxed);
    Clipper2Lib::Clipper64 clipper;
    clipper.PreserveCollinear(false);
    clipper.AddSubject(subject);
    if (!clip.empty()) clipper.AddClip(clip);
    // ORIGINAL CONTOURS MAY ANSWER PIECES THAT ABUT: swept as drawn, rows
    // that share an edge give pieces that share it. Two abutting boxes `&`
    // the same two boxes are two pieces with a common side where merged
    // operands give one polygon, and a reader of that answer sees the common
    // side as two facing edges 0 apart (a width check flags them; a staircase
    // sealring of abutting boxes did). So the operation is answered flat
    // first. Where two of its pieces share a stretch of edge
    // (pieces_share_an_edge), its collapsed crossing triangles are dropped
    // and the pieces united, which joins only what touches: the pieces never
    // overlap and every vertex is on the grid already, so no crossing is
    // rounded a second time. Where none do, the operation's own answer
    // stands, rings and starts as before. `answer` runs the operation, or
    // that union, into either output form. Cost: one more Clipper2 pass over
    // the task's inputs (or, with a seam, its answer), a sort of the
    // answer's edges (56 B each, transient).
    bool join_pieces = false;
    Paths64 swept;
    if (original_contours && !is_merge(op)) {
        clipper.Execute(clip_type(op), fill_rule(op), swept);
        join_pieces = pieces_share_an_edge(swept);
        boolean_task_vertices.fetch_add(join_pieces ? vertices_of(swept) : inputs,
                                        std::memory_order_relaxed);
        clipper.Clear();
        if (join_pieces) {
            std::erase_if(swept, [&](const Path64& path) {
                return crossing_triangle_collapses(path, subject, clip);
            });
            clipper.AddSubject(swept);
        } else {
            Paths64().swap(swept);
            clipper.AddSubject(subject);
            if (!clip.empty()) clipper.AddClip(clip);
        }
    }
    const auto answer = [&](Clipper2Lib::Clipper64& engine, auto& into) {
        if (join_pieces) {
            engine.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero, into);
        } else {
            engine.Execute(clip_type(op), fill_rule(op), into);
        }
    };
    // A BIG SIZER MERGE TAKES CLIPPER2'S FLAT ANSWER and places its holes
    // itself (topology_from_rings): the tree output spent ten times the
    // union's own time placing 22,201 holes in one hull.
    // 512: Lumos's Metal1 grown by 0.1 um (clusters of a few hundred to a
    // few thousand rings) 0.25 s with 2,048, 0.18 s with 512 (KLayout 0.19).
    constexpr size_t kFlatAnswerPaths = 512;
    const bool merge_flat = (op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach) &&
                            subject.size() > kFlatAnswerPaths;
    // A BIG `and` / `not` TAKES THE FLAT ANSWER TOO, WHEN IT HAS NO HOLE.
    // Clipper2's tree output resolves each output ring's owner through
    // the chain of rings it was split from, which grows with every cut:
    // on IHP's OpenTestChip, `gatpoly - activ` had one task of 2 poly
    // combs (15,646 vertices) against 694 activ strips answering 2.7 M
    // pieces, 208 s as a tree and 9 s as flat paths (the `&` of the same
    // task 15.8 s and 11 s). A hole-free answer has no owner to resolve:
    // the tree lists its rings in the flat answer's order, each its own
    // polygon, which is what topology_from_rings gives -- the same rows,
    // in the same order. An answer with a hole is computed again as a
    // tree (the tree and the flat placement may order a hole and its
    // outer differently), so the rows never depend on this choice.
    const bool boolean_flat = (op == ExactOp::And || op == ExactOp::Not) &&
                              subject.size() + clip.size() > kFlatAnswerPaths &&
                              flat_boolean_answers.load(std::memory_order_relaxed);
    Clipper2Lib::PolyTree64 tree;
    Paths64 flat;
    bool flat_answer = merge_flat;
    if (merge_flat) {
        clipper.Execute(clip_type(op), fill_rule(op), flat);
    } else if (boolean_flat) {
        answer(clipper, flat);
        flat_answer = std::none_of(flat.begin(), flat.end(),
                                   [](const Path64& p) { return Clipper2Lib::Area(p) < 0; });
        (flat_answer ? flat_boolean_taken : flat_boolean_retried).fetch_add(1, std::memory_order_relaxed);
        if (!flat_answer) {
            Paths64().swap(flat);
            Clipper2Lib::Clipper64 as_tree;
            as_tree.PreserveCollinear(false);
            if (join_pieces) {
                as_tree.AddSubject(swept);
            } else {
                as_tree.AddSubject(subject);
                if (!clip.empty()) as_tree.AddClip(clip);
            }
            answer(as_tree, tree);
        }
    } else {
        answer(clipper, tree);
    }
    // A BOOLEAN's ROWS ARE NOT STITCHED (the merge's are, merge_cluster):
    // KLayout keeps a kissing pair apart in a boolean's answer (parked P20;
    // `big & kiss2` is 2 polygons). But a command with merged semantics
    // reads that answer MERGED, and KLayout merges before it reads: four
    // bars touching at their corners are one ring with a hole to `holes()`
    // and `with_holes()`. So the stitched pieces are the boolean's merged
    // view, kept where they differ.
    //
    // THE SIZER'S MERGES ANSWER AS A BOOLEAN DOES: rows kissing at a point
    // stay two (KLayout's sizing of two boxes kissing at a corner is two,
    // test_cmd_merged_semantics), and the joined rows (join_at_points: the
    // stitch, then a kissing loop's hole walked out) are the merged view.
    geometry::LayerPolygons piece;
    // Collapsed crossing triangles of original contours go here, unless the
    // pieces were united above (which dropped them first).
    const bool drop_triangles = original_contours && !is_merge(op) && !join_pieces;
    if (flat_answer) {
        if (drop_triangles) std::erase_if(flat, [&](const Path64& path) {
            return crossing_triangle_collapses(path, subject, clip);
        });
        topology_from_rings(std::move(flat), piece);
    }
    StrayHoles strays;
    for (size_t r = 0; r < tree.Count(); ++r) {
        const auto& child = *tree.Child(r);
        if (drop_triangles && child.Count() == 0 &&
            crossing_triangle_collapses(child.Polygon(), subject, clip)) continue;
        flatten_tree(child, -1, -1, piece, false, &strays);
    }
    place_stray_holes(strays, piece);
    // AN XOR'S EDGE SHARED BY ITS TWO HALVES, TRACED TWICE. Where a piece of
    // a - b abuts a piece of b - a along an edge, Clipper2 2.0.1's xor can
    // answer that edge as two edges running opposite ways on one line -- a
    // zero-width slit -- instead of dropping it: on random scenes of 12 to 50
    // lattice boxes per operand in about one scene of ten (on rows and on
    // columns), and on merged bars and their grown copy minus boxes placed at
    // 270 degrees, where width and space read the slit's two edges as a
    // facing pair. An xor's own answer is read only as its merged view (its
    // rows are its two halves, rings.cpp boolean_exact_split), so it is
    // mended as the merge mends its unions: the stretch cancelled and the
    // boundary walked again, the topology rebuilt. Cost: one pass over the
    // answer's edges and the sorts of its axis-parallel ones; a repair walks
    // the answer once.
    if (op == ExactOp::Xor && untrace_doubled_runs(piece.paths)) {
        Paths64 walked = std::move(piece.paths);
        piece = geometry::LayerPolygons{};
        append_with_sidecar(std::move(walked), piece);
    }
    // Only a sloped edge has a crossing that rounds (put_hole_corners_on_their_outers).
    if (any_sloped_edge(subject) || any_sloped_edge(clip)) put_hole_corners_on_their_outers(piece);
    // A PATH THAT TOUCHES ITSELF IS SPLIT INTO ITS SIMPLE LOOPS. Clipper2
    // answers four bars meeting at their corners (`plate & bars`) as ONE
    // 16-vertex path visiting each corner twice: an outer and the hole it
    // frames, in one ring, so no command could see the hole. Split at the
    // repeated vertices it is an outward loop and an inward one -- a polygon
    // and its hole, owned by containment -- which is KLayout's merged view
    // (holes() 1, with_holes() 1). The ROWS stay one polygon where KLayout's
    // boolean answers four pieces: a row-count convention, kept open.
    if (std::any_of(piece.paths.begin(), piece.paths.end(), self_touches)) {
        Paths64 loops;
        for (auto& p : piece.paths) {
            if (self_touches(p)) {
                split_loops(p, loops);
            } else {
                loops.push_back(std::move(p));
            }
        }
        piece = geometry::LayerPolygons{};
        if (merge_flat) {
            topology_from_rings(std::move(loops), piece);
        } else {
            append_with_sidecar(std::move(loops), piece);
        }
    }
    // One polygon is its own merged view, as in merge_cluster.
    size_t hulls = 0;
    for (size_t k = 0; k < piece.paths.size(); ++k) {
        if (piece.owner_idx[k] == static_cast<int32_t>(k)) ++hulls;
    }
    if (view == nullptr || hulls < 2) {
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < piece.paths.size(); ++k) {
            out.paths.push_back(std::move(piece.paths[k]));
            out.parent_idx.push_back(piece.parent_idx[k] < 0 ? -1 : piece.parent_idx[k] + base);
            out.owner_idx.push_back(piece.owner_idx[k] < 0 ? -1 : piece.owner_idx[k] + base);
        }
        return false;
    }
    Paths64 joined = join_at_points(piece.paths);
    const bool differs = joined != piece.paths;
    if (differs) {
        *view = std::make_unique<geometry::LayerPolygons>();
        append_with_sidecar(std::move(joined), **view);
    }
    const auto base = static_cast<int32_t>(out.paths.size());
    for (size_t k = 0; k < piece.paths.size(); ++k) {
        out.paths.push_back(std::move(piece.paths[k]));
        out.parent_idx.push_back(piece.parent_idx[k] < 0 ? -1 : piece.parent_idx[k] + base);
        out.owner_idx.push_back(piece.owner_idx[k] < 0 ? -1 : piece.owner_idx[k] + base);
    }
    return differs;
}

// A GIANT POSITIVE MERGE IN BANDS: the sizer's rings of one cluster that a
// growth fused into one connected whole (22,500 octagons grown by 0.5 um
// are one polygon) were one single-threaded Clipper call. Here the items
// are cut into vertical bands by their boxes' centres, each band is merged
// on its own thread, and the bands' answers are merged once more.
//
// EXACT FOR A GROWTH: each item's rings wind non-negatively (design
// document: cover + [inside]), so a point's total winding is positive
// exactly where one band's is -- the union of the bands' positive regions,
// which the last pass computes (each band answer is a proper region, holes
// negative). Only MergePositive comes here; a shrink's MergePositiveEach
// never clusters.
// Precondition: t.b is empty. Work: the bands in parallel, then one pass
// over their answers (the fused boundary and the bands' seams).
void merge_positive_in_bands(const Inputs& in, const Task& t, geometry::LayerPolygons& out) {
    std::vector<std::pair<int64_t, int32_t>> by_centre;
    by_centre.reserve(t.a.size());
    for (int32_t k : t.a) {
        const Box& b = in.items[k].box;
        by_centre.emplace_back(b.x0 / 2 + b.x1 / 2, k);
    }
    std::sort(by_centre.begin(), by_centre.end());
    const size_t bands = static_cast<size_t>(std::max(2, omp_get_max_threads()));
    std::vector<Task> band_tasks(bands);
    for (size_t r = 0; r < by_centre.size(); ++r) {
        band_tasks[r * bands / by_centre.size()].a.push_back(by_centre[r].second);
    }
    std::vector<geometry::LayerPolygons> band_out(bands);
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t b = 0; b < bands; ++b) {
        try {
            run_task(in, band_tasks[b], band_out[b], nullptr);
        } catch (...) {
#pragma omp critical(davinci_bridge_exact_band_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    geometry::LayerPolygons joined;
    joined.layer_key = in.a.layer_key;
    for (auto& part : band_out) {
        const auto base = static_cast<int32_t>(joined.paths.size());
        for (size_t k = 0; k < part.paths.size(); ++k) {
            joined.paths.push_back(std::move(part.paths[k]));
            joined.parent_idx.push_back(part.parent_idx[k] < 0 ? -1 : part.parent_idx[k] + base);
            joined.owner_idx.push_back(part.owner_idx[k] < 0 ? -1 : part.owner_idx[k] + base);
        }
    }
    joined.topology_valid = true;
    std::vector<Item> joined_items;
    add_items(joined, false, joined_items);
    Task all;
    all.a.resize(joined_items.size());
    std::iota(all.a.begin(), all.a.end(), 0);
    const Inputs again{joined, nullptr, joined_items, in.op};
    run_task(again, all, out, nullptr);
}

// THE EDGES OF ONE A POLYGON (hull and holes), indexed by their boxes, so a
// task can tell which of the B polygons its box meets can touch it at all
// (b_can_touch). Built only for a polygon of more than kIndexedEdges edges
// with more than kFilteredCandidates candidates.
// Memory: 32 B per edge for its ends and 32 B per edge box in the grid.
struct ItemEdges {
    std::vector<std::pair<Point64, Point64>> ends;
    BoxGrid grid;
};

// The edge index of item `it`: every edge of its paths with its box.
// O(vertices of the item).
ItemEdges item_edges(const Inputs& in, const Item& it) {
    std::vector<std::pair<Point64, Point64>> ends;
    std::vector<GridBox> boxes;
    for (int32_t p : it.paths) {
        const Path64& path = path_of(in, it, p);
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& a = path[v];
            const Point64& b = path[(v + 1) % path.size()];
            ends.emplace_back(a, b);
            boxes.push_back(GridBox{std::min(a.x, b.x), std::min(a.y, b.y), std::max(a.x, b.x),
                                    std::max(a.y, b.y)});
        }
    }
    return ItemEdges{std::move(ends), BoxGrid(std::move(boxes))};
}

// Whether B polygon `m` can change `a & B` or `a - B` for the A polygon whose
// edges are `edges` and whose box is `a_box`. EXACT: when no edge of `a`
// meets the box of `m`, the boundary of `a` never enters that box, so `m`
// lies wholly in the material of `a` or wholly outside it (beyond its hull
// or inside one of its holes); one vertex of `m` tells which. A polygon
// wholly outside `a` adds nothing to `a & B` and takes nothing from `a - B`.
// A vertex on the boundary of `a` keeps `m` (no answer is decided there).
// O(edges of `a` near the box of `m`, then near the vertex's rightward ray).
bool b_can_touch(const Inputs& in, const ItemEdges& edges, const Box& a_box, const Item& m) {
    bool near = false;
    edges.grid.for_each_meeting(GridBox{m.box.x0, m.box.y0, m.box.x1, m.box.y1}, [&](uint32_t) {
        near = true;
        return false;
    });
    if (near) return true;
    const Point64& v = path_of(in, m, m.paths[0])[0];
    const __int128 X = static_cast<__int128>(v.x) * 2;
    const __int128 Y = static_cast<__int128>(v.y) * 2;
    const GridBox ray{v.x, v.y, std::max(a_box.x1, v.x + 1), v.y + 1};
    int crossings = 0;
    bool on = false;
    edges.grid.for_each_meeting(ray, [&](uint32_t e) {
        const int c = crosses_rightward_ray(edges.ends[e].first, edges.ends[e].second, X, Y);
        on = on || c < 0;
        crossings += c > 0 ? 1 : 0;
        return true;
    });
    return on || crossings % 2 == 1;
}

// THE TASKS of one cluster. A big `and`/`not` cluster whose B side is a few
// polygons -- the chip-sized boundary every drawn layer is reduced by in
// the sealring rule -- is split into one task per A polygon with the B
// polygons its box meets: A's polygons are disjoint and `a & B`, `a - B`
// stay inside `a`, so the pieces are the exact answer, and they run in
// parallel instead of as one single-threaded call over the whole layer.
//
// MORE B POLYGONS, THE SAME SPLIT through a grid of B's boxes. A big
// cluster against hundreds of B polygons was ONE task: on basilisk
// (deep) the merged Metal1 -- one cluster of 5.69 M polygons, a power
// mesh's box spanning the chip -- less its resistor marker placed 444
// times was one single-threaded Clipper2 call over the whole layer
// (3,015 s on the server; past a 12 GiB cap on a laptop). Each A polygon
// is still a task with the B polygons its box meets; A's polygons are
// disjoint, so the pieces are the exact answer. Basilisk's Metal3 less
// its resistor markers -- 1.46 M merged polygons, 945 k markers, one
// cluster -- was one 97 s single-threaded task the same way.
//
// AND WHEN B HAS MORE POLYGONS THAN A. On a GF180 caravel (caravel_18000abd)
// DF.2a's `comp_3p3v - poly2` is 2,699 diffusion polygons against 597,406
// gate polygons, one cluster because a die-wide comp ring (7,251 vertices)
// has a box meeting every one of them: it was one single-threaded call of
// 52 s, the same at 1, 2 and 12 threads. Split per A polygon, the ring's
// own task would still hold all 597,406; so a task of an A polygon with many
// edges and many candidates keeps only the B polygons that can touch it
// (b_can_touch) -- the ring keeps the few gates near its edges, not the
// core's gates inside its hole. A task copies the paths of each B polygon it
// lists into its Clipper2 call, so a B polygon whose box meets many A
// polygons is copied that many times: with more B polygons than A the split
// is kept only while the vertices listed over all tasks stay within
// kListedVertexFactor times the cluster's own, and the cluster stays one
// task otherwise. With no more B polygons than A the split is taken as
// before.
// Memory: 32 B per B polygon for the grid, 4 B per listing, and an edge
// grid (64 B an edge) for one filtered A polygon at a time.
constexpr int64_t kListedVertexFactor = 4;
constexpr size_t kFilteredCandidates = 64;

// The vertices of item `it` over all its paths. O(paths of the item).
int64_t vertices_of(const Inputs& in, const Item& it) {
    int64_t n = 0;
    for (int32_t p : it.paths) n += static_cast<int64_t>(path_of(in, it, p).size());
    return n;
}

// The tasks of the cluster `members` (item indexes) appended to `out`.
// `in` holds the operands and the items; `a_polygons` whether A's items are
// whole polygons (a topology sidecar). O(listings) plus the filtering above.
void tasks_of(const Inputs& in, const std::vector<int32_t>& members, bool a_polygons,
              std::vector<Task>& out) {
    const std::vector<Item>& items = in.items;
    const ExactOp op = in.op;
    Task whole;
    for (int32_t k : members) (items[k].from_b ? whole.b : whole.a).push_back(k);
    constexpr size_t kSplitA = 64;
    constexpr size_t kFewB = 64;
    // ONLY WHEN A's ITEMS ARE WHOLE POLYGONS: without a topology sidecar a
    // hole path would be a task of its own and read as material.
    if (a_polygons && (op == ExactOp::And || op == ExactOp::Not) &&
        whole.a.size() > kSplitA && whole.b.size() <= kFewB) {
        for (int32_t k : whole.a) {
            Task t;
            t.a.push_back(k);
            for (int32_t m : whole.b) {
                if (touch(items[k].box, items[m].box)) t.b.push_back(m);
            }
            out.push_back(std::move(t));
        }
        return;
    }
    if (a_polygons && (op == ExactOp::And || op == ExactOp::Not) &&
        whole.a.size() > kSplitA && box_grid_fits(whole.b.size())) {
        const bool bounded = whole.b.size() > whole.a.size();
        int64_t budget = 0;
        if (bounded) {
            for (int32_t k : members) budget += vertices_of(in, items[k]);
            budget *= kListedVertexFactor;
        }
        std::vector<GridBox> b_boxes;
        b_boxes.reserve(whole.b.size());
        for (int32_t m : whole.b) {
            const Box& b = items[m].box;
            b_boxes.push_back(GridBox{b.x0, b.y0, b.x1, b.y1});
        }
        const BoxGrid grid(std::move(b_boxes));
        const size_t first_task = out.size();
        int64_t listed = 0;
        for (int32_t k : whole.a) {
            Task t;
            t.a.push_back(k);
            const Box& a = items[k].box;
            grid.for_each_meeting(GridBox{a.x0, a.y0, a.x1, a.y1}, [&](uint32_t id) {
                t.b.push_back(whole.b[id]);
                return true;
            });
            if (bounded && t.b.size() > kFilteredCandidates &&
                vertices_of(in, items[k]) > static_cast<int64_t>(kIndexedEdges)) {
                const ItemEdges edges = item_edges(in, items[k]);
                t.b.erase(std::remove_if(t.b.begin(), t.b.end(),
                                         [&](int32_t m) { return !b_can_touch(in, edges, a, items[m]); }),
                          t.b.end());
            }
            if (bounded) {
                for (int32_t m : t.b) listed += vertices_of(in, items[m]);
                if (listed > budget) {
                    // too many copies: the cluster stays one task
                    out.resize(first_task);
                    out.push_back(std::move(whole));
                    return;
                }
            }
            // in B's own order, as the linear scan lists them
            std::sort(t.b.begin(), t.b.end());
            out.push_back(std::move(t));
        }
        return;
    }
    out.push_back(std::move(whole));
}

uint64_t hash_item(const Inputs& in, const Item& it) {
    uint64_t h = 1469598103934665603ULL ^ it.paths.size();
    for (int32_t p : it.paths) {
        const Path64& path = path_of(in, it, p);
        h = (h ^ path.size()) * 1099511628211ULL;
        for (const auto& pt : path) {
            h = (h ^ static_cast<uint64_t>(pt.x)) * 1099511628211ULL;
            h = (h ^ static_cast<uint64_t>(pt.y)) * 1099511628211ULL;
        }
    }
    return h;
}

// IDENTICAL POLYGONS OF THE TWO OPERANDS, paired and taken out before the
// clustering. Both operands are merged, so nothing else in B can overlap a
// polygon B shares with A: the pair contributes exactly that polygon to
// `and` and `or` and nothing to `not` and `xor`. This is the deck's
// `layer - circles` (circles are polygons of the layer) and every
// self-boolean; left in, the pairs' boxes chain neighbours into big
// clusters of coincident edges -- trident's 50 layers, layer & layer:
// 29.3 s exact against 6.2 s tiled before this pass.
std::vector<int32_t> pair_identical(const Inputs& in, std::vector<uint8_t>& gone) {
    std::vector<int32_t> keep_a;
    std::vector<std::pair<uint64_t, int32_t>> bkeys;
    for (size_t k = 0; k < in.items.size(); ++k) {
        if (in.items[k].from_b) bkeys.emplace_back(hash_item(in, in.items[k]), static_cast<int32_t>(k));
    }
    std::sort(bkeys.begin(), bkeys.end());
    for (size_t k = 0; k < in.items.size(); ++k) {
        if (in.items[k].from_b) continue;
        const uint64_t h = hash_item(in, in.items[k]);
        auto it = std::lower_bound(bkeys.begin(), bkeys.end(), std::make_pair(h, int32_t{-1}));
        for (; it != bkeys.end() && it->first == h; ++it) {
            if (!gone[it->second] && same_item(in, in.items[k], in.items[it->second])) {
                gone[k] = gone[it->second] = 1;
                keep_a.push_back(static_cast<int32_t>(k));
                break;
            }
        }
    }
    return keep_a;
}

// The parts of every task, in task order, as one set with its topology.
// Each part of `parts` is taken -- moved, or with `keep` copied, because
// the rows still need it -- or, where `pick` holds one for that task, the
// part of `pick` instead, moved.
geometry::LayerPolygons assemble(
    std::vector<geometry::LayerPolygons>& parts,
    std::vector<std::unique_ptr<geometry::LayerPolygons>>* pick,
    uint32_t layer_key, bool keep, Cancellation cancel = {}) {
    auto chosen = [&](size_t t) -> bool {
        return pick != nullptr && t < pick->size() && (*pick)[t] != nullptr;
    };
    geometry::LayerPolygons out;
    out.layer_key = layer_key;
    size_t total = 0;
    for (size_t t = 0; t < parts.size(); ++t) {
        if ((t & 16383) == 0) cancel.checkpoint();
        total += (chosen(t) ? *(*pick)[t] : parts[t]).paths.size();
    }
    out.paths.reserve(total);
    out.parent_idx.reserve(total);
    out.owner_idx.reserve(total);
    for (size_t t = 0; t < parts.size(); ++t) {
        if ((t & 16383) == 0) cancel.checkpoint();
        const bool from_pick = chosen(t);
        auto& p = from_pick ? *(*pick)[t] : parts[t];
        const auto base = static_cast<int32_t>(out.paths.size());
        for (size_t k = 0; k < p.paths.size(); ++k) {
            if ((k & 16383) == 0) cancel.checkpoint();
            if (keep && !from_pick) {
                out.paths.push_back(p.paths[k]);
            } else {
                out.paths.push_back(std::move(p.paths[k]));
            }
            out.parent_idx.push_back(p.parent_idx[k] < 0 ? -1 : p.parent_idx[k] + base);
            out.owner_idx.push_back(p.owner_idx[k] < 0 ? -1 : p.owner_idx[k] + base);
        }
    }
    // Merged in the Clipper sense -- no two polygons overlap -- which is
    // what the geometry core's operations read the flag as; a boolean's rows
    // may still touch at a point, and their merged view is the stitched one.
    out.topology_valid = true;
    out.merge_normalized = true;
    return out;
}

// THE SORTED RECTANGLES PUT BACK WHERE THE CLUSTERS WOULD HAVE ANSWERED
// THEM: a rectangle the sort answered (sort_rectangle_pieces) never became an
// item, so `parts` holds only the clipped tasks. The answer's order is the
// clusters' order of first appearance, which is A's path order; here the
// kept rectangles (verdict `kept`) join that order at their own path index,
// consecutive ones as one part, between the clusters' task parts.
//
// Inputs: the clusters `members` (item indices, ascending -- A's items come
// before B's, so every cluster holding an A item precedes every B-only
// one), their task ranges `cluster_tasks` (cluster c owns tasks
// [cluster_tasks[c], cluster_tasks[c + 1])), and `parts` / `views` per task,
// replaced by the interleaved lists (`views` empty when no view is wanted).
// A kept rectangle is its own merged view: it touches no other piece (A is
// merged, so no other polygon of A touches it, and every piece lies in its
// own polygon of A). Work: O(paths of A + tasks); the rectangles are copied
// once, as the answer.
void interleave_sorted(const geometry::LayerPolygons& a, const std::vector<uint8_t>& sorted,
                       PieceVerdict kept, const std::vector<Item>& items,
                       const std::vector<std::vector<int32_t>>& members,
                       const std::vector<size_t>& cluster_tasks,
                       std::vector<geometry::LayerPolygons>& parts,
                       std::vector<std::unique_ptr<geometry::LayerPolygons>>& views) {
    const bool with_views = !views.empty();
    std::vector<geometry::LayerPolygons> ordered;
    std::vector<std::unique_ptr<geometry::LayerPolygons>> ordered_views;
    geometry::LayerPolygons run;
    auto flush_run = [&] {
        if (run.paths.empty()) return;
        ordered.push_back(std::move(run));
        if (with_views) ordered_views.emplace_back();
        run = geometry::LayerPolygons{};
    };
    size_t c = 0;
    auto emit_cluster = [&] {
        flush_run();
        for (size_t t = cluster_tasks[c]; t < cluster_tasks[c + 1]; ++t) {
            ordered.push_back(std::move(parts[t]));
            if (with_views) ordered_views.push_back(std::move(views[t]));
        }
        ++c;
    };
    // whether cluster c is answered before A's path `limit`
    auto comes_before = [&](size_t limit) {
        const Item& first = items[static_cast<size_t>(members[c][0])];
        return !first.from_b && static_cast<size_t>(first.paths[0]) < limit;
    };
    for (size_t k = 0; k < a.paths.size(); ++k) {
        if (sorted[k] != static_cast<uint8_t>(kept)) continue;
        while (c < members.size() && comes_before(k)) emit_cluster();
        run.paths.push_back(a.paths[k]);
        run.parent_idx.push_back(-1);
        run.owner_idx.push_back(static_cast<int32_t>(run.paths.size() - 1));
    }
    flush_run();
    while (c < members.size()) emit_cluster();
    parts = std::move(ordered);
    views = std::move(ordered_views);
}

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
std::atomic<uint64_t> heavy_task_vertex_budget{uint64_t{16} << 20};
std::atomic<uint32_t> heavy_task_threads{4};

}  // namespace

// Forward the borrowed cancellation token into exact task execution.
geometry::LayerPolygons exact_boolean(const geometry::LayerPolygons& a,
                                      const geometry::LayerPolygons* b,
                                      ExactOp op, uint32_t layer_key, Cancellation cancel) {
    return exact_boolean_split(a, b, op, layer_key, nullptr, nullptr, nullptr, cancel);
}

// Whether any path of `set` has a sloped edge (exact.hpp). O(vertices).
bool exact_has_sloped_edge(const geometry::LayerPolygons& set) {
    return any_sloped_edge(set.paths);
}

// The four operands' items in one list (rows of A, rows of B, merged A,
// merged B, in that order), grouped by touching boxes (cluster_of); a
// group is sloped when one of its ROW items has a sloped edge (the merged
// polygons only repeat the rows' boundary). Each item's position within
// its operand is its polygon position (add_items numbers a set's polygons
// in hull order, as select_polygons reads them). See exact.hpp.
ContourGroups exact_contour_groups(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                   const geometry::LayerPolygons& a_merged, const geometry::LayerPolygons& b_merged,
                                   Cancellation cancel) {
    std::vector<Item> items;
    const geometry::LayerPolygons* sets[4] = {&a_rows, &b_rows, &a_merged, &b_merged};
    size_t first[5] = {0, 0, 0, 0, 0};
    for (int s = 0; s < 4; ++s) {
        add_items(*sets[s], s % 2 == 1, items, nullptr, cancel);
        first[s + 1] = items.size();
    }
    const std::vector<int32_t> root = cluster_of(items, cancel);
    // ONE PASS OVER THE ROWS' VERTICES: whether each row item is sloped.
    std::vector<uint8_t> sloped_row(first[2], 0);
#pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < static_cast<int64_t>(first[2]); ++k) {
        const geometry::LayerPolygons& set = *sets[static_cast<size_t>(k) < first[1] ? 0 : 1];
        for (int32_t p : items[k].paths) {
            if (has_sloped_edge(set.paths[p])) {
                sloped_row[k] = 1;
                break;
            }
        }
    }
    cancel.checkpoint();
    // A scatter of the row flags onto their groups' roots.
    std::vector<uint8_t> sloped_group(items.size(), 0);
    for (size_t k = 0; k < first[2]; ++k) {
        if (sloped_row[k]) sloped_group[root[k]] = 1;
    }
    ContourGroups out;
    std::vector<int64_t>* lists[4] = {&out.a_rows, &out.b_rows, &out.a_merged, &out.b_merged};
    for (int s = 0; s < 4; ++s) {
        const bool want_sloped = s < 2;
        for (size_t k = first[s]; k < first[s + 1]; ++k) {
            if ((sloped_group[root[k]] != 0) == want_sloped) {
                lists[s]->push_back(static_cast<int64_t>(k - first[s]));
            }
        }
    }
    return out;
}

// Five item lists (merged A, merged B, rows of A, rows of B, the answer),
// one box grouping; each group's rank is its first merged item's position;
// the answer's polygons stably sorted by their groups' ranks. See exact.hpp.
std::vector<int64_t> exact_contour_order(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                         const geometry::LayerPolygons& a_merged,
                                         const geometry::LayerPolygons& b_merged,
                                         const geometry::LayerPolygons& answer, Cancellation cancel) {
    std::vector<Item> items;
    const geometry::LayerPolygons* sets[5] = {&a_merged, &b_merged, &a_rows, &b_rows, &answer};
    size_t first[6] = {0, 0, 0, 0, 0, 0};
    for (int s = 0; s < 5; ++s) {
        add_items(*sets[s], s % 2 == 1, items, nullptr, cancel);
        first[s + 1] = items.size();
    }
    const std::vector<int32_t> root = cluster_of(items, cancel);
    std::vector<int64_t> rank(items.size(), std::numeric_limits<int64_t>::max());
    for (size_t k = first[0]; k < first[2]; ++k) {
        rank[root[k]] = std::min(rank[root[k]], static_cast<int64_t>(k));
    }
    std::vector<int64_t> order(first[5] - first[4]);
    std::iota(order.begin(), order.end(), int64_t{0});
    std::stable_sort(order.begin(), order.end(), [&](int64_t p, int64_t q) {
        return rank[root[first[4] + p]] < rank[root[first[4] + q]];
    });
    return order;
}

// Original contours are swept once per connected group. This entry is
// separate from the merged-operand API: a merge-normalized flag alone does
// not describe the caller's source-row or ordering contract.
geometry::LayerPolygons exact_boolean_original_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs, Cancellation cancel) {
    cancel.checkpoint();
    if (!b || is_merge(op)) throw std::invalid_argument("original boolean needs two operands");
    if (!any_sloped_edge(a.paths) && !any_sloped_edge(b->paths)) {
        // Axis-aligned crossings are integral: merging cannot lose their
        // history. Keep the established merged boundary representation,
        // including the removal of redundant point-touch vertices.
        auto first = exact_boolean(a, nullptr, ExactOp::Merge, layer_key, cancel);
        auto second = exact_boolean(*b, nullptr, ExactOp::Merge, layer_key, cancel);
        return exact_boolean_split(first, &second, op, layer_key, merged_view,
                                   view_differs, nullptr, cancel);
    }
    if (view_differs) *view_differs = false;
    const bool want_view = merged_view != nullptr;
    // Piece sorting, identical-row removal and per-receiver tasks require
    // disjoint polygons within each operand. Original contours may overlap:
    // sweep them together so their crossings are rounded only once.
    std::vector<Item> items;
    add_items(a, false, items, nullptr, cancel);
    add_items(*b, true, items, nullptr, cancel);
    const auto roots = cluster_of(items, cancel);
    std::map<int32_t, size_t> positions;
    std::vector<Task> tasks;
    for (size_t k = 0; k < items.size(); ++k) {
        auto [at, inserted] = positions.emplace(roots[k], tasks.size());
        if (inserted) tasks.emplace_back();
        auto& task = tasks[at->second];
        (items[k].from_b ? task.b : task.a).push_back(static_cast<int32_t>(k));
    }
    std::vector<geometry::LayerPolygons> parts(tasks.size());
    std::vector<std::unique_ptr<geometry::LayerPolygons>> views(want_view ? tasks.size() : 0);
    const Inputs input{a, b, items, op};
    MergeFailure failure;
    bool differs = false;
#pragma omp parallel for schedule(static) reduction(||:differs)
    for (int64_t k = 0; k < static_cast<int64_t>(tasks.size()); ++k) {
        try {
            parts[k].layer_key = layer_key;
            differs = run_task(input, tasks[k], parts[k], want_view ? &views[k] : nullptr, true) || differs;
            if (tasks[k].a.empty() || tasks[k].b.empty())
                parts[k] = exact_boolean(parts[k], nullptr, ExactOp::Merge, layer_key, cancel);
        } catch (...) { failure.capture(k); }
    }
    failure.rethrow();
    if (view_differs) *view_differs = differs;
    if (want_view && differs) *merged_view = assemble(parts, &views, layer_key, true, cancel);
    return assemble(parts, nullptr, layer_key, false, cancel);
}

// Check setup and task boundaries; exceptions unwind only after workers join.
namespace {

std::atomic<bool> merge_passthrough_enabled{true};
std::atomic<uint64_t> merge_passthrough_merges{0};
std::atomic<uint64_t> merge_passthrough_rows{0};

// THE LONE RECTANGLES OF A MERGE PASS THROUGH, as the release before's
// singletons did (python/davinci/compute/union.py:1884-1960 at 7e98fa4d,
// _split_groups / _carry_through; _command_bodies/layer.py:503-535 at
// 1b77c2bf): a polygon of one path that is a positive axis-aligned
// rectangle (is_rectangle, run_task's own test) and whose closed box meets
// no other path's closed box is a cluster of its own (cluster_of chains closed boxes
// that touch), which run_task answers by copying it (copy_item) -- after it
// has a task and a part, a few hundred bytes each. Taken out of `members`
// here, it gets neither: flagged Inside in `sorted`, interleave_sorted copies
// it back at its own path index, which is the place its cluster held
// (clusters come in path order of first appearance), so the answer is the
// same, path for path. A duplicate, a corner contact or an abutment shares
// a cluster and takes the full path; so does a polygon with a hole (an item
// of several paths) and anything that is not a positive rectangle (Clipper2
// writes those in its own form). The clusters are the merge's own, so the
// test adds no index: one look at each cluster. The rows `absorbed` dropped
// inside another row go along as Outside, answered by nothing; a row that
// holds one (`holder`, kept only when the clusters are handed back) stays in
// its cluster, which the dropped row's group joins. `sorted` is left alone
// when nothing passes. Memory: 1 B per cluster and per path.
void pass_lone_rectangles(const geometry::LayerPolygons& a, const geometry::LayerPolygons* b,
                          const std::vector<Item>& items, const std::vector<uint8_t>& absorbed,
                          const std::vector<int32_t>& holder, std::vector<std::vector<int32_t>>& members,
                          std::vector<uint8_t>& sorted, Cancellation cancel) {
    const Inputs in{a, b, items, ExactOp::Merge};
    std::vector<uint8_t> holds;
    for (size_t r = 0; r < holder.size(); ++r) {
        if (holder[r] < 0) continue;
        if (holds.empty()) holds.assign(a.paths.size(), 0);
        holds[static_cast<size_t>(holder[r])] = 1;
    }
    const auto clusters = static_cast<int64_t>(members.size());
    std::vector<uint8_t> lone(members.size(), 0);
    size_t passed = 0;
#pragma omp parallel for schedule(static) reduction(+ : passed) if (clusters > 16384)
    for (int64_t c = 0; c < clusters; ++c) {
        const auto& m = members[static_cast<size_t>(c)];
        if (m.size() != 1) continue;
        const Item& it = items[static_cast<size_t>(m[0])];
        if (!it.from_b && (holds.empty() || !holds[static_cast<size_t>(it.paths[0])]) && is_rectangle(in, it)) {
            lone[static_cast<size_t>(c)] = 1;
            ++passed;
        }
    }
    cancel.checkpoint();
    // ONLY WHERE IT PAYS: putting the lone rows back (interleave_sorted)
    // moves every other cluster's part once more, so a merge passes them only
    // when they are at least as many as the rest. Measured on R1 Metal1
    // (1,175,281 rows, 1,292 lone, 246 k other clusters), passing them cost
    // 4-7% wall and +68 MB peak; on R1's antenna source (3,487,282 lone of
    // 3,677,891 rows) it saves 1.5 s and 1.3 GB.
    if (passed == 0 || passed < members.size() - passed) return;
    sorted.assign(a.paths.size(), static_cast<uint8_t>(PieceVerdict::Open));
    for (size_t k = 0; k < absorbed.size(); ++k) {
        if (absorbed[k] != 0) sorted[k] = static_cast<uint8_t>(PieceVerdict::Outside);
    }
    size_t kept = 0;
    for (size_t c = 0; c < members.size(); ++c) {
        if (lone[c]) {
            sorted[static_cast<size_t>(items[static_cast<size_t>(members[c][0])].paths[0])] =
                static_cast<uint8_t>(PieceVerdict::Inside);
            continue;
        }
        if (kept != c) members[kept] = std::move(members[c]);
        ++kept;
    }
    members.resize(kept);
    merge_passthrough_merges.fetch_add(1, std::memory_order_relaxed);
    merge_passthrough_rows.fetch_add(passed, std::memory_order_relaxed);
}

// The clusters of a Merge (MergeClusters, exact.hpp). A Merge's cluster is
// one task (tasks_of splits only an And or a Not), so the polygons it wrote
// are its task's part. `holder` names, per raw row the merge took out before
// clustering, the row it lies inside (empty when none was taken out); the
// chain ends at a row that was clustered; it is rewritten in place to the
// cluster each held row joins. Work: one pass over the rows and the parts'
// owner columns, and a sort of each cluster's rows (threads). Memory: what
// MergeClusters keeps; transient 4 B per cluster, and 4 B per path when a
// row is held or a hull has holes.
void record_clusters(const geometry::LayerPolygons& a, const std::vector<Item>& items,
                     const std::vector<std::vector<int32_t>>& members, const std::vector<size_t>& cluster_tasks,
                     const std::vector<geometry::LayerPolygons>& parts, std::vector<int32_t>& holder,
                     const std::vector<uint8_t>& sorted, MergeClusters& out) {
    const size_t n = a.paths.size();
    const size_t nc = members.size();
    auto is_hull = [](const geometry::LayerPolygons& set, size_t k) {
        return static_cast<size_t>(geometry::topology::normalize_owner_index(set.owner_idx[k], set.paths.size(), k)) == k;
    };
    // THE ROW OF A HULL PATH: its rank among the hulls -- the path itself
    // when no path is a hole (no sidecar, or a sidecar of hulls only).
    std::vector<int32_t> row_of;
    if (a.has_valid_topology()) {
        bool holes = false;
        for (size_t k = 0; k < n && !holes; ++k) holes = !is_hull(a, k);
        if (holes) {
            row_of.assign(n, -1);
            int32_t next = 0;
            for (size_t k = 0; k < n; ++k) {
                if (is_hull(a, k)) row_of[k] = next++;
            }
        }
    }
    const auto row = [&](int32_t path) { return row_of.empty() ? path : row_of[static_cast<size_t>(path)]; };
    // THE HELD ROWS JOIN THE CLUSTER OF THE ROW AT THE END OF THEIR CHAIN
    // (raw rows only: a set with a sidecar has none). `holder` becomes, per
    // held row, that cluster.
    const bool held = std::any_of(holder.begin(), holder.end(), [](int32_t s) { return s >= 0; });
    if (held) {
        std::vector<int32_t> cluster_of_path(n, -1);
        for (size_t c = 0; c < nc; ++c) {
            for (int32_t k : members[c]) cluster_of_path[static_cast<size_t>(items[k].paths[0])] = static_cast<int32_t>(c);
        }
        std::vector<int32_t> top(holder);  // the chains read the holders as found
        for (size_t r = 0; r < n; ++r) {
            if (top[r] < 0) continue;
            int32_t s = top[r];
            while (top[static_cast<size_t>(s)] >= 0) s = top[static_cast<size_t>(s)];
            holder[r] = cluster_of_path[static_cast<size_t>(s)];
            if (holder[r] < 0) throw std::logic_error("exact merge: a held row's holder is in no cluster");
        }
    }
    out.start.assign(nc + 1, 0);
    out.outputs.assign(nc, 0);
    out.degenerate.assign(nc, 0);
    for (size_t c = 0; c < nc; ++c) out.start[c + 1] = static_cast<int32_t>(members[c].size());
    if (held) {
        for (int32_t c : holder) {
            if (c >= 0) ++out.start[static_cast<size_t>(c) + 1];
        }
    }
    std::partial_sum(out.start.begin(), out.start.end(), out.start.begin());
    out.rows.assign(static_cast<size_t>(out.start[nc]), 0);
    std::vector<int32_t> fill(out.start.begin(), out.start.end() - 1);
    for (size_t c = 0; c < nc; ++c) {
        if (cluster_tasks[c + 1] - cluster_tasks[c] != 1) {
            throw std::logic_error("exact merge: a cluster is not one task");
        }
        for (int32_t k : members[c]) {
            const int32_t path = items[k].paths[0];
            out.rows[static_cast<size_t>(fill[c]++)] = row(path);
            const auto& ring = a.paths[static_cast<size_t>(path)];
            if (ring.size() < 3 || Clipper2Lib::Area(ring) == 0) out.degenerate[c] = 1;
        }
        const auto& part = parts[cluster_tasks[c]];
        for (size_t k = 0; k < part.paths.size(); ++k) {
            if (is_hull(part, k)) ++out.outputs[c];
        }
    }
    for (size_t r = 0; held && r < n; ++r) {
        if (holder[r] >= 0) out.rows[static_cast<size_t>(fill[static_cast<size_t>(holder[r])]++)] = static_cast<int32_t>(r);
    }
    const auto clusters = static_cast<int64_t>(nc);
#pragma omp parallel for schedule(dynamic, 4096) if (clusters > 16384)
    for (int64_t c = 0; c < clusters; ++c) {
        std::sort(out.rows.begin() + out.start[static_cast<size_t>(c)], out.rows.begin() + out.start[static_cast<size_t>(c) + 1]);
    }
    // THE ROWS THAT PASSED THROUGH (Inside in `sorted`) are clusters of one
    // row and one polygon each, put where interleave_sorted puts them: before
    // a passed row k, every cluster whose first path is below k.
    const auto inside = static_cast<uint8_t>(PieceVerdict::Inside);
    const auto passed = static_cast<size_t>(std::count(sorted.begin(), sorted.end(), inside));
    if (passed == 0) return;
    MergeClusters all;
    all.start.reserve(nc + passed + 1);
    all.rows.reserve(out.rows.size() + passed);
    all.outputs.reserve(nc + passed);
    all.degenerate.reserve(nc + passed);
    size_t c = 0;
    const auto emit = [&](size_t from) {
        all.rows.insert(all.rows.end(), out.rows.begin() + out.start[from], out.rows.begin() + out.start[from + 1]);
        all.start.push_back(static_cast<int32_t>(all.rows.size()));
        all.outputs.push_back(out.outputs[from]);
        all.degenerate.push_back(out.degenerate[from]);
    };
    for (size_t k = 0; k < n; ++k) {
        if (sorted[k] != inside) continue;
        while (c < nc && static_cast<size_t>(items[static_cast<size_t>(members[c][0])].paths[0]) < k) emit(c++);
        all.rows.push_back(row(static_cast<int32_t>(k)));
        all.start.push_back(static_cast<int32_t>(all.rows.size()));
        all.outputs.push_back(1);
        all.degenerate.push_back(0);
    }
    while (c < nc) emit(c++);
    out = std::move(all);
}

// exact_boolean_split, and for a Merge with `clusters` its clusters too
// (exact_merge_with_clusters).
geometry::LayerPolygons split_boolean(const geometry::LayerPolygons& a,
                                      const geometry::LayerPolygons* b,
                                      ExactOp op, uint32_t layer_key,
                                      geometry::LayerPolygons* merged_view,
                                      bool* view_differs,
                                      const std::vector<uint8_t>* answered, Cancellation cancel,
                                      MergeClusters* clusters) {
    cancel.checkpoint();
    if (clusters != nullptr && op != ExactOp::Merge) {
        throw std::invalid_argument("exact boolean: clusters are handed back by a Merge only");
    }
    if (is_merge(op)) b = nullptr;
    if (view_differs != nullptr) *view_differs = false;
    const bool want_view = merged_view != nullptr && op != ExactOp::Merge;
    // RECTANGLES OF A SORTED FIRST (bridge/piece_sort.hpp): one wholly inside
    // B or wholly outside it is answered as it stands and never clustered, so
    // the clusters -- and their Clipper2 calls and memory -- hold only what a
    // boundary of B crosses.
    std::vector<uint8_t> sorted;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not)) {
        sorted = sort_rectangle_pieces(a, *b);
    }
    // AND PIECES OF A FAR FROM B, in a union: one whose box meets no polygon
    // of B is answered as it stands (bridge/piece_sort.hpp, pieces_apart), so
    // a union's work and memory are those of the part of A that B comes near.
    if (b != nullptr && op == ExactOp::Or) sorted = pieces_apart(a, *b);
    // AND PIECES OF B FAR FROM A, in an intersection or a difference: a
    // polygon of B whose box meets no polygon box of A takes no area from A
    // and gives none to `A & B`, so it never becomes an item. Without this,
    // every polygon of B was an item and then a cluster of its own: measured
    // on a GF180 caravel (caravel_180014fb, deep), SB.4's `sab_out_otp &
    // contact` -- 1,019 polygons against 8.4 million merged contacts --
    // rose 8.0 GB inside the boolean, and on caravel_180056c6 (13.76 million
    // contacts) it passed a 12 GiB cap; with this sort it rises 0.4 and
    // 0.7 GB. Now the items, clusters and tasks are those of B's pieces A
    // comes near. Only when B has more paths than
    // A: the sort indexes A's polygon boxes, which for a large A against a
    // small B (`contacts & comp`) would cost more than B's few items.
    std::vector<uint8_t> b_apart;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not) && b->paths.size() > a.paths.size()) {
        b_apart = pieces_apart(*b, a);
    }
    // ROWS THE CALLER ANSWERED, in a positive merge: they take the sorted
    // rectangles' way -- no item, no cluster, copied back at their own index
    // by interleave_sorted -- which keeps the answer's order the one the
    // union would have given them (each touches nothing, so each would have
    // been a cluster of its own, in path order).
    if (answered != nullptr && (op == ExactOp::MergePositive || op == ExactOp::MergePositiveEach)) {
        if (answered->size() != a.paths.size()) {
            throw std::invalid_argument("exact boolean: one answered flag per path is needed");
        }
        sorted.assign(a.paths.size(), static_cast<uint8_t>(PieceVerdict::Open));
        for (size_t k = 0; k < sorted.size(); ++k) {
            cancel.checkpoint();
            if ((*answered)[k] != 0) sorted[k] = static_cast<uint8_t>(PieceVerdict::Inside);
        }
    }
    // AND IN A MERGE OF RAW ROWS, a rectangle inside another row is dropped
    // before the union: it adds nothing to it when no row winds negatively,
    // i.e. no ring crosses itself (rectangles_inside_other_rows states the
    // precondition and what a self-crossing ring does).
    std::vector<uint8_t> absorbed;
    std::vector<int32_t> holder;
    if (op == ExactOp::Merge) absorbed = rectangles_inside_other_rows(a, clusters != nullptr ? &holder : nullptr);
    for (auto* flags : {&sorted, &absorbed, &b_apart}) {
        cancel.checkpoint();
        if (std::all_of(flags->begin(), flags->end(), [](uint8_t v) {
                return v == static_cast<uint8_t>(PieceVerdict::Open);
            })) {
            std::vector<uint8_t>().swap(*flags);
        }
    }
    cancel.checkpoint();
    std::vector<Item> all_items;
    add_items(a, false, all_items,
              !sorted.empty() ? &sorted : !absorbed.empty() ? &absorbed : nullptr, cancel);
    if (b != nullptr) add_items(*b, true, all_items, !b_apart.empty() ? &b_apart : nullptr, cancel);
    std::vector<uint8_t> gone(all_items.size(), 0);
    std::vector<int32_t> paired;
    if (b != nullptr) {
        const Inputs probe{a, b, all_items, op};
        paired = pair_identical(probe, gone);
    }
    // NOTHING PAIRED (always so in a merge): the items are all of them, taken
    // over rather than copied -- a copy held every item's path list twice
    // through the whole boolean.
    std::vector<Item> items;
    if (paired.empty()) {
        items = std::move(all_items);
        all_items = std::vector<Item>();
    } else {
        items.reserve(all_items.size());
        for (size_t k = 0; k < all_items.size(); ++k) {
            cancel.checkpoint();
            if (!gone[k]) items.push_back(all_items[k]);
        }
    }
    std::vector<int32_t> root;
    if (op == ExactOp::MergePositiveEach) {
        root.resize(items.size());
        std::iota(root.begin(), root.end(), 0);
    } else {
        root = cluster_of(items, cancel);
    }

    // CLUSTERS IN ORDER OF FIRST APPEARANCE, so the answer's order is the
    // same at every thread count.
    std::vector<int32_t> slot(root.size(), -1);
    std::vector<std::vector<int32_t>> members;
    for (size_t k = 0; k < root.size(); ++k) {
        cancel.checkpoint();
        int32_t& s = slot[root[k]];
        if (s < 0) {
            s = static_cast<int32_t>(members.size());
            members.emplace_back();
        }
        members[s].push_back(static_cast<int32_t>(k));
    }
    // THE LONE RECTANGLES OF A MERGE PASS THROUGH (pass_lone_rectangles):
    // no task, no part; interleave_sorted copies them back.
    if (op == ExactOp::Merge && merge_passthrough_enabled.load(std::memory_order_relaxed)) {
        pass_lone_rectangles(a, b, items, absorbed, holder, members, sorted, cancel);
    }
    std::vector<Task> tasks;
    tasks.reserve(members.size());
    const bool a_polygons = a.has_valid_topology();
    std::vector<size_t> cluster_tasks(1, 0);
    cluster_tasks.reserve(members.size() + 1);
    const Inputs split_inputs{a, b, items, op};
    for (const auto& m : members) {
        cancel.checkpoint();
        tasks_of(split_inputs, m, a_polygons, tasks);
        cluster_tasks.push_back(tasks.size());
    }
    const size_t nt = tasks.size();
    // THE TASKS' WORK IS THEIR VERTICES, not their items: each task copies
    // the paths it lists into its own Clipper2 call. On IHP's OpenTestChip,
    // `nact_fet & gatpoly` left 1,661 items after the rectangle sort, in
    // 1,224 tasks that each list one diffusion box against two poly combs of
    // 15,646 vertices -- 29 s, all of it on one thread, because the loop
    // below opened its threads only past 2,048 items. So the loop opens on
    // the listed vertices too, the largest tasks start first, and a chunk is
    // small enough that a few heavy tasks spread over every thread. The
    // answer cannot change: each task writes its own part, and the parts are
    // assembled in task order whatever ran where.
    // Work: one pass over the listings. Memory: 8 B per task.
    std::vector<int64_t> task_vertices(nt, 0);
    int64_t listed_vertices = 0;
    for (size_t k = 0; k < nt; ++k) {
        cancel.checkpoint();
        for (int32_t m : tasks[k].a) task_vertices[k] += vertices_of(split_inputs, items[m]);
        for (int32_t m : tasks[k].b) task_vertices[k] += vertices_of(split_inputs, items[m]);
        listed_vertices += task_vertices[k];
    }
    std::vector<size_t> order(nt);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t x, size_t y) { return task_vertices[x] > task_vertices[y]; });
    // 65,536 listed vertices: about a millisecond of Clipper2 work, past
    // which opening the threads costs nothing that shows.
    constexpr int64_t kParallelVertices = int64_t{1} << 16;
    const bool parallel_tasks = nt > 1 && (items.size() > 2048 || listed_vertices > kParallelVertices);
    const int task_chunk = static_cast<int>(std::clamp<size_t>(
        nt / (8 * static_cast<size_t>(std::max(1, omp_get_max_threads()))), 1, 64));
    std::vector<geometry::LayerPolygons> parts(nt);
    std::vector<std::unique_ptr<geometry::LayerPolygons>> views(want_view ? nt : 0);
    std::exception_ptr failure;
    // B POLYGONS WITH MANY HOLES, their holes indexed, so that a task reads
    // only the holes near its A items (b_paths_near).
    // Memory: 8 B per B item for the slots once one is indexed.
    HoleIndexes hole_indexes;
    if (b != nullptr && (op == ExactOp::And || op == ExactOp::Not) && nt > 1) {
        size_t first_b = 0;
        while (first_b < items.size() && !items[first_b].from_b) ++first_b;
        for (size_t k = first_b; k < items.size(); ++k) {
            cancel.checkpoint();
            std::unique_ptr<BoxGrid> grid = hole_index_of(*b, items[k]);
            if (grid == nullptr) continue;
            if (hole_indexes.slots.empty()) {
                hole_indexes.first_item = first_b;
                hole_indexes.slots.resize(items.size() - first_b);
            }
            hole_indexes.slots[k - first_b] = std::move(grid);
        }
    }
    const Inputs in{a, b, items, op, hole_indexes.slots.empty() ? nullptr : &hole_indexes};

    // Giant positive merges first, each in bands across the threads (see
    // merge_positive_in_bands); the loop below then skips them.
    constexpr size_t kBandItems = 1024;
    std::vector<uint8_t> banded(nt, 0);
    if (op == ExactOp::MergePositive && omp_get_max_threads() > 1) {
        for (size_t k = 0; k < nt; ++k) {
            cancel.checkpoint();
            if (tasks[k].a.size() < kBandItems) continue;
            merge_positive_in_bands(in, tasks[k], parts[k]);
            banded[k] = 1;
        }
    }

    // THE REST, HEAVY TASKS BOUNDED (heavy_task_vertex_budget). A task is
    // heavy when it lists more than budget / (2 x threads) vertices; the
    // heavy ones (the front of `order`) go one at a time to the first
    // heavy_task_threads threads only, under the vertex budget
    // (LargeUnionQueue). A thread that finds no room takes a chunk of light
    // tasks meanwhile and waits only when none is left; the other threads take
    // light tasks and stop when none is left. So the heavy tasks' transient
    // memory stays within the budget (or one larger task, alone), their freed
    // memory in a few threads' arenas, and the light tasks in flight list at
    // most half a budget. The answer cannot change: every task writes its own
    // part, whatever ran where and when. Memory: 8 B per heavy task.
    order.erase(std::remove_if(order.begin(), order.end(), [&](size_t k) { return banded[k] != 0; }),
                order.end());
    const uint64_t heavy_budget = heavy_task_vertex_budget.load(std::memory_order_relaxed);
    const auto heavy_above = static_cast<int64_t>(
        heavy_budget / (2 * static_cast<uint64_t>(std::max(1, omp_get_max_threads()))));
    const size_t first_light = static_cast<size_t>(
        std::partition_point(order.begin(), order.end(),
                             [&](size_t k) { return task_vertices[k] > heavy_above; }) -
        order.begin());
    std::vector<uint64_t> heavy_cost(first_light);
    for (size_t t = 0; t < first_light; ++t) heavy_cost[t] = static_cast<uint64_t>(task_vertices[order[t]]);
    LargeUnionQueue heavy(std::move(heavy_cost), heavy_budget);
    std::atomic<size_t> next_light{first_light};
    const uint32_t heavy_threads = std::max<uint32_t>(heavy_task_threads.load(std::memory_order_relaxed), 1);
    const auto run_at = [&](size_t t) {
        if (cancel.stopped()) return;
        try {
            cancel.checkpoint();
            const size_t k = order[t];
            run_task(in, tasks[k], parts[k], want_view ? &views[k] : nullptr);
            cancel.checkpoint();
        } catch (...) {
#pragma omp critical(davinci_bridge_exact_failure)
            if (!failure) failure = std::current_exception();
        }
    };
#pragma omp parallel if (parallel_tasks)
    {
        // thread 0 always exists, so some thread takes the heavy tasks
        const bool takes_heavy = static_cast<uint32_t>(omp_get_thread_num()) < heavy_threads;
        for (;;) {
            bool heavy_left = false;
            const int64_t item = takes_heavy ? heavy.take(heavy_left) : -1;
            if (item >= 0) {
                run_at(static_cast<size_t>(item));
                heavy.finish(item);
                continue;
            }
            const size_t first = next_light.fetch_add(static_cast<size_t>(task_chunk), std::memory_order_relaxed);
            if (first < order.size()) {
                for (size_t t = first; t < std::min(first + task_chunk, order.size()); ++t) run_at(t);
                continue;
            }
            if (!heavy_left) break;  // never set on a thread that takes no heavy task
            heavy.wait_for_room();
        }
    }
    if (static_cast<uint64_t>(listed_vertices) >= kTrimFreedPagesVertices && first_light > 0) malloc_trim(0);
    if (failure) std::rethrow_exception(failure);
    cancel.checkpoint();
    // the task lists are spent: released before the answer is put together
    std::vector<Task>().swap(tasks);
    if (clusters != nullptr) record_clusters(a, items, members, cluster_tasks, parts, holder, sorted, *clusters);
    if (!sorted.empty()) {
        // kept as they stand: outside B for `-` and `|`; inside it for `&`,
        // and the rows a positive merge's caller answered (marked Inside)
        const bool outside_kept = op == ExactOp::Not || op == ExactOp::Or;
        interleave_sorted(a, sorted, outside_kept ? PieceVerdict::Outside : PieceVerdict::Inside,
                          items, members, cluster_tasks, parts, views);
    }
    // Identical pairs touch nothing else: each is a polygon of both merged
    // operands, so no other polygon of either meets it, even at a point.
    if (!paired.empty() && (op == ExactOp::And || op == ExactOp::Or)) {
        const Inputs whole{a, b, all_items, op};
        parts.emplace_back();
        for (int32_t k : paired) copy_item(whole, all_items[k], parts.back());
    }
    const bool any = std::any_of(views.begin(), views.end(),
                                 [](const auto& v) { return v != nullptr; });
    if (any) {
        *merged_view = assemble(parts, &views, layer_key, true, cancel);
        if (view_differs != nullptr) *view_differs = true;
    }
    return assemble(parts, nullptr, layer_key, false, cancel);
}

}  // namespace

geometry::LayerPolygons exact_boolean_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs,
                                            const std::vector<uint8_t>* answered, Cancellation cancel) {
    return split_boolean(a, b, op, layer_key, merged_view, view_differs, answered, cancel, nullptr);
}

// The merge's own clusters travel with its answer, as the release before's
// merge carried its group table with its rings (python/davinci/_command_bodies/
// layer.py:488-578 at 1b77c2bf; :604-617 at 7e98fa4d): a caller that carries a
// per-row column through the merge reads the clusters instead of walking the
// answer against the rows again.
geometry::LayerPolygons exact_merge_with_clusters(const geometry::LayerPolygons& a, uint32_t layer_key,
                                                  MergeClusters& clusters, Cancellation cancel) {
    if (a.paths.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("exact merge: more rows than an int32 numbers");
    }
    clusters = MergeClusters{};
    return split_boolean(a, nullptr, ExactOp::Merge, layer_key, nullptr, nullptr, nullptr, cancel, &clusters);
}

std::pair<uint64_t, uint64_t> merge_passthrough_counts() {
    return {merge_passthrough_merges.load(std::memory_order_relaxed),
            merge_passthrough_rows.load(std::memory_order_relaxed)};
}

bool set_merge_passthrough(bool enabled) {
    return merge_passthrough_enabled.exchange(enabled, std::memory_order_relaxed);
}

namespace {

// THE SEEDS AND THE ROWS THAT CAN CUT THEIR EDGES NEAR A PARTNER: what
// rows_within_reach answers without the clusters (bridge/exact.hpp).
//
// The seeds alone cover, in the reach zone, what the whole merge covers;
// but a merge also puts a vertex on an edge wherever another row's edge
// crosses or touches it, rounded to the grid -- and a vertex rounded even
// OUTSIDE the zone tilts the edge's part inside it (a sloped edge crossing a
// row the seeds left out ends at a different grid point). Every such row has
// a box meeting the box of the edge it cuts. So with the seeds come the rows
// whose box meets the box of a SLOPED seed edge that enters the zone (its box
// meets a grown partner edge box): then every edge in the zone lies, in the
// merge of the returned rows, where the whole merge puts it. An axis-parallel
// edge needs none -- a crossing on it rounds to a point of its own line -- and
// leaving them out keeps a long implant edge, whose box would meet millions
// of rows, out of the index.
// The rows added lie wholly outside the zone (else they were seeds), so
// their own edges and the vertices on them are never read near a partner.
//
// Inputs: the rows (`topology` says whether holes are owned by hulls), one
// box per row in hull order, the seed flag per row, and the grid of the
// grown partner edge boxes. Returned: the rows, ascending. Work: one pass
// over the paths, one box query per seed edge, one per other row (threads);
// memory 4 B per path (its row), 1 B per row (flag), 32 B per sloped seed
// edge in the zone plus the grid over those boxes, transient.
std::vector<int64_t> seeds_and_their_cutters(const geometry::LayerPolygons& rows, bool topology,
                                             const std::vector<Box>& boxes,
                                             const std::vector<uint8_t>& seed,
                                             const BoxGrid& near) {
    const size_t n = rows.paths.size();
    const size_t row_count = boxes.size();
    auto hull_of = [&](size_t k) {
        return topology
                   ? static_cast<size_t>(geometry::topology::normalize_owner_index(rows.owner_idx[k], n, k))
                   : k;
    };
    // the row of every hull path, in the order `boxes` holds them
    std::vector<int32_t> row_of(n, -1);
    int32_t next_row = 0;
    for (size_t k = 0; k < n; ++k) {
        if (hull_of(k) == k) row_of[k] = next_row++;
    }
    const auto meets = [](const BoxGrid& grid, const GridBox& b) {
        return !grid.for_each_meeting(b, [](uint32_t) { return false; });
    };
    // the boxes of the seeds' edges (hulls and holes) that enter the zone
    std::vector<GridBox> cut_boxes;
    for (size_t k = 0; k < n; ++k) {
        const int32_t r = row_of[hull_of(k)];
        if (r < 0 || !seed[static_cast<size_t>(r)]) continue;
        const Path64& path = rows.paths[k];
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& p = path[v];
            const Point64& q = path[(v + 1) % path.size()];
            // an axis-parallel edge keeps its line: a crossing rounds to a
            // point still on it, wherever it lies
            if (p.x == q.x || p.y == q.y) continue;
            const GridBox edge_box{std::min(p.x, q.x), std::min(p.y, q.y), std::max(p.x, q.x),
                                   std::max(p.y, q.y)};
            if (meets(near, edge_box)) cut_boxes.push_back(edge_box);
        }
    }
    std::vector<uint8_t> taken(seed);
    if (!cut_boxes.empty() && !box_grid_fits(cut_boxes.size())) {
        taken.assign(row_count, 1);  // more edges than one grid holds: every row
    } else if (!cut_boxes.empty()) {
        const BoxGrid cutters(std::move(cut_boxes));
        const auto count = static_cast<int64_t>(row_count);
#pragma omp parallel for schedule(dynamic, 4096) if (count > 16384)
        for (int64_t r = 0; r < count; ++r) {
            const auto at = static_cast<size_t>(r);
            if (taken[at]) continue;
            const Box& b = boxes[at];
            taken[at] = meets(cutters, GridBox{b.x0, b.y0, b.x1, b.y1}) ? 1 : 0;
        }
    }
    std::vector<int64_t> out;
    for (size_t r = 0; r < row_count; ++r) {
        if (taken[r]) out.push_back(static_cast<int64_t>(r));
    }
    return out;
}

}  // namespace

std::vector<int64_t> rows_within_reach(const geometry::LayerPolygons& rows,
                                       const geometry::LayerPolygons& partner, int64_t reach,
                                       int64_t most, bool whole_clusters, int64_t sloped_reach) {
    if (reach < 0) throw std::invalid_argument("bridge: a negative reach");
    if (sloped_reach < 0) sloped_reach = reach;
    // The rows: each hull with its holes, in path order (the Region's row
    // order); its box is the hull's, which is the box of its keyhole ring.
    const size_t n = rows.paths.size();
    const bool topology = rows.has_valid_topology();
    std::vector<Box> boxes;
    for (size_t k = 0; k < n; ++k) {
        if (topology && static_cast<size_t>(geometry::topology::normalize_owner_index(
                            rows.owner_idx[k], n, k)) != k) {
            continue;
        }
        boxes.push_back(box_of(rows.paths[k]));
    }
    const size_t row_count = boxes.size();
    if (row_count >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("bridge: more than 2^31 rows in one reach");
    }
    // Every edge of the partner, its box grown by the reach (a sloped edge's
    // by its own: the square metric's region reaches farther along an axis).
    std::vector<GridBox> reach_boxes;
    for (const Path64& path : partner.paths) {
        for (size_t v = 0; v < path.size(); ++v) {
            const Point64& p = path[v];
            const Point64& q = path[(v + 1) % path.size()];
            if (p == q) continue;
            const int64_t grow = (p.x == q.x || p.y == q.y) ? reach : sloped_reach;
            reach_boxes.push_back(GridBox{std::min(p.x, q.x) - grow, std::min(p.y, q.y) - grow,
                                          std::max(p.x, q.x) + grow, std::max(p.y, q.y) + grow});
        }
    }
    std::vector<int64_t> out;
    if (reach_boxes.empty() || row_count == 0) return out;
    // Every row, which the caller reads as "merge the whole receiver".
    auto every_row = [&] {
        out.resize(row_count);
        std::iota(out.begin(), out.end(), int64_t{0});
    };
    if (!box_grid_fits(reach_boxes.size())) {  // too many partner edges for one grid
        every_row();
        return out;
    }
    const BoxGrid near(std::move(reach_boxes));
    // 1. The rows a partner edge can reach: their box meets a grown edge box.
    // Under a bound the threads count what they seed, in batches so the
    // shared counter is touched once per batch rather than once per row;
    // a row is still asked until the count read there passes the bound, so
    // the total is exact unless the bound was passed.
    constexpr int64_t kSeedBatch = 256;
    std::vector<uint8_t> seed(row_count, 0);
    std::atomic<int64_t> seeded{0};
    const bool bounded = most >= 0;
    const auto count = static_cast<int64_t>(row_count);
#pragma omp parallel if (count > 16384)
    {
        int64_t batch = 0;
#pragma omp for schedule(dynamic, 4096)
        for (int64_t r = 0; r < count; ++r) {
            if (bounded && seeded.load(std::memory_order_relaxed) > most) continue;
            const Box& b = boxes[static_cast<size_t>(r)];
            const bool met =
                !near.for_each_meeting(GridBox{b.x0, b.y0, b.x1, b.y1}, [](uint32_t) { return false; });
            seed[static_cast<size_t>(r)] = met ? 1 : 0;
            if (met && bounded && ++batch == kSeedBatch) {
                seeded.fetch_add(batch, std::memory_order_relaxed);
                batch = 0;
            }
        }
        if (batch != 0) seeded.fetch_add(batch, std::memory_order_relaxed);
    }
    if (bounded && seeded.load() > most) {
        every_row();
        return out;
    }
    if (std::none_of(seed.begin(), seed.end(), [](uint8_t s) { return s != 0; })) return out;
    if (!whole_clusters) return seeds_and_their_cutters(rows, topology, boxes, seed, near);
    // 2. Every row of a cluster holding a seed: the merge unions a cluster as
    // one, so these rows merge into exactly the polygons the whole merge
    // makes of them.
    const std::vector<int32_t> cluster =
        cluster_boxes(row_count, [&](size_t k) -> const Box& { return boxes[k]; });
    std::vector<uint8_t> hot(row_count, 0);
    for (size_t r = 0; r < row_count; ++r) {
        if (seed[r]) hot[static_cast<size_t>(cluster[r])] = 1;
    }
    for (size_t r = 0; r < row_count; ++r) {
        if (hot[static_cast<size_t>(cluster[r])]) out.push_back(static_cast<int64_t>(r));
    }
    return out;
}

// ================================================================ spans

namespace {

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
int side_of_line(const Point64& p, const Point64& q, const Point64& r) {
    const __int128 cross = static_cast<__int128>(q.x - p.x) * (r.y - p.y) -
                           static_cast<__int128>(q.y - p.y) * (r.x - p.x);
    return (cross > 0) - (cross < 0);
}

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

// The scratch of ring_crosses_itself, kept by each thread across rings.
struct SelfCrossingScratch {
    Path64 ring;                   // the ring without repeated points, when it had any
    std::vector<uint32_t> order;   // edges by lowest x
    std::vector<std::pair<Point64, uint32_t>> contacts;  // (point, pass code)
};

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

// A ring that meets itself, as pieces that do not: its own NonZero union
// (outers counter-clockwise, holes clockwise), so every point winds 0 or +1
// and the ring's footprint is the set of points it winds around at all.
void resolve_ring(const Path64& ring, Paths64& pieces) {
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

// A cluster of at least this many rings, every one a positive rectangle, is
// coalesced (coalesce_rectangles) before its union. A smaller one's union is
// cheap already -- on basilisk's Metal1 pin the 1,990 clusters of 17 to 256
// rectangles took 0.3 thread-seconds -- and every coalesced cluster may start
// its rings at another vertex (end_at_lowest_leftmost), so only the clusters
// where the union's cost lies are coalesced. A test changes it
// (set_coalesced_cluster_rings) to reach small scenes, or raises it past every
// cluster to compare the answer with the members' own union.
std::atomic<uint32_t> coalesced_cluster_rings{256};

// Clusters of at least this many rings use the existing vertex-budgeted
// queue; smaller clusters share a queue with chunks sized by vertex work.
constexpr uint32_t kSingleClusterRings = 1024;

// The input vertices merge_spans' large unions (the clusters handed out one
// at a time and the giants' last passes) may hold at once; a test changes it
// (set_large_union_vertex_budget) to reach the waits with a small scene.
std::atomic<uint64_t> large_union_vertex_budget{uint64_t{4} << 20};

// Every worker may take a large union; the measured vertex cost and budget
// bound concurrent input. Tests may restrict the first workers explicitly.
// The maximum value means the whole team, independent of its size.
std::atomic<uint32_t> large_union_threads{std::numeric_limits<uint32_t>::max()};

// THE UNION'S INPUT FOR A RECTANGLE CLUSTER: when every member is a positive
// rectangle, `subject` is set to the coalesced rectangles as counter-clockwise
// paths; otherwise it is left empty and the caller reads the members as they
// are. Input as covering_rectangle (`read(m, path)` writes member m as the
// union reads it; `scratch` is reused). Memory: 32 B per member for the boxes,
// then the coalesced paths. O(count log count).
template <typename Read>
void rectangle_subject(uint32_t count, const Read& read, Path64& scratch, Paths64& subject) {
    std::vector<Box> boxes(count);
    for (uint32_t m = 0; m < count; ++m) {
        read(m, scratch);
        if (!is_positive_rectangle(scratch)) return;
        boxes[m] = box_of(scratch);
    }
    coalesce_rectangles(boxes);
    subject.reserve(boxes.size());
    for (const Box& b : boxes) {
        subject.push_back(Path64{Point64(b.x0, b.y0), Point64(b.x1, b.y0), Point64(b.x1, b.y1), Point64(b.x0, b.y1)});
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

// Clusters of at least banded_cluster_rings rings are merged in bands
// (merge_rings_in_bands), one band per band_rings rings. Below it the last
// pass over the bands' answers can cost as much as the one union it
// replaces: a cluster that barely shrinks (OpenTestChip's Metal1, 42,837
// rings) gains nothing from the bands and pays the pass again. With the
// strips' size below this one (strip_merge_rings), the bands merge only a
// cluster whose sloped edges leave the strips too few seams. A test lowers
// both (set_band_merge_rings) to reach the bands with a small scene.
std::atomic<uint32_t> banded_cluster_rings{131072};
std::atomic<uint32_t> band_rings{16384};

// How many clusters were merged in two bands or more, and how many band
// cuts were moved off their even ring count to keep a polygon's rings in one
// band: a test reads them (band_merge_counts).
std::atomic<uint64_t> band_merges{0};
std::atomic<uint64_t> band_cuts_moved{0};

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
                clipper.AddSubject(subject);
                Paths64().swap(subject);
                clipper.Execute(Clipper2Lib::ClipType::Union, Clipper2Lib::FillRule::NonZero,
                                band_out[static_cast<size_t>(b)]);
                clipper.Clear();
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
std::atomic<uint32_t> strip_merge_rings{uint32_t{1} << 15};

// A strip merge needs at least this many seams; with fewer (sloped edges
// covering the cluster's width leave no x for a seam) the cluster goes to
// the bands, whose passes run in parallel, rather than to one union of all
// its rings over a strip or two.
constexpr size_t kFewestStripSeams = 4;

// How many clusters were cut in strips: a test reads it (strip_merges_cut)
// to tell the strips from the bands' fallback.
std::atomic<uint64_t> strip_merges_cut{0};

// How many clusters the strips could not glue and the bands merged
// instead (the safety net of merge_spans), and their rings in all; the
// Python entry points read both around each merge to warn, and a test
// reads them (strip_merge_fallbacks_count, strip_merge_fallback_rings_count).
// Zero on every input known so far.
std::atomic<uint64_t> strip_merge_fallbacks{0};
std::atomic<uint64_t> strip_merge_fallback_rings{0};

// FOR TESTS ONLY (set_strip_seam_fault): the glue refuses every cluster,
// so that a test reaches the safety net.
std::atomic<bool> strip_seam_fault{false};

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
                const int64_t x0 = left(s), x1 = right(s);
                Paths64 clip{Path64{Point64(x0, y_low - 1), Point64(x1, y_low - 1), Point64(x1, y_high + 1),
                                    Point64(x0, y_high + 1)}};
                clipper.AddSubject(subject);
                Paths64().swap(subject);
                clipper.AddClip(clip);
                Paths64 cut;
                clipper.Execute(Clipper2Lib::ClipType::Intersection, Clipper2Lib::FillRule::NonZero, cut);
                clipper.Clear();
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
            rectangle_subject(end - begin, [&](uint32_t m, Path64& path) {
                const uint32_t ring = members[begin + m];
                span_path(rings, first[ring], rings.sizes[ring], is_forward(ring), path);
            }, scratch, subject);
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
bool segment_meets_box(const Point64& p, const Point64& q, const Box& b) {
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

}  // namespace

bool exact_split_spans_by_reach(const RingSpans<int32_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline, geometry::LayerPolygons* within_rows) {
    return split_spans_by_reach(rings, partner, most_reached, layer_key, far_rows, reached, by_outline,
                                within_rows);
}

bool exact_split_spans_by_reach(const RingSpans<int64_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline, geometry::LayerPolygons* within_rows) {
    return split_spans_by_reach(rings, partner, most_reached, layer_key, far_rows, reached, by_outline,
                                within_rows);
}

geometry::LayerPolygons exact_merge_spans(const RingSpans<int32_t>& rings, uint32_t layer_key) {
    return merge_spans(rings, layer_key);
}

geometry::LayerPolygons exact_merge_spans(const RingSpans<int64_t>& rings, uint32_t layer_key) {
    return merge_spans(rings, layer_key);
}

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
