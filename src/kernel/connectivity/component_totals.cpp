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

#include "connectivity/component_columns.hpp"

#include "api/polygon_set.hpp"
#include "bridge/box_grid.hpp"
#include "bridge/exact.hpp"
#include "bridge/rings.hpp"
#include "geometry/reference_perimeter.hpp"
#include "port/p5/graph_columns.hpp"
#include "port/p5/stack_columns.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace davinci::connectivity {

namespace {

// One edge crossed by a sweep: at sweep position `at` the winding of the
// elementary intervals [lo, hi) (indices into the sorted distinct cross
// coordinates) changes by `delta`.
struct SweepEdge {
    int64_t at;
    uint32_t lo;
    uint32_t hi;
    int32_t delta;
};

// WINDING NUMBERS OVER ELEMENTARY INTERVALS with lazy range addition.
//
// Per node: `low`, the smallest winding in the node; `at_low`, the total
// length of its intervals at that winding; `runs`, how many maximal runs of
// intervals lie ABOVE it; whether its first / last interval lies above it.
// Adding a constant to every interval of a node changes `low` alone, so an
// addition stops at the nodes that cover its range (pending for their
// children in `pending`). The tree is stored in preorder over [0, n): the
// left child of node v covering [lo, hi) is v + 1, the right child
// v + 2 * (mid - lo), so exactly 2n - 1 nodes are used.
// Memory: 21 B per node (4 + 4 + 8 + 4 + 1).
class WindingTree {
public:
    // `lengths`: the elementary intervals' lengths, all positive.
    explicit WindingTree(const std::vector<int64_t>& lengths)
        : n_(lengths.size()),
          low_(2 * n_, 0),
          pending_(2 * n_, 0),
          at_low_(2 * n_, 0),
          runs_(2 * n_, 0),
          ends_(2 * n_, 0),
          lengths_(lengths) {
        total_ = std::accumulate(lengths.begin(), lengths.end(), int64_t{0});
        if (n_ > 0) build(0, 0, n_);
    }

    // Adds `delta` to the winding of intervals [lo, hi).
    void add(uint32_t lo, uint32_t hi, int32_t delta) {
        if (lo < hi) add(0, 0, n_, lo, hi, delta);
    }

    // The smallest winding over the whole range.
    int32_t lowest() const { return n_ ? low_[0] : 0; }

    // Whether the first and the last elementary interval are covered.
    // Precondition: lowest() >= 0.
    void ends_covered(bool& first, bool& last) const {
        if (n_ == 0) {
            first = last = false;
        } else if (low_[0] > 0) {
            first = last = true;
        } else {
            first = (ends_[0] & kFirstAbove) != 0;
            last = (ends_[0] & kLastAbove) != 0;
        }
    }

    // The covered length (winding above zero) and the number of maximal
    // covered runs. Precondition: lowest() >= 0.
    void covered(int64_t& length, int64_t& runs) const {
        if (n_ == 0) {
            length = runs = 0;
        } else if (low_[0] > 0) {
            length = total_;
            runs = 1;
        } else {
            length = total_ - at_low_[0];
            runs = runs_[0];
        }
    }

private:
    static constexpr uint8_t kFirstAbove = 1;
    static constexpr uint8_t kLastAbove = 2;

    size_t right_of(size_t v, size_t lo, size_t mid) const { return v + 2 * (mid - lo); }

    void build(size_t v, size_t lo, size_t hi) {
        if (hi - lo == 1) {
            at_low_[v] = lengths_[lo];
            return;
        }
        const size_t mid = lo + (hi - lo) / 2;
        build(v + 1, lo, mid);
        build(right_of(v, lo, mid), mid, hi);
        pull(v, v + 1, right_of(v, lo, mid));
    }

    void apply(size_t v, int32_t delta) {
        low_[v] += delta;
        pending_[v] += delta;
    }

    // A node from its two children (both up to date).
    void pull(size_t v, size_t a, size_t b) {
        const int32_t low = std::min(low_[a], low_[b]);
        int64_t at_low = 0;
        int32_t runs = 0;
        bool first_above, last_above, a_last, b_first;
        if (low_[a] == low) {
            at_low += at_low_[a];
            runs += runs_[a];
            first_above = (ends_[a] & kFirstAbove) != 0;
            a_last = (ends_[a] & kLastAbove) != 0;
        } else {  // the whole child lies above: one run
            runs += 1;
            first_above = a_last = true;
        }
        if (low_[b] == low) {
            at_low += at_low_[b];
            runs += runs_[b];
            b_first = (ends_[b] & kFirstAbove) != 0;
            last_above = (ends_[b] & kLastAbove) != 0;
        } else {
            runs += 1;
            b_first = last_above = true;
        }
        if (a_last && b_first) --runs;  // one run across the children's seam
        low_[v] = low;
        at_low_[v] = at_low;
        runs_[v] = runs;
        ends_[v] = static_cast<uint8_t>((first_above ? kFirstAbove : 0) | (last_above ? kLastAbove : 0));
    }

    void add(size_t v, size_t lo, size_t hi, uint32_t from, uint32_t to, int32_t delta) {
        if (to <= lo || hi <= from) return;
        if (from <= lo && hi <= to) {
            apply(v, delta);
            return;
        }
        const size_t mid = lo + (hi - lo) / 2;
        const size_t a = v + 1, b = right_of(v, lo, mid);
        if (pending_[v] != 0) {
            apply(a, pending_[v]);
            apply(b, pending_[v]);
            pending_[v] = 0;
        }
        add(a, lo, mid, from, to, delta);
        add(b, mid, hi, from, to, delta);
        pull(v, a, b);
    }

    size_t n_;
    std::vector<int32_t> low_;
    std::vector<int32_t> pending_;
    std::vector<int64_t> at_low_;
    std::vector<int32_t> runs_;
    std::vector<uint8_t> ends_;
    const std::vector<int64_t>& lengths_;
    int64_t total_ = 0;
};

// What one sweep answers: the swept area, and the length of the boundary
// edges that run ALONG the sweep direction (traced by the covered runs' ends
// as the sweep advances); `negative` when some point wound below zero.
// With `seams`, also where along the sweep the band's first and last
// elementary interval are covered, as (position, covered) changes in sweep
// order -- what joins a band's runs to its neighbours' (seam_overlap).
struct SweepAnswer {
    __int128 area = 0;
    __int128 along = 0;
    bool negative = false;
    std::vector<std::pair<int64_t, bool>> first_covered;
    std::vector<std::pair<int64_t, bool>> last_covered;
};

// ONE BAND OF ONE COMPONENT ON ONE AXIS: the cross coordinates in [low,
// high) (the whole axis when unbounded). `vertical` true: the vertical
// edges, swept along x, crossing y; false: the horizontal edges, swept along
// y, crossing x.
struct BandTask {
    uint32_t group;   // index into the components present
    bool vertical;
    int64_t low;
    int64_t high;
    uint64_t work;    // vertices of its component, for the order
};

// The edges of one band: every edge of the component's rings on the task's
// axis, its cross interval clipped to [low, high), with the band's distinct
// cross coordinates (the band's limits included when they are inner seams,
// so its first and last intervals end on them). `orient` holds +1 / -1 per
// ring. O(edges log edges) for the band's own edges.
void band_edges(const ComponentRings& in, const std::vector<uint64_t>& first, const std::vector<int8_t>& orient,
                const uint32_t* members, size_t count, const BandTask& task, std::vector<SweepEdge>& edges,
                std::vector<int64_t>& cross) {
    std::vector<int64_t> raw_lo, raw_hi;
    for (size_t m = 0; m < count; ++m) {
        const uint32_t r = members[m];
        const uint64_t f = first[r];
        const auto n = static_cast<uint64_t>(in.sizes[r]);
        for (uint64_t v = 0; v < n; ++v) {
            const uint64_t w = v + 1 == n ? 0 : v + 1;
            const int64_t px = ring_x(in, f + v), py = ring_y(in, f + v);
            const int64_t qx = ring_x(in, f + w), qy = ring_y(in, f + w);
            int64_t at, lo, hi;
            int32_t delta;
            if (task.vertical) {
                if (px != qx || py == qy) continue;
                // a ring made positive (counter-clockwise) has its material on
                // the LEFT of each edge: an edge going up has material at
                // smaller x, so crossing it in +x leaves the material
                at = px;
                lo = std::min(py, qy);
                hi = std::max(py, qy);
                delta = (qy > py ? -1 : 1) * orient[r];
            } else {
                if (py != qy || px == qx) continue;
                // an edge going right has its material above it: crossing it
                // in +y enters the material
                at = py;
                lo = std::min(px, qx);
                hi = std::max(px, qx);
                delta = (qx > px ? 1 : -1) * orient[r];
            }
            lo = std::max(lo, task.low);
            hi = std::min(hi, task.high);
            if (lo >= hi) continue;
            edges.push_back(SweepEdge{at, 0, 0, delta});
            raw_lo.push_back(lo);
            raw_hi.push_back(hi);
        }
    }
    cross.clear();
    cross.reserve(2 * raw_lo.size() + 2);
    cross.insert(cross.end(), raw_lo.begin(), raw_lo.end());
    cross.insert(cross.end(), raw_hi.begin(), raw_hi.end());
    if (!edges.empty()) {
        if (task.low != std::numeric_limits<int64_t>::min()) cross.push_back(task.low);
        if (task.high != std::numeric_limits<int64_t>::max()) cross.push_back(task.high);
    }
    std::sort(cross.begin(), cross.end());
    cross.erase(std::unique(cross.begin(), cross.end()), cross.end());
    for (size_t k = 0; k < edges.size(); ++k) {
        edges[k].lo = static_cast<uint32_t>(std::lower_bound(cross.begin(), cross.end(), raw_lo[k]) - cross.begin());
        edges[k].hi = static_cast<uint32_t>(std::lower_bound(cross.begin(), cross.end(), raw_hi[k]) - cross.begin());
    }
}

// One sweep over `edges` (sorted by `at` on return). `cross` holds the
// distinct cross coordinates the edges' [lo, hi) index into. With `seams`,
// the coverage changes of the first and last interval are recorded.
// O(E log E) time; the tree is 21 B per node, 2 nodes per interval.
SweepAnswer sweep(std::vector<SweepEdge>& edges, const std::vector<int64_t>& cross, bool seams) {
    SweepAnswer out;
    if (edges.empty() || cross.size() < 2) return out;
    std::sort(edges.begin(), edges.end(), [](const SweepEdge& a, const SweepEdge& b) { return a.at < b.at; });
    std::vector<int64_t> lengths(cross.size() - 1);
    for (size_t k = 0; k + 1 < cross.size(); ++k) lengths[k] = cross[k + 1] - cross[k];
    WindingTree tree(lengths);
    int64_t covered = 0, runs = 0;
    bool first_was = false, last_was = false;
    size_t e = 0;
    while (e < edges.size()) {
        const int64_t at = edges[e].at;
        for (; e < edges.size() && edges[e].at == at; ++e) tree.add(edges[e].lo, edges[e].hi, edges[e].delta);
        if (tree.lowest() < 0) {
            out.negative = true;
            return out;
        }
        tree.covered(covered, runs);
        if (seams) {
            bool first_now, last_now;
            tree.ends_covered(first_now, last_now);
            if (first_now != first_was) out.first_covered.emplace_back(at, first_now);
            if (last_now != last_was) out.last_covered.emplace_back(at, last_now);
            first_was = first_now;
            last_was = last_now;
        }
        if (e < edges.size()) {
            const __int128 step = static_cast<__int128>(edges[e].at) - at;
            out.area += step * covered;
            out.along += step * 2 * runs;
        }
    }
    return out;
}

// THE LENGTH ALONG THE SWEEP over which both `below`'s last interval and
// `above`'s first are covered: there a covered run crosses the seam between
// two bands, and each band counted an end of it on the seam that is no
// boundary. Both lists are (position, covered) changes from "uncovered",
// in sweep order. O(changes).
__int128 seam_overlap(const std::vector<std::pair<int64_t, bool>>& below,
                      const std::vector<std::pair<int64_t, bool>>& above) {
    __int128 both = 0;
    bool b = false, a = false;
    int64_t since = 0;
    size_t i = 0, j = 0;
    while (i < below.size() || j < above.size()) {
        const int64_t next = j >= above.size() || (i < below.size() && below[i].first <= above[j].first)
                                 ? below[i].first
                                 : above[j].first;
        if (a && b) both += static_cast<__int128>(next) - since;
        while (i < below.size() && below[i].first == next) b = below[i++].second;
        while (j < above.size() && above[j].first == next) a = above[j++].second;
        since = next;
    }
    return both;
}

// Batches swept, and the most vertices one batch held (component_totals_batches).
std::atomic<uint64_t> totals_batches{0};
std::atomic<uint64_t> totals_batch_peak{0};

TotalsRefusal sweep_groups(const ComponentRings& in, const std::vector<uint64_t>& first,
                           const std::vector<int8_t>& orient, const std::vector<uint32_t>& members,
                           const std::vector<uint32_t>& group_start, const std::vector<uint64_t>& group_vertices,
                           size_t g0, size_t g1, bool perimeter, int team, std::vector<__int128>& sum_area,
                           std::vector<__int128>& sum_boundary);

}  // namespace

TotalsRefusal component_totals(const ComponentRings& in, bool perimeter, int threads, int64_t* area,
                               int64_t* boundary) {
    constexpr int64_t kCoordinateLimit = int64_t{1} << 60;
    // the rings' first vertices, checked against the vertex count
    std::vector<uint64_t> first(in.rings);
    uint64_t at = 0;
    for (size_t r = 0; r < in.rings; ++r) {
        if (in.sizes[r] < 0) throw std::invalid_argument("component_totals: a negative ring size");
        if (in.comp[r] < 0 || static_cast<uint64_t>(in.comp[r]) >= in.components) {
            throw std::invalid_argument("component_totals: a component out of range");
        }
        first[r] = at;
        at += static_cast<uint64_t>(in.sizes[r]);
    }
    if (at != in.vertices) throw std::invalid_argument("component_totals: the sizes do not add up to the vertices");
    if (in.rings >= std::numeric_limits<uint32_t>::max()) {
        throw std::length_error("component_totals: 2^32 rings or more");
    }
    // PER RING: refused when sloped; its orientation from its doubled signed
    // area (each ring is made positive, as the merge makes it). In
    // parallel; O(vertices).
    std::vector<int8_t> orient(in.rings, 0);
    std::atomic<int> refusal{0};
    std::atomic<bool> beyond{false};
    const int team = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(team) schedule(dynamic, 4096) if (in.rings > 16384)
    for (size_t r = 0; r < in.rings; ++r) {
        if (in.take != nullptr && in.take[r] == 0) continue;  // not one of this call's rings
        const uint64_t f = first[r];
        const auto n = static_cast<uint64_t>(in.sizes[r]);
        __int128 twice = 0;
        for (uint64_t v = 0; v < n; ++v) {
            const uint64_t w = v + 1 == n ? 0 : v + 1;
            const int64_t px = ring_x(in, f + v), py = ring_y(in, f + v);
            const int64_t qx = ring_x(in, f + w), qy = ring_y(in, f + w);
            if (px < -kCoordinateLimit || px > kCoordinateLimit || py < -kCoordinateLimit || py > kCoordinateLimit) {
                beyond.store(true, std::memory_order_relaxed);
            }
            if (px != qx && py != qy) refusal.store(static_cast<int>(TotalsRefusal::SlopedEdge));
            twice += static_cast<__int128>(px) * qy - static_cast<__int128>(qx) * py;
        }
        // only a NEGATIVE ring is turned, as the merge turns it: a ring of
        // zero total area (a figure eight whose lobes cancel) keeps its
        // windings, and a lobe winding below zero is then refused
        orient[r] = twice < 0 ? -1 : 1;
        // A RING THAT CROSSES ITSELF IS REFUSED. The merge fills such a ring
        // by itself before it meets the others (each polygon filled on its
        // own, as KLayout fills it), while the sweep sums every ring's
        // winding: a figure eight's -1 lobe that another ring of the
        // component covers sums to 0 there and was read as uncovered (area
        // 4 / boundary 8 where the merge and KLayout answer 5 / 12). The
        // merge's own predicate decides, so both paths class the same rings;
        // a Manhattan ring of 4 vertices cannot cross itself and is not
        // tested. A refused call is answered by the merge.
        if (n > 4) {
            bool crosses = true;  // a test that cannot run refuses too
            try {
                if (in.x32 != nullptr) {
                    // the int32 columns' ring widened for the test alone
                    std::vector<int64_t> rx(n), ry(n);
                    for (uint64_t v = 0; v < n; ++v) {
                        rx[v] = ring_x(in, f + v);
                        ry[v] = ring_y(in, f + v);
                    }
                    crosses = bridge::exact_ring_crosses_itself(rx.data(), ry.data(), static_cast<size_t>(n));
                } else {
                    crosses = bridge::exact_ring_crosses_itself(in.x + f, in.y + f, static_cast<size_t>(n));
                }
            } catch (...) {
            }
            if (crosses) refusal.store(static_cast<int>(TotalsRefusal::SelfCrossing));
        }
    }
    if (beyond.load()) throw std::overflow_error("component_totals: a coordinate beyond +-2^60");
    if (refusal.load() != 0) return static_cast<TotalsRefusal>(refusal.load());

    // THE COMPONENTS PRESENT and their rings, by one sort of the rings by
    // component (stable: each component's rings in stream order). A call
    // names a component space of millions (every net of the extraction)
    // and may hold a handful of them, so everything below is sized by the
    // components present, not by `components`. Memory: 4 B per ring, 16 B
    // per component present.
    std::vector<uint32_t> members;
    members.reserve(in.rings);
    for (size_t r = 0; r < in.rings; ++r) {
        if (in.take == nullptr || in.take[r] != 0) members.push_back(static_cast<uint32_t>(r));
    }
    std::stable_sort(members.begin(), members.end(),
                     [&](uint32_t a, uint32_t b) { return in.comp[a] < in.comp[b]; });
    std::vector<uint32_t> group_start;   // into `members`, one past the last at the end
    std::vector<int64_t> group_comp;
    std::vector<uint64_t> group_vertices;
    for (size_t m = 0; m < members.size(); ++m) {
        const int64_t c = in.comp[members[m]];
        if (group_comp.empty() || group_comp.back() != c) {
            group_start.push_back(static_cast<uint32_t>(m));
            group_comp.push_back(c);
            group_vertices.push_back(0);
        }
        group_vertices.back() += static_cast<uint64_t>(in.sizes[members[m]]);
    }
    const size_t groups = group_comp.size();
    group_start.push_back(static_cast<uint32_t>(members.size()));

    // BATCHES OF WHOLE COMPONENTS, in component order, each of at most
    // `batch_vertices` vertices (a larger component alone) -- 1.2.0's
    // `_totals_batches` / `_weighted_ranges` partition (python/davinci/hier/
    // connect.py:1296-1349, compute/unionbatch.py:368-391 at 7e98fa4d), which
    // merged one batch at a time. The tasks, their answers and their sums are
    // a batch's and go with it; one int128 pair per component present stays.
    // Measured on GF180 caravel_1800c979 (antenna ANT.8, 13.7 M contacts):
    // swept whole, the call held every component's tasks and answers at once.
    std::vector<size_t> batch_start{0};
    if (in.batch_vertices > 0) {
        uint64_t used = 0;
        for (size_t g = 0; g < groups; ++g) {
            if (g > batch_start.back() && used + group_vertices[g] > in.batch_vertices) {
                batch_start.push_back(g);
                used = 0;
            }
            used += group_vertices[g];
        }
    }
    batch_start.push_back(groups);
    std::vector<__int128> sum_area(groups, 0), sum_boundary(perimeter ? groups : 0, 0);
    for (size_t b = 0; b + 1 < batch_start.size(); ++b) {
        const size_t g0 = batch_start[b], g1 = batch_start[b + 1];
        uint64_t held = 0;
        for (size_t g = g0; g < g1; ++g) held += group_vertices[g];
        totals_batches.fetch_add(1, std::memory_order_relaxed);
        uint64_t peak = totals_batch_peak.load(std::memory_order_relaxed);
        while (held > peak && !totals_batch_peak.compare_exchange_weak(peak, held, std::memory_order_relaxed)) {
        }
        const TotalsRefusal refused = sweep_groups(in, first, orient, members, group_start, group_vertices, g0, g1,
                                                   perimeter, team, sum_area, sum_boundary);
        if (refused != TotalsRefusal::None) return refused;
    }
    const __int128 most = std::numeric_limits<int64_t>::max();
    for (size_t g = 0; g < groups; ++g) {
        const auto c = static_cast<size_t>(group_comp[g]);
        const __int128 a = static_cast<__int128>(area[c]) + sum_area[g];
        if (a > most) throw std::overflow_error("component_totals: an area beyond int64");
        area[c] = static_cast<int64_t>(a);
        if (perimeter) {
            const __int128 l = static_cast<__int128>(boundary[c]) + sum_boundary[g];
            if (l > most) throw std::overflow_error("component_totals: a boundary length beyond int64");
            boundary[c] = static_cast<int64_t>(l);
        }
    }
    return TotalsRefusal::None;
}

namespace {

// ONE BATCH: groups [g0, g1) swept and their totals written to
// sum_area[g] / sum_boundary[g]; a refusal returns before any of them is read.
TotalsRefusal sweep_groups(const ComponentRings& in, const std::vector<uint64_t>& first,
                           const std::vector<int8_t>& orient, const std::vector<uint32_t>& members,
                           const std::vector<uint32_t>& group_start, const std::vector<uint64_t>& group_vertices,
                           size_t g0, size_t g1, bool perimeter, int team, std::vector<__int128>& sum_area,
                           std::vector<__int128>& sum_boundary) {
    std::atomic<int> refusal{0};
    // THE TASKS: per component and axis, one band -- or, for a component of
    // more than band_vertices vertices, up to `team` bands across the sweep,
    // cut at quantiles of a sample of its cross coordinates, so one large
    // net's sweep uses every thread. The largest first. A band reads every
    // edge of its component and keeps those reaching into it, so an edge
    // crossing k bands is held k times (at most `team` times).
    // 2^18 vertices: a sweep of about 30 ms, past which a band pays for itself
    const uint64_t band_vertices = in.band_vertices > 0 ? in.band_vertices : uint64_t{1} << 18;
    std::vector<BandTask> tasks;
    std::vector<uint32_t> first_task_of;  // per (group, axis): its first task, then one past the end
    for (size_t g = g0; g < g1; ++g) {
        for (int axis = 0; axis < (perimeter ? 2 : 1); ++axis) {
            const bool vertical = axis == 0;
            first_task_of.push_back(static_cast<uint32_t>(tasks.size()));
            const uint64_t bands_wanted =
                std::min<uint64_t>(static_cast<uint64_t>(std::max(1, team)),
                                   std::max<uint64_t>(1, group_vertices[g] / band_vertices));
            std::vector<int64_t> cuts;
            if (bands_wanted > 1) {
                // every stride-th vertex's cross coordinate, sorted, cut at
                // its quantiles
                const uint64_t stride = std::max<uint64_t>(1, group_vertices[g] / (64 * bands_wanted));
                std::vector<int64_t> sample;
                uint64_t seen = 0;
                for (uint32_t m = group_start[g]; m < group_start[g + 1]; ++m) {
                    const uint32_t r = members[m];
                    for (int64_t v = 0; v < in.sizes[r]; ++v, ++seen) {
                        if (seen % stride == 0) sample.push_back(vertical ? ring_y(in, first[r] + v) : ring_x(in, first[r] + v));
                    }
                }
                std::sort(sample.begin(), sample.end());
                for (uint64_t k = 1; k < bands_wanted; ++k) cuts.push_back(sample[k * sample.size() / bands_wanted]);
                cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            }
            int64_t low = std::numeric_limits<int64_t>::min();
            for (size_t k = 0; k <= cuts.size(); ++k) {
                const int64_t high = k < cuts.size() ? cuts[k] : std::numeric_limits<int64_t>::max();
                if (high > low) {
                    tasks.push_back(BandTask{static_cast<uint32_t>(g), vertical, low, high, group_vertices[g]});
                }
                low = high;
            }
        }
    }
    first_task_of.push_back(static_cast<uint32_t>(tasks.size()));
    std::vector<size_t> order(tasks.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return tasks[a].work > tasks[b].work; });
    std::vector<SweepAnswer> answers(tasks.size());
    std::exception_ptr failure;
#pragma omp parallel for num_threads(team) schedule(dynamic, 1) if (tasks.size() > 1)
    for (size_t t = 0; t < order.size(); ++t) {
        if (refusal.load(std::memory_order_relaxed) != 0) continue;
        try {
            const size_t k = order[t];
            const BandTask& task = tasks[k];
            std::vector<SweepEdge> edges;
            std::vector<int64_t> cross;
            band_edges(in, first, orient, members.data() + group_start[task.group],
                       group_start[task.group + 1] - group_start[task.group], task, edges, cross);
            const bool seams = task.low != std::numeric_limits<int64_t>::min() ||
                               task.high != std::numeric_limits<int64_t>::max();
            answers[k] = sweep(edges, cross, seams);
            if (answers[k].negative) refusal.store(static_cast<int>(TotalsRefusal::NegativeWinding));
        } catch (...) {
#pragma omp critical(davinci_component_totals_failure)
            if (!failure) failure = std::current_exception();
        }
    }
    if (failure) std::rethrow_exception(failure);
    if (refusal.load() != 0) return static_cast<TotalsRefusal>(refusal.load());

    // PER COMPONENT AND AXIS: the bands' sums, less twice the length of each
    // seam that a covered run crosses (seam_overlap). The x sweep's runs end
    // on HORIZONTAL boundary edges, the y sweep's on vertical ones.
    const size_t local = g1 - g0;
    std::vector<__int128> swept_area(2 * local, 0), swept_along(2 * local, 0);
    for (size_t ga = 0; ga + 1 < first_task_of.size(); ++ga) {
        const size_t g = perimeter ? ga / 2 : ga;
        const size_t axis = perimeter ? ga % 2 : 0;
        for (uint32_t k = first_task_of[ga]; k < first_task_of[ga + 1]; ++k) {
            swept_area[2 * g + axis] += answers[k].area;
            swept_along[2 * g + axis] += answers[k].along;
            if (k > first_task_of[ga]) {
                swept_along[2 * g + axis] -= 2 * seam_overlap(answers[k - 1].last_covered, answers[k].first_covered);
            }
        }
    }
    if (perimeter) {
        for (size_t g = 0; g < local; ++g) {
            if (swept_area[2 * g] != swept_area[2 * g + 1]) return TotalsRefusal::Disagreement;
        }
    }
    for (size_t g = 0; g < local; ++g) {
        sum_area[g0 + g] = swept_area[2 * g];
        if (perimeter) sum_boundary[g0 + g] = swept_along[2 * g] + swept_along[2 * g + 1];
    }
    return TotalsRefusal::None;
}

}  // namespace

// 1.2.0's split (component_merge.sloped_copies / copies_near_sloped at
// 7e98fa4d): the sloped rings, then the Manhattan rings whose box grown by one
// dbu meets a sloped ring's box of the same component. See the header.
void component_ring_split(const ComponentRings& in, int threads, uint8_t* sloped, uint8_t* near) {
    std::vector<uint64_t> first(in.rings);
    uint64_t at = 0;
    for (size_t r = 0; r < in.rings; ++r) {
        if (in.sizes[r] < 0) throw std::invalid_argument("component_ring_split: a negative ring size");
        first[r] = at;
        at += static_cast<uint64_t>(in.sizes[r]);
    }
    if (at != in.vertices) throw std::invalid_argument("component_ring_split: the sizes do not add up to the vertices");
    const int team = threads > 0 ? threads : omp_get_max_threads();
    // PER RING: sloped (any edge, the closing one included), and its box
    std::vector<bridge::GridBox> box(in.rings);
#pragma omp parallel for num_threads(team) schedule(dynamic, 4096) if (in.rings > 16384)
    for (size_t r = 0; r < in.rings; ++r) {
        sloped[r] = 0;
        near[r] = 0;
        const uint64_t f = first[r];
        const auto n = static_cast<uint64_t>(in.sizes[r]);
        if ((in.take != nullptr && in.take[r] == 0) || n == 0) {
            box[r] = bridge::GridBox{1, 1, 0, 0};  // empty: meets nothing
            continue;
        }
        bridge::GridBox b{ring_x(in, f), ring_y(in, f), ring_x(in, f), ring_y(in, f)};
        for (uint64_t v = 0; v < n; ++v) {
            const uint64_t w = v + 1 == n ? 0 : v + 1;
            const int64_t px = ring_x(in, f + v), py = ring_y(in, f + v);
            const int64_t qx = ring_x(in, f + w), qy = ring_y(in, f + w);
            if (px != qx && py != qy) sloped[r] = 1;
            b.x0 = std::min(b.x0, px);
            b.y0 = std::min(b.y0, py);
            b.x1 = std::max(b.x1, px);
            b.y1 = std::max(b.y1, py);
        }
        box[r] = b;
    }
    // THE SLOPED RINGS' BOXES, indexed once (or scanned past the grid's limit)
    std::vector<uint32_t> on_slope;
    for (size_t r = 0; r < in.rings; ++r) {
        if (sloped[r]) on_slope.push_back(static_cast<uint32_t>(r));
    }
    if (on_slope.empty() || on_slope.size() == in.rings) return;
    std::vector<bridge::GridBox> slope_boxes(on_slope.size());
    for (size_t k = 0; k < on_slope.size(); ++k) slope_boxes[k] = box[on_slope[k]];
    std::unique_ptr<bridge::BoxGrid> grid;
    if (bridge::box_grid_fits(slope_boxes.size())) grid = std::make_unique<bridge::BoxGrid>(slope_boxes);
    // PER MANHATTAN RING: its box grown by one dbu against the sloped boxes of
    // its own component (closed boxes: touching counts)
#pragma omp parallel for num_threads(team) schedule(dynamic, 4096) if (in.rings > 16384)
    for (size_t r = 0; r < in.rings; ++r) {
        if (sloped[r] || (in.take != nullptr && in.take[r] == 0) || in.sizes[r] == 0) continue;
        const bridge::GridBox q{box[r].x0 - 1, box[r].y0 - 1, box[r].x1 + 1, box[r].y1 + 1};
        const int64_t c = in.comp[r];
        auto visit = [&](size_t k) {
            if (in.comp[on_slope[k]] == c && bridge::grid_boxes_meet(q, slope_boxes[k])) {
                near[r] = 1;
                return false;
            }
            return true;
        };
        if (grid) {
            grid->for_each_meeting(q, visit);
        } else {
            for (size_t k = 0; k < on_slope.size() && visit(k); ++k) {
            }
        }
    }
}

namespace {
std::atomic<uint64_t> merge_batches{0};
std::atomic<uint64_t> merge_batch_peak{0};
std::atomic<uint64_t> strip_groups{0};
std::atomic<uint64_t> strips_merged{0};
std::atomic<uint64_t> strip_peak{0};

void raise_peak(std::atomic<uint64_t>& peak, uint64_t value) {
    uint64_t seen = peak.load(std::memory_order_relaxed);
    while (value > seen && !peak.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

int64_t add_checked(int64_t a, int64_t b, const char* what) {
    int64_t out = 0;
    if (__builtin_add_overflow(a, b, &out)) throw std::overflow_error(what);
    return out;
}

// One component's taken rings (members[m0, m1)) merged whole and measured as
// port::p5::net_geometry_of measures a net: the merged rings' areas, each
// merged path's reference perimeter.
void whole_group_totals(const ComponentRings& in, const std::vector<uint32_t>& members, size_t m0, size_t m1,
                        const std::vector<uint64_t>& first, uint64_t vertices, bool perimeter,
                        int64_t& area, int64_t& boundary) {
    port::p5::Column xs, ys, ss;
    xs.reserve(vertices);
    ys.reserve(vertices);
    for (size_t m = m0; m < m1; ++m) {
        const uint32_t r = members[m];
        for (int64_t v = 0; v < in.sizes[r]; ++v) {
            xs.push_back(ring_x(in, first[r] + static_cast<uint64_t>(v)));
            ys.push_back(ring_y(in, first[r] + static_cast<uint64_t>(v)));
        }
        ss.push_back(in.sizes[r]);
    }
    auto region = bridge::polygon_set_from_rings(0, xs.data(), ys.data(), ss.data(), ss.size(), true);
    bridge::RingStream stream;
    bridge::rings_from_polygon_set(*region, stream);
    const auto areas = port::p5::ring_areas(stream.x, stream.y, stream.sizes, 1);
    int64_t a = 0;
    for (const auto v : areas) a = add_checked(a, v, "merged_totals: an area beyond int64");
    area = a;
    if (perimeter) {
        int64_t l = 0;
        for (const auto& path : region->get_data().paths) {
            const double value = geometry::reference_perimeter_dbu(path);
            if (!(value < 9223372036854775808.0)) throw std::overflow_error("merged_totals: a perimeter beyond int64");
            l = add_checked(l, static_cast<int64_t>(value), "merged_totals: a perimeter beyond int64");
        }
        boundary = l;
    }
}

// Whether every edge of a component's taken rings is horizontal or vertical
// (the closing edges included): only such a component is cut into strips, so
// every cut lies on an integer line and crosses no sloped edge.
bool manhattan_group(const ComponentRings& in, const std::vector<uint32_t>& members, size_t m0, size_t m1,
                     const std::vector<uint64_t>& first) {
    for (size_t m = m0; m < m1; ++m) {
        const uint32_t r = members[m];
        const auto n = static_cast<uint64_t>(in.sizes[r]);
        for (uint64_t v = 0; v < n; ++v) {
            const uint64_t w = v + 1 == n ? 0 : v + 1;
            if (ring_x(in, first[r] + v) != ring_x(in, first[r] + w) &&
                ring_y(in, first[r] + v) != ring_y(in, first[r] + w)) {
                return false;
            }
        }
    }
    return true;
}

// One edge on a line, from lo to hi along it, `sign` +1 when walked towards hi.
struct LineEdge {
    int64_t line, lo, hi, sign;
};

// How much of their lines the edges cover with a non-zero signed sum: 1.2.0's
// _add_covered_lengths (python/davinci/hier/component_merge.py:1092 at
// 7e98fa4d). Each edge opens its sign at its low end and closes it at its high
// end; sorted by line and position, the running sum after an event is the
// signed coverage up to the next one, and it is back at zero at each line's
// end. O(E log E); 24 B per edge transiently.
int64_t covered_length(const std::vector<LineEdge>& edges) {
    struct Event {
        int64_t line, at, weight;
    };
    std::vector<Event> events;
    events.reserve(2 * edges.size());
    for (const auto& e : edges) {
        events.push_back({e.line, e.lo, e.sign});
        events.push_back({e.line, e.hi, -e.sign});
    }
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        return a.line != b.line ? a.line < b.line : a.at < b.at;
    });
    int64_t run = 0, total = 0;
    for (size_t i = 0; i + 1 < events.size(); ++i) {
        run += events[i].weight;
        if (run != 0) total = add_checked(total, events[i + 1].at - events[i].at, "merged_totals: a perimeter beyond int64");
    }
    return total;
}

// One Manhattan component's merged area and boundary length, STRIP BY STRIP:
// 1.2.0's _stripwise_totals (python/davinci/hier/component_merge.py:516-583
// at 7e98fa4d, with _strip_bounds :665-690, _clipped_strip :585-622 and
// _add_strip_lengths). The component's y extent is cut at its copies' lowest
// y, taken every `cap` vertices of the copies in that order (copies starting
// at one y never cut apart); each strip is the merge of the copies reaching
// into it, ANDed with the strip's box. EXACT: the strips share only their cut
// lines, which are integer, and a Manhattan polygon cut by a horizontal line
// has integer corners, so the strips' areas add up to the merge's. THE
// PERIMETER: every edge off a strip's two lines lies inside that strip and is
// summed there; the horizontal edges on its lines (the cut's own, walked one
// way by the strip below and the other way by the strip above, and the true
// boundary lying on the line) are kept and their signed coverage taken at the
// end, where the cut stretches cancel. False (nothing written) when a strip's
// merge cannot be measured; the caller then merges the component whole.
// Memory: one strip's copies and merge at a time (about `cap` vertices plus
// the copies crossing in from below), 16 B per copy for their extents, and
// the cut lines' edges until the end.
bool strip_group_totals(const ComponentRings& in, const std::vector<uint32_t>& members, size_t m0, size_t m1,
                        const std::vector<uint64_t>& first, uint64_t cap, bool perimeter,
                        int64_t& area, int64_t& boundary) {
    const size_t n = m1 - m0;
    std::vector<int64_t> low(n), high(n);
    int64_t xmin = std::numeric_limits<int64_t>::max(), xmax = std::numeric_limits<int64_t>::min();
    uint64_t total = 0;
    for (size_t k = 0; k < n; ++k) {
        const uint32_t r = members[m0 + k];
        int64_t lo = std::numeric_limits<int64_t>::max(), hi = std::numeric_limits<int64_t>::min();
        for (int64_t v = 0; v < in.sizes[r]; ++v) {
            const int64_t x = ring_x(in, first[r] + static_cast<uint64_t>(v));
            const int64_t y = ring_y(in, first[r] + static_cast<uint64_t>(v));
            lo = std::min(lo, y);
            hi = std::max(hi, y);
            xmin = std::min(xmin, x);
            xmax = std::max(xmax, x);
        }
        low[k] = lo;
        high[k] = hi;
        total += static_cast<uint64_t>(in.sizes[r]);
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return low[a] < low[b]; });
    // a cut at the lowest y of the copy where each further `cap` vertices are reached (_strip_bounds)
    const int64_t lowest = *std::min_element(low.begin(), low.end());
    const int64_t highest = *std::max_element(high.begin(), high.end());
    std::vector<int64_t> bounds{lowest};
    uint64_t run = 0, target = cap;
    for (const uint32_t k : order) {
        run += static_cast<uint64_t>(in.sizes[members[m0 + k]]);
        while (target < total && run >= target) {
            if (low[k] > bounds.back() && low[k] < highest) bounds.push_back(low[k]);
            target += cap;
        }
    }
    bounds.push_back(highest);
    const int64_t bx[4] = {xmin - 1, xmin - 1, xmax + 1, xmax + 1};
    const int64_t box_size[1] = {4};
    std::vector<LineEdge> on_cuts;
    int64_t a_sum = 0, l_sum = 0;
    for (size_t s = 0; s + 1 < bounds.size(); ++s) {
        const int64_t lo = bounds[s], hi = bounds[s + 1];
        port::p5::Column xs, ys, ss;
        for (size_t k = 0; k < n; ++k) {
            if (!(low[k] < hi && high[k] > lo)) continue;
            const uint32_t r = members[m0 + k];
            for (int64_t v = 0; v < in.sizes[r]; ++v) {
                xs.push_back(ring_x(in, first[r] + static_cast<uint64_t>(v)));
                ys.push_back(ring_y(in, first[r] + static_cast<uint64_t>(v)));
            }
            ss.push_back(in.sizes[r]);
        }
        if (ss.empty()) continue;
        strips_merged.fetch_add(1, std::memory_order_relaxed);
        raise_peak(strip_peak, xs.size());
        auto copies = bridge::polygon_set_from_rings(0, xs.data(), ys.data(), ss.data(), ss.size(), true);
        port::p5::Column().swap(xs);
        port::p5::Column().swap(ys);
        port::p5::Column().swap(ss);
        const int64_t by[4] = {lo, hi, hi, lo};
        auto strip = bridge::polygon_set_from_rings(0, bx, by, box_size, 1, false);
        auto clipped = bridge::boolean_exact(*copies, *strip, 1);
        copies.reset();
        int64_t a = 0;
        if (!bridge::exact_area_dbu2(*clipped, a)) return false;
        a_sum = add_checked(a_sum, a, "merged_totals: an area beyond int64");
        if (!perimeter) continue;
        bridge::RingStream rings;
        bridge::hull_and_hole_rings_from_polygon_set(*clipped, rings);
        std::vector<LineEdge> across, along;  // horizontal off the cuts, vertical
        uint64_t f = 0;
        for (const int64_t size : rings.sizes) {
            for (int64_t v = 0; v < size; ++v) {
                const uint64_t p = f + static_cast<uint64_t>(v);
                const uint64_t q = f + static_cast<uint64_t>(v + 1 == size ? 0 : v + 1);
                const int64_t x0 = rings.x[p], y0 = rings.y[p], x1 = rings.x[q], y1 = rings.y[q];
                if (y0 == y1 && x0 != x1) {
                    LineEdge e{y0, std::min(x0, x1), std::max(x0, x1), x1 > x0 ? 1 : -1};
                    (y0 == lo || y0 == hi ? on_cuts : across).push_back(e);
                } else if (x0 == x1 && y0 != y1) {
                    along.push_back({x0, std::min(y0, y1), std::max(y0, y1), y1 > y0 ? 1 : -1});
                } else if (x0 != x1 || y0 != y1) {
                    return false;  // a sloped edge: not this component's form
                }
            }
            f += static_cast<uint64_t>(size);
        }
        l_sum = add_checked(l_sum, covered_length(across), "merged_totals: a perimeter beyond int64");
        l_sum = add_checked(l_sum, covered_length(along), "merged_totals: a perimeter beyond int64");
    }
    area = a_sum;
    if (perimeter) boundary = add_checked(l_sum, covered_length(on_cuts), "merged_totals: a perimeter beyond int64");
    return true;
}
}  // namespace

// 1.2.0's merged share of the split (hier.connect._merged_component_batches,
// python/davinci/hier/connect.py:1222 at 7e98fa4d): the taken rings, grouped by
// component, merged and measured per component in batches of whole components
// -- each component's merge exactly port::p5::net_geometry_of's (the merge, the
// merged rings' areas, each merged path's reference perimeter). A Manhattan
// component of more than `batch_vertices` vertices is totalled strip by strip
// instead (strip_group_totals; 1.2.0's _add_oversized_totals,
// component_merge.py:462-513 at 7e98fa4d). See the header.
void merged_totals(const ComponentRings& in, bool perimeter, int threads, int64_t* area, int64_t* boundary) {
    std::vector<uint64_t> first(in.rings);
    uint64_t at = 0;
    for (size_t r = 0; r < in.rings; ++r) {
        if (in.sizes[r] < 0) throw std::invalid_argument("merged_totals: a negative ring size");
        if (in.comp[r] < 0 || static_cast<uint64_t>(in.comp[r]) >= in.components) {
            throw std::invalid_argument("merged_totals: a component out of range");
        }
        first[r] = at;
        at += static_cast<uint64_t>(in.sizes[r]);
    }
    if (at != in.vertices) throw std::invalid_argument("merged_totals: the sizes do not add up to the vertices");
    // the taken rings by component (stable: stream order within each)
    std::vector<uint32_t> members;
    for (size_t r = 0; r < in.rings; ++r) {
        if ((in.take == nullptr || in.take[r] != 0) && in.sizes[r] > 0) members.push_back(static_cast<uint32_t>(r));
    }
    std::stable_sort(members.begin(), members.end(),
                     [&](uint32_t a, uint32_t b) { return in.comp[a] < in.comp[b]; });
    std::vector<size_t> group_start;
    std::vector<int64_t> group_comp;
    std::vector<uint64_t> group_vertices;
    for (size_t m = 0; m < members.size(); ++m) {
        const int64_t c = in.comp[members[m]];
        if (group_comp.empty() || group_comp.back() != c) {
            group_start.push_back(m);
            group_comp.push_back(c);
            group_vertices.push_back(0);
        }
        group_vertices.back() += static_cast<uint64_t>(in.sizes[members[m]]);
    }
    const size_t groups = group_comp.size();
    group_start.push_back(members.size());
    // batches of whole components, 1.2.0's greedy partition (as component_totals)
    std::vector<size_t> batch_start{0};
    if (in.batch_vertices > 0) {
        uint64_t used = 0;
        for (size_t g = 0; g < groups; ++g) {
            if (g > batch_start.back() && used + group_vertices[g] > in.batch_vertices) {
                batch_start.push_back(g);
                used = 0;
            }
            used += group_vertices[g];
        }
    }
    batch_start.push_back(groups);
    std::vector<int64_t> sum_area(groups, 0), sum_boundary(groups, 0);
    // A MANHATTAN COMPONENT ABOVE THE BATCH GOES STRIP BY STRIP (1.2.0's
    // _add_oversized_totals): merged whole, its merge grows with all its
    // vertices -- on IHP FMD_QNC_LNA_2_45 the antenna's metal1 holds one
    // component of 780,836 Manhattan copies (7.8 M vertices), whose whole
    // merge took the check from 158 to 2,070 MiB.
    std::vector<uint8_t> by_strips(groups, 0);
    if (in.batch_vertices > 0) {
        for (size_t g = 0; g < groups; ++g) {
            by_strips[g] = group_vertices[g] > in.batch_vertices &&
                           manhattan_group(in, members, group_start[g], group_start[g + 1], first);
        }
    }
    const int team = threads > 0 ? threads : omp_get_max_threads();
    for (size_t b = 0; b + 1 < batch_start.size(); ++b) {
        const size_t g0 = batch_start[b], g1 = batch_start[b + 1];
        uint64_t held = 0;
        for (size_t g = g0; g < g1; ++g) held += by_strips[g] ? 0 : group_vertices[g];
        if (held == 0) continue;
        merge_batches.fetch_add(1, std::memory_order_relaxed);
        raise_peak(merge_batch_peak, held);
        std::exception_ptr failure;
#pragma omp parallel for num_threads(team) schedule(dynamic)
        for (int64_t gi = static_cast<int64_t>(g0); gi < static_cast<int64_t>(g1); ++gi) {
            try {
                const auto g = static_cast<size_t>(gi);
                if (by_strips[g]) continue;
                whole_group_totals(in, members, group_start[g], group_start[g + 1], first, group_vertices[g],
                                   perimeter, sum_area[g], sum_boundary[g]);
            } catch (...) {
#pragma omp critical(davinci_merged_totals_failure)
                if (!failure) failure = std::current_exception();
            }
        }
        if (failure) std::rethrow_exception(failure);
    }
    // the strip groups one at a time, outside the batches' team: each strip's
    // merge takes the whole team itself
    for (size_t g = 0; g < groups; ++g) {
        if (!by_strips[g]) continue;
        strip_groups.fetch_add(1, std::memory_order_relaxed);
        if (!strip_group_totals(in, members, group_start[g], group_start[g + 1], first, in.batch_vertices,
                                perimeter, sum_area[g], sum_boundary[g])) {
            whole_group_totals(in, members, group_start[g], group_start[g + 1], first, group_vertices[g],
                               perimeter, sum_area[g], sum_boundary[g]);
        }
    }
    for (size_t g = 0; g < groups; ++g) {
        const auto c = static_cast<size_t>(group_comp[g]);
        if (__builtin_add_overflow(area[c], sum_area[g], &area[c])) {
            throw std::overflow_error("merged_totals: an area beyond int64");
        }
        if (perimeter && __builtin_add_overflow(boundary[c], sum_boundary[g], &boundary[c])) {
            throw std::overflow_error("merged_totals: a perimeter beyond int64");
        }
    }
}

// {batches merged, the most vertices one batch held} since the last reset.
std::pair<uint64_t, uint64_t> merged_totals_batches(bool reset) {
    if (reset) return {merge_batches.exchange(0), merge_batch_peak.exchange(0)};
    return {merge_batches.load(), merge_batch_peak.load()};
}

// {components totalled by strips, strips merged, the most vertices one strip held}.
void merged_totals_strips(bool reset, uint64_t* out) {
    if (reset) {
        out[0] = strip_groups.exchange(0);
        out[1] = strips_merged.exchange(0);
        out[2] = strip_peak.exchange(0);
        return;
    }
    out[0] = strip_groups.load();
    out[1] = strips_merged.load();
    out[2] = strip_peak.load();
}

// {batches swept, the most vertices one batch held} since the last reset.
std::pair<uint64_t, uint64_t> component_totals_batches(bool reset) {
    if (reset) return {totals_batches.exchange(0), totals_batch_peak.exchange(0)};
    return {totals_batches.load(), totals_batch_peak.load()};
}

namespace {
// Plain int64 words -- native order, signed, contiguous, aligned: what an engine's own NumPy
// int64 column is. A borrowing call reads them where they lie.
bool plain_words(const ComponentColumns::Column& c) noexcept {
    return c.count > 0 && !c.swapped && !c.is_unsigned && c.width == sizeof(int64_t) &&
           c.stride == static_cast<std::ptrdiff_t>(sizeof(int64_t)) &&
           reinterpret_cast<std::uintptr_t>(c.data) % alignof(int64_t) == 0;
}
}  // namespace

ComponentColumns::Result ComponentColumns::coordinates(Column x, Column y, bool narrow, bool borrow) {
    const size_t width = narrow ? 4 : 8;
    // A wide column is snapshotted so the range checked is the range read; a borrowing call's
    // plain words cannot change before the kernel reads them, so they are checked where they lie.
    x_.integers(x, width, x.width == 8 && !(borrow && plain_words(x)));
    y_.integers(y, width, y.width == 8 && !(borrow && plain_words(y)));
    layer.wide = !narrow;
    layer.x = x_.data;
    layer.y = y_.data;
    // Check the exact snapshot the kernel will read, preserving the source signedness.
    auto range = [](Column source, const void* data, port::stream::Field field) {
        if (source.width != 8) return Result{};
        return port::stream::check_range({static_cast<const unsigned char*>(data), 8, source.count},
                                         field, source.is_unsigned, false);
    };
    auto result = range(x, layer.x, port::stream::Field::x);
    if (result.failure != port::stream::Failure::none) return result;
    return range(y, layer.y, port::stream::Field::y);
}

ComponentColumns::Result ComponentColumns::sizes(Column source, int64_t vertices, bool net, bool borrow) {
    layer.vertices = vertices;
    if (borrow && plain_words(source)) {
        // read where they lie: 8 bytes a ring of the whole stack not copied
        sizes_.clear();
        layer.rings = static_cast<size_t>(source.count);
        layer.sizes = reinterpret_cast<const int64_t*>(source.data);
    } else {
        port::stream::fill64(sizes_, source);
        layer.rings = sizes_.size();
        layer.sizes = sizes_.data();
    }
    if (net) {
        port::p5::net_sizes({layer.sizes, layer.rings}, layer.vertices);
        return {};
    }
    return port::stream::check_sizes({layer.sizes, source.count}, layer.vertices);
}

const char* ComponentMeasure::name() const noexcept {
    if (method_ == ComponentMethod::Split) return "component_ring_split";
    if (method_ == ComponentMethod::Merge) return "component_merged_totals";
    return "component_totals";
}

void ComponentMeasure::prepare(RingSpan layer, ComponentColumns::Column source, int count, ComponentMethod method,
                               bool borrow) {
    method_ = method;
    if (source.count != static_cast<int64_t>(layer.rings))
        throw std::invalid_argument(std::string(name()) + ": " + std::to_string(source.count) +
                                    " components for " + std::to_string(layer.rings) + " rings");
    if (count < 0) throw std::invalid_argument(std::string(name()) + ": a negative component count");
    // A borrowing call's plain int64 labels are read where they lie: 8 B a ring
    // not copied (the IHP antenna deck's diode totals on basilisk, 41 M rings
    // of a 7.4 M-net stack: 0.33 GB of the sweep call's 5 GB transient).
    const int64_t* ids = nullptr;
    if (borrow && plain_words(source)) {
        ids_.clear();
        ids = reinterpret_cast<const int64_t*>(source.data);
    } else {
        port::stream::fill64(ids_, source);
        ids = ids_.data();
    }
    const port::p5::WordSpan labels{ids, static_cast<size_t>(source.count)};
    if (method == ComponentMethod::Split) {
        sloped.resize(layer.rings);
        near.resize(layer.rings);
    } else {
        if (!port::p5::in_range(labels, 0, static_cast<int64_t>(count) - 1))
            throw std::invalid_argument(std::string(name()) + ": a component out of range");
        area.resize(count);
        boundary.resize(count);
    }
    if (layer.wide) {
        rings_.x = static_cast<const int64_t*>(layer.x);
        rings_.y = static_cast<const int64_t*>(layer.y);
    } else {
        rings_.x32 = static_cast<const int32_t*>(layer.x);
        rings_.y32 = static_cast<const int32_t*>(layer.y);
    }
    rings_.sizes = layer.sizes;
    rings_.rings = layer.rings;
    rings_.vertices = layer.vertices;
    rings_.comp = ids;
    rings_.components = count;
}

int32_t ComponentMeasure::run(bool perimeter, int threads, uint64_t band, uint64_t batch, const uint8_t* take) {
    rings_.band_vertices = band;
    rings_.batch_vertices = batch;
    rings_.take = take;
    if (method_ == ComponentMethod::Sweep)
        return component_totals_code(rings_, perimeter, threads, area.data(), boundary.data());
    if (method_ == ComponentMethod::Merge)
        merged_totals(rings_, perimeter, threads, area.data(), boundary.data());
    else if (rings_.rings)
        component_ring_split(rings_, threads, sloped.data(), near.data());
    return 0;
}

void NetStack::append(RingSpan layer) {
    layers_.push_back(layer);
    total_ += layer.rings;
}

hierarchy::TypedSpan NetStack::label(const std::vector<std::pair<uint32_t, uint32_t>>& links,
                                     int threads, NetLaneOptions lane, NetComponentStats& stats) const {
    if (total_ >= std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("net_components: " + std::to_string(total_) +
                                  " rings, past the 2**32 one extraction labels");
    int64_t* labels = nullptr;
    auto result = port::p5::component_labels(total_, labels);
    int64_t empty = 0;
    net_components(layers_, links, threads, total_ ? labels : &empty, stats, lane);
    return result;
}

hierarchy::TypedSpan NetStack::label_source(const LayerSource& source,
                                            const std::vector<std::pair<uint32_t, uint32_t>>& links, int threads,
                                            NetLaneOptions lane, NetComponentStats& stats) {
    uint64_t total = 0;
    for (size_t k = 0; k < source.layers; ++k) total += source.summaries[k].rings;
    if (total >= std::numeric_limits<uint32_t>::max())
        throw std::overflow_error("net_components: " + std::to_string(total) +
                                  " rings, past the 2**32 one extraction labels");
    int64_t* labels = nullptr;
    auto result = port::p5::component_labels(total, labels);
    int64_t empty = 0;
    net_components(source, links, threads, total ? labels : &empty, stats, lane);
    return result;
}

}  // namespace davinci::connectivity
