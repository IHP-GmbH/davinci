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

// Per-ring perimeters and hole counts of a whole layer (port/ring_measures.hpp). Every step is a
// pass over all edges, a whole-layer sort (lexicographic_order) or a per-ring sum (row_totals).

#include "port/ring_measures.hpp"
#include "geometry/topology.hpp"

#include <algorithm>
#include <iterator>
#include <tuple>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace davinci::port {
namespace {
using I = std::int64_t;
using W = __int128_t;
using U = __uint128_t;
using machine::math::ColumnOps;

constexpr int kFraction = 16;  // the length bracket's scale: 2^-16 dbu

// |v| of a 128-bit value as unsigned. O(1).
U magnitude(W v) { return v < 0 ? U(-v) : U(v); }

// floor(sqrt(n)), exact. O(64).
U root(U n) {
    U r = 0, bit = U(1) << 126;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) { n -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return r;
}

// Validate the offsets: off[0] = 0, non-decreasing. O(rings).
void check_offsets(const std::vector<I>& off) {
    if (off.empty() || off.front() != 0) throw std::invalid_argument("ring offsets must start at 0");
    for (std::size_t r = 1; r < off.size(); ++r)
        if (off[r] < off[r - 1]) throw std::invalid_argument("ring offsets must not decrease");
}

// The ring of every vertex (= of the edge leaving it): one write per vertex. O(vertices).
std::vector<I> edge_rings(const std::vector<I>& off) {
    const auto rings = static_cast<I>(off.size()) - 1;
    std::vector<I> ring(static_cast<std::size_t>(off.back()));
#pragma omp parallel for schedule(dynamic, 1024)
    for (I r = 0; r < rings; ++r) std::fill(ring.begin() + off[r], ring.begin() + off[r + 1], r);
    return ring;
}

// The vertex an edge from k runs to: the next one, or the ring's first for its last. O(1).
I next_vertex(I k, I ring, const std::vector<I>& off) { return k + 1 == off[ring + 1] ? off[ring] : k + 1; }

// Positions of the flagged rows in a 0/1 column (one ExclusiveScan); returns their count. O(n).
I compact_positions(ColumnOps& ops, const std::vector<I>& flag, std::vector<I>& at) {
    const auto n = static_cast<I>(flag.size());
    at.assign(flag.size(), 0);
    if (!n) return 0;
    ops.exclusive_scan(flag.data(), at.data(), n);
    return at.back() + flag.back();
}

// Gather column `values` at `order`. O(n).
std::vector<I> gather(const std::vector<I>& values, const std::vector<I>& order) {
    std::vector<I> out(order.size());
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < order.size(); ++i) out[i] = values[static_cast<std::size_t>(order[i])];
    return out;
}

// One "first failure wins" message across an OpenMP pass.
struct Failure {
    std::atomic<const char*> message{nullptr};
    void set(const char* text) { const char* none = nullptr; message.compare_exchange_strong(none, text); }
    void raise() const { if (const char* text = message.load()) throw std::overflow_error(text); }
};

// The CSR row starts of rings over a column of ring ids sorted ascending. O(rings log n).
std::vector<I> ring_starts(const std::vector<I>& sorted_ring, I rings) {
    std::vector<I> start(static_cast<std::size_t>(rings) + 1);
#pragma omp parallel for schedule(static)
    for (I r = 0; r <= rings; ++r)
        start[r] = std::lower_bound(sorted_ring.begin(), sorted_ring.end(), r) - sorted_ring.begin();
    return start;
}
}  // namespace

namespace {
std::vector<I> perimeters_by(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off,
                             const std::vector<I>* ring_row, I rows);
}
std::vector<I> ring_perimeters(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off) {
    check_offsets(off);
    return perimeters_by(ops, x, y, off, nullptr, static_cast<I>(off.size()) - 1);
}
std::vector<I> row_perimeters(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off,
                              const std::vector<I>& ring_row, I rows) {
    check_offsets(off);
    if (ring_row.size() + 1 != off.size()) throw std::invalid_argument("perimeter: one row per ring is required");
    for (std::size_t r = 0; r < ring_row.size(); ++r)
        if (ring_row[r] < 0 || ring_row[r] >= rows || (r && ring_row[r] < ring_row[r - 1]))
            throw std::invalid_argument("perimeter: ring rows must be ascending and in range");
    return perimeters_by(ops, x, y, off, &ring_row, rows);
}

namespace {
// THE WOUND BOUNDARY RUNS of a ring stream, its edges grouped by `key` (key[ring]; null: the
// ring itself): per (key, line), the stretches where the signed count of the edges on it is
// not zero -- a cut cancels against its retrace (also fused into a hole edge), a duplicate
// counts once -- joined across abutting edges into maximal runs. A run goes from run_start
// to run_stop along its line's parameter when run_sign > 0, the other way when < 0.
struct WoundRuns {
    std::vector<I> line_key, line_ux, line_uy;
    std::vector<W> line_c;                         // ux * y - uy * x along the line
    std::vector<I> run_line, run_start, run_stop, run_sign;
    I runs = 0;
};
WoundRuns wound_runs(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off,
                     const std::vector<I>* key, Failure& failure) {
    WoundRuns out;
    const I vertices = off.back();
    if (!vertices) return out;
    const auto ring_of = edge_rings(off);

    // 1. Live edges (non-zero length), compacted.
    std::vector<I> live(static_cast<std::size_t>(vertices));
#pragma omp parallel for schedule(static)
    for (I k = 0; k < vertices; ++k) {
        const I j = next_vertex(k, ring_of[k], off);
        const W dx = W(x[j]) - x[k], dy = W(y[j]) - y[k];
        if (magnitude(dx) > U(INT64_MAX) || magnitude(dy) > U(INT64_MAX)) failure.set("perimeter edge delta exceeds int64");
        live[k] = dx != 0 || dy != 0;
    }
    failure.raise();
    std::vector<I> at;
    const I edges = compact_positions(ops, live, at);
    if (!edges) return out;

    // 2. Each live edge's canonical supporting line (reduced direction with a fixed sign, and
    //    the line constant in 128 bits as two ordered words) and its dominant parameter.
    std::vector<I> ring(edges), ux(edges), uy(edges), off_high(edges), off_low(edges), t1(edges), t2(edges);
#pragma omp parallel for schedule(static)
    for (I k = 0; k < vertices; ++k) {
        if (!live[k]) continue;
        const I e = at[k], j = next_vertex(k, ring_of[k], off);
        I dx = x[j] - x[k], dy = y[j] - y[k];
        const I divisor = std::gcd(dx, dy);
        dx /= divisor; dy /= divisor;
        if (dx < 0 || (!dx && dy < 0)) { dx = -dx; dy = -dy; }
        const W constant = W(dx) * y[k] - W(dy) * x[k];
        ring[e] = key ? (*key)[static_cast<std::size_t>(ring_of[k])] : ring_of[k]; ux[e] = dx; uy[e] = dy;
        off_high[e] = static_cast<I>(constant >> 64);
        off_low[e] = static_cast<I>(static_cast<std::uint64_t>(constant) ^ (std::uint64_t{1} << 63));
        t1[e] = dx == 0 ? y[k] : x[k];
        t2[e] = dx == 0 ? y[j] : x[j];
    }

    // 3. Lines: one dense id per (ring, ux, uy, constant), ordered with the ring first.
    std::vector<I> line;
    I lines = 0;
    const auto line_order = machine::math::lexicographic_order(
        ops, {ring.data(), ux.data(), uy.data(), off_high.data(), off_low.data()}, edges, &line, &lines);
    auto& line_ring = out.line_key;
    auto& line_ux = out.line_ux;
    auto& line_uy = out.line_uy;
    line_ring.assign(lines, 0); line_ux.assign(lines, 0); line_uy.assign(lines, 0); out.line_c.assign(lines, 0);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < edges; ++i) {
        const I e = line_order[i];
        if (i == 0 || line[e] != line[line_order[i - 1]]) {
            line_ring[line[e]] = ring[e]; line_ux[line[e]] = ux[e]; line_uy[line[e]] = uy[e];
            const auto low_word = static_cast<std::uint64_t>(off_low[e]) ^ (std::uint64_t{1} << 63);
            out.line_c[line[e]] = static_cast<W>((static_cast<U>(static_cast<std::uint64_t>(off_high[e])) << 64) | low_word);
        }
    }

    // 4. Two events per edge along its line: +direction at its lower end, -direction at its
    //    upper end; sorted by (line, position) and wound by one scan.
    const I events = 2 * edges;
    std::vector<I> event_line(events), event_pos(events), event_delta(events);
#pragma omp parallel for schedule(static)
    for (I e = 0; e < edges; ++e) {
        const I step = t2[e] > t1[e] ? 1 : -1;
        event_line[e] = event_line[edges + e] = line[e];
        event_pos[e] = std::min(t1[e], t2[e]);
        event_pos[edges + e] = std::max(t1[e], t2[e]);
        event_delta[e] = step;
        event_delta[edges + e] = -step;
    }
    const auto event_order = machine::math::lexicographic_order(ops, {event_line.data(), event_pos.data()}, events);
    const auto sorted_line = gather(event_line, event_order), sorted_pos = gather(event_pos, event_order),
               sorted_delta = gather(event_delta, event_order);
    std::vector<I> net(events);
    ops.exclusive_scan(sorted_delta.data(), net.data(), events);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < events; ++i) net[i] += sorted_delta[i];

    // 5. Wound spans: between consecutive events of one line, of non-zero length.
    std::vector<I> span(events, 0);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < events - 1; ++i)
        span[i] = sorted_line[i + 1] == sorted_line[i] && sorted_pos[i + 1] > sorted_pos[i] && net[i] != 0;
    std::vector<I> span_at;
    const I spans = compact_positions(ops, span, span_at);
    std::vector<I> span_line(spans), span_start(spans), span_stop(spans), span_sign(spans);
#pragma omp parallel for schedule(static)
    for (I i = 0; i < events; ++i) {
        if (!span[i]) continue;
        const I s = span_at[i];
        span_line[s] = sorted_line[i]; span_start[s] = sorted_pos[i]; span_stop[s] = sorted_pos[i + 1];
        span_sign[s] = net[i] > 0 ? 1 : -1;
    }

    // 6. Runs: maximal chains of spans on one line, one direction, each starting where the
    //    previous one stopped (a run continues across abutting edges).
    std::vector<I> fresh(spans);
#pragma omp parallel for schedule(static)
    for (I s = 0; s < spans; ++s)
        fresh[s] = s == 0 || span_line[s] != span_line[s - 1] || span_sign[s] != span_sign[s - 1] ||
                   span_start[s] != span_stop[s - 1];
    std::vector<I> run_at;
    const I runs = compact_positions(ops, fresh, run_at);
    out.runs = runs;
    out.run_line.assign(runs, 0); out.run_start.assign(runs, 0); out.run_stop.assign(runs, 0);
    out.run_sign.assign(runs, 0);
#pragma omp parallel for schedule(static)
    for (I s = 0; s < spans; ++s) {
        const I r = run_at[s] + fresh[s] - 1;
        if (fresh[s]) {
            out.run_line[r] = span_line[s]; out.run_start[r] = span_start[s]; out.run_sign[r] = span_sign[s];
        }
        if (s + 1 == spans || fresh[s + 1]) out.run_stop[r] = span_stop[s];
    }
    return out;
}

// The ring-scoped winding boundary, its runs' exact length brackets summed per row (a row is
// one ring, or the rings `ring_row` gives it), and one rounding per row.
std::vector<I> perimeters_by(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off,
                             const std::vector<I>* ring_row, I rows) {
    std::vector<I> perimeter(static_cast<std::size_t>(rows), 0);
    Failure failure;
    const auto wound = wound_runs(ops, x, y, off, nullptr, failure);
    const I runs = wound.runs;
    if (!runs) return perimeter;
    const auto& run_line = wound.run_line;
    const auto& run_start = wound.run_start;
    const auto& run_stop = wound.run_stop;
    const auto& line_ring = wound.line_key;
    const auto& line_ux = wound.line_ux;
    const auto& line_uy = wound.line_uy;

    // 7. Each run's exact length bracket at 2^-16 and Manhattan length, then per-ring sums
    //    (runs follow their lines, and lines are ordered by ring).
    std::vector<I> run_ring(runs), low(runs), high(runs), manhattan(runs);
#pragma omp parallel for schedule(static)
    for (I r = 0; r < runs; ++r) {
        const I l = run_line[r], along = run_stop[r] - run_start[r];
        run_ring[r] = line_ring[l];
        const W dx = line_ux[l] == 0 ? W(0) : W(along);
        const W dy = line_ux[l] == 0 ? W(along) : W(along) * line_uy[l] / line_ux[l];
        const U ell = U(dx * dx + dy * dy);
        const U run_manhattan = magnitude(dx) + magnitude(dy);
        if (ell > U(INT64_MAX)) { failure.set("perimeter edge exceeds exact length budget"); continue; }
        if (run_manhattan >= (U{1} << 46)) { failure.set("perimeter outline exceeds exact length budget"); continue; }
        const U q = root(ell), remainder = ell - q * q;
        U lo = 0, hi = 0;
        if (!remainder) { lo = hi = q << kFraction; }
        else if (ell < (U{1} << 31)) {
            const U scaled = root(ell << (2 * kFraction));
            lo = scaled; hi = scaled + 1;
        } else {
            const U num = remainder << kFraction;
            lo = (q << kFraction) + num / (2 * q + 1);
            hi = (q << kFraction) + (num + 2 * q - 1) / (2 * q);
        }
        low[r] = static_cast<I>(lo); high[r] = static_cast<I>(hi); manhattan[r] = static_cast<I>(run_manhattan);
    }
    failure.raise();
    if (ring_row) {   // runs are in ring order and the rows ascend with the rings: still sorted
#pragma omp parallel for schedule(static)
        for (std::size_t r = 0; r < run_ring.size(); ++r) run_ring[r] = (*ring_row)[static_cast<std::size_t>(run_ring[r])];
    }
    const auto start = ring_starts(run_ring, rows);
    const auto low_sum = machine::math::row_totals(ops, start, low);
    const auto high_sum = machine::math::row_totals(ops, start, high);
    const auto manhattan_sum = machine::math::row_totals(ops, start, manhattan);

    // 8. The rounding of each row's exact total, decided from its bracket.
#pragma omp parallel for schedule(static)
    for (I r = 0; r < rows; ++r) {
        if (manhattan_sum[r] >= (I{1} << 46)) { failure.set("perimeter outline exceeds exact length budget"); continue; }
        const I a = (low_sum[r] + (I{1} << (kFraction - 1))) >> kFraction;
        const I b = (high_sum[r] + (I{1} << (kFraction - 1))) >> kFraction;
        if (a != b) { failure.set("perimeter: integer bracket does not decide rounding"); continue; }
        perimeter[r] = a;
    }
    failure.raise();
    return perimeter;
}
}  // namespace

namespace {
std::atomic<std::int64_t> hole_runs_traced{0};     // boundary runs row_hole_loops linked, since load

// The direction (dx, dy) in counter-clockwise order from the positive x axis: exact, no angle.
bool ccw_before(I ax, I ay, I bx, I by) {
    const int ha = (ay < 0 || (ay == 0 && ax < 0)), hb = (by < 0 || (by == 0 && bx < 0));
    if (ha != hb) return ha < hb;
    return W(ax) * by - W(ay) * bx > 0;
}
}  // namespace

// Boundary loops per row: the wound runs keyed by row, each run linked to the run that
// continues its loop at its end, the loops counted as the components of those links, and a
// loop wound against its row's total a hole. At a vertex where loops touch, the link turns
// so that the side opposite the row's interior stays on the same hand (the hole or the
// outside is followed, never crossed), so holes touching each other or the hull at a point
// are separate loops -- KLayout's merged polygons count them so.
std::vector<I> row_hole_loops(ColumnOps& ops, const I* x, const I* y, const std::vector<I>& off,
                              const std::vector<I>& ring_row, I rows) {
    check_offsets(off);
    if (ring_row.size() + 1 != off.size()) throw std::invalid_argument("hole count: one row per ring is required");
    std::vector<I> holes(static_cast<std::size_t>(rows), 0);
    Failure failure;
    const auto wound = wound_runs(ops, x, y, off, &ring_row, failure);
    const I runs = wound.runs;
    if (!runs) return holes;
    if (runs > I(UINT32_MAX)) throw std::overflow_error("hole count: more boundary runs than uint32 labels");
    hole_runs_traced.fetch_add(runs, std::memory_order_relaxed);

    // 1. Each run as a directed segment: its row, its start and end points, its direction.
    std::vector<I> row(runs), sx(runs), sy(runs), ex(runs), ey(runs), dx(runs), dy(runs);
#pragma omp parallel for schedule(static)
    for (I r = 0; r < runs; ++r) {
        const I l = wound.run_line[r], ux = wound.line_ux[l], uy = wound.line_uy[l];
        const W c = wound.line_c[l];
        auto point = [&](I t, I& px, I& py) {      // the lattice point at parameter t on line l
            if (ux == 0) { px = static_cast<I>(-c); py = t; return; }
            px = t; py = static_cast<I>((c + W(uy) * t) / ux);
        };
        I ax, ay, bx, by;
        point(wound.run_start[r], ax, ay);
        point(wound.run_stop[r], bx, by);
        const bool forward = wound.run_sign[r] > 0;
        row[r] = wound.line_key[l];
        sx[r] = forward ? ax : bx; sy[r] = forward ? ay : by;
        ex[r] = forward ? bx : ax; ey[r] = forward ? by : ay;
        dx[r] = forward ? ux : -ux; dy[r] = forward ? uy : -uy;
        if (std::max({std::abs(ax), std::abs(ay), std::abs(bx), std::abs(by)}) >= (I{1} << 60))
            failure.set("hole count: a coordinate exceeds 2^60");
    }
    failure.raise();

    // 2. Each row's orientation: the sign of its doubled area, taken about a point of the row
    //    (its first run's start) so the 128-bit sums stay within the row's extent.
    std::vector<I> ox(static_cast<std::size_t>(rows), 0), oy(static_cast<std::size_t>(rows), 0);
    std::vector<std::uint8_t> seen(static_cast<std::size_t>(rows), 0);
    for (I r = 0; r < runs; ++r)
        if (!seen[row[r]]) { seen[row[r]] = 1; ox[row[r]] = sx[r]; oy[row[r]] = sy[r]; }
    auto term = [&](I r) {
        const W ax = W(sx[r]) - ox[row[r]], ay = W(sy[r]) - oy[row[r]];
        const W bx = W(ex[r]) - ox[row[r]], by = W(ey[r]) - oy[row[r]];
        return ax * by - bx * ay;
    };
    std::vector<W> row_area(static_cast<std::size_t>(rows), 0);
    for (I r = 0; r < runs; ++r) row_area[row[r]] += term(r);

    // 3. The runs leaving each point, grouped by (row, start point) by one sort, each group in
    //    counter-clockwise order of direction (a group of more than one run is a touching point).
    std::vector<I> group;
    I groups = 0;
    auto out_order = machine::math::lexicographic_order(ops, {row.data(), sx.data(), sy.data()}, runs, &group, &groups);
    std::vector<I> group_start(static_cast<std::size_t>(groups) + 1, 0);
    for (I i = 0; i < runs; ++i) ++group_start[static_cast<std::size_t>(group[out_order[i]]) + 1];
    std::partial_sum(group_start.begin(), group_start.end(), group_start.begin());
#pragma omp parallel for schedule(dynamic, 1024)
    for (I g = 0; g < groups; ++g) {
        if (group_start[g + 1] - group_start[g] < 2) continue;
        std::sort(out_order.begin() + group_start[g], out_order.begin() + group_start[g + 1],
                  [&](I a, I b) { return ccw_before(dx[a], dy[a], dx[b], dy[b]); });
    }

    // 4. Each run's successor: among the runs leaving its end point, the first met turning
    //    from its reversed direction -- counter-clockwise in a row wound counter-clockwise
    //    (its interior on the left, so the right side is followed), clockwise otherwise.
    std::vector<std::uint32_t> pairs(2 * static_cast<std::size_t>(runs));
#pragma omp parallel for schedule(static)
    for (I r = 0; r < runs; ++r) {
        auto lo = std::lower_bound(out_order.begin(), out_order.end(), r, [&](I o, I) {
            return std::tie(row[o], sx[o], sy[o]) < std::tie(row[r], ex[r], ey[r]);
        });
        auto hi = lo;
        while (hi != out_order.end() && row[*hi] == row[r] && sx[*hi] == ex[r] && sy[*hi] == ey[r]) ++hi;
        I next = r;                                  // an open end links to itself
        if (lo != hi) {
            const I rx = -dx[r], ry = -dy[r];
            if (row_area[row[r]] > 0) {
                auto it = std::find_if(lo, hi, [&](I o) { return ccw_before(rx, ry, dx[o], dy[o]); });
                next = it == hi ? *lo : *it;
            } else {
                auto it = std::find_if(std::make_reverse_iterator(hi), std::make_reverse_iterator(lo),
                                       [&](I o) { return ccw_before(dx[o], dy[o], rx, ry); });
                next = it == std::make_reverse_iterator(lo) ? *(hi - 1) : *it;
            }
        }
        pairs[2 * r] = static_cast<std::uint32_t>(r);
        pairs[2 * r + 1] = static_cast<std::uint32_t>(next);
    }

    // 5. Loops = components of the links; a loop wound against its row is a hole.
    std::vector<std::uint32_t> label(static_cast<std::size_t>(runs));
    ops.connected_components(runs, pairs.data(), runs, label.data());
    std::vector<W> loop_area(static_cast<std::size_t>(runs), 0);
    for (I r = 0; r < runs; ++r) loop_area[label[r]] += term(r);
    for (I r = 0; r < runs; ++r) {
        if (label[r] != static_cast<std::uint32_t>(r)) continue;
        const W total = row_area[row[r]], mine = loop_area[r];
        if (total != 0 && mine != 0 && (mine > 0) != (total > 0)) ++holes[row[r]];
    }
    return holes;
}

// Hulls numbered in path order, every owned path given its hull's row, the paths regrouped
// row by row by one counting sort (CSR over the rows). O(paths + vertices).
StoredRows stored_rows(const geometry::LayerPolygons& set) {
    const std::size_t n = set.paths.size();
    const bool owned = set.has_valid_topology();
    std::vector<I> row_of_path(n, -1), owner(n);
    StoredRows out;
    for (std::size_t k = 0; k < n; ++k) {
        owner[k] = owned ? geometry::topology::normalize_owner_index(set.owner_idx[k], n, k) : static_cast<I>(k);
        if (owner[k] == static_cast<I>(k)) row_of_path[k] = out.rows++;
    }
    std::vector<I> start(static_cast<std::size_t>(out.rows) + 1, 0);
    for (std::size_t k = 0; k < n; ++k) {
        if (row_of_path[k] < 0) {                     // a hole path: its owner's row, if a hull
            row_of_path[k] = row_of_path[static_cast<std::size_t>(owner[k])];
            if (row_of_path[k] < 0) continue;         // owned by a non-hull: no row (as 1.2.0)
        }
        ++start[static_cast<std::size_t>(row_of_path[k]) + 1];
    }
    std::partial_sum(start.begin(), start.end(), start.begin());
    const auto rings = static_cast<std::size_t>(start.back());
    out.ring_path.resize(rings);
    out.ring_row.resize(rings);
    auto fill = start;
    for (int pass = 0; pass < 2; ++pass)              // every row's hull first, then the paths it owns
        for (std::size_t k = 0; k < n; ++k) {
            if (row_of_path[k] < 0 || (owner[k] == static_cast<I>(k)) != (pass == 0)) continue;
            const auto at = static_cast<std::size_t>(fill[static_cast<std::size_t>(row_of_path[k])]++);
            out.ring_path[at] = static_cast<I>(k);
            out.ring_row[at] = row_of_path[k];
        }
    out.off.assign(rings + 1, 0);
    for (std::size_t r = 0; r < rings; ++r)
        out.off[r + 1] = out.off[r] + static_cast<I>(set.paths[static_cast<std::size_t>(out.ring_path[r])].size());
    out.x.resize(static_cast<std::size_t>(out.off.back()));
    out.y.resize(out.x.size());
#pragma omp parallel for schedule(static)
    for (std::size_t r = 0; r < rings; ++r) {
        const auto& path = set.paths[static_cast<std::size_t>(out.ring_path[r])];
        for (std::size_t i = 0; i < path.size(); ++i) {
            out.x[static_cast<std::size_t>(out.off[r]) + i] = path[i].x;
            out.y[static_cast<std::size_t>(out.off[r]) + i] = path[i].y;
        }
    }
    return out;
}

std::vector<I> stored_perimeters(ColumnOps& ops, const StoredRows& rows) {
    return row_perimeters(ops, rows.x.data(), rows.y.data(), rows.off, rows.ring_row, rows.rows);
}

std::int64_t hole_loop_work() { return hole_runs_traced.load(); }

std::vector<I> stored_hole_counts(ColumnOps& ops, const StoredRows& rows) {
    return row_hole_loops(ops, rows.x.data(), rows.y.data(), rows.off, rows.ring_row, rows.rows);
}

}  // namespace davinci::port
