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

#include "checks/distance_checks_detail.hpp"

namespace davinci::checks {

// ====================================================================== raw absence proof

bool raw_positive_check_is_empty(CompareOp op, const EdgeSpan& subject, const EdgeSpan& intruder,
                                 const CheckOptions& o) {
    double d;
    if (op == CompareOp::Lt) {
        d = o.rule_dbu;
    } else if (op == CompareOp::Le) {
        d = o.rule_dbu + o.one_dbu;
    } else {
        throw std::invalid_argument("raw_positive_check_is_empty op must be '<' or '<='");
    }
    require_distance(d);
    if (subject.coords64 || intruder.coords64) {
        throw std::invalid_argument("raw_positive_check_is_empty takes int32 edges");
    }
    const int T = resolve_threads(o.threads);
    const DebugLog dbg(o.debug);
    Clock total;
    dbg.line("raw_absence_start", total,
             kvs("faces", facing_word(o).c_str()) + kvf("distance_dbu", d, "%.6g") + kv("subject_edges", subject.n) +
                 kv("intruder_edges", intruder.n) + kv("threads", T));
    if (subject.n == 0 || intruder.n == 0) {
        return true;
    }
    const std::int32_t* se = static_cast<const std::int32_t*>(subject.edges);
    const std::int32_t* ie = static_cast<const std::int32_t*>(intruder.edges);

    Clock grid_t;
    Grid grid;
    {
        GridParams gp = edge_grid_params<std::int32_t>(ie, intruder.n, d, T);
        edge_grid_build<std::int32_t>(ie, intruder.n, gp, grid, T);
    }
    dbg.line("raw_absence_grid", grid_t, kv("cells", static_cast<long long>(grid.counts.size()) - 1) +
                                             kv("items", static_cast<long long>(grid.items.size())) +
                                             kv("cell_size", grid.g.cs));

    // no projection window: the proof is over raw edges, where a window could only drop pairs
    const PairRules rules(make_pair_query(o, d, false));
    const i64 margin = ceil_i64(d);
    const GridParams& g = grid.g;
    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();

    // Any admissible pair settles the answer, so the candidate lists need no de-duplication:
    // a repeated candidate only repeats a check.
    const i64 block_size = 32768;
    const i64 nb = (subject.n + block_size - 1) / block_size;
    std::atomic<bool> found{false};
    ErrorSink sink;
    Clock kernel;
#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
    for (i64 b = 0; b < nb; ++b) {
        sink.run([&] {
            const i64 lo = b * block_size;
            const i64 hi = std::min(subject.n, lo + block_size);
            Marker marker;
            for (i64 edge_idx = lo; edge_idx < hi; ++edge_idx) {
                if (found.load(std::memory_order_relaxed)) {
                    return;
                }
                // inputs arrive counter-clockwise: reverse for the clockwise pair test
                const Edge a{se[4 * edge_idx + 2], se[4 * edge_idx + 3], se[4 * edge_idx], se[4 * edge_idx + 1]};
                i64 lox = imin(a.x1, a.x2) - margin;
                i64 loy = imin(a.y1, a.y2) - margin;
                i64 hix = imax(a.x1, a.x2) + margin;
                i64 hiy = imax(a.y1, a.y2) + margin;
                i64 cx1 = floordiv(lox - g.gx0, g.cs), cy1 = floordiv(loy - g.gy0, g.cs);
                i64 cx2 = floordiv(hix - g.gx0, g.cs), cy2 = floordiv(hiy - g.gy0, g.cs);
                if (cx1 < 0) cx1 = 0;
                if (cy1 < 0) cy1 = 0;
                if (cx2 > g.nx - 1) cx2 = g.nx - 1;
                if (cy2 > g.ny - 1) cy2 = g.ny - 1;
                for (i64 cy = cy1; cy <= cy2; ++cy) {
                    for (i64 cx = cx1; cx <= cx2; ++cx) {
                        const i64 c = cy * g.nx + cx;
                        for (i64 k = counts[c]; k < counts[c + 1]; ++k) {
                            const std::int32_t* r = ie + 4 * static_cast<i64>(items[k]);
                            const Edge e{r[2], r[3], r[0], r[1]};
                            if (edge_boxes_apart(a, e, d)) {
                                continue;
                            }
                            if (rules.find_marker(a, e, marker)) {
                                found.store(true, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                }
            }
        });
    }
    sink.rethrow();
    dbg.line("raw_absence_complete", total, kv("empty", found.load() ? 0 : 1) +
                                                kvf("kernel_s", kernel.seconds(), "%.3f"));
    return !found.load();
}

}  // namespace davinci::checks
