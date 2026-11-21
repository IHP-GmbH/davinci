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

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include <clipper2/clipper.h>

namespace davinci::geometry {

// Canonical form of off-grid 45-degree "staircase bars", as the reference
// DRC tool answers them.
//
// A drawn bar whose 45-degree sides meet at corners where the two diagonal
// lines (x+y = c and x-y = k) have MISMATCHED parity has its true corner at
// half-integer coordinates. The reference's merged answer (every merge and
// boolean) puts such a corner at ( floor((c+k)/2), floor((c-k)/2) ): the
// half-integer point snapped DOWN in both coordinates. Measured with twin
// runs on:
//   - the gf180 sab bar (8/8 corners bit-exact, both mirror orientations),
//   - clean on-grid 45-degree polygons (unchanged; formula is exact there),
//   - isolated staircase sides meeting Manhattan edges (the reference
//     answers them as drawn -> we bail),
//   - mid-side 1-DBU jogs between parallel diagonal runs (answered as
//     drawn -> we bail).
// Downstream DRC checks (width/space/separation) measure against the merged
// boundary, so without this pass every check involving such a polygon is
// off by 1 DBU against the reference.
//
// The transform is restricted to rings made ONLY of long 45-degree runs
// joined by unit "stitch" steps, with classes alternating NW/SE vs NE/SW
// and EVERY corner parity-mismatched -- the only pattern measured to move.
// Anything else (Manhattan runs, other slopes, jogs, matched corners)
// returns the ring untouched, so Manhattan layers pay one early-out test.
// The transform is idempotent: its output has no stitches left.

namespace staircase45_detail {

inline int64_t floor_div2(int64_t v) {
    // arithmetic shift = floor division by 2 (two's complement)
    return v >> 1;
}

struct DiagRun {
    int cls = 0;        // 0 = NW/SE (x+y const), 1 = NE/SW (x-y const)
    int64_t line = 0;   // c (x+y) for cls 0, k (x-y) for cls 1
    int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;  // run edge bbox
    int64_t ax = 0, ay = 0, bx = 0, by = 0;              // run endpoints
    size_t idx_a = 0, idx_b = 0;                         // ring indices of endpoints
};

}  // namespace staircase45_detail

// Returns true and rewrites `ring` if it matched the off-grid 45-degree
// bar pattern; otherwise leaves it untouched and returns false.
inline bool canonicalize_offgrid_45_ring(Clipper2Lib::Path64& ring) {
    using namespace staircase45_detail;
    const size_t n = ring.size();
    if (n < 8) {
        return false;  // a mismatched corner needs >=2 verts; 4 corners min
    }

    std::vector<DiagRun> runs;
    runs.reserve(8);
    int stitches_since_run = 0;
    bool first_edge_diag = false;
    bool first_edge_seen = false;

    for (size_t i = 0; i < n; ++i) {
        const auto& a = ring[i];
        const auto& b = ring[(i + 1) % n];
        const int64_t dx = b.x - a.x;
        const int64_t dy = b.y - a.y;
        const int64_t adx = std::llabs(dx);
        const int64_t ady = std::llabs(dy);

        if ((adx <= 1 && ady <= 1) || dx == 0 || dy == 0) {
            // corner connector: unit stitch step or a Manhattan "cap" edge
            // (flat-capped bar ends). Only allowed in small clusters between
            // diagonal runs; validity of a long cap is bounded later by the
            // apex-proximity check.
            if (++stitches_since_run > 2) {
                return false;
            }
            if (!first_edge_seen) {
                first_edge_seen = true;
            }
            continue;
        }
        if (adx != ady) {
            return false;  // arbitrary slope -> answered as drawn
        }

        const int cls = (dx > 0) == (dy > 0) ? 1 : 0;
        const int64_t line = (cls == 0) ? (a.x + a.y) : (a.x - a.y);
        if (!first_edge_seen) {
            first_edge_seen = true;
            first_edge_diag = true;
        }
        if (!runs.empty() && runs.back().cls == cls) {
            if (runs.back().line != line || stitches_since_run != 0) {
                // same-class neighbor: collinear continuation is fine,
                // a stitch-separated jog (answered as drawn) is not
                return false;
            }
            auto& r = runs.back();
            r.min_x = std::min(r.min_x, std::min(a.x, b.x));
            r.max_x = std::max(r.max_x, std::max(a.x, b.x));
            r.min_y = std::min(r.min_y, std::min(a.y, b.y));
            r.max_y = std::max(r.max_y, std::max(a.y, b.y));
            r.bx = b.x; r.by = b.y; r.idx_b = (i + 1) % n;
        } else {
            DiagRun r;
            r.cls = cls;
            r.line = line;
            r.min_x = std::min(a.x, b.x); r.max_x = std::max(a.x, b.x);
            r.min_y = std::min(a.y, b.y); r.max_y = std::max(a.y, b.y);
            r.ax = a.x; r.ay = a.y; r.bx = b.x; r.by = b.y;
            r.idx_a = i; r.idx_b = (i + 1) % n;
            runs.push_back(r);
        }
        stitches_since_run = 0;
    }

    // a ring may start mid-diagonal: the first and last classified runs are
    // then the same run split across the wrap — merge them
    if (runs.size() > 1 && first_edge_diag && stitches_since_run == 0 &&
        runs.front().cls == runs.back().cls &&
        runs.front().line == runs.back().line) {
        auto& f = runs.front();
        const auto& l = runs.back();
        f.min_x = std::min(f.min_x, l.min_x); f.max_x = std::max(f.max_x, l.max_x);
        f.min_y = std::min(f.min_y, l.min_y); f.max_y = std::max(f.max_y, l.max_y);
        f.ax = l.ax; f.ay = l.ay;  // run now starts where the wrapped piece did
        f.idx_a = l.idx_a;
        runs.pop_back();
    }

    const size_t m = runs.size();
    if (m < 4 || (m % 2) != 0) {
        return false;
    }
    // wrap-around: first and last run must be distinct classes (alternation),
    // and merge the wrap collinear case conservatively by bailing
    for (size_t i = 0; i < m; ++i) {
        if (runs[i].cls == runs[(i + 1) % m].cls) {
            return false;
        }
    }
    // every corner must be parity-mismatched (the measured trigger);
    // mixed rings are left alone (conservative)
    for (size_t i = 0; i < m; ++i) {
        const auto& r1 = runs[i];
        const auto& r2 = runs[(i + 1) % m];
        const int64_t c = (r1.cls == 0) ? r1.line : r2.line;
        const int64_t k = (r1.cls == 0) ? r2.line : r1.line;
        if (((c + k) & 1) == 0) {
            return false;
        }
    }

    // Bar-vs-diamond gate, fitted to the twin runs: the corners move when
    // a vertex off the run's line tucks INSIDE a diagonal run's bbox
    // (sharp bar corners: sab bars, poly2 bars, flat-capped bars), and a
    // ring whose corner vertices all fall OUTSIDE the adjacent diagonals'
    // bboxes is answered as drawn (dnwell diamonds; every probe shape
    // checked). Endpoints of the run itself never count.
    bool tucked = false;
    for (const auto& r : runs) {
        for (const auto& p : ring) {
            if ((p.x == r.ax && p.y == r.ay) || (p.x == r.bx && p.y == r.by)) {
                continue;
            }
            if (p.x < r.min_x || p.x > r.max_x || p.y < r.min_y || p.y > r.max_y) {
                continue;
            }
            const int64_t v = (r.cls == 0) ? (p.x + p.y) : (p.x - p.y);
            if (v == r.line) {
                continue;  // on the run's own line: does not tuck
            }
            tucked = true;
            break;
        }
        if (tucked) {
            break;
        }
    }
    if (!tucked) {
        return false;
    }

    // main-contour corners (one per run pair)
    std::vector<Clipper2Lib::Point64> corners(m);
    for (size_t i = 0; i < m; ++i) {
        const auto& r1 = runs[i];
        const auto& r2 = runs[(i + 1) % m];
        const int64_t c = (r1.cls == 0) ? r1.line : r2.line;
        const int64_t k = (r1.cls == 0) ? r2.line : r1.line;
        corners[i] = Clipper2Lib::Point64(floor_div2(c + k), floor_div2(c - k));
    }
    for (size_t i = 0; i < m; ++i) {
        if (corners[i] == corners[(i + 1) % m]) {
            return false;  // degenerate corner -> keep raw
        }
    }

    // Emit corners plus the reference's corner spikes. The raw cluster at
    // corner i is ring[runs[i].idx_b .. runs[i+1].idx_a] (cyclic,
    // inclusive). If the snapped corner coincides with a cluster vertex, the
    // leftover stitch edges cancel exactly and the answer is the bare
    // corner; otherwise the raw cluster vertices survive as a 1-DBU spike,
    // visited in REVERSED ring order (matched vertex for vertex against the
    // reference's answers).
    Clipper2Lib::Path64 out;
    out.reserve(m * 4);
    for (size_t i = 0; i < m; ++i) {
        const auto& corner = corners[i];
        const size_t lo = runs[i].idx_b;
        const size_t hi = runs[(i + 1) % m].idx_a;
        std::vector<Clipper2Lib::Point64> cluster;
        for (size_t j = lo; ; j = (j + 1) % n) {
            cluster.push_back(ring[j]);
            if (j == hi) break;
            if (cluster.size() > 4) return false;  // runaway guard
        }
        // apex-proximity bound: the corner cluster must be a small rounding
        // of the true diagonal-diagonal corner. This is what keeps chamfered
        // rectangles / octagons (whose diagonal lines intersect far from the
        // Manhattan sides) out of the transform.
        for (const auto& v : cluster) {
            if (std::llabs(v.x - corner.x) > 64 || std::llabs(v.y - corner.y) > 64) {
                return false;
            }
        }
        bool corner_is_raw = false;
        for (const auto& v : cluster) {
            if (v == corner) { corner_is_raw = true; break; }
        }
        out.push_back(corner);
        if (!corner_is_raw) {
            for (auto it = cluster.rbegin(); it != cluster.rend(); ++it) {
                out.push_back(*it);
            }
            out.push_back(corner);
        }
    }

    // orientation must survive the rewrite
    const double old_area = Clipper2Lib::Area(ring);
    const double new_area = Clipper2Lib::Area(out);
    if ((old_area > 0) != (new_area > 0) || new_area == 0.0) {
        return false;
    }

    ring = std::move(out);
    return true;
}

inline void canonicalize_offgrid_45_paths(Clipper2Lib::Paths64& paths) {
    for (auto& ring : paths) {
        canonicalize_offgrid_45_ring(ring);
    }
}

}  // namespace davinci::geometry
