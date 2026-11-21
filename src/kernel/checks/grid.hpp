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

// Uniform CSR grids over edge or polygon bounding boxes: a conservative
// prefilter for the distance checks (cell >= ceil(d), cell count capped near
// 4 x edges, at most 4,194,304 cells). The items of a cell are in ascending
// index order, whatever the thread count: a threaded build fills cells with
// atomic cursors and sorts every cell afterwards.

#pragma once

#include "checks/parallel.hpp"
#include "checks/edge_boxes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace davinci::checks::detail {

struct BBox {
    i64 xlo, ylo, xhi, yhi;
};

struct GridParams {
    i64 gx0 = 0, gy0 = 0, cs = 1, nx = 1, ny = 1;
};

struct Grid {
    GridParams g;
    std::vector<i64> counts{0, 0};  // CSR offsets, nx * ny + 1
    std::vector<std::int32_t> items;

    void reset_empty() {
        g = GridParams{};
        counts.assign(2, 0);
        items.clear();
    }
};

// edges per thread of the threaded grid passes
constexpr i64 kGridGrain = static_cast<i64>(1) << 17;
constexpr i64 kMaxGridCells = 4194304;

// ceil(d) as a 64-bit integer; d must be finite and below 2^62 (checked by the
// public entry points)
inline i64 ceil_i64(double d) { return static_cast<i64>(std::ceil(d)); }

// Coordinates beyond +-2^61 would overflow the span / cell-count arithmetic of the grids (the
// edge products overflow long before: real layouts are int32).
constexpr i64 kMaxCoord = static_cast<i64>(1) << 61;

inline void require_grid_range(i64 x0, i64 y0, i64 x1, i64 y1) {
    if (x0 < -kMaxCoord || y0 < -kMaxCoord || x1 > kMaxCoord || y1 > kMaxCoord || x0 > x1 || y0 > y1) {
        throw std::invalid_argument("distance checks: coordinate outside the supported range (|x| <= 2^61)");
    }
}

// Grid origin / cell size / dims for an edge array (rows of 4 coordinates):
// only a conservative prefilter, so the cell count is capped near the edge count.
template <class C>
GridParams edge_grid_params(const C* e, i64 n, double d, int threads) {
    i64 gx0 = e[0], gy0 = e[1], gx1 = gx0, gy1 = gy0;
    threads = threads_for(n, kGridGrain, threads);
    if (threads > 1) {
#pragma omp parallel for num_threads(threads) schedule(static) reduction(min : gx0, gy0) \
    reduction(max : gx1, gy1)
        for (i64 i = 0; i < n; ++i) {
            const C* r = e + 4 * i;
            for (int c = 0; c < 4; c += 2) {
                i64 x = r[c], y = r[c + 1];
                if (x < gx0) gx0 = x;
                if (x > gx1) gx1 = x;
                if (y < gy0) gy0 = y;
                if (y > gy1) gy1 = y;
            }
        }
    } else {
        for (i64 i = 0; i < n; ++i) {
            const C* r = e + 4 * i;
            for (int c = 0; c < 4; c += 2) {
                i64 x = r[c], y = r[c + 1];
                if (x < gx0) gx0 = x;
                if (x > gx1) gx1 = x;
                if (y < gy0) gy0 = y;
                if (y > gy1) gy1 = y;
            }
        }
    }
    require_grid_range(gx0, gy0, gx1, gy1);
    i64 cs = ceil_i64(d);
    if (cs < 1) cs = 1;
    i64 max_cells = 4 * n + 64;
    if (max_cells > kMaxGridCells) max_cells = kMaxGridCells;
    i64 nx, ny;
    while (true) {
        nx = floordiv(gx1 - gx0, cs) + 1;
        ny = floordiv(gy1 - gy0, cs) + 1;
        if (static_cast<__int128>(nx) * static_cast<__int128>(ny) <= max_cells) break;
        cs *= 2;
    }
    GridParams p;
    p.gx0 = gx0;
    p.gy0 = gy0;
    p.cs = cs;
    p.nx = nx;
    p.ny = ny;
    return p;
}

template <class C>
inline void edge_cells(const C* r, const GridParams& g, i64& cx1, i64& cy1, i64& cx2, i64& cy2) {
    i64 x1 = r[0], y1 = r[1], x2 = r[2], y2 = r[3];
    cx1 = floordiv((x1 < x2 ? x1 : x2) - g.gx0, g.cs);
    cy1 = floordiv((y1 < y2 ? y1 : y2) - g.gy0, g.cs);
    cx2 = floordiv((x2 > x1 ? x2 : x1) - g.gx0, g.cs);
    cy2 = floordiv((y2 > y1 ? y2 : y1) - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;
}

// The boxes lie inside the grid by construction; the clamps keep a wrong grid from ever
// indexing outside its counts.
inline void bbox_cells(const BBox& b, const GridParams& g, i64& cx1, i64& cy1, i64& cx2, i64& cy2) {
    cx1 = floordiv(b.xlo - g.gx0, g.cs);
    cy1 = floordiv(b.ylo - g.gy0, g.cs);
    cx2 = floordiv(b.xhi - g.gx0, g.cs);
    cy2 = floordiv(b.yhi - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;
}

// Shared CSR construction. `cells(i, cx1, cy1, cx2, cy2)` yields the cell range of item i.
template <class CellsFn>
void csr_build(i64 n, const GridParams& g, CellsFn cells, Grid& out, int threads) {
    if (n > static_cast<i64>(INT32_MAX)) {
        throw std::invalid_argument("distance checks: more than 2^31 - 1 edges in one grid");
    }
    if (g.nx < 1 || g.ny < 1 || g.cs < 1 ||
        static_cast<__int128>(g.nx) * static_cast<__int128>(g.ny) > (static_cast<__int128>(1) << 28)) {
        throw std::invalid_argument("distance checks: grid dimensions out of range");
    }
    const i64 ncell = g.nx * g.ny;
    out.g = g;
    out.counts.assign(static_cast<std::size_t>(ncell) + 1, 0);
    i64* counts = out.counts.data();
    threads = threads_for(n, kGridGrain, threads);
    const bool threaded = threads > 1;

    if (!threaded) {
        for (i64 i = 0; i < n; ++i) {
            i64 cx1, cy1, cx2, cy2;
            cells(i, cx1, cy1, cx2, cy2);
            for (i64 cy = cy1; cy <= cy2; ++cy)
                for (i64 cx = cx1; cx <= cx2; ++cx) counts[cy * g.nx + cx + 1] += 1;
        }
        for (i64 c = 0; c < ncell; ++c) counts[c + 1] += counts[c];
        out.items.assign(static_cast<std::size_t>(counts[ncell]), 0);
        std::vector<i64> fill(counts, counts + ncell);
        for (i64 i = 0; i < n; ++i) {
            i64 cx1, cy1, cx2, cy2;
            cells(i, cx1, cy1, cx2, cy2);
            for (i64 cy = cy1; cy <= cy2; ++cy)
                for (i64 cx = cx1; cx <= cx2; ++cx) {
                    i64 c = cy * g.nx + cx;
                    out.items[static_cast<std::size_t>(fill[c])] = static_cast<std::int32_t>(i);
                    fill[c] += 1;
                }
        }
        return;
    }

#pragma omp parallel for num_threads(threads) schedule(static)
    for (i64 i = 0; i < n; ++i) {
        i64 cx1, cy1, cx2, cy2;
        cells(i, cx1, cy1, cx2, cy2);
        for (i64 cy = cy1; cy <= cy2; ++cy)
            for (i64 cx = cx1; cx <= cx2; ++cx) {
#pragma omp atomic update
                counts[cy * g.nx + cx + 1] += 1;
            }
    }
    for (i64 c = 0; c < ncell; ++c) counts[c + 1] += counts[c];
    out.items.assign(static_cast<std::size_t>(counts[ncell]), 0);
    std::int32_t* items = out.items.data();
    std::vector<i64> fill(counts, counts + ncell);
    i64* cursor = fill.data();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (i64 i = 0; i < n; ++i) {
        i64 cx1, cy1, cx2, cy2;
        cells(i, cx1, cy1, cx2, cy2);
        for (i64 cy = cy1; cy <= cy2; ++cy)
            for (i64 cx = cx1; cx <= cx2; ++cx) {
                i64 pos;
#pragma omp atomic capture
                {
                    pos = cursor[cy * g.nx + cx];
                    cursor[cy * g.nx + cx] += 1;
                }
                items[pos] = static_cast<std::int32_t>(i);
            }
    }
    // The fill order within a cell followed the thread schedule: sort every cell so the
    // result equals the serial (ascending index) build.
    constexpr i64 kChunk = 4096;
    const i64 nchunk = (ncell + kChunk - 1) / kChunk;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (i64 ch = 0; ch < nchunk; ++ch) {
        i64 lo = ch * kChunk, hi = std::min(ncell, lo + kChunk);
        for (i64 c = lo; c < hi; ++c) {
            i64 b = counts[c], e = counts[c + 1];
            if (e - b > 1) {
                std::sort(items + b, items + e);
            }
        }
    }
}

// Bin edges into a uniform grid by their bounding boxes (CSR).
template <class C>
void edge_grid_build(const C* e, i64 n, const GridParams& g, Grid& out, int threads) {
    csr_build(
        n, g,
        [&](i64 i, i64& cx1, i64& cy1, i64& cx2, i64& cy2) { edge_cells(e + 4 * i, g, cx1, cy1, cx2, cy2); },
        out, threads);
}

// Bin polygon bounding boxes into a uniform grid (CSR); the boxes lie inside the grid.
inline void bbox_grid_build(const BBox* bb, i64 n, const GridParams& g, Grid& out, int threads) {
    csr_build(
        n, g,
        [&](i64 i, i64& cx1, i64& cy1, i64& cx2, i64& cy2) { bbox_cells(bb[i], g, cx1, cy1, cx2, cy2); },
        out, threads);
}

// Indices of edges whose grid cells meet the probe bbox grown by `margin` (a
// superset of the edges within Chebyshev distance `margin`), de-duplicated with the
// stamp array, in cell order. Returns the count.
inline i64 edge_grid_query(i64 bx1, i64 by1, i64 bx2, i64 by2, i64 margin, const Grid& grid,
                           i64* stamp, i64 stamp_val, i64* out_idx) {
    const GridParams& g = grid.g;
    i64 lox = (bx1 < bx2 ? bx1 : bx2) - margin;
    i64 loy = (by1 < by2 ? by1 : by2) - margin;
    i64 hix = (bx2 > bx1 ? bx2 : bx1) + margin;
    i64 hiy = (by2 > by1 ? by2 : by1) + margin;
    i64 cx1 = floordiv(lox - g.gx0, g.cs);
    i64 cy1 = floordiv(loy - g.gy0, g.cs);
    i64 cx2 = floordiv(hix - g.gx0, g.cs);
    i64 cy2 = floordiv(hiy - g.gy0, g.cs);
    if (cx1 < 0) cx1 = 0;
    if (cy1 < 0) cy1 = 0;
    if (cx2 > g.nx - 1) cx2 = g.nx - 1;
    if (cy2 > g.ny - 1) cy2 = g.ny - 1;
    i64 m = 0;
    const i64* counts = grid.counts.data();
    const std::int32_t* items = grid.items.data();
    for (i64 cy = cy1; cy <= cy2; ++cy) {
        for (i64 cx = cx1; cx <= cx2; ++cx) {
            i64 c = cy * g.nx + cx;
            for (i64 k = counts[c]; k < counts[c + 1]; ++k) {
                i64 i = items[k];
                if (stamp[i] == stamp_val) {
                    continue;
                }
                stamp[i] = stamp_val;
                out_idx[m] = i;
                ++m;
            }
        }
    }
    return m;
}

}  // namespace davinci::checks::detail
