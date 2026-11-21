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

#include "bridge/window_area.hpp"

#include "api/polygon_set.hpp"
#include "geometry/topology.hpp"
#include "geometry/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include <omp.h>

namespace davinci::bridge {

namespace {

using Clipper2Lib::Path64;
using Clipper2Lib::Point64;

// Every coordinate offset from the grid's origin, and every grid extent, stays inside this
// bound, so each 128-bit product below has room to spare (at most ~2^92 per term).
constexpr int64_t kOffsetLimit = int64_t{1} << 45;
// At most this many windows: the per-thread grids are 48 B a window.
constexpr int64_t kMostWindows = int64_t{1} << 28;
// One work item covers at most this many edges of one path.
constexpr size_t kChunkEdges = 65536;
// The thread-private grids together stay under this many bytes.
constexpr int64_t kGridBudgetBytes = int64_t{1} << 30;

// floor(a / b) for b > 0, exact in 128 bits.
__int128 floor_div(__int128 a, __int128 b) {
    __int128 q = a / b;
    if ((a % b != 0) && (a < 0)) --q;
    return q;
}

// ceil(a / b) for b > 0, exact in 128 bits.
__int128 ceil_div(__int128 a, __int128 b) {
    return -floor_div(-a, b);
}

// Twice the integral, from height 0 upwards, of a window's clamped height: 2 H(u) where
// H(u) = integral_0^u clamp(v, 0, h) dv. Below the floor nothing, inside the window u^2,
// above it the whole height for the rest (2 h u - h^2). `u` is the height above the floor.
long double twice_clamped_integral(long double u, long double h) {
    if (u <= 0) return 0;
    if (u <= h) return u * u;
    return 2 * h * u - h * h;
}

// One thread's sums: `below` the full-height terms, each at the highest row it reaches, to be
// carried down its column by a running sum; `inside` the exact partial terms of horizontal
// edges; `sloped` the partial terms of sloped edges. All doubled areas, index i * ny + j.
struct WindowSums {
    std::vector<__int128> below;
    std::vector<__int128> inside;
    std::vector<long double> sloped;

    explicit WindowSums(size_t windows) : below(windows, 0), inside(windows, 0), sloped(windows, 0) {}
};

// A slice of one path's edges: edges begin..end-1 of path `path`, edge e running from vertex e
// to vertex e + 1 (the last one closing the path).
struct EdgeChunk {
    size_t path;
    size_t begin;
    size_t end;
};

// Adds edge a -> b of a path whose interior lies to its `orientation` side (+1: the path is
// counter-clockwise around material, -1: clockwise, or a hole) to `sums`. Coordinates are
// offsets from the grid's origin. O(columns spanned x rows passed through).
void add_edge(const Point64& a, const Point64& b, int orientation, const WindowGrid& grid,
              WindowSums& sums) {
    const int64_t xa = a.x, ya = a.y, xb = b.x, yb = b.y;
    if (xa == xb) return;  // a vertical edge has no dx
    const int64_t x_lo = std::min(xa, xb), x_hi = std::max(xa, xb);
    // the columns whose open x-range the edge's open x-range meets
    const int64_t first_col = static_cast<int64_t>(
        std::max<__int128>(0, floor_div(x_lo - grid.sw, grid.px) + 1));
    const int64_t last_col = static_cast<int64_t>(
        std::min<__int128>(grid.nx - 1, ceil_div(x_hi, grid.px) - 1));
    // the boundary integral's sign: -(integral of y dx), times the path's orientation, doubled
    const __int128 sign = -2 * static_cast<__int128>(orientation);
    for (int64_t col = first_col; col <= last_col; ++col) {
        const int64_t left = col * grid.px, right = left + grid.sw;
        const int64_t s = std::clamp(xa, left, right), t = std::clamp(xb, left, right);
        const int64_t span = t - s;  // signed, in the edge's direction
        if (span == 0) continue;
        const size_t base = static_cast<size_t>(col) * static_cast<size_t>(grid.ny);
        if (ya == yb) {
            // A HORIZONTAL EDGE: every window wholly below it gets span * height; the window
            // whose open y-range holds it gets span * (its height above that window's floor).
            const __int128 full_row = floor_div(ya - grid.sh, grid.py);
            if (full_row >= 0) {
                const int64_t row = static_cast<int64_t>(std::min<__int128>(full_row, grid.ny - 1));
                sums.below[base + static_cast<size_t>(row)] += sign * span * grid.sh;
            }
            const int64_t row_lo = static_cast<int64_t>(std::max<__int128>(0, full_row + 1));
            const int64_t row_hi = static_cast<int64_t>(
                std::min<__int128>(grid.ny - 1, ceil_div(ya, grid.py) - 1));
            for (int64_t row = row_lo; row <= row_hi; ++row) {
                sums.inside[base + static_cast<size_t>(row)] +=
                    sign * span * static_cast<__int128>(ya - row * grid.py);
            }
            continue;
        }
        // A SLOPED EDGE: its heights at s and t are the rationals num / den, den = |dx| > 0.
        const int64_t dx = xb - xa, dy = yb - ya;
        const __int128 den = dx > 0 ? dx : -dx;
        const __int128 dir = dx > 0 ? 1 : -1;
        const __int128 num_s = static_cast<__int128>(ya) * den + static_cast<__int128>(s - xa) * dy * dir;
        const __int128 num_t = static_cast<__int128>(ya) * den + static_cast<__int128>(t - xa) * dy * dir;
        const __int128 num_lo = std::min(num_s, num_t), num_hi = std::max(num_s, num_t);
        const __int128 pitch = static_cast<__int128>(grid.py) * den;
        // windows wholly below the piece: top <= its lowest point, exactly as for a flat edge
        const __int128 full_row = floor_div(num_lo - static_cast<__int128>(grid.sh) * den, pitch);
        if (full_row >= 0) {
            const int64_t row = static_cast<int64_t>(std::min<__int128>(full_row, grid.ny - 1));
            sums.below[base + static_cast<size_t>(row)] += sign * span * grid.sh;
        }
        // windows whose floor lies below the piece's highest point and whose top lies above
        // its lowest: twice (H(u_t) - H(u_s)) dx / dy, the clamped height integrated along it
        const int64_t row_lo = static_cast<int64_t>(std::max<__int128>(0, full_row + 1));
        const int64_t row_hi = static_cast<int64_t>(
            std::min<__int128>(grid.ny - 1, ceil_div(num_hi, pitch) - 1));
        const long double height = static_cast<long double>(grid.sh);
        const long double run_over_rise = static_cast<long double>(dx) / static_cast<long double>(dy);
        for (int64_t row = row_lo; row <= row_hi; ++row) {
            const __int128 floor_num = static_cast<__int128>(row) * pitch;
            const long double u_s = static_cast<long double>(num_s - floor_num) / static_cast<long double>(den);
            const long double u_t = static_cast<long double>(num_t - floor_num) / static_cast<long double>(den);
            const long double integral = (twice_clamped_integral(u_t, height)
                                          - twice_clamped_integral(u_s, height)) * run_over_rise;
            sums.sloped[base + static_cast<size_t>(row)] -= static_cast<long double>(orientation) * integral;
        }
    }
}

}  // namespace

bool window_twice_areas(api::PolygonSet& set, const WindowGrid& grid,
                        std::vector<int64_t>& twice_area, const std::vector<uint8_t>* skip) {
    twice_area.clear();
    if (skip && skip->size() != set.get_data().paths.size()) return false;
    if (grid.nx < 1 || grid.ny < 1 || grid.px <= 0 || grid.py <= 0 || grid.sw < grid.px ||
        grid.sh < grid.py) {
        return false;
    }
    if (grid.nx > kMostWindows / grid.ny) return false;
    const auto within = [](__int128 v) { return v > -kOffsetLimit && v < kOffsetLimit; };
    if (!within(grid.sw) || !within(grid.sh) || !within(static_cast<__int128>(grid.nx) * grid.px + grid.sw) ||
        !within(static_cast<__int128>(grid.ny) * grid.py + grid.sh) || !within(grid.ox) || !within(grid.oy)) {
        return false;
    }
    const size_t windows = static_cast<size_t>(grid.nx * grid.ny);
    const geometry::LayerPolygons& data = set.get_data();
    const size_t paths = data.paths.size();
    twice_area.assign(windows, 0);
    if (paths == 0) return true;
    if (!data.has_valid_topology()) return false;

    // Per path, the side its material lies on: the winding (from its doubled shoelace) times
    // its role, +1 for a hull, -1 for a hole. A degenerate path (no area) contributes nothing,
    // and so does a skipped one (left at 0, not read at all: the copy would not hold it).
    std::vector<int8_t> orientation(paths, 0);
    bool in_range = true;
    size_t edge_total = 0;
    for (size_t k = 0; k < paths; ++k) {
        if (skip && (*skip)[k]) continue;
        const Path64& path = data.paths[k];
        edge_total += path.size();
        __int128 shoelace = 0;
        for (size_t i = 0; i < path.size(); ++i) {
            const Point64& a = path[i];
            const Point64& b = path[(i + 1) % path.size()];
            if (!within(static_cast<__int128>(a.x) - grid.ox) || !within(static_cast<__int128>(a.y) - grid.oy)) {
                in_range = false;
            }
            shoelace += static_cast<__int128>(a.x) * b.y - static_cast<__int128>(b.x) * a.y;
        }
        const bool hull = static_cast<size_t>(
            geometry::topology::normalize_owner_index(data.owner_idx[k], paths, k)) == k;
        const int winding = shoelace > 0 ? 1 : (shoelace < 0 ? -1 : 0);
        orientation[k] = static_cast<int8_t>(hull ? winding : -winding);
    }
    if (!in_range) return false;

    std::vector<EdgeChunk> chunks;
    for (size_t k = 0; k < paths; ++k) {
        const size_t n = data.paths[k].size();
        if (n < 2 || orientation[k] == 0) continue;
        for (size_t begin = 0; begin < n; begin += kChunkEdges) {
            chunks.push_back({k, begin, std::min(n, begin + kChunkEdges)});
        }
    }
    int threads = edge_total < kChunkEdges ? 1 : omp_get_max_threads();
    const int64_t per_thread = static_cast<int64_t>(windows) * 48;
    threads = std::max(1, std::min<int>(threads, static_cast<int>(
        std::max<int64_t>(1, kGridBudgetBytes / std::max<int64_t>(1, per_thread)))));

    WindowSums total(windows);
    const auto chunk_count = static_cast<int64_t>(chunks.size());
#pragma omp parallel num_threads(threads)
    {
        WindowSums local(windows);
#pragma omp for schedule(dynamic, 1)
        for (int64_t c = 0; c < chunk_count; ++c) {
            const EdgeChunk& chunk = chunks[static_cast<size_t>(c)];
            const Path64& path = data.paths[chunk.path];
            const int side = orientation[chunk.path];
            for (size_t e = chunk.begin; e < chunk.end; ++e) {
                const Point64& from = path[e];
                const Point64& to = path[(e + 1) % path.size()];
                add_edge(Point64(from.x - grid.ox, from.y - grid.oy), Point64(to.x - grid.ox, to.y - grid.oy),
                         side, grid, local);
            }
        }
#pragma omp critical(davinci_bridge_window_area_sum)
        {
            for (size_t w = 0; w < windows; ++w) {
                total.below[w] += local.below[w];
                total.inside[w] += local.inside[w];
                total.sloped[w] += local.sloped[w];
            }
        }
    }

    // carry each full-height term down its column, then add the partial terms
    const auto ny = static_cast<size_t>(grid.ny);
    for (size_t col = 0; col < static_cast<size_t>(grid.nx); ++col) {
        __int128 carried = 0;
        for (size_t row = ny; row-- > 0;) {
            const size_t w = col * ny + row;
            carried += total.below[w];
            const __int128 value = carried + total.inside[w] + static_cast<__int128>(std::llround(total.sloped[w]));
            if (value > std::numeric_limits<int64_t>::max() || value < std::numeric_limits<int64_t>::min()) {
                twice_area.clear();
                return false;
            }
            twice_area[w] = static_cast<int64_t>(value);
        }
    }
    return true;
}

}  // namespace davinci::bridge
