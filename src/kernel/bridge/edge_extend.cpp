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

#include "bridge/edge_extend.hpp"

#include <omp.h>

#include <atomic>
#include <cmath>
#include <limits>

namespace davinci::bridge {

namespace {

using i64 = std::int64_t;

template <class W>
bool fits(__int128 v) {
    return v >= std::numeric_limits<W>::min() && v <= std::numeric_limits<W>::max();
}

// floor(sqrt(v)), exactly, for 0 <= v < 2^63
i64 isqrt(i64 v) {
    if (v <= 0) return 0;
    i64 r = static_cast<i64>(std::sqrt(static_cast<long double>(v)));
    while (r > 0 && static_cast<__int128>(r) * r > v) --r;
    while (static_cast<__int128>(r + 1) * (r + 1) <= v) ++r;
    return r;
}

// the nearest integer to num / den (den > 0), half away from zero
__int128 round_div(__int128 num, __int128 den) {
    const __int128 mag = (2 * (num < 0 ? -num : num) + den) / (2 * den);
    return num < 0 ? -mag : mag;
}

}  // namespace

template <class W>
bool extend_edges(const W* x1, const W* y1, const W* x2, const W* y2, i64 n, i64 before, i64 after, i64 outside,
                  i64 inside, int threads, std::vector<W>& x, std::vector<W>& y) {
    x.assign(static_cast<std::size_t>(4 * n), W{0});
    y.assign(static_cast<std::size_t>(4 * n), W{0});
    std::atomic<bool> ok{true};
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const i64 values[4] = {before, after, outside, inside};
#pragma omp parallel for num_threads(team) schedule(static) if (n > 4096)
    for (i64 k = 0; k < n; ++k) {
        if (!ok.load(std::memory_order_relaxed)) continue;
        const __int128 ex = static_cast<__int128>(x2[k]) - x1[k], ey = static_cast<__int128>(y2[k]) - y1[k];
        // the deltas at the run's width, and inside the window whose squares fit int64
        if (!fits<W>(ex) || !fits<W>(ey) || ex > (i64{1} << 31) || ex < -(i64{1} << 31) || ey > (i64{1} << 31) ||
            ey < -(i64{1} << 31)) {
            ok.store(false, std::memory_order_relaxed);
            continue;
        }
        const bool dead = ex == 0 && ey == 0;
        const i64 rx = dead ? 1 : static_cast<i64>(ex), ry = dead ? 0 : static_cast<i64>(ey);
        i64 length = isqrt(rx * rx + ry * ry);
        if (length < 1) length = 1;
        __int128 cx[4], cy[4];  // back, fore, left, right: along-edge components
        bool good = true;
        for (int v = 0; v < 4; ++v) {
            const __int128 px = static_cast<__int128>(values[v]) * rx, py = static_cast<__int128>(values[v]) * ry;
            if (!fits<i64>(px) || !fits<i64>(py)) good = false;
            cx[v] = round_div(px, length);
            cy[v] = round_div(py, length);
            if (!fits<W>(cx[v]) || !fits<W>(cy[v])) good = false;
        }
        // a = p1 - back - (left_y, -left_x), b = p2 + fore - (left_y, -left_x),
        // c = p2 + fore + (right_y, -right_x), e = p1 - back + (right_y, -right_x)
        const __int128 ox[4] = {-cx[0] - cy[2], cx[1] - cy[2], cx[1] + cy[3], -cx[0] + cy[3]};
        const __int128 oy[4] = {-cy[0] + cx[2], cy[1] + cx[2], cy[1] - cx[3], -cy[0] - cx[3]};
        const __int128 bx[4] = {x1[k], x2[k], x2[k], x1[k]};
        const __int128 by[4] = {y1[k], y2[k], y2[k], y1[k]};
        for (int c = 0; c < 4 && good; ++c) {
            const __int128 vx = bx[c] + ox[c], vy = by[c] + oy[c];
            if (!fits<W>(ox[c]) || !fits<W>(oy[c]) || !fits<W>(vx) || !fits<W>(vy)) {
                good = false;
                break;
            }
            x[static_cast<std::size_t>(4 * k + c)] = static_cast<W>(vx);
            y[static_cast<std::size_t>(4 * k + c)] = static_cast<W>(vy);
        }
        if (!good) ok.store(false, std::memory_order_relaxed);
    }
    return ok.load();
}

template bool extend_edges<std::int32_t>(const std::int32_t*, const std::int32_t*, const std::int32_t*,
                                         const std::int32_t*, i64, i64, i64, i64, i64, int,
                                         std::vector<std::int32_t>&, std::vector<std::int32_t>&);
template bool extend_edges<std::int64_t>(const std::int64_t*, const std::int64_t*, const std::int64_t*,
                                         const std::int64_t*, i64, i64, i64, i64, i64, int,
                                         std::vector<std::int64_t>&, std::vector<std::int64_t>&);

}  // namespace davinci::bridge
