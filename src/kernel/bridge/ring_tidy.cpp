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

#include "bridge/ring_tidy.hpp"

#include <omp.h>

#include <algorithm>
#include <type_traits>
#include <utility>

namespace davinci::bridge {

namespace {

using i64 = std::int64_t;

// a - b at the run's width (wrapping), widened, as release 1.2.0's carrier formed it
template <class W>
i64 diff(W a, W b) {
    using U = std::make_unsigned_t<W>;
    return static_cast<i64>(static_cast<W>(static_cast<U>(static_cast<U>(a) - static_cast<U>(b))));
}

i64 wmul(i64 a, i64 b) { return static_cast<i64>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b)); }
i64 wsub(i64 a, i64 b) { return static_cast<i64>(static_cast<std::uint64_t>(a) - static_cast<std::uint64_t>(b)); }
i64 wadd(i64 a, i64 b) { return static_cast<i64>(static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b)); }

// Which vertices of one ring the compression keeps (1) -- all when none goes.
template <class W>
i64 kept_of(const W* x, const W* y, i64 n, std::vector<std::uint8_t>& keep) {
    keep.assign(static_cast<std::size_t>(n), 1);
    if (n == 0) return 0;
    std::vector<std::uint8_t> straight(static_cast<std::size_t>(n), 0);
    bool any = false;
    for (i64 i = 0; i < n; ++i) {
        const i64 p = (i - 1 + n) % n, q = (i + 1) % n;
        const i64 ax = diff(x[i], x[p]), ay = diff(y[i], y[p]);
        const i64 bx = diff(x[q], x[i]), by = diff(y[q], y[i]);
        const bool s = wsub(wmul(ax, by), wmul(ay, bx)) == 0 && wadd(wmul(ax, bx), wmul(ay, by)) > 0;
        straight[static_cast<std::size_t>(i)] = s;
        any = any || s;
    }
    if (!any) return n;
    // a vertex whose coordinates repeat in the ring is never dropped
    std::vector<std::pair<std::pair<i64, i64>, i64>> pts(static_cast<std::size_t>(n));
    for (i64 i = 0; i < n; ++i) pts[static_cast<std::size_t>(i)] = {{static_cast<i64>(x[i]), static_cast<i64>(y[i])}, i};
    std::sort(pts.begin(), pts.end());
    std::vector<std::uint8_t> repeated(static_cast<std::size_t>(n), 0);
    for (std::size_t a = 0; a < pts.size();) {
        std::size_t b = a + 1;
        while (b < pts.size() && pts[b].first == pts[a].first) ++b;
        if (b - a > 1) {
            for (std::size_t k = a; k < b; ++k) repeated[static_cast<std::size_t>(pts[k].second)] = 1;
        }
        a = b;
    }
    i64 drop = 0;
    for (i64 i = 0; i < n; ++i) drop += straight[static_cast<std::size_t>(i)] && !repeated[static_cast<std::size_t>(i)];
    if (n - drop < 3) return n;
    for (i64 i = 0; i < n; ++i) {
        if (straight[static_cast<std::size_t>(i)] && !repeated[static_cast<std::size_t>(i)]) keep[static_cast<std::size_t>(i)] = 0;
    }
    return n - drop;
}

}  // namespace

template <class W>
void tidy_rings(const W* x, const W* y, const i64* sizes, i64 rings, bool compress, bool orient, int threads,
                std::vector<W>& out_x, std::vector<W>& out_y, std::vector<i64>& out_sizes) {
    std::vector<i64> start(static_cast<std::size_t>(rings) + 1, 0);
    for (i64 r = 0; r < rings; ++r) start[static_cast<std::size_t>(r) + 1] = start[static_cast<std::size_t>(r)] + sizes[r];
    out_sizes.assign(static_cast<std::size_t>(rings), 0);
    const int team = threads > 0 ? threads : omp_get_max_threads();
    // PASS ONE: what each ring keeps.
#pragma omp parallel num_threads(team)
    {
        std::vector<std::uint8_t> keep;
#pragma omp for schedule(dynamic, 256)
        for (i64 r = 0; r < rings; ++r) {
            const i64 o = start[static_cast<std::size_t>(r)], n = sizes[r];
            out_sizes[static_cast<std::size_t>(r)] = compress ? kept_of(x + o, y + o, n, keep) : n;
        }
    }
    std::vector<i64> at(static_cast<std::size_t>(rings) + 1, 0);
    for (i64 r = 0; r < rings; ++r) at[static_cast<std::size_t>(r) + 1] = at[static_cast<std::size_t>(r)] + out_sizes[static_cast<std::size_t>(r)];
    out_x.resize(static_cast<std::size_t>(at[static_cast<std::size_t>(rings)]));
    out_y.resize(static_cast<std::size_t>(at[static_cast<std::size_t>(rings)]));
    // PASS TWO: the kept vertices, each ring reversed whole when its area is positive.
#pragma omp parallel num_threads(team)
    {
        std::vector<std::uint8_t> keep;
#pragma omp for schedule(dynamic, 256)
        for (i64 r = 0; r < rings; ++r) {
            const i64 o = start[static_cast<std::size_t>(r)], n = sizes[r];
            const i64 base = at[static_cast<std::size_t>(r)], m = out_sizes[static_cast<std::size_t>(r)];
            if (compress && m != n) {
                kept_of(x + o, y + o, n, keep);
            } else {
                keep.assign(static_cast<std::size_t>(n), 1);
            }
            i64 w = 0;
            for (i64 i = 0; i < n; ++i) {
                if (!keep[static_cast<std::size_t>(i)]) continue;
                out_x[static_cast<std::size_t>(base + w)] = x[o + i];
                out_y[static_cast<std::size_t>(base + w)] = y[o + i];
                ++w;
            }
            if (!orient || m == 0) continue;
            __int128 area2 = 0;
            for (i64 i = 0; i < m; ++i) {
                const i64 j = i + 1 < m ? i + 1 : 0;
                const __int128 xi = out_x[static_cast<std::size_t>(base + i)], yi = out_y[static_cast<std::size_t>(base + i)];
                const __int128 xj = out_x[static_cast<std::size_t>(base + j)], yj = out_y[static_cast<std::size_t>(base + j)];
                area2 += xi * yj - xj * yi;
            }
            if (area2 > 0) {
                std::reverse(out_x.begin() + base, out_x.begin() + base + m);
                std::reverse(out_y.begin() + base, out_y.begin() + base + m);
            }
        }
    }
}

template void tidy_rings<std::int32_t>(const std::int32_t*, const std::int32_t*, const i64*, i64, bool, bool, int,
                                       std::vector<std::int32_t>&, std::vector<std::int32_t>&, std::vector<i64>&);
template void tidy_rings<std::int64_t>(const std::int64_t*, const std::int64_t*, const i64*, i64, bool, bool, int,
                                       std::vector<std::int64_t>&, std::vector<std::int64_t>&, std::vector<i64>&);

}  // namespace davinci::bridge
