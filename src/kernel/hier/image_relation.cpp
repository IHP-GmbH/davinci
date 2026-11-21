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

// See hier/image_relation.hpp for what is computed and why it is exact.

#include "hier/image_relation.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace davinci::hier {

namespace {

using i128 = __int128;

// The most bin entries the grid may hold (4 B each): past it the region is
// too large or too long-edged to bin, and the caller keeps its flat route.
constexpr i64 kMaxGridItems = i64{1} << 27;

// The most bins the grid may have: a few per edge (a grid over a compact
// extent has about one per two edges) plus a floor for tiny inputs. Past
// it the extent is elongated and square bins would mostly be empty.
constexpr double kMaxBinsPerEdge = 4.0;
constexpr double kSpareBins = 65536.0;

// A box with every coordinate doubled: centres become lattice points.
Box doubled(const Box& b) { return Box{2 * b.x0, 2 * b.y0, 2 * b.x1, 2 * b.y1}; }

// The sign of the cross product (b - a) x (c - a), exact.
int side_of(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const i128 v = static_cast<i128>(bx - ax) * (cy - ay) - static_cast<i128>(by - ay) * (cx - ax);
    return (v > 0) - (v < 0);
}

// One crossing of the ray with an edge: x = num / den (den > 0), and the
// edge's vertical direction (+1 up, -1 down).
struct Crossing {
    i128 num;
    i128 den;
    int dir;
};

bool before(const Crossing& a, const Crossing& b) { return a.num * b.den < b.num * a.den; }
bool same_x(const Crossing& a, const Crossing& b) { return a.num * b.den == b.num * a.den; }

// Floor and ceiling of a / b for b > 0, any sign of a.
i128 floor_div(i128 a, i128 b) { return a / b - ((a % b != 0 && a < 0) ? 1 : 0); }
i128 ceil_div(i128 a, i128 b) { return -floor_div(-a, b); }

// The square bins of side `bin` over `ext` (nx columns, ny rows; a
// coordinate beyond the grid clamps onto its last bin) that the segment
// (xa, ya)-(xb, yb) passes through: f(bin index) for each, once. A
// horizontal or vertical segment, or one inside one bin row, takes the bins
// of its box. Any other takes, row by row, the columns from the floor of the
// least x it has in the row's closed band to the ceiling of the greatest --
// every bin it meets, and at most one more a row. So a sloped edge enters
// about (rows + columns it crosses) bins, never every bin of its box: a
// 45-degree edge across an N x N grid enters ~2N, not N^2. Exact (128-bit
// products); O(bins entered).
template <class F>
void bins_of_segment(i64 xa, i64 ya, i64 xb, i64 yb, const Box& ext, i64 bin, i64 nx, i64 ny, F&& f) {
    auto col = [&](i64 x) {
        const i64 c = (x - ext.x0) / bin;
        return c < 0 ? i64{0} : (c >= nx ? nx - 1 : c);
    };
    auto row = [&](i64 y) {
        const i64 r = (y - ext.y0) / bin;
        return r < 0 ? i64{0} : (r >= ny ? ny - 1 : r);
    };
    const i64 xlo = std::min(xa, xb), xhi = std::max(xa, xb);
    const i64 ylo = std::min(ya, yb), yhi = std::max(ya, yb);
    const i64 r0 = row(ylo), r1 = row(yhi);
    if (xa == xb || ya == yb || r0 == r1) {
        const i64 c0 = col(xlo), c1 = col(xhi);
        for (i64 r = r0; r <= r1; ++r) {
            for (i64 c = c0; c <= c1; ++c) f(r * nx + c);
        }
        return;
    }
    // x(y) = (xa (yb - ya) + (y - ya)(xb - xa)) / (yb - ya), with a
    // positive denominator
    const bool flip = yb < ya;
    const i128 den = flip ? static_cast<i128>(ya - yb) : static_cast<i128>(yb - ya);
    auto numerator = [&](i64 y) {
        const i128 n = static_cast<i128>(xa) * (yb - ya) + static_cast<i128>(y - ya) * (xb - xa);
        return flip ? -n : n;
    };
    for (i64 r = r0; r <= r1; ++r) {
        // the row's closed band, clamped to the segment (the first and last
        // rows reach past the grid's own band when the coordinate clamped)
        const i64 band0 = r == r0 ? ylo : std::max(ylo, ext.y0 + r * bin);
        const i64 band1 = r == r1 ? yhi : std::min(yhi, ext.y0 + (r + 1) * bin);
        const i128 n0 = numerator(band0), n1 = numerator(band1);
        i64 lo = static_cast<i64>(std::min(floor_div(n0, den), floor_div(n1, den)));
        i64 hi = static_cast<i64>(std::max(ceil_div(n0, den), ceil_div(n1, den)));
        lo = std::max(lo, xlo);
        hi = std::min(hi, xhi);
        const i64 c0 = col(lo), c1 = col(hi);
        for (i64 c = c0; c <= c1; ++c) f(r * nx + c);
    }
}

}  // namespace

// Reads every non-degenerate edge and bins it (bin_edges). The side rule of
// `inside` reads the region on the right of each edge. A merged region's
// export gives that for every ring when all run one way, so unless the
// rings come `wound` (each already with the region on its right: hulls
// clockwise, holes counter-clockwise; no ring is read for its way round
// then), rings running the other way round from the first oriented ring's
// are refused and a stream running counter-clockwise is reversed. A
// zero-area ring is turned with the others: its edges come in coincident
// opposite pairs, whose crossings cancel and whose meetings are the same
// either way round. THE EDGES ARE KEPT COMPACT: each end as a 32-bit offset
// from the region's least x and y, read from the stream at its own width
// (16 B an edge; the stream is not needed after the build). A region
// spanning 2^32 or more on an axis, or with more than 2^31 - 1 edges, is
// refused (std::invalid_argument). Parallel over rings; the edge order is
// the rings'.
EdgeGrid::EdgeGrid(const RowsView& stream, int threads, bool wound, bool union_of_rings)
    : union_(union_of_rings) {
    if (union_of_rings && !wound) throw std::invalid_argument("EdgeGrid: the union form takes wound rings");
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const i64 rings = stream.n;
    const i64* sizes = stream.sizes;
    const auto vx = [&](i64 j) -> i64 {
        return stream.coords64 ? static_cast<const i64*>(stream.x)[j] : static_cast<const i32*>(stream.x)[j];
    };
    const auto vy = [&](i64 j) -> i64 {
        return stream.coords64 ? static_cast<const i64*>(stream.y)[j] : static_cast<const i32*>(stream.y)[j];
    };
    std::vector<i64> start(static_cast<std::size_t>(rings) + 1, 0);
    for (i64 r = 0; r < rings; ++r) start[static_cast<std::size_t>(r) + 1] = start[static_cast<std::size_t>(r)] + sizes[r];
    const i64 total = start.back();
    if (total == 0) return;
    if (total > static_cast<i64>(std::numeric_limits<i32>::max())) {
        throw std::invalid_argument("EdgeGrid: too many edges");  // bins hold 32-bit edge ids
    }
    // the frame: offsets from the least coordinates, each within 32 bits
    i64 lx = vx(0), ly = vy(0), hx = lx, hy = ly;
#pragma omp parallel for num_threads(team) schedule(static) reduction(min : lx, ly) reduction(max : hx, hy)
    for (i64 j = 0; j < total; ++j) {
        lx = std::min(lx, vx(j));
        ly = std::min(ly, vy(j));
        hx = std::max(hx, vx(j));
        hy = std::max(hy, vy(j));
    }
    constexpr i64 kSpan = static_cast<i64>(std::numeric_limits<std::uint32_t>::max());
    if (hx - lx > kSpan || hy - ly > kSpan) throw std::invalid_argument("EdgeGrid: the region spans 2^32 or more");
    origin_x_ = 2 * lx;
    origin_y_ = 2 * ly;
    // clockwise (negative area in a y-up frame) has the region on the right:
    // +1; a wound stream is not read for it
    int way = wound ? 1 : 0;  // +1: region on the right as stored; -1: reversed
    if (!wound) {
        std::vector<std::int8_t> ring_way(static_cast<std::size_t>(rings), 0);
#pragma omp parallel for num_threads(team) schedule(static)
        for (i64 r = 0; r < rings; ++r) {
            const i64 s = start[static_cast<std::size_t>(r)], n = sizes[r];
            i128 area2 = 0;
            for (i64 k = 0; k < n; ++k) {
                const i64 j = s + k, nxt = s + (k + 1) % n;
                area2 += static_cast<i128>(vx(j)) * vy(nxt) - static_cast<i128>(vx(nxt)) * vy(j);
            }
            ring_way[static_cast<std::size_t>(r)] = static_cast<std::int8_t>(area2 < 0 ? 1 : (area2 > 0 ? -1 : 0));
        }
        for (const std::int8_t w : ring_way) {
            if (w == 0) continue;
            if (way == 0) way = w;
            if (w != way) throw std::invalid_argument("EdgeGrid: rings run both ways");
        }
    }
    edges_.resize(static_cast<std::size_t>(total));
#pragma omp parallel for num_threads(team) schedule(static)
    for (i64 r = 0; r < rings; ++r) {
        const i64 s = start[static_cast<std::size_t>(r)], n = sizes[r];
        for (i64 k = 0; k < n; ++k) {
            const i64 j = s + k, nxt = s + (k + 1) % n;
            Edge e{static_cast<std::uint32_t>(vx(j) - lx), static_cast<std::uint32_t>(vy(j) - ly),
                   static_cast<std::uint32_t>(vx(nxt) - lx), static_cast<std::uint32_t>(vy(nxt) - ly)};
            if (way < 0) {
                std::swap(e.xa, e.xb);
                std::swap(e.ya, e.yb);
            }
            edges_[static_cast<std::size_t>(j)] = e;
        }
        drop_cut_lines(s, n);
    }
    auto degenerate = [](const Edge& e) { return e.xa == e.xb && e.ya == e.yb; };
    if (union_) {
        // each ring's edges stay contiguous through the (stable) erase below
        ring_off_.assign(static_cast<std::size_t>(rings) + 1, 0);
#pragma omp parallel for num_threads(team) schedule(static)
        for (i64 r = 0; r < rings; ++r) {
            i32 kept = 0;
            for (i64 j = start[static_cast<std::size_t>(r)]; j < start[static_cast<std::size_t>(r) + 1]; ++j) {
                kept += degenerate(edges_[static_cast<std::size_t>(j)]) ? 0 : 1;
            }
            ring_off_[static_cast<std::size_t>(r) + 1] = kept;
        }
        for (std::size_t r = 1; r < ring_off_.size(); ++r) ring_off_[r] += ring_off_[r - 1];
    }
    std::vector<i64>().swap(start);
    // (no shrink_to_fit: degenerate edges are few, and a shrink would hold
    // the edges twice for a moment)
    edges_.erase(std::remove_if(edges_.begin(), edges_.end(), degenerate), edges_.end());
    if (edges_.empty()) return;
    bin_edges(team);
    if (union_) bin_rings(team);
}

// The bins a ring's box covers, from its (kept) edges: x0..x1 columns,
// y0..y1 rows; an empty box when no edge of the ring is left (no area).
Box EdgeGrid::ring_bins(i64 ring) const {
    Box box;
    for (i64 k = ring_off_[static_cast<std::size_t>(ring)]; k < ring_off_[static_cast<std::size_t>(ring) + 1]; ++k) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(k));
        box.x0 = std::min(box.x0, std::min(e.xa, e.xb));
        box.y0 = std::min(box.y0, std::min(e.ya, e.yb));
        box.x1 = std::max(box.x1, std::max(e.xa, e.xb));
        box.y1 = std::max(box.y1, std::max(e.ya, e.yb));
    }
    if (box.x0 > box.x1) return Box{};
    return Box{bin_x(box.x0), bin_y(box.y0), bin_x(box.x1), bin_y(box.y1)};
}

// The union form's second grid: each ring listed in every bin its box
// covers (the edge grid's bins), counted first against the same budget,
// then filled by atomic slots and each bin's ids sorted -- the same grid for
// every thread count. A ring's bins are recomputed from its few edges in
// each pass rather than held (that would be 32 B a ring).
void EdgeGrid::bin_rings(int team) {
    const i64 rings = static_cast<i64>(ring_off_.size()) - 1;
    auto entries = [](const Box& b) { return b.x0 > b.x1 ? i64{0} : (b.x1 - b.x0 + 1) * (b.y1 - b.y0 + 1); };
    i64 total = 0;
#pragma omp parallel for num_threads(team) schedule(static) reduction(+ : total)
    for (i64 r = 0; r < rings; ++r) total += entries(ring_bins(r));
    if (total > kMaxGridItems) throw std::invalid_argument("EdgeGrid: too many ring-bin entries");
    ring_bin_off_.assign(static_cast<std::size_t>(nx_ * ny_) + 1, 0);
#pragma omp parallel for num_threads(team) schedule(dynamic, 1024)
    for (i64 r = 0; r < rings; ++r) {
        const Box b = ring_bins(r);
        for (i64 iy = b.y0; b.x0 <= b.x1 && iy <= b.y1; ++iy) {
            for (i64 ix = b.x0; ix <= b.x1; ++ix) {
#pragma omp atomic
                ++ring_bin_off_[static_cast<std::size_t>(iy * nx_ + ix) + 1];
            }
        }
    }
    for (std::size_t b = 1; b < ring_bin_off_.size(); ++b) ring_bin_off_[b] += ring_bin_off_[b - 1];
    ring_items_.assign(static_cast<std::size_t>(total), 0);
    std::vector<i32> fill(ring_bin_off_.begin(), ring_bin_off_.end() - 1);
#pragma omp parallel for num_threads(team) schedule(dynamic, 1024)
    for (i64 r = 0; r < rings; ++r) {
        const Box b = ring_bins(r);
        for (i64 iy = b.y0; b.x0 <= b.x1 && iy <= b.y1; ++iy) {
            for (i64 ix = b.x0; ix <= b.x1; ++ix) {
                i32 slot;
#pragma omp atomic capture
                slot = fill[static_cast<std::size_t>(iy * nx_ + ix)]++;
                ring_items_[static_cast<std::size_t>(slot)] = static_cast<i32>(r);
            }
        }
    }
    const i64 n_bins = nx_ * ny_;
#pragma omp parallel for num_threads(team) schedule(dynamic, 4096)
    for (i64 bin = 0; bin < n_bins; ++bin) {
        std::sort(ring_items_.begin() + ring_bin_off_[static_cast<std::size_t>(bin)],
                  ring_items_.begin() + ring_bin_off_[static_cast<std::size_t>(bin) + 1]);
    }
}

// The union form's point test: the point is in the union exactly when the
// winding sum around it is negative (the header's notes).
bool EdgeGrid::inside_union(i64 px, i64 py) const { return winding_union(px, py) < 0; }

// The winding numbers of the rings listed in the point's bin, summed (each
// ring's crossings of the ray to +x, every edge of the ring read); 0 beyond
// the grid's extent, where no ring is. The grid's frame. Precondition as
// `inside`: the point is on no edge.
i64 EdgeGrid::winding_union(i64 px, i64 py) const {
    if (edges_.empty() || px < extent_.x0 || px > extent_.x1 || py < extent_.y0 || py > extent_.y1) return 0;
    const std::size_t bin = static_cast<std::size_t>(bin_y(py) * nx_ + bin_x(px));
    i64 total = 0;
    for (i64 t = ring_bin_off_[bin]; t < ring_bin_off_[bin + 1]; ++t) {
        const std::size_t r = static_cast<std::size_t>(ring_items_[static_cast<std::size_t>(t)]);
        for (i64 k = ring_off_[r]; k < ring_off_[r + 1]; ++k) {
            const Doubled e = doubled_edge(static_cast<std::size_t>(k));
            if (e.ya == e.yb) continue;
            if (py < std::min(e.ya, e.yb) || py >= std::max(e.ya, e.yb)) continue;
            i128 den = static_cast<i128>(e.yb - e.ya);
            i128 num = static_cast<i128>(e.xa) * den + static_cast<i128>(e.xb - e.xa) * (py - e.ya);
            if (den < 0) {
                den = -den;
                num = -num;
            }
            if (num <= static_cast<i128>(px) * den) continue;  // not right of the point
            total += e.yb > e.ya ? 1 : -1;
        }
    }
    return total;
}

// A KEYHOLE'S CUT LINE is drawn twice inside its ring, once each way: the
// region lies on both sides of it, so it is no boundary. Their crossings
// cancel in `inside` already, but `cuts` / `meets` would read the cut line
// as boundary through the region's interior and send every image on it
// flat. So in a ring that revisits a vertex (only such a ring can hold a
// cut line), each exactly opposite pair of equal edges is collapsed to a
// point (dropped with the degenerate edges). The ring's edges are
// `edges_[s, s + n)`; their first ends are its vertices (either way round).
// O(n log n) for such a ring, O(n log n) to find out otherwise.
void EdgeGrid::drop_cut_lines(i64 s, i64 n) {
    std::vector<std::pair<i64, i64>> points;
    points.reserve(static_cast<std::size_t>(n));
    for (i64 k = 0; k < n; ++k) {
        const Edge& e = edges_[static_cast<std::size_t>(s + k)];
        points.emplace_back(e.xa, e.ya);
    }
    std::sort(points.begin(), points.end());
    if (std::adjacent_find(points.begin(), points.end()) == points.end()) return;
    struct Key {
        i64 lx, ly, hx, hy;  // the lower endpoint, then the higher (lexicographic)
        int forward;         // 1: stored from the lower endpoint
        std::size_t at;
    };
    std::vector<Key> keys;
    keys.reserve(static_cast<std::size_t>(n));
    for (i64 k = 0; k < n; ++k) {
        const std::size_t at = static_cast<std::size_t>(s + k);
        const Edge& e = edges_[at];
        const bool forward = std::make_pair(e.xa, e.ya) < std::make_pair(e.xb, e.yb);
        keys.push_back(forward ? Key{e.xa, e.ya, e.xb, e.yb, 1, at} : Key{e.xb, e.yb, e.xa, e.ya, 0, at});
    }
    auto line_of = [](const Key& k) { return std::make_tuple(k.lx, k.ly, k.hx, k.hy); };
    std::sort(keys.begin(), keys.end(), [&](const Key& a, const Key& b) {
        return std::make_tuple(a.lx, a.ly, a.hx, a.hy, a.forward) < std::make_tuple(b.lx, b.ly, b.hx, b.hy, b.forward);
    });
    for (std::size_t g = 0; g < keys.size();) {
        std::size_t end = g, reverse = 0;
        while (end < keys.size() && line_of(keys[end]) == line_of(keys[g])) {
            reverse += keys[end].forward == 0 ? 1 : 0;
            ++end;
        }
        const std::size_t pairs = std::min(reverse, end - g - reverse);
        for (std::size_t p = 0; p < pairs; ++p) {
            for (const std::size_t at : {keys[g + p].at, keys[g + reverse + p].at}) {
                edges_[at].xb = edges_[at].xa;
                edges_[at].yb = edges_[at].ya;
            }
        }
        g = end;
    }
}

// The bin side is chosen so there are about half as many bins as edges; an
// edge goes into every bin its segment passes through. Counted first (the budget is
// checked before anything is allocated per bin), then the slots are taken by
// atomic increments and each bin's ids sorted: the same grid for every
// thread count, in O(entries) work spread over the team.
void EdgeGrid::bin_edges(int team) {
    const i64 n_edges = static_cast<i64>(edges_.size());
    const Doubled first = doubled_edge(0);
    i64 ex0 = first.xa, ey0 = first.ya, ex1 = ex0, ey1 = ey0;
#pragma omp parallel for num_threads(team) schedule(static) \
    reduction(min : ex0, ey0) reduction(max : ex1, ey1)
    for (i64 i = 0; i < n_edges; ++i) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(i));
        ex0 = std::min(ex0, std::min(e.xa, e.xb));
        ey0 = std::min(ey0, std::min(e.ya, e.yb));
        ex1 = std::max(ex1, std::max(e.xa, e.xb));
        ey1 = std::max(ey1, std::max(e.ya, e.yb));
    }
    extent_ = Box{ex0, ey0, ex1, ey1};
    const double w = static_cast<double>(extent_.x1 - extent_.x0) + 1.0;
    const double h = static_cast<double>(extent_.y1 - extent_.y0) + 1.0;
    const double bins = std::max(1.0, static_cast<double>(n_edges) / 2.0);
    bin_ = std::max<i64>(1, static_cast<i64>(std::ceil(std::sqrt(w * h / bins))));
    // THE BIN COUNT IS BOUNDED BEFORE ANYTHING PER BIN IS MADE: square bins
    // over an elongated extent number about bins + sqrt(bins * w / h) (a
    // million edges in a strip 1 dbu tall and 2^31 wide: ~4e7 bins, ~1 GB),
    // so a grid past a few bins per edge is refused (the caller keeps its
    // flat route), and the column count stays an i32 (`next_`).
    const double bins_x = std::floor(static_cast<double>(extent_.x1 - extent_.x0) / static_cast<double>(bin_)) + 1.0;
    const double bins_y = std::floor(static_cast<double>(extent_.y1 - extent_.y0) / static_cast<double>(bin_)) + 1.0;
    if (bins_x * bins_y > kMaxBinsPerEdge * static_cast<double>(n_edges) + kSpareBins ||
        bins_x > static_cast<double>(std::numeric_limits<i32>::max())) {
        throw std::invalid_argument("EdgeGrid: too many bins for its edges (an elongated extent)");
    }
    nx_ = (extent_.x1 - extent_.x0) / bin_ + 1;
    ny_ = (extent_.y1 - extent_.y0) / bin_ + 1;
    // each edge enters the bins its SEGMENT passes through (bins_of_segment),
    // so a long sloped edge costs its length in bins, not its box's area
    i64 total = 0;
#pragma omp parallel for num_threads(team) schedule(static) reduction(+ : total)
    for (i64 i = 0; i < n_edges; ++i) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(i));
        bins_of_segment(e.xa, e.ya, e.xb, e.yb, extent_, bin_, nx_, ny_, [&](i64) { ++total; });
    }
    if (total > kMaxGridItems) throw std::invalid_argument("EdgeGrid: too many bin entries");
    const i64 n_bins = nx_ * ny_;
    off_.assign(static_cast<std::size_t>(n_bins) + 1, 0);
#pragma omp parallel for num_threads(team) schedule(static)
    for (i64 i = 0; i < n_edges; ++i) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(i));
        bins_of_segment(e.xa, e.ya, e.xb, e.yb, extent_, bin_, nx_, ny_, [&](i64 b) {
#pragma omp atomic
            ++off_[static_cast<std::size_t>(b) + 1];
        });
    }
    for (std::size_t b = 1; b < off_.size(); ++b) off_[b] += off_[b - 1];
    items_.assign(static_cast<std::size_t>(total), 0);
    std::vector<i32> fill(off_.begin(), off_.end() - 1);
#pragma omp parallel for num_threads(team) schedule(static)
    for (i64 i = 0; i < n_edges; ++i) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(i));
        bins_of_segment(e.xa, e.ya, e.xb, e.yb, extent_, bin_, nx_, ny_, [&](i64 b) {
            i32 slot;
#pragma omp atomic capture
            slot = fill[static_cast<std::size_t>(b)]++;
            items_[static_cast<std::size_t>(slot)] = static_cast<i32>(i);
        });
    }
    std::vector<i32>().swap(fill);
    // the ray's jump over empty bins (4 B a bin), and each bin's ids in order
    next_.assign(static_cast<std::size_t>(n_bins), static_cast<i32>(nx_));
#pragma omp parallel for num_threads(team) schedule(dynamic, 16)
    for (i64 iy = 0; iy < ny_; ++iy) {
        i32 ahead = static_cast<i32>(nx_);
        for (i64 ix = nx_ - 1; ix >= 0; --ix) {
            const std::size_t bin = static_cast<std::size_t>(iy * nx_ + ix);
            if (off_[bin + 1] > off_[bin]) {
                ahead = static_cast<i32>(ix);
                std::sort(items_.begin() + off_[bin], items_.begin() + off_[bin + 1]);
            }
            next_[bin] = ahead;
        }
    }
}

// The bin column / row of a coordinate of the grid's frame, clamped onto
// the grid.
i64 EdgeGrid::bin_x(i64 x) const {
    const i64 b = (x - extent_.x0) / bin_;
    return b < 0 ? 0 : (b >= nx_ ? nx_ - 1 : b);
}
i64 EdgeGrid::bin_y(i64 y) const {
    const i64 b = (y - extent_.y0) / bin_;
    return b < 0 ? 0 : (b >= ny_ ? ny_ - 1 : b);
}

// Separating axes of a segment and a box: the box's two axes, then the
// segment's normal. Open box: separated when the extents at most touch or
// all four corners lie on one CLOSED side of the line. Closed box: only a
// strict gap separates (extents apart, or all four corners strictly on one
// side). Every edge of every bin the box covers is tested; the first
// meeting ends it.
bool EdgeGrid::edge_meets_box(const Doubled& e, const Box& b, bool closed) {
    const i64 ex0 = std::min(e.xa, e.xb), ex1 = std::max(e.xa, e.xb);
    const i64 ey0 = std::min(e.ya, e.yb), ey1 = std::max(e.ya, e.yb);
    const bool apart = closed ? (ex1 < b.x0 || ex0 > b.x1 || ey1 < b.y0 || ey0 > b.y1)
                              : (ex1 <= b.x0 || ex0 >= b.x1 || ey1 <= b.y0 || ey0 >= b.y1);
    if (apart) return false;
    const int s0 = side_of(e.xa, e.ya, e.xb, e.yb, b.x0, b.y0);
    const int s1 = side_of(e.xa, e.ya, e.xb, e.yb, b.x1, b.y0);
    const int s2 = side_of(e.xa, e.ya, e.xb, e.yb, b.x1, b.y1);
    const int s3 = side_of(e.xa, e.ya, e.xb, e.yb, b.x0, b.y1);
    const bool one_side =
        closed ? ((s0 > 0 && s1 > 0 && s2 > 0 && s3 > 0) || (s0 < 0 && s1 < 0 && s2 < 0 && s3 < 0))
               : ((s0 >= 0 && s1 >= 0 && s2 >= 0 && s3 >= 0) || (s0 <= 0 && s1 <= 0 && s2 <= 0 && s3 <= 0));
    return !one_side;
}

bool EdgeGrid::any_edge_in(const Box& b, bool closed) const {
    if (edges_.empty() || !b.touches(extent_)) return false;
    const i64 x0 = bin_x(b.x0), x1 = bin_x(b.x1), y0 = bin_y(b.y0), y1 = bin_y(b.y1);
    for (i64 iy = y0; iy <= y1; ++iy) {
        for (i64 ix = x0; ix <= x1; ++ix) {
            const std::size_t bin = static_cast<std::size_t>(iy * nx_ + ix);
            for (i64 t = off_[bin]; t < off_[bin + 1]; ++t) {
                const Doubled e = doubled_edge(static_cast<std::size_t>(items_[static_cast<std::size_t>(t)]));
                if (edge_meets_box(e, b, closed)) return true;
            }
        }
    }
    return false;
}

// The open test of `any_edge_in`, collecting instead of stopping: an edge
// entered in several bins is listed once (its ids sorted, then unique).
void EdgeGrid::edges_in(const Box& box, std::vector<i64>& out, std::vector<i32>& ids) const {
    const Box b = shifted(box);
    if (edges_.empty() || !b.touches(extent_)) return;
    ids.clear();
    const i64 x0 = bin_x(b.x0), x1 = bin_x(b.x1), y0 = bin_y(b.y0), y1 = bin_y(b.y1);
    for (i64 iy = y0; iy <= y1; ++iy) {
        for (i64 ix = x0; ix <= x1; ++ix) {
            const std::size_t bin = static_cast<std::size_t>(iy * nx_ + ix);
            for (i64 t = off_[bin]; t < off_[bin + 1]; ++t) {
                const i32 id = items_[static_cast<std::size_t>(t)];
                if (edge_meets_box(doubled_edge(static_cast<std::size_t>(id)), b, false)) ids.push_back(id);
            }
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (const i32 id : ids) {
        const Doubled e = doubled_edge(static_cast<std::size_t>(id));
        out.insert(out.end(), {e.xa + origin_x_, e.ya + origin_y_, e.xb + origin_x_, e.yb + origin_y_});
    }
}

// The ray y = py, x > px, bin by bin to the right. In each bin the
// crossings that fall in the bin's own x range (half-open, so a crossing on a
// bin border is read once) are ordered; the first x whose crossings do not
// cancel decides: net downward -> the region is on the ray's start side.
// A non-horizontal edge crosses when min y <= py < max y (a vertex on the
// ray counts for the edge leaving it upward and the one arriving from above).
// The grid's frame.
bool EdgeGrid::inside_local(i64 px, i64 py) const {
    if (edges_.empty() || py < extent_.y0 || py > extent_.y1 || px > extent_.x1) return false;
    if (union_) return inside_union(px, py);
    const i64 iy = bin_y(py);
    std::vector<Crossing> found;
    for (i64 ix = bin_x(px); ix < nx_; ++ix) {
        ix = next_[static_cast<std::size_t>(iy * nx_ + ix)];  // empty bins hold no crossing
        if (ix >= nx_) break;
        const i64 left = extent_.x0 + ix * bin_;
        const i64 right = left + bin_;
        const bool last = ix == nx_ - 1;
        found.clear();
        const std::size_t bin = static_cast<std::size_t>(iy * nx_ + ix);
        for (i64 t = off_[bin]; t < off_[bin + 1]; ++t) {
            const Doubled e = doubled_edge(static_cast<std::size_t>(items_[static_cast<std::size_t>(t)]));
            if (e.ya == e.yb) continue;
            const i64 lo = std::min(e.ya, e.yb), hi = std::max(e.ya, e.yb);
            if (py < lo || py >= hi) continue;
            Crossing c;
            c.den = static_cast<i128>(e.yb - e.ya);
            c.num = static_cast<i128>(e.xa) * c.den + static_cast<i128>(e.xb - e.xa) * (py - e.ya);
            c.dir = e.yb > e.ya ? 1 : -1;
            if (c.den < 0) {
                c.den = -c.den;
                c.num = -c.num;
            }
            if (c.num <= static_cast<i128>(px) * c.den) continue;    // not right of the point
            if (c.num < static_cast<i128>(left) * c.den) continue;   // another bin's
            if (!last && c.num >= static_cast<i128>(right) * c.den) continue;
            found.push_back(c);
        }
        if (found.empty()) continue;
        std::sort(found.begin(), found.end(), before);
        for (std::size_t k = 0; k < found.size();) {
            int net = 0;
            std::size_t j = k;
            while (j < found.size() && same_x(found[j], found[k])) net += found[j++].dir;
            if (net != 0) return net < 0;
            k = j;
        }
    }
    return false;
}

// The context answers' counts since the process started (image_context_counts).
std::atomic<std::int64_t> g_context_counts[5] = {};

void image_context_counts(std::int64_t* out) {
    for (int k = 0; k < 5; ++k) out[k] = g_context_counts[k].load(std::memory_order_relaxed);
}

namespace {

// The most bytes one thread's context cache keeps (keys and classes); past
// it no new key is kept, and occurrences with unkept keys are tested.
constexpr std::size_t kContextBytes = std::size_t{64} << 20;
// A cell with fewer asked own answers than this is tested image by image:
// reading its window's edges would cost about as much as the tests.
constexpr i64 kContextMinAnswers = 4;
// A cell keyed this many times whose keys came back fewer than one time in
// eight stops being keyed by that thread (its occurrences see differing
// geometry, and keying them only adds the edge reads).
constexpr i32 kContextTrial = 64;

// A 64-bit mixing step (the finaliser of splitmix64).
std::uint64_t mix64(std::uint64_t h) {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

// What a walk is asked: the rows `keep` marks (null: every row), or, with
// `queries`, each query box of a row; and per cell whether its subtree holds
// anything asked (`reach`), so the walk never enters a subtree that does not.
struct WalkAsk {
    const std::uint8_t* keep = nullptr;
    const RowQueries* queries = nullptr;
    std::vector<std::uint8_t> reach;  // per cell
    std::vector<i64> own;             // per cell: its asked own answers (rows, or queries)
    std::size_t answers = 0;          // rows, or queries

    // `reach` from the cells' own asked rows up through the placements, and
    // `own`. O(cells + placements + rows).
    WalkAsk(const Index& index, const std::uint8_t* k, const RowQueries* q)
        : keep(q == nullptr ? k : nullptr), queries(q), reach(static_cast<std::size_t>(index.cell_count()), 0),
          own(static_cast<std::size_t>(index.cell_count()), 0) {
        const LayerIndex& layer = index.layer(0);
        const std::size_t rows = layer.bbox.size();
        answers = queries == nullptr ? rows : static_cast<std::size_t>(queries->off[rows]);
        for (const i32 cell : index.bottom_up_order()) {
            const std::size_t c = static_cast<std::size_t>(cell);
            for (i64 t = layer.cell_off[c]; t < layer.cell_off[c + 1]; ++t) {
                const i32 row = layer.cell_rows[static_cast<std::size_t>(t)];
                own[c] += queries != nullptr ? queries->off[row + 1] - queries->off[row] : (asked(row) ? 1 : 0);
            }
            std::uint8_t found = own[c] > 0 ? 1 : 0;
            for (i64 p = index.placements_begin(cell); !found && p < index.placements_end(cell); ++p) {
                found = reach[static_cast<std::size_t>(index.placement(static_cast<i32>(p)).child)];
            }
            reach[c] = found;
        }
    }

    bool asked(i32 row) const {
        if (queries != nullptr) return queries->off[row + 1] > queries->off[row];
        return keep == nullptr || keep[row] != 0;
    }
    // A query's box (the row's cell frame).
    Box query_box(i64 q) const {
        const i64* b = queries->boxes + 4 * q;
        return Box{b[0], b[1], b[2], b[3]};
    }
};

// One thread's kept local keys (the header's notes): per distinct (cell,
// key) the classes of the cell's asked own answers, in the order the walk
// visits them; and per cell how often it was keyed and a key came back.
struct ContextCache {
    using Edge = std::array<i64, 4>;  // a.x a.y b.x b.y, doubled, the cell's frame
    struct Entry {
        i32 cell = 0;
        i64 level = 0;  // the union form's winding sum at the window's reference point (0 merged)
        std::vector<Edge> key;
        std::vector<std::uint8_t> classes;
    };
    std::unordered_map<std::uint64_t, std::vector<i32>> slots;  // key hash -> entries
    std::vector<Entry> entries;
    std::size_t bytes = 0;
    std::vector<i32> tries, hits;  // per cell, sized at the first keying
    std::int64_t counts[5] = {};   // as image_context_counts
    // scratch, reused by every occurrence
    std::vector<i64> found;
    std::vector<i32> ids;
    std::vector<Edge> key;
    std::vector<std::uint8_t> classes;
};

// The union form's REFERENCE POINT of a window: a point of the open window
// `w` (doubled, the cell's frame) on none of the key's `edges` -- the first
// of nine odd lattice points next to its lower-left corner, all inside it
// (a window is at least six doubled units wide: an own row's unit plus one
// on each side). Every edge end is even, so only a sloped edge can pass
// through one. False when all nine lie on edges. O(9 x edges).
bool reference_point(const Box& w, const std::vector<ContextCache::Edge>& edges, i64& px, i64& py) {
    for (i64 j = 0; j < 3; ++j) {
        for (i64 i = 0; i < 3; ++i) {
            const i64 x = w.x0 + 1 + 2 * i, y = w.y0 + 1 + 2 * j;
            bool on_edge = false;
            for (const ContextCache::Edge& e : edges) {
                if (x < std::min(e[0], e[2]) || x > std::max(e[0], e[2]) || y < std::min(e[1], e[3]) ||
                    y > std::max(e[1], e[3])) {
                    continue;
                }
                if (side_of(e[0], e[1], e[2], e[3], x, y) == 0) {
                    on_edge = true;
                    break;
                }
            }
            if (!on_edge) {
                px = x;
                py = y;
                return true;
            }
        }
    }
    return false;
}

// One thread's walk: its own answer bits per row (or per query) and, per
// cell, the classes already marked on the cell's whole subtree.
struct ImageWalk {
    const Index& index;
    const LayerIndex& layer;
    const WalkAsk& ask;
    const EdgeGrid& region;
    bool closed;                       // the join's test: a box an edge touches is cut
    bool keyed;                        // own rows answered once per local key
    std::vector<std::uint8_t> bits;    // per row, or per query
    std::vector<std::uint8_t> marked;  // per cell
    ContextCache cache;

    ImageWalk(const Index& ix, const WalkAsk& a, const EdgeGrid& g, bool closed_boxes, bool contexts)
        : index(ix), layer(ix.layer(0)), ask(a), region(g), closed(closed_boxes),
          keyed(contexts && image_contexts()), bits(a.answers, 0),
          marked(static_cast<std::size_t>(ix.cell_count()), 0) {}

    // Adds this walk's context counts to the process's.
    void flush_counts() {
        cache.counts[4] = static_cast<std::int64_t>(cache.entries.size());
        for (int k = 0; k < 5; ++k) g_context_counts[k].fetch_add(cache.counts[k], std::memory_order_relaxed);
    }

    // f(answer, box) for every asked own answer of `cell` -- a row, or each
    // query of a row -- in one fixed order, with its box in the cell's frame.
    template <class F>
    void for_own_answers(i32 cell, F&& f) const {
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 t = layer.cell_off[c]; t < layer.cell_off[c + 1]; ++t) {
            const i32 row = layer.cell_rows[static_cast<std::size_t>(t)];
            if (ask.queries != nullptr) {
                for (i64 q = ask.queries->off[row]; q < ask.queries->off[row + 1]; ++q) {
                    f(static_cast<std::size_t>(q), ask.query_box(q));
                }
            } else if (ask.asked(row)) {
                f(static_cast<std::size_t>(row), layer.bbox[static_cast<std::size_t>(row)]);
            }
        }
    }

    // The class of a placed box no edge enters (or, closed, meets): inside
    // or outside, by its centre; kImageCut when an edge enters (meets) it.
    std::uint8_t box_class(const Box& placed) const {
        const Box b = doubled(placed);
        if (closed ? region.meets(b) : region.cuts(b)) return kImageCut;
        return region.inside((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2) ? kImageInside : kImageOutside;
    }

    // Every asked row (query) of `cell`'s subtree gets `cls`, once per cell
    // per class. Exact for a query too: it lies inside its row's box, so in
    // the subtree's box no edge enters.
    void mark(i32 cell, std::uint8_t cls, int depth) {
        if (depth > kMaxDepth) throw std::runtime_error("relate_images: nesting too deep");
        const std::size_t c = static_cast<std::size_t>(cell);
        if (!ask.reach[c]) return;
        std::uint8_t& m = marked[c];
        if (m & cls) return;
        m = static_cast<std::uint8_t>(m | cls);
        for (i64 t = layer.cell_off[c]; t < layer.cell_off[c + 1]; ++t) {
            const i32 row = layer.cell_rows[static_cast<std::size_t>(t)];
            if (ask.queries != nullptr) {
                for (i64 q = ask.queries->off[row]; q < ask.queries->off[row + 1]; ++q) {
                    bits[static_cast<std::size_t>(q)] |= cls;
                }
            } else if (ask.asked(row)) {
                bits[static_cast<std::size_t>(row)] |= cls;
            }
        }
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            mark(index.placement(static_cast<i32>(p)).child, cls, depth + 1);
        }
    }

    // The asked rows (queries) of `cell` placed by `to_top`: from the
    // occurrence's local key when the cell is keyed, else image by image.
    void own_rows(i32 cell, const Trans& to_top) {
        if (keyed && own_rows_by_key(cell, to_top)) return;
        for_own_answers(cell, [&](std::size_t answer, const Box& box) {
            bits[answer] |= box_class(to_top.apply(box));
        });
    }

    // One occurrence's asked own answers from its LOCAL KEY (the header's
    // notes): the region's edges in the open window around the cell's own
    // rows, in the cell's frame -- and, in the union form, the winding sum at
    // the window's reference point. A window no edge meets answers every own
    // row by its centre; a key kept from an earlier occurrence of the cell
    // gives its classes; a new key is tested image by image and kept (under
    // the thread's budget). False, with nothing answered, for a cell with
    // too few own answers, one this thread has stopped keying, or (union
    // form) a window whose every candidate reference point lies on an edge.
    // O(edges in the window x log) plus the own answers.
    bool own_rows_by_key(i32 cell, const Trans& to_top) {
        const std::size_t c = static_cast<std::size_t>(cell);
        if (ask.own[c] < kContextMinAnswers) return false;
        ContextCache& k = cache;
        if (k.tries.empty()) {
            k.tries.assign(static_cast<std::size_t>(index.cell_count()), 0);
            k.hits.assign(static_cast<std::size_t>(index.cell_count()), 0);
        }
        if (k.tries[c] >= kContextTrial && k.hits[c] * 8 < k.tries[c]) return false;
        // every own box lies inside the open window (grown by one unit)
        const Box window = doubled(to_top.apply(layer.own_bb[c].grown(1)));
        k.found.clear();
        region.edges_in(window, k.found, k.ids);
        if (k.found.empty()) {
            // the region lies on one side of the whole window
            const std::uint8_t cls =
                region.inside((window.x0 + window.x1) / 2, (window.y0 + window.y1) / 2) ? kImageInside : kImageOutside;
            for_own_answers(cell, [&](std::size_t answer, const Box&) { bits[answer] |= cls; });
            ++k.counts[2];
            return true;
        }
        // the key: each edge clipped (axis-parallel) and mapped into the
        // cell's frame (doubled), a mirrored placement's ends swapped
        Trans back = inverse(to_top);
        back.dx *= 2;
        back.dy *= 2;
        const bool mirrored = to_top.mirrors();
        k.key.clear();
        for (std::size_t e = 0; e < k.found.size(); e += 4) {
            i64 xa = k.found[e], ya = k.found[e + 1], xb = k.found[e + 2], yb = k.found[e + 3];
            if (ya == yb) {
                xa = std::clamp(xa, window.x0, window.x1);
                xb = std::clamp(xb, window.x0, window.x1);
            } else if (xa == xb) {
                ya = std::clamp(ya, window.y0, window.y1);
                yb = std::clamp(yb, window.y0, window.y1);
            }
            ContextCache::Edge m;
            back.apply(xa, ya, m[0], m[1]);
            back.apply(xb, yb, m[2], m[3]);
            if (mirrored) {
                std::swap(m[0], m[2]);
                std::swap(m[1], m[3]);
            }
            k.key.push_back(m);
        }
        std::sort(k.key.begin(), k.key.end());
        // THE UNION FORM'S LEVEL: there the edges fix only how the winding
        // sum changes across the window, not its value (a ring round the
        // whole window adds to it everywhere), so the sum at one point of the
        // window, the same point in the cell's frame for every occurrence,
        // completes the key. Counted in the top frame, it does not depend on
        // the placement's orientation.
        i64 level = 0;
        if (region.union_form()) {
            i64 px = 0, py = 0;
            if (!reference_point(doubled(layer.own_bb[c].grown(1)), k.key, px, py)) return false;
            Trans up = to_top;
            up.dx *= 2;
            up.dy *= 2;
            i64 tx = 0, ty = 0;
            up.apply(px, py, tx, ty);
            level = region.winding(tx, ty);
        }
        ++k.tries[c];
        ++k.counts[0];
        std::uint64_t h = mix64(static_cast<std::uint64_t>(cell) + 1);
        h = mix64(h ^ static_cast<std::uint64_t>(level));
        for (const ContextCache::Edge& m : k.key) {
            for (const i64 v : m) h = mix64(h ^ static_cast<std::uint64_t>(v));
        }
        auto slot = k.slots.find(h);
        if (slot != k.slots.end()) {
            for (const i32 id : slot->second) {
                const ContextCache::Entry& entry = k.entries[static_cast<std::size_t>(id)];
                if (entry.cell != cell || entry.level != level || entry.key != k.key) continue;
                std::size_t at = 0;
                for_own_answers(cell, [&](std::size_t answer, const Box&) { bits[answer] |= entry.classes[at++]; });
                ++k.hits[c];
                ++k.counts[1];
                k.counts[3] += static_cast<std::int64_t>(at);
                return true;
            }
        }
        k.classes.clear();
        for_own_answers(cell, [&](std::size_t answer, const Box& box) {
            const std::uint8_t cls = box_class(to_top.apply(box));
            bits[answer] |= cls;
            k.classes.push_back(cls);
        });
        const std::size_t cost = k.key.size() * sizeof(ContextCache::Edge) + k.classes.size() + 72;
        if (k.bytes + cost <= kContextBytes) {
            k.bytes += cost;
            k.slots[h].push_back(static_cast<i32>(k.entries.size()));
            k.entries.push_back(ContextCache::Entry{cell, level, k.key, k.classes});
        }
        return true;
    }

    // One occurrence of `cell`: a subtree no edge enters is marked whole;
    // otherwise its own rows image by image and each placement in turn.
    void walk(i32 cell, const Trans& to_top, int depth) {
        if (depth > kMaxDepth) throw std::runtime_error("relate_images: nesting too deep");
        if (!ask.reach[static_cast<std::size_t>(cell)]) return;
        const Box sub = index.sub_box(cell, 1u);
        if (sub.empty()) return;
        const std::uint8_t whole = box_class(to_top.apply(sub));
        if (whole != kImageCut) {
            mark(cell, whole, depth);
            return;
        }
        own_rows(cell, to_top);
        for (i64 p = index.placements_begin(cell); p < index.placements_end(cell); ++p) {
            placement(static_cast<i32>(p), to_top, depth);
        }
    }

    // Every member of one placement record of an occurrence placed by `to_top`.
    void placement(i32 p, const Trans& to_top, int depth) {
        const Placement& pl = index.placement(p);
        if (!ask.reach[static_cast<std::size_t>(pl.child)] || index.sub_box(pl.child, 1u).empty()) return;
        const std::uint8_t whole = box_class(to_top.apply(index.placement_box(p)));
        if (whole != kImageCut) {
            mark(pl.child, whole, depth + 1);
            return;
        }
        for (i64 m = 0; m < pl.members(); ++m) walk(pl.child, compose(to_top, pl.member(m)), depth + 1);
    }
};

// A unit of parallel work: members [first, last) of placement record
// `place`, its parent placed by `to_top`; (place kOneOccurrence) one
// occurrence of `cell` placed by `to_top`; or (place kPlacementRange) the
// placement records [first, last) of the occurrence of `cell` placed by
// `to_top`, each classified and walked by the worker.
constexpr i32 kOneOccurrence = -1;
constexpr i32 kPlacementRange = -2;
struct WalkTask {
    i32 cell;
    i32 place;
    i64 first;
    i64 last;
    Trans to_top;
    int depth;
};

}  // namespace

// The tops' occurrences are opened level by level into tasks until there
// are enough to spread over the threads (or four levels are open): a single
// occurrence is opened (its own rows tested here, its placements become
// tasks), an array record becomes member ranges, which are not opened
// further. AN OCCURRENCE WITH MORE PLACEMENT RECORDS THAN TASKS WANTED (a
// block of a million standard cells, each its own record) is not classified
// here record by record -- that serial pass was close to half the walk on
// greyhound_09's contact layer -- but cut into ranges of records that the
// workers classify and walk. The tasks then run in parallel, each thread
// with its own bits, OR-ed at the end. Task memory: about 64 B a task, at
// most ~ 32 per thread per opened occurrence or record. A subtree holding
// nothing asked is never entered.
std::vector<std::uint8_t> relate_images(const Index& index, const std::uint8_t* keep,
                                        const EdgeGrid& region, int threads, bool closed,
                                        const RowQueries* queries, bool contexts) {
    const WalkAsk ask(index, keep, queries);
    const std::size_t answers = ask.answers;
    std::vector<std::uint8_t> out(answers, 0);
    if (answers == 0) return out;
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const i64 enough = 8 * static_cast<i64>(team);
    ImageWalk opener(index, ask, region, closed, contexts);
    std::vector<WalkTask> tasks;
    for (i64 top : index.tops()) {
        tasks.push_back(WalkTask{static_cast<i32>(top), kOneOccurrence, 0, 1, Trans{}, 0});
    }
    constexpr int kOpenLevels = 4;
    for (int level = 0; level < kOpenLevels && static_cast<i64>(tasks.size()) < enough; ++level) {
        std::vector<WalkTask> next;
        bool opened = false;
        for (const WalkTask& task : tasks) {
            if (task.place != kOneOccurrence) {  // a member or record range stays as it is
                next.push_back(task);
                continue;
            }
            opened = true;
            if (!ask.reach[static_cast<std::size_t>(task.cell)]) continue;
            const Box sub = index.sub_box(task.cell, 1u);
            if (sub.empty()) continue;
            const std::uint8_t whole = opener.box_class(task.to_top.apply(sub));
            if (whole != kImageCut) {
                opener.mark(task.cell, whole, task.depth);
                continue;
            }
            opener.own_rows(task.cell, task.to_top);
            const i64 first = index.placements_begin(task.cell), last = index.placements_end(task.cell);
            if (last - first > enough) {
                // many records: the workers classify them, a range each
                const i64 chunk = std::max<i64>(1, (last - first) / (4 * enough));
                for (i64 p = first; p < last; p += chunk) {
                    next.push_back(WalkTask{task.cell, kPlacementRange, p, std::min(last, p + chunk), task.to_top,
                                            task.depth});
                }
                continue;
            }
            for (i64 p = first; p < last; ++p) {
                const Placement& pl = index.placement(static_cast<i32>(p));
                if (!ask.reach[static_cast<std::size_t>(pl.child)] || index.sub_box(pl.child, 1u).empty()) continue;
                const std::uint8_t placed =
                    opener.box_class(task.to_top.apply(index.placement_box(static_cast<i32>(p))));
                if (placed != kImageCut) {
                    opener.mark(pl.child, placed, task.depth + 1);
                    continue;
                }
                if (pl.members() == 1) {
                    next.push_back(WalkTask{pl.child, kOneOccurrence, 0, 1, compose(task.to_top, pl.member(0)),
                                            task.depth + 1});
                    continue;
                }
                const i64 chunk = std::max<i64>(1, pl.members() / enough);
                for (i64 m = 0; m < pl.members(); m += chunk) {
                    next.push_back(WalkTask{pl.child, static_cast<i32>(p), m,
                                            std::min(pl.members(), m + chunk), task.to_top, task.depth});
                }
            }
        }
        tasks.swap(next);
        if (!opened) break;
    }
    for (std::size_t r = 0; r < answers; ++r) out[r] = opener.bits[r];
    std::vector<std::uint8_t>().swap(opener.bits);
    opener.flush_counts();

    const i64 n = static_cast<i64>(tasks.size());
    std::mutex merge_lock;
    std::exception_ptr failure;
#pragma omp parallel num_threads(team)
    {
        ImageWalk walker(index, ask, region, closed, contexts);
        bool failed = false;
#pragma omp for schedule(dynamic, 1)
        for (i64 k = 0; k < n; ++k) {
            if (failed) continue;
            try {
                const WalkTask& task = tasks[static_cast<std::size_t>(k)];
                if (task.place == kOneOccurrence) {
                    walker.walk(task.cell, task.to_top, task.depth);
                } else if (task.place == kPlacementRange) {
                    for (i64 p = task.first; p < task.last; ++p) {
                        walker.placement(static_cast<i32>(p), task.to_top, task.depth);
                    }
                } else {
                    const Placement& pl = index.placement(task.place);
                    for (i64 m = task.first; m < task.last; ++m) {
                        walker.walk(pl.child, compose(task.to_top, pl.member(m)), task.depth + 1);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> hold(merge_lock);
                if (!failure) failure = std::current_exception();
                failed = true;
            }
        }
        walker.flush_counts();
        std::lock_guard<std::mutex> hold(merge_lock);
        for (std::size_t r = 0; r < answers; ++r) out[r] |= walker.bits[r];
    }
    if (failure) std::rethrow_exception(failure);
    return out;
}

}  // namespace davinci::hier
