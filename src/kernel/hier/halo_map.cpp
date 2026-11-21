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

#include "hier/halo_map.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace davinci::hier {

namespace {

// The most member offsets one array (or one pair of records on one lattice)
// may need searched before the map gives up on the layer.
constexpr i64 kMaxLatticeOffsets = i64{1} << 16;
// A cell with this many own rows pairs them on a grid of its own (grid_own).
constexpr i64 kSweepRows = 64;
// That grid's most bins along an axis, and the bins a row may cover before it
// is met by a scan instead of being filed.
constexpr i64 kMaxBinsPerAxis = 2048;
constexpr i64 kHugeBins = 4096;
// A thread's pair list is sorted and made unique each time it doubles past this.
constexpr std::size_t kFirstCompaction = std::size_t{1} << 16;

bool same_lattice(const Placement& a, const Placement& b) {
    return a.code == b.code && a.dx == b.dx && a.dy == b.dy && a.cols == b.cols && a.rows == b.rows &&
           a.cx == b.cx && a.cy == b.cy && a.rx == b.rx && a.ry == b.ry;
}

// The offsets k in [-(n - 1), n - 1] whose shift k * step lies in [lo, hi]:
// [k0, k1], empty when k0 > k1. A zero step shifts by nothing.
void offset_range(i64 lo, i64 hi, i64 step, i64 n, i64& k0, i64& k1) {
    k0 = -(n - 1);
    k1 = n - 1;
    if (step == 0) {
        if (lo > 0 || hi < 0) k0 = 1, k1 = 0;
        return;
    }
    if (step < 0) {
        std::swap(lo, hi);
        lo = -lo, hi = -hi, step = -step;
    }
    const i64 c = lo >= 0 ? (lo + step - 1) / step : -((-lo) / step);
    const i64 f = hi >= 0 ? hi / step : -((-hi + step - 1) / step);
    k0 = std::max(k0, c);
    k1 = std::min(k1, f);
}

template <class T>
void compact(std::vector<T>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

struct Found {
    bool detailed = false;
    std::vector<std::array<i64, 5>> frames;
    std::vector<std::array<i64, 6>> lattice_details;

    void frame(i32 p, const Trans& a, i32 q, const Trans& b) {
        if (!detailed || p == q) return;
        const Trans relative = p < q ? compose(inverse(a), b) : compose(inverse(b), a);
        frames.push_back({std::min(p, q), std::max(p, q), relative.code, relative.dx, relative.dy});
    }
    std::vector<std::pair<i32, i32>> pairs;
    std::vector<std::array<i32, 3>> lattice;
    std::size_t pairs_at = kFirstCompaction;
    std::size_t lattice_at = kFirstCompaction;

    void pair(i32 p, i32 q) {
        if (p == q) return;
        const std::pair<i32, i32> e = p < q ? std::make_pair(p, q) : std::make_pair(q, p);
        if (!pairs.empty() && pairs.back() == e) return;
        if (pairs.size() >= pairs_at) {
            compact(pairs);
            pairs_at = std::max(kFirstCompaction, 2 * pairs.size());
        }
        pairs.push_back(e);
    }
    void lattice_pair(i32 p, i32 q, i32 cell, i64 array, i64 dc, i64 dr) {
        if (detailed) lattice_details.push_back({p, q, array, dc, dr, cell});
        const std::array<i32, 3> e{p < q ? p : q, p < q ? q : p, cell};
        if (!lattice.empty() && lattice.back() == e) return;
        if (lattice.size() >= lattice_at) {
            compact(lattice);
            lattice_at = std::max(kFirstCompaction, 2 * lattice.size());
        }
        lattice.push_back(e);
    }
};

// EXACT CONTACT of two closed polygons (vertex lists, one frame). Every
// orientation is a 128-bit cross product, so any 64-bit coordinates are exact.
int orient(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return (v > 0) - (v < 0);
}

bool on_segment(i64 ax, i64 ay, i64 bx, i64 by, i64 px, i64 py) {
    return std::min(ax, bx) <= px && px <= std::max(ax, bx) && std::min(ay, by) <= py && py <= std::max(ay, by);
}

// closed segments ab and cd share a point
bool segments_meet(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy, i64 dx, i64 dy) {
    if (std::max(ax, bx) < std::min(cx, dx) || std::max(cx, dx) < std::min(ax, bx) ||
        std::max(ay, by) < std::min(cy, dy) || std::max(cy, dy) < std::min(ay, by)) {
        return false;
    }
    const int o1 = orient(ax, ay, bx, by, cx, cy), o2 = orient(ax, ay, bx, by, dx, dy);
    const int o3 = orient(cx, cy, dx, dy, ax, ay), o4 = orient(cx, cy, dx, dy, bx, by);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && on_segment(ax, ay, bx, by, cx, cy)) return true;
    if (o2 == 0 && on_segment(ax, ay, bx, by, dx, dy)) return true;
    if (o3 == 0 && on_segment(cx, cy, dx, dy, ax, ay)) return true;
    if (o4 == 0 && on_segment(cx, cy, dx, dy, bx, by)) return true;
    return false;
}

// Segment tests the exact contact has made (exact_contact_segment_tests).
std::atomic<std::uint64_t> segment_tests{0};

// A POLYGON PLACED in the search's frame, with its box and -- when it has
// kIndexEdges edges or more -- a Y-BAND INDEX of its edges: band b covers
// rows [y0 + b * h, y0 + (b + 1) * h - 1], and lists every edge whose y range
// meets it. A small polygon's edges are scanned whole.
// THE SWITCH, measured (a microbenchmark of these predicates, a small box
// against an n-gon): placing + indexing costs about two scans, a query then
// about 0.4-0.5 us whatever n, so the index pays from ~2.5 pairs per polygon
// at every n from 8 to 512 (2.8 at 16, 2.4 at 32, 2.1 at 64). Below 32
// vertices one scanned pair costs under 1.7 us, not worth the cache's hash and
// memory; caravel_18100002's PL.6 has polygons of 7,251 points met by
// thousands of boxes.
constexpr std::size_t kIndexEdges = 32;

struct Placed {
    std::vector<i64> xs, ys;
    Box box;
    i64 y0 = 0, h = 1, bands = 0;
    std::vector<i64> off;    // bands + 1
    std::vector<i32> edges;  // edge i runs from vertex i to vertex i + 1 (mod n)

    std::size_t size() const { return xs.size(); }
    i64 band(i64 y) const { return std::min<i64>(std::max<i64>((y - y0) / h, 0), bands - 1); }

    // Fills the box and, for a large polygon, the band index. O(n + filings).
    void index() {
        const std::size_t n = xs.size();
        box = Box{};
        for (std::size_t i = 0; i < n; ++i) box.add(Box{xs[i], ys[i], xs[i], ys[i]});
        bands = 0;
        off.clear();
        edges.clear();
        if (n < kIndexEdges) return;
        bands = std::min<i64>(std::max<i64>(static_cast<i64>(n) / 4, 1), i64{1} << 16);
        y0 = box.y0;
        const i64 span = box.y1 - box.y0 + 1;
        h = std::max<i64>(1, (span + bands - 1) / bands);
        bands = (span + h - 1) / h;
        off.assign(static_cast<std::size_t>(bands + 1), 0);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = i + 1 < n ? i + 1 : 0;
            for (i64 b = band(std::min(ys[i], ys[j])); b <= band(std::max(ys[i], ys[j])); ++b) ++off[b + 1];
        }
        for (std::size_t b = 1; b < off.size(); ++b) off[b] += off[b - 1];
        edges.resize(static_cast<std::size_t>(off.back()));
        std::vector<i64> at(off.begin(), off.end() - 1);
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = i + 1 < n ? i + 1 : 0;
            for (i64 b = band(std::min(ys[i], ys[j])); b <= band(std::max(ys[i], ys[j])); ++b)
                edges[static_cast<std::size_t>(at[b]++)] = static_cast<i32>(i);
        }
    }

    // f(edge) for every edge whose y range meets [ylo, yhi] -- each once: an
    // edge filed in several bands is reported from the first band of the
    // query it lies in. A small polygon reports every edge.
    template <class F>
    void edges_in_rows(i64 ylo, i64 yhi, F&& f) const {
        const std::size_t n = xs.size();
        if (bands == 0) {
            for (std::size_t i = 0; i < n; ++i) f(i);
            return;
        }
        if (yhi < box.y0 || ylo > box.y1) return;
        const i64 b0 = band(std::max(ylo, box.y0)), b1 = band(std::min(yhi, box.y1));
        for (i64 b = b0; b <= b1; ++b) {
            for (i64 k = off[b]; k < off[b + 1]; ++k) {
                const std::size_t i = static_cast<std::size_t>(edges[static_cast<std::size_t>(k)]);
                const std::size_t j = i + 1 < n ? i + 1 : 0;
                const i64 lo = std::min(ys[i], ys[j]), hi = std::max(ys[i], ys[j]);
                if (hi < ylo || lo > yhi) continue;
                if (b > b0 && band(std::max(lo, ylo)) != b) continue;  // reported from an earlier band
                f(i);
            }
        }
    }
};

// (px, py) strictly inside the placed polygon by the even-odd rule: the same
// crossing test as `inside`, over the edges that straddle py only (all of
// them lie in py's band).
bool inside_placed(const Placed& p, i64 px, i64 py) {
    bool in = false;
    const std::size_t n = p.size();
    p.edges_in_rows(py, py, [&](std::size_t i) {
        const std::size_t j = i + 1 < n ? i + 1 : 0;
        const i64 xi = p.xs[i], yi = p.ys[i], xj = p.xs[j], yj = p.ys[j];
        if ((yi > py) != (yj > py)) {
            const __int128 lhs = static_cast<__int128>(px - xi) * (yj - yi);
            const __int128 rhs = static_cast<__int128>(xj - xi) * (py - yi);
            if ((yj > yi) ? (lhs < rhs) : (lhs > rhs)) in = !in;
        }
    });
    return in;
}

// THE EXACT CONTACT of two placed polygons: they share a point. The same
// answer as `polygons_meet`, in work near-linear in the edges near the
// contact: a meeting pair of edges shares a point, which lies in both boxes,
// so only the smaller polygon's edges that touch the boxes' intersection are
// tried, each against the larger's edges whose y range meets its own (the
// band index). Then, as before, a vertex of either inside the other.
bool placed_meet(const Placed& a, const Placed& b) {
    if (a.size() == 0 || b.size() == 0) return false;
    const Box both{std::max(a.box.x0, b.box.x0), std::max(a.box.y0, b.box.y0), std::min(a.box.x1, b.box.x1),
                   std::min(a.box.y1, b.box.y1)};
    if (both.x0 > both.x1 || both.y0 > both.y1) return false;
    const Placed& s = a.size() <= b.size() ? a : b;
    const Placed& l = a.size() <= b.size() ? b : a;
    const std::size_t ns = s.size(), nl = l.size();
    std::uint64_t tests = 0;
    bool met = false;
    for (std::size_t i = 0; i < ns && !met; ++i) {
        const std::size_t i2 = i + 1 < ns ? i + 1 : 0;
        const i64 ex0 = std::min(s.xs[i], s.xs[i2]), ex1 = std::max(s.xs[i], s.xs[i2]);
        const i64 ey0 = std::min(s.ys[i], s.ys[i2]), ey1 = std::max(s.ys[i], s.ys[i2]);
        if (ex1 < both.x0 || ex0 > both.x1 || ey1 < both.y0 || ey0 > both.y1) continue;
        l.edges_in_rows(std::max(ey0, both.y0), std::min(ey1, both.y1), [&](std::size_t j) {
            if (met) return;
            const std::size_t j2 = j + 1 < nl ? j + 1 : 0;
            ++tests;
            if (segments_meet(s.xs[i], s.ys[i], s.xs[i2], s.ys[i2], l.xs[j], l.ys[j], l.xs[j2], l.ys[j2])) met = true;
        });
    }
    segment_tests.fetch_add(tests, std::memory_order_relaxed);
    if (met) return true;
    return (b.size() >= 3 && inside_placed(b, a.xs[0], a.ys[0])) || (a.size() >= 3 && inside_placed(a, b.xs[0], b.ys[0]));
}

// THE SEARCH OF ONE CELL at a halo: every pair of its items whose grown boxes
// reach each other, descended to the rows.
class CellSearch {
public:
    CellSearch(const Index& index, i64 halo, bool exact, std::atomic<bool>& stop, Found& found,
               const std::vector<i64>& arrays, const i64* side, std::size_t cache_vertices)
        : index_(index), rows_(index.layer(0)), halo_(halo), exact_(exact && halo == 0), stop_(stop),
          found_(found), arrays_(arrays), side_(side), cache_vertices_(cache_vertices) {}

    void own(i32 cell) { own_against_own(cell); }

    void across(i32 cell) {
        own_against_placements(cell);
        placements_against_placements(cell);
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell) && !stopped(); ++p) {
            const Placement& pl = index_.placement(static_cast<i32>(p));
            if (pl.members() > 1) members_against_members(pl, cell, arrays_[static_cast<std::size_t>(p)]);
        }
    }

private:
    const Index& index_;
    const LayerIndex& rows_;
    const i64 halo_;
    const bool exact_;
    std::atomic<bool>& stop_;
    Found& found_;
    const std::vector<i64>& arrays_;
    const i64* side_;
    Placed small_a_, small_b_;  // a candidate pair's small polygons, placed in their common frame
    // LARGE POLYGONS PLACED ONCE: a row of kIndexEdges vertices or more, placed
    // by one transform, is placed and band-indexed on first use and kept for
    // the search's later pairs (a big polygon meets many small ones). Keyed by
    // (row, transform); cleared, between pairs, once the kept vertices pass
    // cache_vertices_ (so at most that plus two polygons are kept).
    // THE CAP IS THE LAYER'S OWN SIZE, split over the team (halo_map_details):
    // all threads together keep at most about the layer's vertex count once
    // (~25 B a kept vertex: 16 B placed coordinates, the band index's offsets
    // and filings) -- at most ~1.6x the operand's own coordinate bytes, which
    // are resident already, so no fixed byte count and no box share is needed.
    struct Key {
        i32 row;
        int code;
        i64 dx, dy;
        bool operator==(const Key& o) const { return row == o.row && code == o.code && dx == o.dx && dy == o.dy; }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const {
            std::uint64_t h = static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.row)) * 0x9E3779B97F4A7C15ull;
            h ^= static_cast<std::uint64_t>(k.code) + 0x7F4A7C159E3779B9ull + (h << 6) + (h >> 2);
            h ^= static_cast<std::uint64_t>(k.dx) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h ^= static_cast<std::uint64_t>(k.dy) + 0x7F4A7C159E3779B9ull + (h << 6) + (h >> 2);
            return static_cast<std::size_t>(h);
        }
    };
    const std::size_t cache_vertices_;
    std::unordered_map<Key, std::unique_ptr<Placed>, KeyHash> large_;
    std::size_t large_vertices_ = 0;

    // One row's vertices placed by `t` into `p`, indexed.
    void place(i32 row, const Trans& t, Placed& p) const {
        const i64 v0 = rows_.voff[static_cast<std::size_t>(row)], v1 = rows_.voff[static_cast<std::size_t>(row) + 1];
        p.xs.resize(static_cast<std::size_t>(v1 - v0));
        p.ys.resize(static_cast<std::size_t>(v1 - v0));
        for (i64 v = v0; v < v1; ++v) t.apply(rows_.vx(v), rows_.vy(v), p.xs[static_cast<std::size_t>(v - v0)],
                                             p.ys[static_cast<std::size_t>(v - v0)]);
        p.index();
    }

    // The row placed by `t`: a large one from the cache (placed on first use),
    // a small one into `scratch`.
    const Placed& placed(i32 row, const Trans& t, Placed& scratch) {
        const i64 n = rows_.voff[static_cast<std::size_t>(row) + 1] - rows_.voff[static_cast<std::size_t>(row)];
        if (n < static_cast<i64>(kIndexEdges)) {
            place(row, t, scratch);
            return scratch;
        }
        const Key key{row, t.code, t.dx, t.dy};
        auto it = large_.find(key);
        if (it != large_.end()) return *it->second;
        auto p = std::make_unique<Placed>();
        place(row, t, *p);
        large_vertices_ += static_cast<std::size_t>(n);
        return *large_.emplace(key, std::move(p)).first->second;
    }

    // Whether two rows, placed, MEET: at a halo their boxes did (the search's
    // own test); at zero with `exact`, the closed polygons share a point -- an
    // edge of one meets an edge of the other, or a vertex of one lies inside
    // the other (exact contact, a corner touch included).
    bool meets(i32 ra, const Trans& ta, i32 rb, const Trans& tb) {
        // Cross-layer pairs use the rule halo. Within either layer only
        // raw box contact is needed for the frame's pre-merge union.
        if (side_ != nullptr && halo_ > 0 && side_[ra] == side_[rb] &&
            !ta.apply(row_box(ra)).touches(tb.apply(row_box(rb)))) return false;
        if (exact_) {
            // the cache is trimmed only here, before either row is placed, so
            // both references stay valid for the test (each kept polygon sits
            // behind its own pointer; a rehash does not move it)
            if (large_vertices_ > cache_vertices_) {
                large_.clear();
                large_vertices_ = 0;
            }
            const Placed& pa = placed(ra, ta, small_a_);
            const Placed& pb = placed(rb, tb, small_b_);
            if (!placed_meet(pa, pb)) return false;
        }
        found_.frame(ra, ta, rb, tb);
        return true;
    }

    bool stopped() const { return stop_.load(std::memory_order_relaxed); }
    const Box& row_box(i32 row) const { return rows_.bbox[static_cast<std::size_t>(row)]; }
    const Box& subtree(i32 cell) const { return rows_.sub_bb[static_cast<std::size_t>(cell)]; }

    // f(box in the parent's frame, row) for every row of the subtree a member
    // places (transform `t`) whose placed box touches `window` (parent frame).
    template <class F>
    void rows_under(const Placement& pl, const Trans& t, const Box& window, F&& f) const {
        index_.query(pl.child, inverse(t).apply(window), 1u, nullptr, 0, [&](int, i32 row, const Trans& to_child) {
            const Trans placed_by = compose(t, to_child);
            f(placed_by.apply(row_box(row)), row, placed_by);
        });
    }

    // A cell's own rows pairwise. Above a few dozen rows: a GRID of the
    // cell's own, every row filed in EVERY bin it covers (no "big" list: a top
    // cell of 26 k long wires running both ways sent most rows there and
    // scanned it per query -- 2.5 s for no pair -- and a sweep along either
    // axis scans the wires running along it). Only a row covering more bins
    // than kHugeBins stays out of the bins, met by every row's scan of those
    // few. A pair is reported from the first bin its query and its row share.
    void own_against_own(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        const i64 a = rows_.cell_off[c], b = rows_.cell_off[c + 1];
        if (b - a >= kSweepRows) {
            grid_own(a, b);
            return;
        }
        for (i64 t = a; t < b && !stopped(); ++t) {
            const i32 r = rows_.cell_rows[static_cast<std::size_t>(t)];
            const Box q = row_box(r).grown(halo_);
            for (i64 u = a; u < b; ++u) {
                const i32 s = rows_.cell_rows[static_cast<std::size_t>(u)];
                if (s > r && row_box(s).touches(q) && meets(r, Trans{}, s, Trans{})) found_.pair(r, s);
            }
        }
    }

    void grid_own(i64 a, i64 b) {
        std::vector<i32> rows;
        rows.reserve(static_cast<std::size_t>(b - a));
        Box ext;
        for (i64 t = a; t < b; ++t) {
            const i32 r = rows_.cell_rows[static_cast<std::size_t>(t)];
            if (row_box(r).empty()) continue;
            rows.push_back(r);
            ext.add(row_box(r));
        }
        if (rows.empty()) return;
        const __int128 w = static_cast<__int128>(ext.x1) - ext.x0 + 1, h = static_cast<__int128>(ext.y1) - ext.y0 + 1;
        const double target = 4.0 * static_cast<double>(rows.size());  // about four bins a row
        i64 cs = std::max<i64>(1, static_cast<i64>(std::ceil(std::sqrt(static_cast<double>(w) * static_cast<double>(h) / target))));
        cs = std::max<i64>(cs, static_cast<i64>((std::max(w, h) + kMaxBinsPerAxis - 1) / kMaxBinsPerAxis));
        const i64 nx = static_cast<i64>((w + cs - 1) / cs), ny = static_cast<i64>((h + cs - 1) / cs);
        auto bx = [&](i64 x) { return std::min<i64>(std::max<i64>((x - ext.x0) / cs, 0), nx - 1); };
        auto by = [&](i64 y) { return std::min<i64>(std::max<i64>((y - ext.y0) / cs, 0), ny - 1); };
        auto clampx = [&](i64 x) { return x < ext.x0 ? i64{0} : bx(x); };
        auto clampy = [&](i64 y) { return y < ext.y0 ? i64{0} : by(y); };
        std::vector<i32> huge;
        std::vector<i64> off(static_cast<std::size_t>(nx * ny + 1), 0);
        std::vector<std::uint8_t> is_huge(rows.size(), 0);
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const Box& r = row_box(rows[k]);
            const i64 cover = (bx(r.x1) - bx(r.x0) + 1) * (by(r.y1) - by(r.y0) + 1);
            if (cover > kHugeBins) {
                is_huge[k] = 1;
                huge.push_back(rows[k]);
                continue;
            }
            for (i64 iy = by(r.y0); iy <= by(r.y1); ++iy)
                for (i64 ix = bx(r.x0); ix <= bx(r.x1); ++ix) ++off[static_cast<std::size_t>(iy * nx + ix + 1)];
        }
        for (std::size_t i = 1; i < off.size(); ++i) off[i] += off[i - 1];
        std::vector<i32> items(static_cast<std::size_t>(off.back()));
        {
            std::vector<i64> at(off.begin(), off.end() - 1);
            for (std::size_t k = 0; k < rows.size(); ++k) {
                if (is_huge[k]) continue;
                const Box& r = row_box(rows[k]);
                for (i64 iy = by(r.y0); iy <= by(r.y1); ++iy)
                    for (i64 ix = bx(r.x0); ix <= bx(r.x1); ++ix)
                        items[static_cast<std::size_t>(at[static_cast<std::size_t>(iy * nx + ix)]++)] = rows[k];
            }
        }
        for (std::size_t k = 0; k < rows.size() && !stopped(); ++k) {
            const i32 r = rows[k];
            const Box q = row_box(r).grown(halo_);
            // every huge row, from every row (a huge row meets the huge ones
            // after it and, from their own scans, every other row)
            for (i32 s : huge) {
                if ((is_huge[k] && s <= r) || s == r) continue;
                if (row_box(s).touches(q) && meets(r, Trans{}, s, Trans{})) found_.pair(r, s);
            }
            if (is_huge[k]) continue;
            const i64 qx0 = clampx(q.x0), qx1 = bx(q.x1), qy0 = clampy(q.y0), qy1 = by(q.y1);
            for (i64 iy = qy0; iy <= qy1; ++iy) {
                for (i64 ix = qx0; ix <= qx1; ++ix) {
                    const std::size_t bin = static_cast<std::size_t>(iy * nx + ix);
                    for (i64 t = off[bin]; t < off[bin + 1]; ++t) {
                        const i32 s = items[static_cast<std::size_t>(t)];
                        if (s <= r) continue;
                        const Box& sb = row_box(s);
                        if (!sb.touches(q)) continue;
                        // reported from the first bin the query and the row share
                        if (std::max(qx0, bx(sb.x0)) != ix || std::max(qy0, by(sb.y0)) != iy) continue;
                        if (meets(r, Trans{}, s, Trans{})) found_.pair(r, s);
                    }
                }
            }
        }
    }

    void own_against_placements(i32 cell) {
        const std::size_t c = static_cast<std::size_t>(cell);
        for (i64 t = rows_.cell_off[c]; t < rows_.cell_off[c + 1] && !stopped(); ++t) {
            const i32 r = rows_.cell_rows[static_cast<std::size_t>(t)];
            const Box q = row_box(r).grown(halo_);
            index_.placements_touching(cell, q, [&](i32 p) {
                const Placement& pl = index_.placement(p);
                for_lattice_members(pl, subtree(pl.child), q, [&](i64 m) {
                    if (stopped()) return;
                    rows_under(pl, pl.member(m), q, [&](const Box&, i32 s, const Trans& ts) {
                        if (meets(r, Trans{}, s, ts)) found_.pair(r, s);
                    });
                });
            });
        }
    }

    // The rows of one member within the halo of the other's, pairwise. Two
    // PLACEMENT items of one parent meet here (siblings, or members of one
    // array), and every such pair is also a lattice row of that parent
    // (`lattice_cell`), as release 1.2.0's sibling promotion recorded it, a
    // row meeting its own sibling image included, and a resolve raises the
    // pair's frame to that parent.
    void member_against_member(const Placement& pa, const Trans& ta, const Placement& pb, const Trans& tb,
                               i32 lattice_cell, i64 array = -1, i64 dc = 0, i64 dr = 0) {
        const Box a = ta.apply(subtree(pa.child));
        const Box b = tb.apply(subtree(pb.child));
        if (!a.grown(halo_).touches(b) || stopped()) return;
        rows_under(pa, ta, b.grown(halo_), [&](const Box& ra, i32 row_a, const Trans& tra) {
            if (stopped()) return;
            rows_under(pb, tb, ra.grown(halo_), [&](const Box&, i32 row_b, const Trans& trb) {
                if (!meets(row_a, tra, row_b, trb)) return;
                found_.pair(row_a, row_b);
                if (lattice_cell >= 0) found_.lattice_pair(row_a, row_b, lattice_cell, array, dc, dr);
            });
        });
    }

    bool same_lattice_by_offsets(const Placement& pa, const Placement& pb, i32 cell) {
        Trans turn;
        turn.code = pa.code;
        const Box a = turn.apply(subtree(pa.child));
        const Box b = turn.apply(subtree(pb.child));
        if (a.empty() || b.empty()) return true;
        const i64 sx0 = a.x0 - halo_ - b.x1, sx1 = a.x1 + halo_ - b.x0;
        const i64 sy0 = a.y0 - halo_ - b.y1, sy1 = a.y1 + halo_ - b.y0;
        i64 a0 = -(pa.cols - 1), a1 = pa.cols - 1, b0 = -(pa.rows - 1), b1 = pa.rows - 1;
        if (pa.cy == 0 && pa.rx == 0) {
            offset_range(sx0, sx1, pa.cx, pa.cols, a0, a1);
            offset_range(sy0, sy1, pa.ry, pa.rows, b0, b1);
        } else if (pa.cx == 0 && pa.ry == 0) {
            offset_range(sy0, sy1, pa.cy, pa.cols, a0, a1);
            offset_range(sx0, sx1, pa.rx, pa.rows, b0, b1);
        }
        if (a0 > a1 || b0 > b1) return true;
        if (static_cast<__int128>(a1 - a0 + 1) * (b1 - b0 + 1) > kMaxLatticeOffsets) return false;
        for (i64 da = a0; da <= a1 && !stopped(); ++da) {
            for (i64 db = b0; db <= b1 && !stopped(); ++db) {
                const __int128 sx = static_cast<__int128>(da) * pa.cx + static_cast<__int128>(db) * pa.rx;
                const __int128 sy = static_cast<__int128>(da) * pa.cy + static_cast<__int128>(db) * pa.ry;
                if (sx < sx0 || sx > sx1 || sy < sy0 || sy > sy1) continue;
                const i64 c1 = da < 0 ? -da : 0, r1 = db < 0 ? -db : 0;
                member_against_member(pa, pa.member(c1 * pa.rows + r1), pb,
                                      pb.member((c1 + da) * pb.rows + (r1 + db)), cell);
            }
        }
        return true;
    }

    void placements_against_placements(i32 cell) {
        for (i64 p = index_.placements_begin(cell); p < index_.placements_end(cell) && !stopped(); ++p) {
            const i32 pid = static_cast<i32>(p);
            const Placement& pa = index_.placement(pid);
            const Box& achild = subtree(pa.child);
            index_.placements_touching(cell, index_.placement_box(pid).grown(halo_), [&](i32 q) {
                if (q <= pid || stopped()) return;
                const Placement& pb = index_.placement(q);
                // TWO IDENTICAL RECORDS (a tie) are two items whose images
                // coincide: every row meets its twin, so the lattice search
                // below records each of them (offset zero) with this parent
                if (same_lattice(pa, pb) && same_lattice_by_offsets(pa, pb, cell)) return;
                const Box& bchild = subtree(pb.child);
                for_lattice_members(pa, achild, index_.placement_box(q).grown(halo_), [&](i64 ma) {
                    const Trans ta = pa.member(ma);
                    for_lattice_members(pb, bchild, ta.apply(achild).grown(halo_), [&](i64 mb) {
                        member_against_member(pa, ta, pb, pb.member(mb), cell);
                    });
                });
            });
        }
    }

    void members_against_members(const Placement& pl, i32 cell, i64 array) {
        const Box child = subtree(pl.child);
        if (child.empty()) return;
        Trans turn;
        turn.code = pl.code;
        const Box b0 = turn.apply(child);
        const i64 w = b0.x1 - b0.x0 + halo_, h = b0.y1 - b0.y0 + halo_;
        auto reach = [](i64 step, i64 extent, i64 n) {
            if (step == 0) return n - 1;
            const i64 k = extent / (step < 0 ? -step : step);
            return k < n - 1 ? k : n - 1;
        };
        i64 a_max, b_max;
        if (pl.cy == 0 && pl.rx == 0) {
            a_max = reach(pl.cx, w, pl.cols);
            b_max = reach(pl.ry, h, pl.rows);
        } else if (pl.cx == 0 && pl.ry == 0) {
            a_max = reach(pl.cy, h, pl.cols);
            b_max = reach(pl.rx, w, pl.rows);
        } else {
            a_max = pl.cols - 1;
            b_max = pl.rows - 1;
        }
        if (static_cast<__int128>(a_max + 1) * (2 * static_cast<__int128>(b_max) + 1) > kMaxLatticeOffsets) {
            stop_.store(true, std::memory_order_relaxed);
            return;
        }
        for (i64 a = 0; a <= a_max && !stopped(); ++a) {
            for (i64 b = -b_max; b <= b_max && !stopped(); ++b) {
                if (a == 0 && b <= 0) continue;
                const __int128 sx = static_cast<__int128>(a) * pl.cx + static_cast<__int128>(b) * pl.rx;
                const __int128 sy = static_cast<__int128>(a) * pl.cy + static_cast<__int128>(b) * pl.ry;
                // a zero shift (a step of 0) is two members on one site: still two items
                if ((sx < 0 ? -sx : sx) > w || (sy < 0 ? -sy : sy) > h) continue;
                const i64 r1 = b < 0 ? -b : 0;
                member_against_member(pl, pl.member(r1), pl, pl.member(a * pl.rows + (r1 + b)), cell, array, a, b);
            }
        }
    }
};

}  // namespace

std::uint64_t exact_contact_segment_tests() { return segment_tests.load(std::memory_order_relaxed); }

DetailedHaloMap halo_map_details(const HierarchyView& h, const RowsView& rows, i64 top, i64 halo, int threads,
                 SharedPlacements placements, bool exact, bool detailed, const i64* side) {
    DetailedHaloMap out;
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    Index index(h, {rows}, 0, false, std::move(placements));
    const auto t1 = clock::now();
    const i64 n_cells = index.cell_count();
    // the cells the top reaches: only there do items of different placements meet
    std::vector<std::uint8_t> reached(static_cast<std::size_t>(n_cells), 0);
    if (top >= 0 && top < n_cells) {
        std::vector<i32> stack{static_cast<i32>(top)};
        reached[static_cast<std::size_t>(top)] = 1;
        while (!stack.empty()) {
            const i32 c = stack.back();
            stack.pop_back();
            for (i64 p = index.placements_begin(c); p < index.placements_end(c); ++p) {
                const i32 child = index.placement(static_cast<i32>(p)).child;
                if (!reached[static_cast<std::size_t>(child)]) {
                    reached[static_cast<std::size_t>(child)] = 1;
                    stack.push_back(child);
                }
            }
        }
    }
    // PlacementTable groups records by parent, SREFs then AREFs in input
    // order. Recover the original array id once, outside the search.
    std::vector<i64> arrays(static_cast<std::size_t>(h.n_sref + h.n_aref), -1);
    if (detailed) {
        std::vector<i64> next(static_cast<std::size_t>(n_cells));
        for (i64 c = 0; c < n_cells; ++c) next[c] = index.placements_begin(static_cast<i32>(c));
        for (i64 i = 0; i < h.n_sref; ++i) ++next[h.s_parent[i]];
        for (i64 i = 0; i < h.n_aref; ++i) arrays[next[h.a_parent[i]]++] = i;
    }
    const LayerIndex& li = index.layer(0);
    std::vector<i32> cells;
    for (i64 c = 0; c < n_cells; ++c) {
        if (!li.sub_bb[static_cast<std::size_t>(c)].empty()) cells.push_back(static_cast<i32>(c));
    }
    std::atomic<bool> stop{false};
    std::mutex merge_lock;
    std::exception_ptr failure;
    const int team = threads > 0 ? threads : omp_get_max_threads();
    const i64 n = static_cast<i64>(cells.size());
    // THE EXACT TEST'S CACHE CAP per thread (CellSearch::large_): the layer's
    // vertices split over the team, and never below four of its largest rows
    // (so a big polygon is not dropped between its own pairs). Both from the
    // layer itself; see CellSearch.
    std::size_t cache_vertices = 0;
    if (exact && halo == 0) {
        i64 largest = 0;
        for (std::size_t r = 0; r + 1 < li.voff.size(); ++r) largest = std::max(largest, li.voff[r + 1] - li.voff[r]);
        const i64 total = li.voff.empty() ? 0 : li.voff.back();
        cache_vertices = static_cast<std::size_t>(std::max<i64>(total / std::max(team, 1), 4 * largest));
    }
    double own_s = 0, across_s = 0;
#pragma omp parallel num_threads(team) reduction(+ : own_s, across_s)
    {
        Found found;
        found.detailed = detailed;
        CellSearch searcher(index, halo, exact, stop, found, arrays, side, cache_vertices);
#pragma omp for schedule(dynamic, 1)
        for (i64 k = 0; k < n; ++k) {
            if (stop.load(std::memory_order_relaxed)) continue;
            const i32 c = cells[static_cast<std::size_t>(k)];
            try {
                const auto a = clock::now();
                searcher.own(c);
                const auto b = clock::now();
                if (reached[static_cast<std::size_t>(c)]) searcher.across(c);
                own_s += std::chrono::duration<double>(b - a).count();
                across_s += std::chrono::duration<double>(clock::now() - b).count();
            } catch (...) {
                std::lock_guard<std::mutex> hold(merge_lock);
                if (!failure) failure = std::current_exception();
                stop.store(true, std::memory_order_relaxed);
            }
        }
        std::lock_guard<std::mutex> hold(merge_lock);
        out.frames.insert(out.frames.end(), found.frames.begin(), found.frames.end());
        out.lattice_details.insert(out.lattice_details.end(), found.lattice_details.begin(), found.lattice_details.end());
        out.pairs.insert(out.pairs.end(), found.pairs.begin(), found.pairs.end());
        out.lattice.insert(out.lattice.end(), found.lattice.begin(), found.lattice.end());
    }
    if (failure) std::rethrow_exception(failure);
    out.refused = stop.load();
    compact(out.frames);
    compact(out.lattice_details);
    compact(out.pairs);
    compact(out.lattice);
    if (std::getenv("DAVINCI_HALO_PROFILE") != nullptr) {
        // a study switch: where the map's time goes (seconds; own / across summed over threads)
        std::fprintf(stderr, "halo_map: index %.3f s, cells %lld, own %.3f s, across %.3f s, total %.3f s\n",
                     std::chrono::duration<double>(t1 - t0).count(), static_cast<long long>(n), own_s, across_s,
                     std::chrono::duration<double>(clock::now() - t0).count());
    }
    return out;
}

HaloMap halo_map(const HierarchyView& h, const RowsView& rows, i64 top, i64 halo, int threads,
                 SharedPlacements placements, bool exact) {
    DetailedHaloMap result = halo_map_details(h, rows, top, halo, threads, std::move(placements), exact, false);
    return std::move(static_cast<HaloMap&>(result));
}

bool halo_map_columns(const HierarchyView& h, const RowsView& rows, i64 top, i64 halo, int threads,
                      SharedPlacements placements, std::vector<i64>& first, std::vector<i64>& second,
                      std::vector<i64>& lattice, bool exact) {
    const HaloMap map = halo_map(h, rows, top, halo, threads, std::move(placements), exact);
    first.clear();
    second.clear();
    lattice.clear();
    if (map.refused) return false;
    first.reserve(map.pairs.size());
    second.reserve(map.pairs.size());
    for (const auto& [p, q] : map.pairs) {
        first.push_back(p);
        second.push_back(q);
    }
    lattice.reserve(3 * map.lattice.size());
    for (const auto& row : map.lattice) lattice.insert(lattice.end(), row.begin(), row.end());
    return true;
}

}  // namespace davinci::hier
