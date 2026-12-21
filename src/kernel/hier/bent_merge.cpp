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

#include "hier/bent_merge.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "api/polygon_set.hpp"
#include "bridge/exact.hpp"
#include "bridge/rings.hpp"
#include "port/p5/transforms.hpp"

namespace davinci::hier {

namespace {

namespace xform = port::p5::transform;


struct Linear {
    double angle_degrees = 0.0;
    double magnification = 1.0;
    bool mirror = false;
};

// A polygon set in one frame: one closed ring per polygon (outer clockwise, holes keyholed in), with boxes.
struct Rings {
    std::vector<i64> x, y;
    std::vector<i64> off{0};  // ring r is [off[r], off[r + 1])
    std::vector<Box> box;     // per ring
    Box all;

    std::size_t count() const { return off.size() - 1; }

    void add(const i64* xs, const i64* ys, i64 n) {
        Box b;
        for (i64 v = 0; v < n; ++v) {
            x.push_back(xs[v]);
            y.push_back(ys[v]);
            b.x0 = std::min(b.x0, xs[v]);
            b.y0 = std::min(b.y0, ys[v]);
            b.x1 = std::max(b.x1, xs[v]);
            b.y1 = std::max(b.y1, ys[v]);
        }
        off.push_back(static_cast<i64>(x.size()));
        box.push_back(b);
        all.x0 = std::min(all.x0, b.x0);
        all.y0 = std::min(all.y0, b.y0);
        all.x1 = std::max(all.x1, b.x1);
        all.y1 = std::max(all.y1, b.y1);
    }
};

// A placement's transform: its linear part and its displacement (doubles, exact for the integers a file holds),
// applied to a point with ONE rounding -- round half away of (linear(p) + displacement), the products taken one at a
// time (the placement tree's apply_transform). A quarter turn at magnification 1 with an integral displacement is
// applied exactly in integers.
struct Xf {
    Linear linear;
    std::array<double, 4> e{};
    double fx = 0.0, fy = 0.0;
    bool exact = false;
    int m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    i64 ix = 0, iy = 0;

    bool mirrors() const { return linear.mirror; }
};

// The matrix entries of a linear part. A quarter turn at any magnification gets exact entries: the sine and cosine of
// a multiple of 90 degrees carry a 1e-16 residue, which shifts an exact half-dbu tie of a magnified relative
// transform (and so a contact) far from the origin.
std::array<double, 4> entries_of(const Linear& linear) {
    if (std::fmod(linear.angle_degrees, 90.0) != 0.0) return xform::entries(linear);
    const i64 turns = static_cast<i64>(std::floor(linear.angle_degrees / 90.0));
    const int quarter = static_cast<int>(((turns % 4) + 4) % 4);
    const double c = quarter == 0 ? 1.0 : (quarter == 2 ? -1.0 : 0.0);
    const double s = quarter == 1 ? 1.0 : (quarter == 3 ? -1.0 : 0.0);
    const double sign = linear.mirror ? -1.0 : 1.0;
    const double m = linear.magnification;
    return {c * m, -s * m * sign, s * m, c * m * sign};
}

Xf make_xf(const Linear& linear, double fx, double fy) {
    Xf t;
    t.linear = linear;
    t.e = entries_of(linear);
    t.fx = fx;
    t.fy = fy;
    if (xform::orthogonal(linear) && fx == std::floor(fx) && fy == std::floor(fy)) {
        t.exact = true;
        const i64 turns = static_cast<i64>(std::floor(linear.angle_degrees / 90.0));
        const int quarter = static_cast<int>(((turns % 4) + 4) % 4);
        const int s = linear.mirror ? -1 : 1;
        switch (quarter) {
            case 0: t.m00 = 1; t.m01 = 0; t.m10 = 0; t.m11 = s; break;
            case 1: t.m00 = 0; t.m01 = -s; t.m10 = 1; t.m11 = 0; break;
            case 2: t.m00 = -1; t.m01 = 0; t.m10 = 0; t.m11 = -s; break;
            default: t.m00 = 0; t.m01 = s; t.m10 = -1; t.m11 = 0; break;
        }
        t.ix = static_cast<i64>(fx);
        t.iy = static_cast<i64>(fy);
    }
    return t;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void apply(const Xf& t, i64 px, i64 py, i64& qx, i64& qy) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (t.exact) {
        qx = t.m00 * px + t.m01 * py + t.ix;
        qy = t.m10 * px + t.m11 * py + t.iy;
        return;
    }
    const double x = static_cast<double>(px), y = static_cast<double>(py);
    const double ax = t.e[0] * x, by = t.e[1] * y;
    const double cx = t.e[2] * x, dy = t.e[3] * y;
    qx = static_cast<i64>(xform::round_half_away((ax + by) + t.fx));
    qy = static_cast<i64>(xform::round_half_away((cx + dy) + t.fy));
}

// The inverse of a placement: the inverse linear part (the angle negated unless mirrored, 1 / magnification) and the
// displacement taken back, -(L^-1 d), in doubles.
Xf inverse(const Xf& t) {
    Linear inv{t.linear.mirror ? t.linear.angle_degrees : xform::remainder_360(-t.linear.angle_degrees),
               1.0 / t.linear.magnification, t.linear.mirror};
    const std::array<double, 4> e = entries_of(inv);
    return make_xf(inv, -(e[0] * t.fx + e[1] * t.fy), -(e[2] * t.fx + e[3] * t.fy));
}

// outer after inner, composed in doubles (no rounding until a point is placed).
Xf compose(const Xf& outer, const Xf& inner) {
    const Linear linear = xform::compose(inner.linear, outer.linear);  // outer after inner
    return make_xf(linear, (outer.e[0] * inner.fx + outer.e[1] * inner.fy) + outer.fx,
                   (outer.e[2] * inner.fx + outer.e[3] * inner.fy) + outer.fy);
}

// first^-1 * second: a point of the second's frame into the first's frame, one rounding.
Xf relative(const Xf& first, const Xf& second) { return compose(inverse(first), second); }

const Xf& identity() {
    static const Xf one = make_xf(Linear{}, 0.0, 0.0);
    return one;
}

Rings transformed(const Rings& r, const Xf& t) {
    Rings out;
    out.x.resize(r.x.size());
    out.y.resize(r.y.size());
    for (std::size_t v = 0; v < r.x.size(); ++v) apply(t, r.x[v], r.y[v], out.x[v], out.y[v]);
    out.off = r.off;
    out.box.resize(r.count());
    for (std::size_t k = 0; k < r.count(); ++k) {
        const auto v0 = static_cast<std::size_t>(r.off[k]), v1 = static_cast<std::size_t>(r.off[k + 1]);
        if (t.mirrors()) {
            // a mirror turns a clockwise ring counter-clockwise: reversed, it stays an outer
            std::reverse(out.x.begin() + static_cast<std::ptrdiff_t>(v0), out.x.begin() + static_cast<std::ptrdiff_t>(v1));
            std::reverse(out.y.begin() + static_cast<std::ptrdiff_t>(v0), out.y.begin() + static_cast<std::ptrdiff_t>(v1));
        }
        Box b;
        for (std::size_t v = v0; v < v1; ++v) {
            b.x0 = std::min(b.x0, out.x[v]);
            b.y0 = std::min(b.y0, out.y[v]);
            b.x1 = std::max(b.x1, out.x[v]);
            b.y1 = std::max(b.y1, out.y[v]);
        }
        out.box[k] = b;
        out.all.x0 = std::min(out.all.x0, b.x0);
        out.all.y0 = std::min(out.all.y0, b.y0);
        out.all.x1 = std::max(out.all.x1, b.x1);
        out.all.y1 = std::max(out.all.y1, b.y1);
    }
    return out;
}

// The merge of a clockwise ring stream, as one keyholed clockwise ring per polygon.
Rings merged(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes, std::uint32_t layer_key) {
    Rings out;
    if (sizes.empty()) return out;
    bridge::RingSpans<int64_t> spans;
    spans.x = x.data();
    spans.y = y.data();
    spans.sizes = sizes.data();
    spans.ring_count = sizes.size();
    spans.vertex_count = x.size();
    spans.clockwise = true;
    api::PolygonSet set(bridge::exact_merge_spans(spans, layer_key));
    bridge::RingStream rs;
    bridge::rings_from_polygon_set(set, rs);
    std::size_t v = 0;
    for (const i64 n : rs.sizes) {
        out.add(rs.x.data() + v, rs.y.data() + v, n);
        v += static_cast<std::size_t>(n);
    }
    return out;
}

void append(const Rings& r, std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes) {
    x.insert(x.end(), r.x.begin(), r.x.end());
    y.insert(y.end(), r.y.begin(), r.y.end());
    for (std::size_t k = 0; k < r.count(); ++k) sizes.push_back(r.off[k + 1] - r.off[k]);
}

// ---- indices ------------------------------------------------------------------------------------------------

// BOXES IN A GRID, for the pass's searches: which boxes touch a query box (closed). The grid is the one
// bridge/exact.cpp's cluster_boxes uses (since 1f138012): cells about square on the layout, n / 2 of them, at most
// 2048 x 2048, so a long thin extent is cut along its length rather than into slivers that hold every box. A box
// spanning more than kWideCells cells is kept in a list every query reads, not stamped. Memory: 32 B per box, 4 B
// per stamp, 8 B per cell. A query reads the cells its box covers and the wide list; it answers each index once.
// Not hier::BoxGrid (index.hpp): that grid sizes its cells by the longer extent at most 512 to a side, the rule
// that cut a long thin extent into slivers holding every box -- what 1f138012 replaced in cluster_boxes.
class PassGrid {
public:
    template <class BoxAt>
    PassGrid(std::size_t n, const BoxAt& box_at) : boxes_(n), mark_(n, 0) {
        for (std::size_t k = 0; k < n; ++k) {
            boxes_[k] = box_at(k);
            bounds_.add(boxes_[k]);
        }
        if (bounds_.empty()) return;
        const double cells = std::clamp(static_cast<double>(n) / 2.0, 1.0, 2048.0 * 2048.0);
        const double fx = static_cast<double>(bounds_.x1 - bounds_.x0) + 1.0;
        const double fy = static_cast<double>(bounds_.y1 - bounds_.y0) + 1.0;
        const double edge = std::sqrt(fx * fy / cells);
        gx_ = static_cast<i64>(std::clamp(std::ceil(fx / edge), 1.0, cells));
        gy_ = static_cast<i64>(std::clamp(std::floor(cells / static_cast<double>(gx_)), 1.0,
                                          std::max(1.0, std::ceil(fy / edge))));
        cw_ = (bounds_.x1 - bounds_.x0) / gx_ + 1;
        ch_ = (bounds_.y1 - bounds_.y0) / gy_ + 1;
        start_.assign(static_cast<std::size_t>(gx_ * gy_) + 1, 0);
        for (std::size_t k = 0; k < n; ++k) {
            i64 i0, i1, j0, j1;
            if (!span(boxes_[k], i0, i1, j0, j1)) continue;
            if ((i1 - i0 + 1) * (j1 - j0 + 1) > kWideCells) {
                wide_.push_back(static_cast<std::uint32_t>(k));
                continue;
            }
            for (i64 j = j0; j <= j1; ++j)
                for (i64 i = i0; i <= i1; ++i) ++start_[static_cast<std::size_t>(j * gx_ + i) + 1];
        }
        for (std::size_t c = 1; c < start_.size(); ++c) start_[c] += start_[c - 1];
        ids_.resize(start_.back());
        std::vector<std::size_t> at(start_.begin(), start_.end() - 1);
        for (std::size_t k = 0; k < n; ++k) {
            i64 i0, i1, j0, j1;
            if (!span(boxes_[k], i0, i1, j0, j1) || (i1 - i0 + 1) * (j1 - j0 + 1) > kWideCells) continue;
            for (i64 j = j0; j <= j1; ++j)
                for (i64 i = i0; i <= i1; ++i) ids_[at[static_cast<std::size_t>(j * gx_ + i)]++] =
                    static_cast<std::uint32_t>(k);
        }
    }

    // The indices of the boxes touching `b`, each once, into `out` (cleared); ascending when `sorted`.
    void query(const Box& b, std::vector<std::uint32_t>& out, bool sorted = true) const {
        out.clear();
        if (b.empty() || bounds_.empty()) return;
        if (++epoch_ == 0) {  // wrapped: every mark is stale
            std::fill(mark_.begin(), mark_.end(), 0);
            epoch_ = 1;
        }
        const auto take = [&](std::uint32_t k) {
            if (mark_[k] == epoch_) return;
            mark_[k] = epoch_;
            if (boxes_[k].touches(b)) out.push_back(k);
        };
        for (const std::uint32_t k : wide_) take(k);
        i64 i0, i1, j0, j1;
        if (span(b, i0, i1, j0, j1)) {
            for (i64 j = j0; j <= j1; ++j)
                for (i64 i = i0; i <= i1; ++i) {
                    const auto c = static_cast<std::size_t>(j * gx_ + i);
                    for (std::size_t s = start_[c]; s < start_[c + 1]; ++s) take(ids_[s]);
                }
        }
        if (sorted) std::sort(out.begin(), out.end());
    }

    const Box& box(std::size_t k) const { return boxes_[k]; }

private:
    static constexpr i64 kWideCells = 1024;  // as cluster_boxes' kBig

    // The cells a box covers, clipped to the grid; false when it lies outside the grid's bounds.
    bool span(const Box& b, i64& i0, i64& i1, i64& j0, i64& j1) const {
        if (b.empty() || !b.touches(bounds_)) return false;
        const auto at = [](i64 v, i64 origin, i64 size, i64 count) {
            return std::clamp<i64>(v < origin ? 0 : (v - origin) / size, 0, count - 1);
        };
        i0 = at(b.x0, bounds_.x0, cw_, gx_);
        i1 = at(b.x1, bounds_.x0, cw_, gx_);
        j0 = at(b.y0, bounds_.y0, ch_, gy_);
        j1 = at(b.y1, bounds_.y0, ch_, gy_);
        return true;
    }

    std::vector<Box> boxes_;
    Box bounds_;
    i64 gx_ = 1, gy_ = 1, cw_ = 1, ch_ = 1;
    std::vector<std::size_t> start_;
    std::vector<std::uint32_t> ids_, wide_;
    mutable std::vector<std::uint32_t> mark_;
    mutable std::uint32_t epoch_ = 0;
};

int orientation(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy);
bool on_segment(i64 ax, i64 ay, i64 bx, i64 by, i64 px, i64 py);

// THE EDGES OF ONE RING IN A GRID (their boxes), for locating many points against it: holder() reads every vertex
// of a raw ring against its merged polygon, and a linear scan of a polygon of V edges made that V^2 for a raw ring
// lying on its boundary (a photonic plate's slots, a waveguide merged with itself). A point is located against the
// edges whose boxes touch the ray from it to the ring's right side: every edge that holds the point and every edge
// the parity test counts (it crosses the point's row to its right) is among them, and only those count -- the same
// answer as the scan.
class RingEdges {
public:
    explicit RingEdges(const Rings& r, std::size_t k)
        : r_(r), v0_(static_cast<std::size_t>(r.off[k])), v1_(static_cast<std::size_t>(r.off[k + 1])),
          right_(r.box[k].x1),
          grid_(v1_ - v0_, [&](std::size_t e) {
              const std::size_t v = v0_ + e, w = v + 1 < v1_ ? v + 1 : v0_;
              return Box{std::min(r.x[v], r.x[w]), std::min(r.y[v], r.y[w]), std::max(r.x[v], r.x[w]),
                         std::max(r.y[v], r.y[w])};
          }) {}

    // 2 inside, 1 on the boundary, 0 outside (locate's answer).
    int locate(i64 px, i64 py, BentMergeStats& stats) const {
        grid_.query(Box{px, py, std::max(px, right_), py}, near_, false);
        stats.edge_visits += static_cast<i64>(near_.size());
        bool inside = false;
        for (const std::uint32_t e : near_) {
            const std::size_t v = v0_ + e, w = v + 1 < v1_ ? v + 1 : v0_;
            if (orientation(r_.x[v], r_.y[v], r_.x[w], r_.y[w], px, py) == 0 &&
                on_segment(r_.x[v], r_.y[v], r_.x[w], r_.y[w], px, py))
                return 1;
        }
        for (const std::uint32_t e : near_) {
            const std::size_t v = v0_ + e, w = v + 1 < v1_ ? v + 1 : v0_;
            if ((r_.y[v] > py) == (r_.y[w] > py)) continue;
            const __int128 lhs = static_cast<__int128>(px - r_.x[v]) * (r_.y[w] - r_.y[v]);
            const __int128 rhs = static_cast<__int128>(r_.x[w] - r_.x[v]) * (py - r_.y[v]);
            if (r_.y[w] > r_.y[v] ? lhs < rhs : lhs > rhs) inside = !inside;
        }
        return inside ? 2 : 0;
    }

private:
    const Rings& r_;
    std::size_t v0_, v1_;
    i64 right_;
    PassGrid grid_;
    mutable std::vector<std::uint32_t> near_;
};

// ---- contact ------------------------------------------------------------------------------------------------

// Up to this many edge pairs polygons_meet tests every pair (by box first); past it, a sweep.
constexpr std::size_t kEdgePairsDirect = 4096;
// From this many edges a ring holder() locates points against is indexed (RingEdges); below, scanned.
constexpr std::size_t kIndexedRingEdges = 64;
// From this many raw shapes a member's are indexed for members_meet (Member::shapes_touching); below, scanned.
constexpr std::size_t kIndexedShapes = 64;

int orientation(i64 ax, i64 ay, i64 bx, i64 by, i64 cx, i64 cy) {
    const __int128 v = static_cast<__int128>(bx - ax) * (cy - ay) - static_cast<__int128>(by - ay) * (cx - ax);
    return v > 0 ? 1 : (v < 0 ? -1 : 0);
}

bool on_segment(i64 ax, i64 ay, i64 bx, i64 by, i64 px, i64 py) {
    return std::min(ax, bx) <= px && px <= std::max(ax, bx) && std::min(ay, by) <= py && py <= std::max(ay, by);
}

// Whether the closed segments a0-a1 and b0-b1 share a point.
bool segments_meet(i64 ax0, i64 ay0, i64 ax1, i64 ay1, i64 bx0, i64 by0, i64 bx1, i64 by1) {
    const int o1 = orientation(ax0, ay0, ax1, ay1, bx0, by0);
    const int o2 = orientation(ax0, ay0, ax1, ay1, bx1, by1);
    const int o3 = orientation(bx0, by0, bx1, by1, ax0, ay0);
    const int o4 = orientation(bx0, by0, bx1, by1, ax1, ay1);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && on_segment(ax0, ay0, ax1, ay1, bx0, by0)) return true;
    if (o2 == 0 && on_segment(ax0, ay0, ax1, ay1, bx1, by1)) return true;
    if (o3 == 0 && on_segment(bx0, by0, bx1, by1, ax0, ay0)) return true;
    if (o4 == 0 && on_segment(bx0, by0, bx1, by1, ax1, ay1)) return true;
    return false;
}

// Whether (px, py), on no edge of ring k, lies inside it (even-odd: a keyhole's two cut edges cancel).
bool holds(const Rings& r, std::size_t k, i64 px, i64 py) {
    bool inside = false;
    const auto v0 = static_cast<std::size_t>(r.off[k]), v1 = static_cast<std::size_t>(r.off[k + 1]);
    for (std::size_t v = v0; v < v1; ++v) {
        const std::size_t w = v + 1 < v1 ? v + 1 : v0;
        if ((r.y[v] > py) == (r.y[w] > py)) continue;
        const __int128 lhs = static_cast<__int128>(px - r.x[v]) * (r.y[w] - r.y[v]);
        const __int128 rhs = static_cast<__int128>(r.x[w] - r.x[v]) * (py - r.y[v]);
        if (r.y[w] > r.y[v] ? lhs < rhs : lhs > rhs) inside = !inside;
    }
    return inside;
}

// Whether polygon i of `a` and polygon j of `b` share a point: boundaries meeting (closed segments), or one inside
// the other (then a vertex of it lies inside the other).
//
// The edges are taken where their boxes touch the overlap of the two polygons' boxes, and only edge pairs whose boxes
// touch are given the segment test: by a double loop for a few, by a sweep along x otherwise (each ring's edges
// sorted by their left side; an edge is tested against the other ring's edges still open there). The double loop
// over all edge pairs was quadratic in the ring sizes -- 2e9 pairs for two polygons of 46,000 vertices.
bool polygons_meet(const Rings& a, std::size_t i, const Rings& b, std::size_t j, BentMergeStats& stats) {
    if (!a.box[i].touches(b.box[j])) return false;
    const Box clip = a.box[i].clipped(b.box[j]);
    const auto a0 = static_cast<std::size_t>(a.off[i]), a1 = static_cast<std::size_t>(a.off[i + 1]);
    const auto b0 = static_cast<std::size_t>(b.off[j]), b1 = static_cast<std::size_t>(b.off[j + 1]);
    struct Edge {
        Box box;
        std::size_t v;
    };
    const auto near = [&](const Rings& r, std::size_t r0, std::size_t r1) {
        std::vector<Edge> edges;
        for (std::size_t v = r0; v < r1; ++v) {
            const std::size_t w = v + 1 < r1 ? v + 1 : r0;
            const Box e{std::min(r.x[v], r.x[w]), std::min(r.y[v], r.y[w]), std::max(r.x[v], r.x[w]),
                        std::max(r.y[v], r.y[w])};
            if (e.touches(clip)) edges.push_back({e, v});
        }
        return edges;
    };
    const std::vector<Edge> ea = near(a, a0, a1), eb = near(b, b0, b1);
    const auto meet = [&](const Edge& f, const Edge& g) {
        ++stats.edge_pairs;
        const std::size_t v = f.v, w = v + 1 < a1 ? v + 1 : a0;
        const std::size_t p = g.v, q = p + 1 < b1 ? p + 1 : b0;
        return segments_meet(a.x[v], a.y[v], a.x[w], a.y[w], b.x[p], b.y[p], b.x[q], b.y[q]);
    };
    if (ea.size() * eb.size() <= kEdgePairsDirect) {
        for (const Edge& f : ea)
            for (const Edge& g : eb)
                if (f.box.touches(g.box) && meet(f, g)) return true;
    } else {
        std::vector<std::pair<i64, std::size_t>> events;  // (left side, index; ea's first, then eb's offset by ea's size)
        events.reserve(ea.size() + eb.size());
        for (std::size_t k = 0; k < ea.size(); ++k) events.emplace_back(ea[k].box.x0, k);
        for (std::size_t k = 0; k < eb.size(); ++k) events.emplace_back(eb[k].box.x0, ea.size() + k);
        std::sort(events.begin(), events.end());
        std::vector<std::size_t> open_a, open_b;
        for (const auto& [x0, id] : events) {
            const bool of_a = id < ea.size();
            const Edge& here = of_a ? ea[id] : eb[id - ea.size()];
            auto& others = of_a ? open_b : open_a;
            std::size_t kept = 0;
            for (const std::size_t o : others) {
                const Edge& there = of_a ? eb[o] : ea[o];
                if (there.box.x1 < x0) continue;  // closed behind the sweep line
                others[kept++] = o;
                if (here.box.touches(there.box) && (of_a ? meet(here, there) : meet(there, here))) return true;
            }
            others.resize(kept);
            (of_a ? open_a : open_b).push_back(of_a ? id : id - ea.size());
        }
    }
    return holds(b, j, a.x[a0], a.y[a0]) || holds(a, i, b.x[b0], b.y[b0]);
}

// Whether any polygon of `a` and any of `b` share a point.
bool sets_meet(const Rings& a, const Rings& b, BentMergeStats& stats) {
    if (a.count() == 0 || b.count() == 0 || !a.all.touches(b.all)) return false;
    for (std::size_t i = 0; i < a.count(); ++i) {
        if (!a.box[i].touches(b.all)) continue;
        for (std::size_t j = 0; j < b.count(); ++j)
            if (polygons_meet(a, i, b, j, stats)) return true;
    }
    return false;
}

// Whether the ring of n vertices is an axis-parallel rectangle once repeated and collinear vertices are dropped.
// O(n^2) at worst; raw rows are short.
bool is_rectangle(const i64* xs, const i64* ys, i64 n) {
    std::vector<std::pair<i64, i64>> v;
    v.reserve(static_cast<std::size_t>(n));
    for (i64 k = 0; k < n; ++k) {
        if (v.empty() || v.back() != std::pair<i64, i64>{xs[k], ys[k]}) v.emplace_back(xs[k], ys[k]);
    }
    while (v.size() > 1 && v.front() == v.back()) v.pop_back();
    bool dropped = true;
    while (dropped && v.size() > 4) {
        dropped = false;
        for (std::size_t k = 0; k < v.size(); ++k) {
            const auto& a = v[(k + v.size() - 1) % v.size()];
            const auto& b = v[k];
            const auto& c = v[(k + 1) % v.size()];
            if (orientation(a.first, a.second, b.first, b.second, c.first, c.second) == 0) {
                v.erase(v.begin() + static_cast<std::ptrdiff_t>(k));
                dropped = true;
                break;
            }
        }
    }
    if (v.size() != 4) return false;
    for (std::size_t k = 0; k < 4; ++k) {
        const auto& a = v[k];
        const auto& b = v[(k + 1) % 4];
        if (a.first != b.first && a.second != b.second) return false;
    }
    // four axis-parallel edges, no two consecutive ones collinear: a rectangle
    for (std::size_t k = 0; k < 4; ++k) {
        const auto& a = v[(k + 3) % 4];
        const auto& b = v[k];
        const auto& c = v[(k + 1) % 4];
        if (orientation(a.first, a.second, b.first, b.second, c.first, c.second) == 0) return false;
    }
    return true;
}

// Where (px, py) lies against ring k of `r`: 2 inside, 1 on its boundary, 0 outside.
int locate(const Rings& r, std::size_t k, i64 px, i64 py, BentMergeStats& stats) {
    const auto v0 = static_cast<std::size_t>(r.off[k]), v1 = static_cast<std::size_t>(r.off[k + 1]);
    stats.edge_visits += static_cast<i64>(v1 - v0);  // the boundary scan's bound, and the parity test's
    for (std::size_t v = v0; v < v1; ++v) {
        const std::size_t w = v + 1 < v1 ? v + 1 : v0;
        if (orientation(r.x[v], r.y[v], r.x[w], r.y[w], px, py) == 0 &&
            on_segment(r.x[v], r.y[v], r.x[w], r.y[w], px, py))
            return 1;
    }
    return holds(r, k, px, py) ? 2 : 0;
}

// The merged polygon (one ring each in `polys`) a raw ring lies in: one of its vertices strictly inside it, or every
// vertex on its boundary; failing both (a ring the merge split), the first whose box holds it and which it meets.
// -1 for a ring no polygon holds (a ring without area).
//
// The polygons are read through their index (Holders): the ones whose boxes hold the raw ring's, in ascending order
// as the scan met them, a large ring's points located through its edge grid. A scan of every polygon, and of every
// edge for each vertex, was quadratic in the cell's polygons and in a ring's size.
struct Holders {
    explicit Holders(const std::vector<Rings>& p)
        : polys(p), boxes(p.size(), [&](std::size_t k) { return p[k].all; }), edges(p.size()) {}

    int locate_in(std::size_t k, i64 px, i64 py, BentMergeStats& stats) const {
        const Rings& r = polys[k];
        if (r.x.size() < kIndexedRingEdges) return locate(r, 0, px, py, stats);
        if (!edges[k]) edges[k] = std::make_unique<RingEdges>(r, 0);
        return edges[k]->locate(px, py, stats);
    }

    const std::vector<Rings>& polys;
    PassGrid boxes;
    mutable std::vector<std::unique_ptr<RingEdges>> edges;
    mutable std::vector<std::uint32_t> found;
};

i64 holder(const Holders& h, const Rings& raw, BentMergeStats& stats) {
    const std::vector<Rings>& polys = h.polys;
    h.boxes.query(raw.all, h.found);
    for (const std::uint32_t k : h.found) {
        if (!polys[k].all.contains(raw.all)) continue;
        bool every_on = true;
        for (std::size_t v = 0; v < raw.x.size(); ++v) {
            const int at = h.locate_in(k, raw.x[v], raw.y[v], stats);
            if (at == 2) return static_cast<i64>(k);
            if (at == 0) {
                every_on = false;
                break;
            }
        }
        if (every_on) return static_cast<i64>(k);
    }
    for (const std::uint32_t k : h.found) {
        if (polys[k].all.contains(raw.all) && polygons_meet(polys[k], 0, raw, 0, stats)) return static_cast<i64>(k);
    }
    return -1;
}

i64 find_root(std::vector<i64>& parent, i64 a) {
    while (parent[static_cast<std::size_t>(a)] != a) {
        parent[static_cast<std::size_t>(a)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
        a = parent[static_cast<std::size_t>(a)];
    }
    return a;
}

// ---- items --------------------------------------------------------------------------------------------------

// One own polygon of some cell, placed into an item's cell by the composed transform from that cell's frame.
struct Part {
    i64 cell = -1;
    i64 own = -1;
    Xf chain;
};

// Geometry is what a merge reads: rounded level by level. Parts are what contact reads: the own polygons the item
// gathers, each from its own cell with the composed transform (one rounding) -- the reading the randomized twins
// against the reference require (a passed image or a formed group met at a higher level).
struct Item {
    Rings geom;          // in its cell's frame
    std::vector<Part> parts;
    i64 src_cell = -1;   // a passed image: the child item it places
    i64 src_item = -1;
    bool lifted = false;
};

// One raw row of a cell, as read (not merged): contact is decided shape by shape.
struct RawShape {
    Rings ring;              // one ring, in its cell's frame
    bool rectangle = false;  // an axis-parallel rectangle once repeated and collinear vertices are dropped
};

// A raw shape a member reads for contact: which shape, which of the member's transforms places it into this cell,
// and its box placed into this cell as a box.
struct PlacedShape {
    const RawShape* raw = nullptr;
    std::size_t xf = 0;  // index into Member::to_cell
    Box box;
};

// One member of a cell's grouping: an own polygon, or a child item placed by one placement.
struct Member {
    i64 own = -1;         // the own polygon, or -1
    i64 placement = -1;   // the placement row, or -1
    i64 child_item = -1;  // the child's item
    Rings placed;         // the member in this cell's frame
    std::vector<Xf> to_cell;          // per part: its cell's frame -> this cell (identity for an own polygon)
    std::vector<PlacedShape> shapes;  // the raw shapes of every part
    Box shapes_box;                   // the shapes' placed boxes, boxed
    mutable std::unique_ptr<PassGrid> shape_grid;  // the shapes' placed boxes, indexed when first searched

    // The shapes whose placed boxes touch `b`, ascending, into `out`: through the grid for a member of many shapes.
    void shapes_touching(const Box& b, std::vector<std::uint32_t>& out) const {
        out.clear();
        if (!shapes_box.touches(b)) return;
        if (shapes.size() < kIndexedShapes) {
            for (std::size_t k = 0; k < shapes.size(); ++k)
                if (shapes[k].box.touches(b)) out.push_back(static_cast<std::uint32_t>(k));
            return;
        }
        if (!shape_grid)
            shape_grid = std::make_unique<PassGrid>(shapes.size(), [&](std::size_t k) { return shapes[k].box; });
        shape_grid->query(b, out);
    }
};

void lift(std::vector<std::vector<Item>>& items, i64 cell, i64 item, BentMergeStats& stats) {
    while (cell >= 0) {
        Item& it = items[static_cast<std::size_t>(cell)][static_cast<std::size_t>(item)];
        if (it.lifted) return;
        it.lifted = true;
        ++stats.lifted;
        const i64 next_cell = it.src_cell, next_item = it.src_item;
        cell = next_cell;
        item = next_item;
    }
}

// The cells, every child before its parents. Throws on a cycle.
std::vector<i64> bottom_up(const BentPlacements& p, i64 cell_count) {
    std::vector<std::vector<i64>> children(static_cast<std::size_t>(cell_count));
    for (i64 k = 0; k < p.count; ++k) {
        if (p.parent[k] < 0 || p.parent[k] >= cell_count || p.child[k] < 0 || p.child[k] >= cell_count)
            throw std::invalid_argument("bent merge: a placement names a cell out of range");
        children[static_cast<std::size_t>(p.parent[k])].push_back(p.child[k]);
    }
    std::vector<std::uint8_t> state(static_cast<std::size_t>(cell_count), 0);  // 0 new, 1 open, 2 done
    std::vector<i64> order;
    order.reserve(static_cast<std::size_t>(cell_count));
    std::vector<std::pair<i64, std::size_t>> stack;
    for (i64 root = 0; root < cell_count; ++root) {
        if (state[static_cast<std::size_t>(root)]) continue;
        stack.emplace_back(root, 0);
        state[static_cast<std::size_t>(root)] = 1;
        while (!stack.empty()) {
            auto& [cell, next] = stack.back();
            const auto& kids = children[static_cast<std::size_t>(cell)];
            if (next < kids.size()) {
                const i64 child = kids[next++];
                if (state[static_cast<std::size_t>(child)] == 1)
                    throw std::invalid_argument("bent merge: the placements form a cycle");
                if (state[static_cast<std::size_t>(child)] == 0) {
                    state[static_cast<std::size_t>(child)] = 1;
                    stack.emplace_back(child, 0);
                }
                continue;
            }
            state[static_cast<std::size_t>(cell)] = 2;
            order.push_back(cell);
            stack.pop_back();
        }
    }
    return order;
}

// The box of `b` placed by `t` as a box: its four corners placed (each rounded once), boxed.
Box placed_box(const Box& b, const Xf& t) {
    Box out;
    const i64 xs[2] = {b.x0, b.x1}, ys[2] = {b.y0, b.y1};
    for (const i64 x : xs) {
        for (const i64 y : ys) {
            i64 qx = 0, qy = 0;
            apply(t, x, y, qx, qy);
            out.add(Box{qx, qy, qx, qy});
        }
    }
    return out;
}

// Whether raw shape `r` (its own frame, placed into the cell by `to_cell_r`) of the FIRST member and raw shape `s`
// (placed by `to_cell_s`) of the second are in contact. Three tests, in this order:
//   1. their boxes, each placed into the cell as a box, touch;
//   2. s's box touches the box of r taken into s's frame (rounded there);
//   3. r meets s taken into r's frame (rounded there) -- or, with `rectangle_clause` and both axis-parallel
//      rectangles, r taken into s's frame meets s.
// The randomized twins against the reference fix every clause: without 1 or 2 a single-point contact made by the
// rounding of one frame is counted where the reference does not count it; 3's second frame is read only for an own
// polygon against an image (rectangle pairs), never for two images.
bool shapes_meet(const RawShape& r, const Xf& to_cell_r, const Box& r_box_in_cell, const RawShape& s,
                 const Xf& to_cell_s, const Box& s_box_in_cell, bool rectangle_clause, BentMergeStats& stats) {
    if (!r_box_in_cell.touches(s_box_in_cell)) return false;
    const Xf s_to_r = relative(to_cell_r, to_cell_s);
    const Xf r_to_s = inverse(s_to_r);
    const Rings r_in_s = transformed(r.ring, r_to_s);
    if (!s.ring.all.touches(r_in_s.all)) return false;
    if (sets_meet(r.ring, transformed(s.ring, s_to_r), stats)) return true;
    return rectangle_clause && r.rectangle && s.rectangle && sets_meet(r_in_s, s.ring, stats);
}

// Whether any raw shape of `first` meets any raw shape of `second` (shapes_meet), the candidates found by a sweep
// over their boxes placed into the cell: only pairs whose boxes touch are tested. Only the shapes whose boxes touch
// the OTHER member's shapes' box enter the sweep (Member::shapes_touching: a grid for a member of many shapes): no
// other shape can touch a shape of the other member. Each pair used to sort both members' whole lists, so a member
// of a hundred thousand shapes paid for them against every neighbour. O((n' + m') log(n' + m') + touching pairs) for
// the n' and m' shapes near the other member.
bool members_meet(const Member& first, const Member& second, bool rectangle_clause, BentMergeStats& stats) {
    struct Event {
        i64 x0;
        bool of_first;
        std::size_t k;
    };
    std::vector<std::uint32_t> near_first, near_second;
    first.shapes_touching(second.shapes_box, near_first);
    second.shapes_touching(first.shapes_box, near_second);
    if (near_first.empty() || near_second.empty()) return false;
    std::vector<Event> events;
    events.reserve(near_first.size() + near_second.size());
    for (const std::uint32_t k : near_first) events.push_back({first.shapes[k].box.x0, true, k});
    for (const std::uint32_t k : near_second) events.push_back({second.shapes[k].box.x0, false, k});
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) { return a.x0 < b.x0; });
    std::vector<std::size_t> open_first, open_second;  // shapes whose box may still reach the sweep line
    const auto test = [&](const PlacedShape& f, const PlacedShape& g) {
        ++stats.shape_pairs;
        return shapes_meet(*f.raw, first.to_cell[f.xf], f.box, *g.raw, second.to_cell[g.xf], g.box,
                           rectangle_clause, stats);
    };
    for (const Event& e : events) {
        const Member& own_side = e.of_first ? first : second;
        const Member& other_side = e.of_first ? second : first;
        const PlacedShape& here = own_side.shapes[e.k];
        auto& others = e.of_first ? open_second : open_first;
        std::size_t kept = 0;
        for (const std::size_t j : others) {
            const PlacedShape& there = other_side.shapes[j];
            if (there.box.x1 < e.x0) continue;  // closed behind the sweep line
            others[kept++] = j;
            if (!here.box.touches(there.box)) continue;
            if (e.of_first ? test(here, there) : test(there, here)) return true;
        }
        others.resize(kept);
        (e.of_first ? open_first : open_second).push_back(e.k);
    }
    return false;
}

// Whether members a and b are in contact (bent_merge.hpp). Two own polygons: in this cell's frame. Two images of one
// placement: never (they met, or not, inside that child already). Otherwise shape by shape (members_meet): an own
// polygon is the first member against an image; of two images of different records the one read first; two members
// of ONE array (the same `instance`) are in contact when they meet with either as the first.
bool in_contact(const Member& a, const Member& b, const BentPlacements& p, BentMergeStats& stats) {
    if (a.own >= 0 && b.own >= 0) return sets_meet(a.placed, b.placed, stats);
    if (a.own >= 0) return members_meet(a, b, true, stats);
    if (b.own >= 0) return members_meet(b, a, true, stats);
    if (a.placement == b.placement) return false;
    if (p.instance != nullptr && p.instance[a.placement] == p.instance[b.placement])
        return members_meet(a, b, false, stats) || members_meet(b, a, false, stats);
    return a.placement < b.placement ? members_meet(a, b, false, stats) : members_meet(b, a, false, stats);
}

}  // namespace

void bent_merge(const BentRows& rows, const BentPlacements& p, i64 cell_count, std::uint32_t layer_key,
                bridge::RingStream& out, std::vector<i64>& out_cell, BentMergeStats& stats) {
    stats = BentMergeStats{};
    out.x.clear();
    out.y.clear();
    out.sizes.clear();
    out_cell.clear();
    // every cell's own rows merged in its frame
    std::vector<std::vector<i64>> ring_of(static_cast<std::size_t>(cell_count));
    std::vector<i64> start(static_cast<std::size_t>(rows.rings) + 1, 0);
    for (i64 r = 0; r < rows.rings; ++r) {
        if (rows.cell[r] < 0 || rows.cell[r] >= cell_count)
            throw std::invalid_argument("bent merge: a row names a cell out of range");
        start[static_cast<std::size_t>(r) + 1] = start[static_cast<std::size_t>(r)] + rows.sizes[r];
        ring_of[static_cast<std::size_t>(rows.cell[r])].push_back(r);
    }
    std::vector<std::vector<Rings>> own(static_cast<std::size_t>(cell_count));
    for (i64 c = 0; c < cell_count; ++c) {
        const auto& rs = ring_of[static_cast<std::size_t>(c)];
        if (rs.empty()) continue;
        std::vector<i64> x, y, sizes;
        for (const i64 r : rs) {
            const auto v0 = static_cast<std::size_t>(start[static_cast<std::size_t>(r)]);
            x.insert(x.end(), rows.x + v0, rows.x + v0 + static_cast<std::size_t>(rows.sizes[r]));
            y.insert(y.end(), rows.y + v0, rows.y + v0 + static_cast<std::size_t>(rows.sizes[r]));
            sizes.push_back(rows.sizes[r]);
        }
        const Rings m = merged(x, y, sizes, layer_key);
        auto& polys = own[static_cast<std::size_t>(c)];
        for (std::size_t k = 0; k < m.count(); ++k) {
            Rings one;
            one.add(m.x.data() + m.off[k], m.y.data() + m.off[k], m.off[k + 1] - m.off[k]);
            polys.push_back(std::move(one));
        }
    }
    // every merged own polygon's raw rows, as read: contact reads them
    std::vector<std::vector<std::vector<RawShape>>> own_raw(static_cast<std::size_t>(cell_count));
    for (i64 c = 0; c < cell_count; ++c) {
        const auto& polys = own[static_cast<std::size_t>(c)];
        auto& raws = own_raw[static_cast<std::size_t>(c)];
        raws.resize(polys.size());
        if (ring_of[static_cast<std::size_t>(c)].empty()) continue;
        const Holders held(polys);
        for (const i64 r : ring_of[static_cast<std::size_t>(c)]) {
            const i64* xs = rows.x + start[static_cast<std::size_t>(r)];
            const i64* ys = rows.y + start[static_cast<std::size_t>(r)];
            RawShape shape;
            shape.ring.add(xs, ys, rows.sizes[r]);
            shape.rectangle = is_rectangle(xs, ys, rows.sizes[r]);
            const i64 k = holder(held, shape.ring, stats);
            if (k >= 0) raws[static_cast<std::size_t>(k)].push_back(std::move(shape));
        }
    }
    // the placements' transforms and, per parent, its rows in their listed order
    const auto cell_order = bottom_up(p, cell_count);
    std::vector<Xf> xf(static_cast<std::size_t>(p.count));
    std::vector<std::vector<i64>> placed_in(static_cast<std::size_t>(cell_count));
    double widest = 1.0;
    for (i64 k = 0; k < p.count; ++k) {
        xf[static_cast<std::size_t>(k)] =
            make_xf(Linear{xform::remainder_360(p.angle[k]), p.magnification[k], p.mirror[k] != 0},
                    static_cast<double>(p.dx[k]), static_cast<double>(p.dy[k]));
        placed_in[static_cast<std::size_t>(p.parent[k])].push_back(k);
        widest = std::max(widest, p.magnification[k]);
    }
    // a contact one frame sees lies within this many dbu in the cell's frame (a rounding in the child frame, at
    // most the widest magnification, plus the ones here)
    const i64 margin = static_cast<i64>(std::ceil(widest)) + 2;
    std::vector<std::vector<Item>> items(static_cast<std::size_t>(cell_count));
    for (const i64 c : cell_order) {
        std::vector<Member> members;
        const auto& mine = own[static_cast<std::size_t>(c)];
        for (std::size_t k = 0; k < mine.size(); ++k) {
            Member m;
            m.own = static_cast<i64>(k);
            m.placed = mine[k];
            m.to_cell.push_back(identity());
            for (const RawShape& raw : own_raw[static_cast<std::size_t>(c)][k])
                m.shapes.push_back(PlacedShape{&raw, 0, raw.ring.all});
            for (const PlacedShape& s : m.shapes) m.shapes_box.add(s.box);
            members.push_back(std::move(m));
        }
        for (const i64 k : placed_in[static_cast<std::size_t>(c)]) {
            const auto& child_items = items[static_cast<std::size_t>(p.child[k])];
            const Xf& t = xf[static_cast<std::size_t>(k)];
            for (std::size_t j = 0; j < child_items.size(); ++j) {
                Member m;
                m.placement = k;
                m.child_item = static_cast<i64>(j);
                m.placed = transformed(child_items[j].geom, t);
                for (const Part& q : child_items[j].parts) {
                    m.to_cell.push_back(compose(t, q.chain));
                    for (const RawShape& raw :
                         own_raw[static_cast<std::size_t>(q.cell)][static_cast<std::size_t>(q.own)])
                        m.shapes.push_back(PlacedShape{&raw, m.to_cell.size() - 1,
                                                       placed_box(raw.ring.all, m.to_cell.back())});
                }
                for (const PlacedShape& s : m.shapes) m.shapes_box.add(s.box);
                members.push_back(std::move(m));
            }
        }
        if (members.empty()) continue;
        // candidate pairs: the members whose boxes, grown by the margin, touch -- found through a grid of the
        // members' boxes (PassGrid), and visited in the order a sweep by their left side visits them (rank), so the
        // same pairs are tested in the same order. The sweep itself read every member whose left side lay within
        // the margin of a member's right side, near in y or not: quadratic for wide members (a waveguide across the
        // cell) over many small ones.
        const std::size_t n = members.size();
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return members[a].placed.all.x0 < members[b].placed.all.x0;
        });
        std::vector<std::size_t> rank(n);
        for (std::size_t s = 0; s < n; ++s) rank[order[s]] = s;
        const PassGrid near(n, [&](std::size_t k) { return members[k].placed.all; });
        std::vector<std::uint32_t> found;
        std::vector<std::size_t> later;
        std::vector<i64> parent(n);
        std::iota(parent.begin(), parent.end(), i64{0});
        for (std::size_t s = 0; s < n; ++s) {
            near.query(members[order[s]].placed.all.grown(margin), found, false);
            later.clear();
            for (const std::uint32_t k : found)
                if (rank[k] > s) later.push_back(rank[k]);
            std::sort(later.begin(), later.end());
            stats.candidates += static_cast<i64>(later.size());
            for (const std::size_t t : later) {
                const std::size_t i = order[s], j = order[t];
                if (find_root(parent, static_cast<i64>(i)) == find_root(parent, static_cast<i64>(j))) continue;
                ++stats.pairs_tested;
                if (!in_contact(members[i], members[j], p, stats)) continue;
                ++stats.contacts;
                parent[static_cast<std::size_t>(find_root(parent, static_cast<i64>(i)))] =
                    find_root(parent, static_cast<i64>(j));
            }
        }
        // the groups, in the order of their first member
        std::vector<std::vector<std::size_t>> groups;
        std::vector<i64> group_of(n, -1);
        for (std::size_t i = 0; i < n; ++i) {
            const auto root = static_cast<std::size_t>(find_root(parent, static_cast<i64>(i)));
            if (group_of[root] < 0) {
                group_of[root] = static_cast<i64>(groups.size());
                groups.emplace_back();
            }
            groups[static_cast<std::size_t>(group_of[root])].push_back(i);
        }
        // a member's parts in this cell: an own polygon is its own part; an image's are its child item's, placed
        const auto add_parts = [&](const Member& m, std::vector<Part>& to) {
            if (m.own >= 0) {
                to.push_back(Part{c, m.own, identity()});
                return;
            }
            const Xf& t = xf[static_cast<std::size_t>(m.placement)];
            for (const Part& q : items[static_cast<std::size_t>(p.child[m.placement])]
                                      [static_cast<std::size_t>(m.child_item)].parts)
                to.push_back(Part{q.cell, q.own, compose(t, q.chain)});
        };
        // The items, in the order of their groups: first every item's parts, source and lifts, and the groups whose
        // polygons must be merged here listed (a formed group; a lone image whose placed polygons may now overlap);
        // then those merges, IN PARALLEL -- each reads only its own group's members and writes only its own item, so
        // the answer is the same at any thread count. Run one after another they were the pass's time on a layer of
        // large placed polygons: 268 of 276 s in one cell (a photonics top of 498 members, 18.7 M placed points).
        std::vector<Item> made(groups.size());
        std::vector<std::size_t> to_merge;
        for (std::size_t q = 0; q < groups.size(); ++q) {
            const auto& g = groups[q];
            Item& it = made[q];
            for (const std::size_t i : g) add_parts(members[i], it.parts);
            if (g.size() == 1 && members[g[0]].own < 0) {
                const Member& m = members[g[0]];
                // the placed polygons are merged again here: rounded into this cell, two of them may overlap
                if (m.placed.count() > 1) to_merge.push_back(q);
                it.src_cell = p.child[m.placement];
                it.src_item = m.child_item;
                ++stats.passed;
            } else {
                for (const std::size_t i : g)
                    if (members[i].own < 0) lift(items, p.child[members[i].placement], members[i].child_item, stats);
                to_merge.push_back(q);
                ++stats.formed;
            }
            ++stats.items;
        }
        // In group order: handing the largest out first ran the few largest at once, which slowed each other (a
        // photonics top: 141 s against 114 s on 12 threads).
        const auto jobs = static_cast<std::int64_t>(to_merge.size());
        std::vector<std::exception_ptr> failed(to_merge.size());
#pragma omp parallel for schedule(dynamic, 1) if (jobs > 1)
        for (std::int64_t k = 0; k < jobs; ++k) {
            try {
                const auto& g = groups[to_merge[static_cast<std::size_t>(k)]];
                std::vector<i64> x, y, sizes;
                for (const std::size_t i : g) append(members[i].placed, x, y, sizes);
                made[to_merge[static_cast<std::size_t>(k)]].geom = merged(x, y, sizes, layer_key);
            } catch (...) {
                failed[static_cast<std::size_t>(k)] = std::current_exception();
            }
        }
        for (const std::exception_ptr& e : failed)
            if (e) std::rethrow_exception(e);
        // a lone image of one polygon is its geometry as placed
        for (std::size_t q = 0; q < groups.size(); ++q) {
            const auto& g = groups[q];
            if (g.size() == 1 && members[g[0]].own < 0 && members[g[0]].placed.count() <= 1)
                made[q].geom = std::move(members[g[0]].placed);
        }
        items[static_cast<std::size_t>(c)] = std::move(made);
        ++stats.cells;
    }
    // the roots, cell by cell
    for (i64 c = 0; c < cell_count; ++c) {
        for (const Item& it : items[static_cast<std::size_t>(c)]) {
            if (it.lifted) continue;
            if (it.src_cell >= 0 &&
                !items[static_cast<std::size_t>(it.src_cell)][static_cast<std::size_t>(it.src_item)].lifted)
                continue;
            append(it.geom, out.x, out.y, out.sizes);
            out_cell.insert(out_cell.end(), it.geom.count(), c);
            ++stats.roots;
        }
    }
}

}  // namespace davinci::hier
