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

// THE REFERENCE'S CELL BOX, piece by piece -- what its DRC `extent` answers:
// the chosen top cell's bounding box over every layer, texts counted as their
// points, children through their placements. These are the rules the box is
// built from, each written the way the reference computes it, float for float,
// so the box agrees to the database unit:
//
//   * a path's box is its outline's box, built with SQUARE ends even for a
//     round path (the reference bounds a round end by its extensions);
//   * a box carried through a placement is the box of its carried corners --
//     two for a quarter turn, four for any other angle -- each corner rounded
//     half away from zero, the displacement added after the rounding;
//   * an array adds its lattice's extreme sites to the carried box.
//
// Everything here is O(points) arithmetic on four integers: nothing is
// stored, nothing is flattened.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace davinci::geometry::klayout {

// A closed box at 64 bits; empty when x0 > x1.
struct KBox {
    int64_t x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    [[nodiscard]] bool empty() const noexcept { return x0 > x1 || y0 > y1; }
    void add(int64_t x, int64_t y) noexcept {
        if (empty()) { x0 = x1 = x; y0 = y1 = y; return; }
        x0 = std::min(x0, x); y0 = std::min(y0, y);
        x1 = std::max(x1, x); y1 = std::max(y1, y);
    }
    void add(const KBox& b) noexcept {
        if (b.empty()) return;
        if (empty()) { *this = b; return; }
        x0 = std::min(x0, b.x0); y0 = std::min(y0, b.y0);
        x1 = std::max(x1, b.x1); y1 = std::max(y1, b.y1);
    }
};

// The reference's coordinate rounding: half away from zero, then truncate.
[[nodiscard]] inline int64_t rounded(double v) noexcept {
    return static_cast<int64_t>(v > 0 ? v + 0.5 : v - 0.5);
}

inline constexpr double kEpsilon = 1e-10;   // the reference's db::epsilon

namespace detail {

struct DV { double x, y; };
struct IP { int64_t x, y; };

[[nodiscard]] inline DV dpx(DV p, double d) noexcept {
    if (std::fabs(p.x) < kEpsilon || std::fabs(p.y) < kEpsilon) {
        const double r = static_cast<double>(rounded(d));
        return {p.x * r, p.y * r};
    }
    if (std::fabs(std::fabs(p.x) - std::fabs(p.y)) < kEpsilon) {
        const double r = M_SQRT2 * static_cast<double>(rounded(d * M_SQRT1_2));
        return {p.x * r, p.y * r};
    }
    return {p.x * d, p.y * d};
}

[[nodiscard]] inline IP shifted(IP p, DV v) noexcept {
    return {p.x + rounded(v.x), p.y + rounded(v.y)};
}

[[nodiscard]] inline double vprod(DV a, DV b) noexcept { return a.x * b.y - a.y * b.x; }
[[nodiscard]] inline double sprod(DV a, DV b) noexcept { return a.x * b.x + a.y * b.y; }
[[nodiscard]] inline double length(DV a) noexcept { return std::sqrt(a.x * a.x + a.y * a.y); }
[[nodiscard]] inline double distance(IP a, IP b) noexcept {
    const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
    const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
    return std::sqrt(dx * dx + dy * dy);
}

// The reference's integer edge test: p within half a unit of the line through
// a-b and between its ends (both scalar products non-negative).
[[nodiscard]] inline bool edge_contains(IP a, IP b, IP p) noexcept {
    if (a.x == b.x && a.y == b.y) return a.x == p.x && a.y == p.y;
    // an axis-parallel edge: the distance is |p's offset across it|, an
    // integer (under half a unit only when zero) -- no float needed
    if (a.y == b.y) return p.y == a.y && p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x);
    if (a.x == b.x) return p.x == a.x && p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
    const __int128 axb = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                         static_cast<__int128>(b.y - a.y) * (p.x - a.x);
    const double len = distance(a, b);
    const double d = std::fabs(static_cast<double>(axb)) / len;
    if (static_cast<uint64_t>(d + 0.5) >= 1u) return false;
    const __int128 s1 = static_cast<__int128>(p.x - a.x) * (b.x - a.x) +
                        static_cast<__int128>(p.y - a.y) * (b.y - a.y);
    const __int128 s2 = static_cast<__int128>(p.x - b.x) * (a.x - b.x) +
                        static_cast<__int128>(p.y - b.y) * (a.y - b.y);
    return s1 >= 0 && s2 >= 0;
}

// The reference's point list after dropping repeated points and the inner
// points of collinear runs.
inline void real_points(const IP* pts, std::size_t n, std::vector<IP>& out) {
    out.clear();
    out.reserve(n);
    std::size_t p = 0;
    while (p < n) {
        out.push_back(pts[p]);
        ++p;
        while (p < n && pts[p].x == out.back().x && pts[p].y == out.back().y) ++p;
        if (p < n) {
            std::size_t pn = p;
            while (++p < n) {
                while (p < n && pts[p].x == pts[pn].x && pts[p].y == pts[pn].y) ++p;
                if (p == n || !edge_contains(out.back(), pts[p], pts[pn])) break;
                pn = p;
            }
            --p;
        }
    }
}

// One side of the outline, as the reference's create_shifted_points draws it
// with its bounding-box resolution (square ends: the round-end arcs only start
// above two segments, and the box asks for two).
template <typename It>
void shifted_side(int64_t start, int64_t end, int64_t width, bool forward,
                  It from, It to, KBox& box) {
    if (from == to) return;
    const double disp = static_cast<double>(width) * 0.5;
    It p = from;
    It pp = p;
    ++pp;
    if (pp == to) {
        const DV ed {forward ? 1.0 : -1.0, 0.0};
        const DV nd {-ed.y, ed.x};
        const IP a = shifted(*p, {ed.x * static_cast<double>(-start) + nd.x * disp,
                                  ed.y * static_cast<double>(-start) + nd.y * disp});
        const IP b = shifted(*p, {ed.x * static_cast<double>(end) + nd.x * disp,
                                  ed.y * static_cast<double>(end) + nd.y * disp});
        box.add(a.x, a.y);
        box.add(b.x, b.y);
    }
    bool first = true;
    while (pp != to) {
        It ppp = pp;
        ++ppp;
        DV ed {static_cast<double>(pp->x - p->x), static_cast<double>(pp->y - p->y)};
        const double inv = 1.0 / length(ed);
        ed.x *= inv;
        ed.y *= inv;
        DV nd = dpx({-ed.y, ed.x}, disp);
        if (first) {
            first = false;
            const DV e = dpx(ed, static_cast<double>(-start));
            const IP q = shifted(*p, {e.x + nd.x, e.y + nd.y});
            box.add(q.x, q.y);
        }
        if (ppp == to) {
            const DV e = dpx(ed, static_cast<double>(end));
            const IP q = shifted(*pp, {e.x + nd.x, e.y + nd.y});
            box.add(q.x, q.y);
        } else {
            DV eed {static_cast<double>(ppp->x - pp->x), static_cast<double>(ppp->y - pp->y)};
            const double inv2 = 1.0 / length(eed);
            eed.x *= inv2;
            eed.y *= inv2;
            const DV nnd = dpx({-eed.y, eed.x}, disp);
            const double l1max = length(nd);
            const double l2max = length(nnd);
            const double l1min = -distance(*p, *pp) - length(nd);
            const double l2min = -distance(*ppp, *pp) - length(nnd);
            const double dv = vprod(ed, eed);
            if (std::fabs(dv) > kEpsilon) {
                const double l1 = vprod({nnd.x - nd.x, nnd.y - nd.y}, eed) / dv;
                const double l2 = vprod({nd.x - nnd.x, nd.y - nnd.y}, ed) / dv;
                if (l1 < l1min - kEpsilon || l2 < l2min - kEpsilon) {
                    const IP a = shifted(*pp, nd);
                    const IP c = shifted(*pp, nnd);
                    box.add(a.x, a.y);
                    box.add(pp->x, pp->y);
                    box.add(c.x, c.y);
                } else if (l1 < l1max + kEpsilon && l2 < l2max + kEpsilon) {
                    const IP a = shifted(*pp, {nd.x + ed.x * l1, nd.y + ed.y * l1});
                    box.add(a.x, a.y);
                } else {
                    const double m1 = std::min(l1max, l1), m2 = std::min(l2max, l2);
                    const IP a = shifted(*pp, {nd.x + ed.x * m1, nd.y + ed.y * m1});
                    const IP c = shifted(*pp, {nnd.x - eed.x * m2, nnd.y - eed.y * m2});
                    box.add(a.x, a.y);
                    box.add(c.x, c.y);
                }
                p = pp;
            } else if (sprod(ed, eed) < -kEpsilon) {
                const DV e1 = dpx(ed, disp);
                const DV e2 = dpx(eed, disp);
                const IP a = shifted(*pp, {nd.x + e1.x, nd.y + e1.y});
                const IP c = shifted(*pp, {nnd.x - e2.x, nnd.y - e2.y});
                box.add(a.x, a.y);
                box.add(c.x, c.y);
                p = pp;
            }
        }
        pp = ppp;
    }
}

// THE SAME BOX FOR A MANHATTAN CENTRE LINE, in integers, in ONE pass over the
// points as written (the common path: no copy, no allocation). Every segment
// along an axis, so the reference's float steps land on the integers this
// takes directly: half the width rounded half away from zero (its dpx on an
// axis); the real points are the written ones less repeats and less the middle
// point of a same-direction run (its collinear test, exact on an axis); a
// turn's two emitted corners at the vertex plus/minus the half width on both
// axes; a reversal's two at the vertex plus the half width along the incoming
// direction; the caps pulled back / pushed on by the extensions. False -- the
// float walk then runs -- when a segment is off the axes or fewer than two
// real points remain.
template <typename Points>
[[nodiscard]] inline bool manhattan_box(const Points& points, int64_t width, int64_t start,
                                        int64_t end, KBox& box) {
    const auto sign = [](int64_t v) -> int64_t { return v > 0 ? 1 : (v < 0 ? -1 : 0); };
    const int64_t hw = rounded(static_cast<double>(width) * 0.5);
    std::size_t kept = 0;
    int64_t k0x = 0, k0y = 0, k1x = 0, k1y = 0;    // the last two real points
    int64_t e0x = 0, e0y = 0;                      // the first segment's direction
    KBox inner;
    for (const auto& point : points) {
        const int64_t qx = static_cast<int64_t>(point.x), qy = static_cast<int64_t>(point.y);
        if (kept == 0) { k1x = qx; k1y = qy; kept = 1; continue; }
        if (qx == k1x && qy == k1y) continue;               // a repeat
        if (qx != k1x && qy != k1y) return false;           // off the axes
        if (kept == 1) {
            e0x = sign(qx - k1x); e0y = sign(qy - k1y);
            k0x = k1x; k0y = k1y; k1x = qx; k1y = qy; kept = 2;
            continue;
        }
        const int64_t dx = sign(k1x - k0x), dy = sign(k1y - k0y);   // into k1
        const int64_t fx = sign(qx - k1x), fy = sign(qy - k1y);     // out of k1
        if (dx == fx && dy == fy) { k1x = qx; k1y = qy; continue; } // k1 is a middle point
        if (dx == -fx && dy == -fy) {                                // a reversal at k1
            inner.add(k1x + dx * hw - dy * hw, k1y + dy * hw + dx * hw);
            inner.add(k1x + dx * hw + dy * hw, k1y + dy * hw - dx * hw);
        } else {                                                     // a quarter turn at k1
            inner.add(k1x - hw, k1y - hw);
            inner.add(k1x + hw, k1y + hw);
        }
        k0x = k1x; k0y = k1y; k1x = qx; k1y = qy; ++kept;
    }
    if (kept < 2) return false;
    // the caps: the first point pulled back by start, the last pushed on by end
    // (the first point was never moved: a middle point is only ever the last one)
    const auto& first = *points.begin();
    const int64_t p0x = static_cast<int64_t>(first.x), p0y = static_cast<int64_t>(first.y);
    const int64_t a0x = p0x - e0x * start, a0y = p0y - e0y * start;
    box.add(a0x - e0y * hw, a0y + e0x * hw);
    box.add(a0x + e0y * hw, a0y - e0x * hw);
    const int64_t enx = sign(k1x - k0x), eny = sign(k1y - k0y);
    const int64_t anx = k1x + enx * end, any = k1y + eny * end;
    box.add(anx - eny * hw, any + enx * hw);
    box.add(anx + eny * hw, any - enx * hw);
    box.add(inner);
    return true;
}

} // namespace detail

// The reference's box of a path (its path::box): `points` the centre line as
// written, `width` the path width (any sign: its magnitude is used),
// `begin`/`end` the reference's extensions for the path (a round GDS path's
// default is half its width, as for a square one). Empty for no point.
// Any container of points with .x / .y (a common::Ring, say); the scratch is
// per thread, so a probe walking millions of paths allocates once.
template <typename Points>
[[nodiscard]] inline KBox path_box(const Points& points, int64_t width, int64_t begin,
                                   int64_t end) {
    KBox box;
    const std::size_t n = points.size();
    if (n == 0) return box;
    const int64_t w = width < 0 ? -width : width;
    if (detail::manhattan_box(points, w, begin, end, box)) return box;
    box = KBox {};
    thread_local std::vector<detail::IP> raw, pts;
    raw.resize(n);
    std::size_t i = 0;
    for (const auto& point : points) raw[i++] = {static_cast<int64_t>(point.x), static_cast<int64_t>(point.y)};
    detail::real_points(raw.data(), n, pts);
    detail::shifted_side(begin, end, w, true, pts.begin(), pts.end(), box);
    detail::shifted_side(end, begin, w, false, pts.rbegin(), pts.rend(), box);
    return box;
}

// A box carried through a placement's LINEAR part, as the reference carries a
// child cell's box (CellInstArray::bbox_from_raw_bbox): the placement's
// displacement is NOT applied here -- the caller adds it, and the lattice,
// after the corners are rounded, which is the reference's order.
struct Linear {
    bool complex = false;    // a quarter turn without magnification otherwise
    int code = 0;            // fixpoint code: rotation (0..3) + 4 when mirrored
    double cos = 1.0, sin = 0.0, mag = 1.0;   // complex: the rebuilt matrix
};

// The placement's linear part from its file values, by the reference's reader
// rules: magnification within `mag_tolerance` of 1 and an angle within
// `angle_tolerance` of a quarter turn (in quarter turns) give a fixpoint
// transformation; anything else is complex, and its matrix is REBUILT the way
// the reference's instance array stores and rebuilds it (quadrant code plus the
// cosine of the residual angle), so the corners round as the reference's do.
[[nodiscard]] inline Linear linear_of(double angle_deg, double magnification, bool mirror,
                                      double mag_tolerance, double angle_tolerance) noexcept {
    Linear t;
    const bool is_mag = std::fabs(magnification - 1.0) > mag_tolerance;
    const double a = angle_deg / 90.0;
    int quarter = static_cast<int>(a < 0 ? (a - 0.5) : (a + 0.5));
    const bool arbitrary = std::fabs(static_cast<double>(quarter) - a) > angle_tolerance;
    if (!is_mag && !arbitrary) {
        if (quarter < 0) quarter += ((4 - 1) - quarter) & ~(4 - 1);
        t.code = (quarter % 4) + (mirror ? 4 : 0);
        return t;
    }
    // ICplxTrans (mag, angle, mirror, disp)
    const double m_mag = mirror ? -magnification : magnification;
    const double rot = angle_deg * M_PI / 180.0;
    const double m_sin = std::sin(rot), m_cos = std::cos(rot);
    // is_complex(): magnifying or off the quarter turn
    const bool complex = std::fabs(std::fabs(m_mag) - 1.0) > kEpsilon ||
                         std::fabs(m_sin * m_cos) > kEpsilon;
    int c;
    double rcos;
    if (m_cos > kEpsilon && m_sin >= -kEpsilon) { c = 0; rcos = m_cos; }
    else if (m_cos <= kEpsilon && m_sin > kEpsilon) { c = 1; rcos = m_sin; }
    else if (m_cos < -kEpsilon && m_sin <= kEpsilon) { c = 2; rcos = -m_cos; }
    else { c = 3; rcos = -m_sin; }
    t.code = c + (m_mag < 0.0 ? 4 : 0);
    if (!complex) return t;
    // complex_trans (simple_trans (fp), rcos, mag): the matrix the box is carried by
    double acos = rcos;
    if (acos > 1.0) acos = 1.0; else if (acos < -1.0) acos = -1.0;
    static constexpr double ux[4] = {1.0, 0.0, -1.0, 0.0};
    static constexpr double uy[4] = {0.0, 1.0, 0.0, -1.0};
    const double tx = ux[c], ty = uy[c];
    const double asin = std::sqrt(1.0 - acos * acos);
    t.complex = true;
    t.cos = tx * acos - ty * asin;
    t.sin = tx * asin + ty * acos;
    t.mag = (t.code >= 4) ? -std::fabs(m_mag) : std::fabs(m_mag);
    return t;
}

// The fixpoint transformation of a point: mirror at x first, then rotate.
inline void fixpoint(int code, int64_t x, int64_t y, int64_t& ox, int64_t& oy) noexcept {
    if (code >= 4) y = -y;
    switch (code & 3) {
        case 0: ox = x; oy = y; break;
        case 1: ox = -y; oy = x; break;
        case 2: ox = -x; oy = -y; break;
        default: ox = y; oy = -x; break;
    }
}

[[nodiscard]] inline KBox carried(const Linear& t, const KBox& b) {   // throws std::overflow_error past 64 bits
    KBox out;
    if (b.empty()) return out;
    if (!t.complex) {
        int64_t x, y;
        fixpoint(t.code, b.x0, b.y0, x, y); out.add(x, y);
        fixpoint(t.code, b.x1, b.y1, x, y); out.add(x, y);
        return out;
    }
    const auto map = [&](int64_t px, int64_t py) {
        const double x = static_cast<double>(px), y = static_cast<double>(py);
        const double fx = t.cos * x * std::fabs(t.mag) - t.sin * y * t.mag;
        const double fy = t.sin * x * std::fabs(t.mag) + t.cos * y * t.mag;
        // a magnified placement can carry a corner past 64 bits: refused,
        // never wrapped (the double -> int64 conversion is undefined there)
        constexpr double kLimit = 9.2e18;
        if (!(std::fabs(fx) < kLimit) || !(std::fabs(fy) < kLimit)) {
            throw std::overflow_error("extent: a placed box corner passes 64 bits");
        }
        out.add(rounded(fx), rounded(fy));
    };
    map(b.x0, b.y0);
    map(b.x1, b.y1);
    if (std::fabs(t.sin * t.cos) > kEpsilon) {   // not ortho: all four corners
        map(b.x0, b.y1);
        map(b.x1, b.y0);
    }
    return out;
}

// The box of a placement's sites (its "raw" box): the displacement, and for a
// lattice its four extreme sites.
[[nodiscard]] inline KBox raw_box(int64_t ox, int64_t oy, int64_t ax, int64_t ay, int64_t na,
                                  int64_t bx, int64_t by, int64_t nb) noexcept {
    KBox r;
    if (na <= 0 || nb <= 0) return r;
    const int64_t max = ax * (na - 1), may = ay * (na - 1);
    const int64_t mbx = bx * (nb - 1), mby = by * (nb - 1);
    r.add(ox, oy);
    r.add(ox + max, oy + may);
    r.add(ox + mbx, oy + mby);
    r.add(ox + max + mbx, oy + may + mby);
    return r;
}

// The reference's box sum (box * box): the carried child box over every site.
[[nodiscard]] inline KBox convolved(const KBox& carried_box, const KBox& raw) noexcept {
    KBox out;
    if (carried_box.empty() || raw.empty()) return out;
    out.x0 = carried_box.x0 + raw.x0; out.y0 = carried_box.y0 + raw.y0;
    out.x1 = carried_box.x1 + raw.x1; out.y1 = carried_box.y1 + raw.y1;
    return out;
}

} // namespace davinci::geometry::klayout
