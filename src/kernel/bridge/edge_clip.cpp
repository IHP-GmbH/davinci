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

#include "bridge/edge_clip_detail.hpp"

namespace davinci::bridge {

namespace edge_clip_detail {

// THE WALK ALONG AN EDGE. Of the pieces of one subject edge only the first
// piece off the outline is located against the region; every other piece's
// parity follows from its neighbour's and the region edges crossed on the
// way between their midpoints. The way from midpoint M to the next, N, runs
// along the pieces themselves -- M to the cut C between them, then C to N --
// moved off the grid by an infinitesimal nudge (eta, eps), both positive,
// eps far smaller than eta. A nudged point is never a grid point and never
// on a line through two grid points (the nudge's cross product with any
// grid direction is a nonzero infinitesimal), so the nudged way meets no
// vertex and runs along no edge: each region edge crosses it transversally
// or not at all, and the parity of the crossings is exactly the change of
// inside / outside between the two nudged midpoints -- the change between
// the midpoints themselves whenever both lie off the outline.
// Every cut is within half a unit of the edge's line in each coordinate,
// so the way stays within 0.71 of the line, and only region edges reaching
// within one unit of it can cross the way or hold a midpoint.
// All points are doubled; every test is a 128-bit product.

// Whether region edge u-v crosses the segment P-Q (doubled points, P != Q)
// with both P and Q nudged by (eta, eps): each must strictly separate the
// other's ends. A side test is an integer cross product; where it is 0 the
// nudge's own term -- led by eta, then eps -- gives the sign. A zero-length
// region edge crosses nothing. O(1).
bool crosses_nudged_segment(const Point64& u, const Point64& v, __int128 PX, __int128 PY, __int128 QX,
                            __int128 QY) {
    const __int128 ux = 2 * static_cast<__int128>(u.x), uy = 2 * static_cast<__int128>(u.y);
    const __int128 ex = 2 * (static_cast<__int128>(v.x) - u.x), ey = 2 * (static_cast<__int128>(v.y) - u.y);
    if (ex == 0 && ey == 0) return false;
    const __int128 dx = QX - PX, dy = QY - PY;
    // a region end W against the nudged line: (Q - P) x (W - P) - (dx eps - dy eta)
    auto end_side = [&](__int128 wx, __int128 wy) {
        const __int128 c = dx * (wy - PY) - dy * (wx - PX);
        if (c != 0) return c > 0;
        if (dy != 0) return dy > 0;
        return dx < 0;
    };
    if (end_side(ux, uy) == end_side(ux + ex, uy + ey)) return false;
    // a nudged end W against the region edge's line: e x (W - u) + (ex eps - ey eta)
    auto nudged_side = [&](__int128 wx, __int128 wy) {
        const __int128 c = ex * (wy - uy) - ey * (wx - ux);
        if (c != 0) return c > 0;
        if (ey != 0) return ey < 0;
        return ex > 0;
    };
    return nudged_side(PX, PY) != nudged_side(QX, QY);
}

namespace {

// The number of significant bits of |v|: 0 for 0, 128 for the most negative
// value. O(1).
int magnitude_bits(__int128 v) {
    const unsigned __int128 m = v < 0 ? -static_cast<unsigned __int128>(v) : static_cast<unsigned __int128>(v);
    const auto high = static_cast<uint64_t>(m >> 64);
    const auto low = static_cast<uint64_t>(m);
    if (high != 0) return 128 - __builtin_clzll(high);
    return low != 0 ? 64 - __builtin_clzll(low) : 0;
}

// The floor and the ceiling of num / den. Precondition: den > 0. O(1).
__int128 floor_quotient(__int128 num, __int128 den) {
    const __int128 q = num / den;  // truncated toward zero
    return num % den < 0 ? q - 1 : q;
}

__int128 ceiling_quotient(__int128 num, __int128 den) {
    const __int128 q = num / den;
    return num % den > 0 ? q + 1 : q;
}

}  // namespace

// THE REACH OF A REGION EDGE ALONG THE SUBJECT. A midpoint the region edge
// u-v holds, and a point where it crosses a way, are points of u-v inside
// the pieces' band (SubjectLine). On u-v the position along the subject is
// linear in the cross product, so the points of u-v in the band have
// positions between those at the band's two limits (clamped to u-v's own
// ends). This answers that interval, doubled -- 2 (p - a) . d, the scale of
// the doubled midpoints -- rounded outward and widened by one each way, in
// [lo, hi]. A transversal crossing reaches about one unit along the subject
// (2 / |sin angle| at most), however long the region edge's box; a region
// edge parallel to the subject inside the band reaches its whole projection.
// Answers Reach::Unknown, and the caller keeps its box bound, when an exact
// product would pass 126 bits (region coordinates far beyond int32 from the
// subject). O(1).
Reach reach_along(const SubjectLine& line, const Point64& u, const Point64& v, __int128& lo, __int128& hi) {
    const __int128 cu = line.cross(u), cv = line.cross(v);
    const __int128 au = line.along(u), av = line.along(v);
    const __int128 band_lo = std::max(std::min(cu, cv), line.band_lo);
    const __int128 band_hi = std::min(std::max(cu, cv), line.band_hi);
    if (band_lo > band_hi) return Reach::None;
    if (cu == cv) {  // parallel to the subject, inside the band throughout
        lo = 2 * std::min(au, av) - 1;
        hi = 2 * std::max(au, av) + 1;
        return Reach::Stretch;
    }
    // at cross product g: 2 along = 2 au + 2 (g - cu) (av - au) / (cv - cu)
    __int128 den = cv - cu, slope = av - au;
    if (den < 0) {
        den = -den;
        slope = -slope;
    }
    const int slope_bits = magnitude_bits(slope);
    bool first = true;
    for (const __int128 g : {band_lo, band_hi}) {
        const __int128 from_u = g - cu;
        if (magnitude_bits(from_u) + slope_bits > 124) return Reach::Unknown;
        const __int128 num = 2 * from_u * slope;
        const __int128 low = 2 * au + floor_quotient(num, den);
        const __int128 high = 2 * au + ceiling_quotient(num, den);
        lo = first ? low : std::min(lo, low);
        hi = first ? high : std::max(hi, high);
        first = false;
    }
    lo -= 1;
    hi += 1;
    return Reach::Stretch;
}

}  // namespace edge_clip_detail

}  // namespace davinci::bridge
