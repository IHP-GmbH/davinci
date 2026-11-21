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

// WHERE A SLOPED EDGE CROSSES A ROW, exactly, for the keyhole cuts
// (bridge/keyhole.cpp, bridge/rings.cpp). A hole's cut runs left along the
// row of its leftmost vertex to the nearest edge; where that edge is sloped
// the landing point is the crossing rounded to the grid.
//
// The crossing is taken on the edge the polygon holds, never on a piece that
// earlier landings split off it: those landings are already rounded, and a
// crossing taken between them adds its own rounding to theirs. Measured on
// one near-vertical hull edge taking every cut, that drift reached 4 dbu at
// 80 landings and 500 dbu at 8,000. On the edge itself, every landing lies
// within half a dbu of it, however many cuts it takes.
//
// Exact in 128-bit integers for coordinates within +-2^60 (the geometry core's
// range): each difference stays below 2^61, each product below 2^122. A
// double holds 53 bits, so near 2^59 it cannot even tell which side of a
// sloped edge a vertex lies on. Nothing is stored: a crossing is three
// integers on the stack while one cut is placed.

#pragma once

#include <cstdint>

#include <clipper2/clipper.h>

namespace davinci::bridge {

// The x of a crossing as whole + remainder / denominator, with
// 0 <= remainder < denominator (so whole is the floor).
struct RowCrossing {
    int64_t whole = 0;
    int64_t remainder = 0;
    int64_t denominator = 1;
};

// The point where the edge from `a` to `b` meets the row y = `row`.
// Preconditions: a.y != b.y, and `row` lies between a.y and b.y inclusive
// (then the floor lies between a.x and b.x, so it fits in int64).
inline RowCrossing row_crossing(const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b,
                                int64_t row) {
    __int128 numerator = static_cast<__int128>(row - a.y) * (b.x - a.x);
    __int128 denominator = static_cast<__int128>(b.y) - a.y;
    if (denominator < 0) {
        numerator = -numerator;
        denominator = -denominator;
    }
    __int128 floor = numerator / denominator;  // truncates toward zero
    __int128 remainder = numerator % denominator;
    if (remainder < 0) {
        floor -= 1;
        remainder += denominator;
    }
    return RowCrossing{a.x + static_cast<int64_t>(floor), static_cast<int64_t>(remainder),
                       static_cast<int64_t>(denominator)};
}

// A crossing at a grid point: a vertex on the row, or the right end of a
// horizontal edge lying on it.
inline RowCrossing grid_crossing(int64_t x) { return RowCrossing{x, 0, 1}; }

// Whether crossing p lies strictly left of crossing q. Exact: both
// remainders are below their denominators (< 2^61), so the cross products
// stay below 2^122.
inline bool left_of(const RowCrossing& p, const RowCrossing& q) {
    if (p.whole != q.whole) return p.whole < q.whole;
    return static_cast<__int128>(p.remainder) * q.denominator <
           static_cast<__int128>(q.remainder) * p.denominator;
}

// The crossing rounded once to the grid: to the nearest integer, a half away
// from zero (as std::llround rounds).
inline int64_t nearest_grid_x(const RowCrossing& c) {
    const __int128 twice = static_cast<__int128>(c.remainder) * 2;
    if (twice < c.denominator) return c.whole;
    if (twice > c.denominator) return c.whole + 1;
    return c.whole >= 0 ? c.whole + 1 : c.whole;  // whole + 1/2: away from zero
}

// The most rows `corner_route_is_clear` walks before it gives up and the cut
// lands on the edge instead: the walk costs one exact crossing per row.
constexpr int64_t kCornerRouteRows = 4096;

// WHETHER A CUT MAY TURN TO AN EDGE'S END instead of landing inside it.
// The cut runs left along `row` and meets the sloped edge a -> b strictly
// between its ends, off the grid. Landing there means rounding the crossing
// into the edge, which bends the edge by up to half a dbu and moves the
// polygon's area by that much times the edge's length. The alternative keeps
// the edge whole: the cut stops at the first grid point right of the
// crossing, `turn_x` on the row (inside the material, the ray came through
// it), and turns to `corner`, one of the edge's ends -- a dog-leg run both
// ways, so it adds no area.
//
// The dog-leg crosses nothing when the thin triangle (corner, crossing, turn
// point) holds no grid point but its two grid corners: no ring edge crosses
// the edge, none crosses the row between the crossing and the turn point (the
// edge is the nearest thing on the ray), and a straight edge entering through
// the dog-leg must leave through one of those or end inside -- at a grid
// point. So this walks the rows strictly between `row` and the corner and
// asks, per row, whether a whole number lies between the edge and the
// dog-leg. A grid point on the edge itself counts (a ring could touch the
// edge there and run inside); one on the dog-leg does not: an edge through
// it cannot enter the triangle without ending at a grid point inside it, so
// a ring can at most touch the dog-leg there, which crosses nothing. (A
// 45-degree dog-leg runs through a grid point on every row.) What else may
// use the corner or the rows (other cuts) the caller rules out.
//
// Returns false when a grid point is found, or when the corner is more than
// kCornerRouteRows rows away. Exact; O(rows), no memory.
inline bool corner_route_is_clear(const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b,
                                  const Clipper2Lib::Point64& corner, int64_t turn_x,
                                  int64_t row) {
    const int64_t rows = corner.y > row ? corner.y - row : row - corner.y;
    if (rows > kCornerRouteRows) return false;
    const int64_t step = corner.y > row ? 1 : -1;
    const Clipper2Lib::Point64 turn(turn_x, row);
    for (int64_t y = row + step; y != corner.y; y += step) {
        const RowCrossing on_edge = row_crossing(a, b, y);
        const RowCrossing on_dog_leg = row_crossing(turn, corner, y);
        // The first whole number at or right of the edge, and the last one
        // strictly left of the dog-leg.
        const int64_t first_whole = on_edge.whole + (on_edge.remainder > 0 ? 1 : 0);
        const int64_t last_whole = on_dog_leg.whole - (on_dog_leg.remainder == 0 ? 1 : 0);
        if (first_whole <= last_whole) return false;
    }
    return true;
}

}  // namespace davinci::bridge
