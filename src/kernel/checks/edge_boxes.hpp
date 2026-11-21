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

// The check pipeline's integer helpers and its candidate prefilter: what the grids and
// the subject drivers need besides the pair rules themselves (checks/pair_rules.hpp,
// which this header only borrows the Edge type from).

#pragma once

#include "checks/pair_rules.hpp"

#include <cstdint>

namespace davinci::checks::detail {

using i64 = std::int64_t;

// Floor division (rounds toward minus infinity, unlike C++'s `/`), for any divisor sign:
// the grid cell of a coordinate left of the grid origin.
inline i64 floordiv(i64 a, i64 b) {
    i64 q = a / b;
    i64 r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

// The smaller / larger of two integers.
inline i64 imin(i64 a, i64 b) { return a < b ? a : b; }
inline i64 imax(i64 a, i64 b) { return a > b ? a : b; }

// Whether the bounding boxes of edges a and b are at least d apart in the Chebyshev
// (max-coordinate) distance. The pipeline offers a pair to the pair rules only when this
// is false, and the pair rules' contract says so (PairRules::find_marker). Exact on the
// integer boxes; O(1).
inline bool edge_boxes_apart(const Edge& a, const Edge& b, double d) {
    const i64 dx = imax(imax(imin(b.x1, b.x2) - imax(a.x1, a.x2), imin(a.x1, a.x2) - imax(b.x1, b.x2)), 0);
    const i64 dy = imax(imax(imin(b.y1, b.y2) - imax(a.y1, a.y2), imin(a.y1, a.y2) - imax(b.y1, b.y2)), 0);
    return static_cast<double>(imax(dx, dy)) >= d;
}

}  // namespace davinci::checks::detail
