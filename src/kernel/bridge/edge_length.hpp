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

// THE ROUTE'S EDGE LENGTH FILTER: `edges.with_length(...)` and `edges.without_length(...)`
// on a flat edge set, answered as the POSITIONS of the kept edges -- never as a copy of the
// set's rows. Release 1.2.0's Python body (compute/edgefilter.py, `length_rows`) is the
// contract, and every rule of it holds here:
//
// - an edge's length is the ROUNDED root of dx^2 + dy^2 -- `r = isqrt(len2)`, plus one
//   when `len2 - r*r > r` -- an integer formed without a float;
// - the window is `lo <= length` and `length < hi` (`length <= hi` in the exact form), an
//   absent bound dropping its term; `without_length` is the window's complement;
// - a zero-length edge is kept by neither form -- unless the window says `points_live`, for
//   a MERGED reading, where every point left is a lone point no merged edge holds: such a
//   point is measured at length 0 and kept wherever the window holds 0;
// - every int32 endpoint is accepted; squared differences widen to 128 bits
//   and the integer root is exact even across the full int32 span.
//
// Memory: the set's edge cache is read in fixed blocks (1 MiB), so nothing per edge is
// held but the answer: 8 B per kept edge. One pass, O(edges).

#pragma once

#include <cstdint>
#include <vector>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::bridge {

// The window a length filter applies, in dbu.
struct LengthWindow {
    bool has_lo = false;   // whether `lo` bites
    int64_t lo = 0;        // lower bound, inclusive; never negative
    bool has_hi = false;   // whether `hi` bites
    int64_t hi = 0;        // upper bound; never negative
    bool hi_inclusive = false;  // the exact form: `length <= hi`
    bool negate = false;   // `without_length`: keep the edges outside the window
    bool points_live = false;  // measure a zero-length edge at 0 instead of dropping it
};

// The positions, ascending, of the edges of `set` that `window` keeps. Returns
// true after a successful read. Throws std::runtime_error when
// the set's edge cache cannot be read.
bool edge_rows_by_length(api::EdgeSet& set, const LengthWindow& window,
                         std::vector<int64_t>& rows);

}  // namespace davinci::bridge
