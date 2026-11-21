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

// EDGE PAIRS INTO POLYGONS: `polygons(e)` on a check's answer, one pair at a time.
//
// Release 1.2.0's Python kernel (`python/davinci/compute/pairconv.py`, `pair_polygons`) is the
// contract, and this is the same arithmetic per pair instead of per column:
//
// - the pair is NORMALISED (the first edge turned antiparallel to the second, both turned so
//   the loop first.p1 -> first.p2 -> second.p1 -> second.p2 runs clockwise, the zero-area
//   fallback applied);
// - for e != 0 each non-degenerate edge is extended by e at both ends and shifted e to its
//   left, every coordinate rounded ONCE, half away from zero, from the exact ratio
//   a * e / sqrt(R) (no float: an integer square root and, where the two bracketing quotients
//   differ, a bisection with a 128-bit product compare); a two-point pair becomes a box (one
//   point) or a strip (two points);
// - the four points are a hull, compressed by the same two walks (the count pass, seven
//   visits; the copy pass from the lowest point, nine) -- repeated points and points strictly
//   between their neighbours dropped, and a hull left with fewer than three points dropped;
// - the ring starts at its lowest (y, x) point and is wound clockwise, reversed after its first
//   point otherwise (a zero-area ring is reversed too).
//
// Every int64 product that kernel formed is formed here with the same two's-complement
// wrap, so the two agree bit for bit even past the window the rounding is proven for.
//
// Memory: the answer only (at most four vertices per pair). Work: constant per pair; parallel
// over pairs in two passes (count, then write at the prefix offsets), so the answer keeps the
// pairs' order.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace davinci::bridge {

// The pairs' polygons. `cols` holds eight int64 columns of `count` values each, in the order
// first.x1, first.y1, first.x2, first.y2, second.x1, second.y1, second.x2, second.y2. `e` is
// the enlargement in dbu, of either sign.
//
// Returns false -- the outputs meaningless -- when |e| > 2^30 or a coordinate lies outside
// +-2^29 (the window the rounding is proven inside), or a hull walk does not settle in its
// visit count; the caller then refuses the call (the command's interface, or an OverflowError).
// Otherwise `x`, `y` hold the surviving rings' vertices (first vertex not repeated), `sizes`
// three or four per surviving ring, and `keep` one 0/1 per pair, in pair order.
bool pair_polygons(const int64_t* const cols[8], size_t count, int64_t e,
                   std::vector<int64_t>& x, std::vector<int64_t>& y,
                   std::vector<int64_t>& sizes, std::vector<uint8_t>& keep);

}  // namespace davinci::bridge
