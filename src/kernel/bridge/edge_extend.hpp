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

// EDGES EXTRUDED INTO QUADRILATERALS -- `extended(b, e, o, i)`, `extended_in`,
// `extended_out` on a flat edge layer. The contract, integer for integer, is
// release 1.2.0's `compute.shapes.extend_rings` (frozen in the tests):
//
//   - the direction is the edge's own (a point edge reads as (1, 0)), its
//     length `max(isqrt(dx^2 + dy^2), 1)`;
//   - each distance d becomes the along-edge components
//     round(d * dx / len), round(d * dy / len), rounded half away from zero
//     by `(2|n| + len) / (2 len)` -- one rounding, no float;
//   - the four corners, looking from the edge's start to its end with the
//     OUTSIDE to the left and the INSIDE to the right:
//       a = p1 - back - left_normal,  b = p2 + fore - left_normal,
//       c = p2 + fore + right_normal, e = p1 - back + right_normal,
//     each at the run's width.
//
// Returns false -- the answer meaningless -- when an edge's delta, a component or
// a corner leaves the run's width (the binding answers None). Memory: the answer (four vertices an edge). Parallel over edges.

#pragma once

#include <cstdint>
#include <vector>

namespace davinci::bridge {

template <class W>
bool extend_edges(const W* x1, const W* y1, const W* x2, const W* y2, std::int64_t n, std::int64_t before,
                  std::int64_t after, std::int64_t outside, std::int64_t inside, int threads, std::vector<W>& x,
                  std::vector<W>& y);

extern template bool extend_edges<std::int32_t>(const std::int32_t*, const std::int32_t*, const std::int32_t*,
                                                const std::int32_t*, std::int64_t, std::int64_t, std::int64_t,
                                                std::int64_t, std::int64_t, int, std::vector<std::int32_t>&,
                                                std::vector<std::int32_t>&);
extern template bool extend_edges<std::int64_t>(const std::int64_t*, const std::int64_t*, const std::int64_t*,
                                                const std::int64_t*, std::int64_t, std::int64_t, std::int64_t,
                                                std::int64_t, std::int64_t, int, std::vector<std::int64_t>&,
                                                std::vector<std::int64_t>&);

}  // namespace davinci::bridge
