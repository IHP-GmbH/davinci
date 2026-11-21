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

// A GENERATED RING STREAM TIDIED as a layer stores it: straight joints dropped
// and every ring wound clockwise. Release 1.2.0's Python carrier
// (`compute.booleans.compress_collinear`, then `orient_negative`) is the
// contract, ring for ring:
//
//   - COMPRESS: a vertex whose incoming and outgoing edges run on in one line
//     (cross product 0, dot product > 0, the edge vectors taken at the run's
//     width) is dropped, unless its coordinates occur more than once in its
//     ring (a keyhole's cut-line foot) -- and a ring that would fall under three
//     vertices keeps all of them. One pass is exact.
//   - ORIENT: a ring of positive signed area (exact, 128-bit) is reversed whole.
//
// Memory: the answer, and one byte a vertex. Parallel over rings.

#pragma once

#include <cstdint>
#include <vector>

namespace davinci::bridge {

template <class W>
void tidy_rings(const W* x, const W* y, const std::int64_t* sizes, std::int64_t rings, bool compress,
                bool orient, int threads, std::vector<W>& out_x, std::vector<W>& out_y,
                std::vector<std::int64_t>& out_sizes);

extern template void tidy_rings<std::int32_t>(const std::int32_t*, const std::int32_t*, const std::int64_t*,
                                              std::int64_t, bool, bool, int, std::vector<std::int32_t>&,
                                              std::vector<std::int32_t>&, std::vector<std::int64_t>&);
extern template void tidy_rings<std::int64_t>(const std::int64_t*, const std::int64_t*, const std::int64_t*,
                                              std::int64_t, bool, bool, int, std::vector<std::int64_t>&,
                                              std::vector<std::int64_t>&, std::vector<std::int64_t>&);

}  // namespace davinci::bridge
