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

// THE DEEP `corners`, FRAME BY FRAME: a resolved ring stream (every ring in
// its frame's coordinates, rings that meet already in one frame) is merged
// per frame, every vertex of the merge -- outers and holes as rings of their
// own -- is classified by its exact turn, and each kept vertex becomes a box
// of side 2 * half centred on it; the boxes of a frame are merged again. The
// contract (release 1.2.0's deep corners, kept rule for rule):
//
//   - THE TURN is read in the product's winding (outers clockwise, holes
//     counter-clockwise -- the geometry core's merge walks the other way, so
//     its cross product is negated): cross = a x b and dot = a . b of the
//     incoming and outgoing edge vectors, exact in 128 bits.
//   - THE WANTED ANGLES are a bit mask over the nine turns with a rational
//     tangent (-180, -135, -90, -45, 0, 45, 90, 135, 180 degrees; bit k for
//     the k-th), each an exact turn test on (cross, dot); a straight
//     joint (cross 0, dot > 0) is never a corner, and a zero edge is none.
//   - THE MARKERS of a frame are merged into the product's ring form (one
//     clockwise ring per polygon, its holes keyholed in).
//
// Frames are taken side by side over the threads (a large frame alone, its
// merge spread over them), and the answers are kept per frame, frames
// ascending -- the order the caller lists them in. Throws
// std::invalid_argument for sizes that do not tile the columns or a frame
// column of another length; std::overflow_error as the merge does.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bridge/rings.hpp"

namespace davinci::bridge {

void corner_marks_per_frame(uint32_t layer_key, const int32_t* x, const int32_t* y, const int64_t* sizes,
                            size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame,
                            uint32_t wanted, int64_t half, std::vector<RingStream>& answers,
                            std::vector<int64_t>& answer_frames);
void corner_marks_per_frame(uint32_t layer_key, const int64_t* x, const int64_t* y, const int64_t* sizes,
                            size_t ring_count, uint64_t vertex_count, const int64_t* ring_frame,
                            uint32_t wanted, int64_t half, std::vector<RingStream>& answers,
                            std::vector<int64_t>& answer_frames);

}  // namespace davinci::bridge
