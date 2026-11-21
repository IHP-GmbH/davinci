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

// `and` / `not` OVER DEEP OPERANDS, ANSWERED IN THE CELLS -- the lift
// (release 1.2.0's Python `lift_clip`) in one compiled call.
//
// A subject row is answered in its OWN cell's frame against the intruder rows
// of its own subtree -- the same answer in every placement of the cell. What is
// left of it (its `not` remainder) is emitted there unless the cell's CONTEXT
// REGION touches it: the intruder rows from OUTSIDE the cell's subtree that
// reach its subject footprint in some placement, one set per cell, built top
// down (for each placement e of C in P: what P's subtree holds outside e over
// C's placed footprint, and the part of P's own context region that reaches it).
// A touched piece LIFTS: one copy per placement of its cell into the parent's
// frame, answered there against the parent's subtree outside the placement it
// came through, and settled again. The top cell has no outside, so every piece
// is answered by the time it gets there. Each flat copy's answer is therefore
// emitted exactly once, at the lowest cell of its path no outside intruder
// reaches. `and` pieces are emitted where they are found.
//
// The answer's AREA per cell is release 1.2.0's lift's; its rings are the geometry
// core's exact booleans (bridge/exact.hpp), cut into polygons as that cuts
// them, raw (pieces of one row may abut), in their cells' frames. Contexts are
// tested by boxes, which lifts no fewer pieces than an exact test and changes
// nothing but the work.
//
// Orthogonal placements only (the index refuses others). Memory: the index over
// both operands; the context of a cell only once one of its pieces asks for it
// (a cut layer wholly inside its metal builds none), as boxes in the cell's
// frame clipped to its footprint, without repeats (32 B each, a grid over a
// large one), dropped once the cell's pool is answered; the own answers in
// batches of 4,096 rows, a piece over 2^12 intruder vertices alone, in tiles of
// about 2^12 intruder vertices across the team (its answer cut at the tile
// lines, raw as every lifted answer is); the
// pieces lifted, the answer.

#pragma once

#include <cstdint>
#include <vector>

#include "bridge/rings.hpp"
#include "hier/index.hpp"

namespace davinci::hier {

struct LiftAnswer {
    bridge::RingStream and_rings, not_rings;
    std::vector<i64> and_cell, not_cell;  // per ring: the cell whose frame it is in
};

// `subject` / `intruder`: stored rows, cells resolved, each in an identity
// frame of its cell; `top`: the cell whose projection counts.
void lift_clip(const HierarchyView& h, const RowsView& subject, const RowsView& intruder, i64 top, bool want_and,
               bool want_not, std::uint32_t layer_key, int threads, SharedPlacements placements, LiftAnswer& out);

}  // namespace davinci::hier
