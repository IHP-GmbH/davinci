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

// THE ROUTE'S EDGE BOOLEANS: `edges & edges` and `edges - edges`, one line at a time.
//
// Only edges that lie on one line can share a part, so the question is one-dimensional
// per line (bridge/edge_lines.hpp). Each operand covers its line with a SIGNED count of
// its own -- +1 over an edge running the line's canonical way, -1 over one running against
// it, summed over that operand's edges -- so an edge and its reverse in ONE operand cancel
// before the other operand is looked at, while between the operands the direction is not
// compared at all:
//
//     first & second   keeps the stretches where   first's count != 0  and  second's != 0
//     first - second   keeps the stretches where   first's count != 0  and  second's == 0
//
// and every kept stretch runs the way of the sign of first's count: the answer is parts of
// the first operand's edges. Abutting kept stretches of one way are one edge; a zero-length
// edge covers nothing. One exception, the reference's: `first - second` with an EMPTY second
// operand is the first operand as it is, its edges neither merged nor dropped.
//
// The work: one ordering of both operands' edges by line (24 B per edge), then one sweep per
// chain of touching or overlapping edges over its members' ends (32 B per member end while
// the chain is swept). An edge alone on its line is answered without a sweep. The answer is
// written into a new EdgeSet in chunks. Memory: 16 B per edge of either operand (the int32
// rows) + 24 B per edge (the order), then 16 B per answer edge in the set.

#pragma once

#include <memory>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::bridge {

// Which stretches of the first operand an edge boolean keeps.
enum class EdgeBooleanKeep { Both, FirstOnly };

// `first & second` (Both) or `first - second` (FirstOnly) of two edge sets, as described
// above, in a new set keyed like `first`. Edges are read as the sets store them; the
// answer keeps that orientation. Neither operand is changed. Throws std::length_error for
// 2^32 or more edges in all.
std::unique_ptr<api::EdgeSet> edge_sets_boolean(api::EdgeSet& first, api::EdgeSet& second, EdgeBooleanKeep keep);

}  // namespace davinci::bridge
