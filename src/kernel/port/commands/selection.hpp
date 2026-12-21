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

#pragma once

#include "port/p7/rows.hpp"
#include "port/p8/columns.hpp"

namespace davinci::port::commands {

// The boundary edges of a ring stream with no keyhole cut line: one per vertex, edge j ENDING at vertex j and
// starting at the ring's previous vertex (its last, for the first). x and y are int32 or int64 columns of one
// width; the answer's coordinates are int32 when narrow (values wrap as a cast does), else int64.
// Returns {id, x1, y1, x2, y2}: id is the edge's own position (int64, 0 .. n-1). The rings' sizes are checked
// serially, in this order: a negative size, a vertex count overflow, columns of different lengths, the
// coordinate types, then a size total that is not the vertex count; the pass that follows cannot throw.
p8::Buffers ring_boundary_edges(p8::Column x, p8::Column y, p8::Column sizes, bool narrow);

// The vertex-count column `size` rows long when every count of `first` followed by `second` is one value (the
// value is the first count, 0 when both are empty), else no buffer. Returns {counts} (int64) or {}.
// Both columns must be integer columns; the check is serial and precedes the single parallel comparison.
p8::Buffers uniform_vertex_counts(p8::Column first, p8::Column second, int64_t size);

// How each present kept row's images meet a merged region: the relation's answer `bits` (one byte per audit row,
// 1 inside, 2 outside, 4 cut) is gathered at `rows` and handed to the audit's meeting decision (mode 1, twin groups
// closed). A row outside `bits` throws std::out_of_range("row outside column") before any decision is made.
// The gather is one parallel pass over the rows (1 byte a row); the decision's own checks run after it.
p7::Split decide_meets(const p7::Rows& audit, const std::int64_t* rows, std::int64_t n, const std::uint8_t* bits,
                       std::int64_t nbits, bool negate, double share);

}  // namespace davinci::port::commands
