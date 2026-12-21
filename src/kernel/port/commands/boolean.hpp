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

#include "api/polygon_set.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace davinci::port::commands {

// What the two-operand boolean of merged regions answers: an operand as it stands (an empty operand decides the
// answer outright, in the order the gates are asked), or the exact boolean's pieces.
enum class BooleanTake { Mine, Theirs, Compute, Unknown };

struct BooleanPieces {
    std::unique_ptr<api::PolygonSet> pieces;
    std::unique_ptr<api::PolygonSet> merged;  // null where the pieces are their own merged view
};

// Which operand is the larger (the whole) of a union kept as parts, or that it is not kept.
enum class PartedGate { Declined, MineWhole, TheirsWhole };
// What the intersection of the whole's near polygons with the other operand answers.
enum class PartedOverlap { TooNear, Unexportable, Disjoint, Overlap };

class BooleanCommand {
public:
    // Boolean codes: 1 and, 2 not, 3 or, 4 xor; any other code is unknown.
    // Empty `mine`: its own for and/not, the other operand otherwise (an unknown code included).
    // Empty `theirs`: its own for and, `mine` otherwise. Only two non-empty operands compute, and an unknown
    // code is reported after both gates.
    static BooleanTake gate(int32_t op, bool mine_empty, bool theirs_empty) noexcept;

    // The gates, then for Compute the exact boolean (pieces and merged view) into `out`.
    static BooleanTake answer(api::PolygonSet& mine, api::PolygonSet& theirs, int32_t op, BooleanPieces& out);

    // The gates of a union kept as parts, in order: switched off (`enabled` false), an empty operand, the larger
    // operand (`mine` when its polygon count is at least `theirs`'s) under `min_polygons` polygons, either one
    // with a sloped edge. Declined for any of them. `whole_count` is the larger operand's polygon count.
    static PartedGate parted_gate(api::PolygonSet& mine, api::PolygonSet& theirs, bool enabled,
                                  int64_t min_polygons, int64_t& whole_count);

    // `whole & other` from the polygons of `whole` (`whole_count` of them) whose box meets a polygon box of
    // `other`: TooNear when more than `near_share` of the whole's polygons are near; otherwise `other` first against those polygons (its
    // rectangles sorted against their edges), the answer's merged view when it differs from its pieces, and the
    // exportability of both operands (checked after the intersection, as the stored order does). `overlap` is set
    // for Disjoint (empty) and Overlap.
    static PartedOverlap parted_overlap(api::PolygonSet& whole, api::PolygonSet& other, double near_share,
                                        int64_t whole_count, std::unique_ptr<api::PolygonSet>& overlap);
};

}  // namespace davinci::port::commands
