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

#include "placement_columns.hpp"
#include "port/p8/columns.hpp"

namespace davinci::port::layout {
using p8::Buffers;
using p8::Column;

TypedSpan foreign_span(Column column, std::shared_ptr<void> allocation, bool writable);
Buffers variant_matrix(Column angle, Column mag, Column mirror, Column cell, int64_t cells);
bool identity_frames(Column cell, const p8::Buffer& identities, Column variants);
Buffers placements(const std::vector<Column>& table, Column cell, Column live, bool select,
                   bool lattice, bool host);

struct PlacementView {
    PlacementSnapshot source;
    std::vector<TypedSpan> matrix;
    Buffers single, lattice;
    PlacementView(PlacementSnapshot snapshot, bool host);
};

std::vector<TypedSpan> resolved_frames(const std::vector<TypedSpan>& rings, const TypedSpan& chosen,
                                       const TypedSpan& cells, int64_t gap, int64_t limit);
TypedSpan ring_column(const TypedSpan& column, int type, const TypedSpan* picked, bool trim);
}
