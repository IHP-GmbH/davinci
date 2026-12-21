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

#include "port/p8/columns.hpp"
#include <vector>

namespace davinci::port::layout {

// Copy each column into engine-owned storage of its own type.
p8::Buffers own_columns(const std::vector<p8::Column>& columns);

// Pass one of a placed-row count: every row's variant must name a cell-column entry. Throws what a
// gather of `cells` at `variants` throws, for the lowest failing row.
void check_cell_gather(p8::Column cells, p8::Column variants);
// Pass two: sum of weights[cells[variants[i]]] over all rows, in 128 bits, with no intermediate column.
// Throws what the second gather and the sum throw (lowest failing row first, then overflow).
int64_t weighted_count(p8::Column cells, p8::Column weights, p8::Column variants);

} // namespace davinci::port::layout
