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

#include "port/p2/owned_column.hpp"
#include "port/p2/row_columns.hpp"

namespace davinci::port::p2 {

struct PlacementColumns {
    hierarchy::TypedSpan x, y, starts, sizes, owners;
};
PlacementColumns pack_placement_edges(const int64_t* table, RowSpan variants, int64_t count);

struct WindowColumns {
    hierarchy::TypedSpan x, y, sizes;
};
WindowColumns packed_windows(RowSpan x, RowSpan y, RowSpan starts, RowSpan sizes);
WindowColumns packed_narrow_windows(const int32_t* x, const int32_t* y, size_t vertices,
                                    RowSpan starts, RowSpan sizes);

}  // namespace davinci::port::p2
