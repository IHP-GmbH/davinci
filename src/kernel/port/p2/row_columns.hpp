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
#include <cstdint>
#include <span>
#include <vector>

namespace davinci::port::p2 {
using RowSpan = std::span<const int64_t>;

bool join_indices(RowSpan left, RowSpan right, int64_t* out) noexcept;
void check_windows(RowSpan sizes, RowSpan starts, int64_t vertices);
void edge_columns(RowSpan x1, RowSpan y1, RowSpan x2, RowSpan y2, int64_t* table);
void compose_rows(RowSpan parent, RowSpan within, int64_t* out);
void join_column(RowSpan left, RowSpan right, bool keep, int64_t* out);
void pack_edges(const int64_t* table, RowSpan variants, int64_t variant_count,
                int64_t* x, int64_t* y, int64_t* starts, int64_t* sizes);
void unpack_edges(RowSpan x, RowSpan y, int64_t n, int64_t* table);
struct RingWindow {
    int64_t source;
    int64_t destination;
};
int64_t window_offsets(RowSpan starts, RowSpan sizes, int64_t vertices, std::vector<RingWindow>& windows);
void gather_windows(RowSpan x, RowSpan y, const std::vector<RingWindow>& windows, int64_t* out_x, int64_t* out_y);
std::vector<int64_t> membership_positions(RowSpan values, RowSpan members, bool negate);
std::vector<int64_t> first_members(const std::vector<int64_t>& starts, const std::vector<int32_t>& rows);
void region_columns(RowSpan sizes, uint32_t variant, int64_t* starts, uint32_t* owners);
}
