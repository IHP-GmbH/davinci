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
#include "port/stream/columns.hpp"
#include <array>

namespace davinci::port::p7 {
// Borrowed columns live only for the duration of a binding's compiled call.
struct TableView {
    const i64 *x, *y, *first, *sizes, *cell, *owner;
    i64 vertices, rows;
};
class TableColumns {
public:
    void bind(const void* const* fields, const i64* lengths);
    TableView read(std::vector<stream::StreamBuffer>& aligned) const;
private:
    std::array<const void*, 6> fields_{};
    i64 vertices_ = 0, rows_ = 0;
};
std::vector<i64> constant(i64 count, i64 value);
std::vector<u8> relation_union(const std::vector<const u8*>& columns, i64 n);
std::vector<u8> covered_bits(const u8* bits, i64 n, const i64* rows, i64 nr);
bool stream_needs_wide(const i64* x, const i64* y, i64 n, bool wide);
bool coordinates_fit(const i64* x, const i64* y, i64 n, i64 lo, i64 hi);
bool all_outside(const u8* bits, i64 n, const i64* rows, i64 nr);
std::vector<u8> byte_column(i64 n, u8 value);
std::vector<i64> bit_rows(const u8* bits, i64 n, u8 value);
bool boxes_contained(const i64* boxes, i64 n, const i64* own, i64 no,
                      const i64* rows);
std::vector<i64> signed_areas(const TableView& table);
bool has_placed_area(const TableView& table, const i64* mult, i64 nm);
bool flat_share_exceeded(const i64* mult, i64 nm, const i64* cells, i64 n,
                         const i64* flat, i64 nf, double share);

struct CellResolution { Rings pieces; std::vector<i64> flat; bool has_pieces = false; };
class CellCuts {
public:
    CellCuts(uint32_t key, const TableView& table, const i64* cut, i64 n,
              const TableView& partner, bool intersect);
    Rings queries;
    std::vector<i64> of_row;
    std::vector<i64> covered() const;
    CellResolution resolve(const u8* bits, i64 n) const;
    i64 count() const { return tried_.size(); }
private:
    struct Attempt { i64 row, qbegin, qend; Rings answer; };
    std::vector<Attempt> tried_;
    std::vector<i64> cut_;
};
}  // namespace davinci::port::p7
