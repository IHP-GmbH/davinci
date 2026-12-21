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
#include "../core/hierarchy/owner_view.hpp"
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace davinci::port::p4 { class PairPayload; }

namespace davinci::port::p8 {
enum Type { Bool, U8, I32, U32, I64, U64, F64, I8, I16, U16 };
struct Column {
    const void* data = nullptr;
    int64_t size = 0;
    int64_t stride = 0;
    int type = I64;
    int64_t integer(int64_t row) const;
    double real(int64_t row) const;
};
struct Buffer {
    std::vector<int64_t> words;
    int64_t size = 0;
    int type = I64;
    Buffer(int64_t n, int t);
    void* data() { return words.data(); }
    int64_t integer(int64_t row) const;
    void put(int64_t row, int64_t value);
};
// P8 buffers have fixed storage once published. The aliasing owner pins that
// allocation, and admission checks the generation before exposing its address.
hierarchy::TypedSpan buffer_span(const std::shared_ptr<Buffer>& buffer);
Column admitted_column(const hierarchy::CheckedView& view);
Column buffer_column(const Buffer& buffer);
Column false_column(int64_t size) noexcept;
std::shared_ptr<Buffer> native_byte_order(Column column);
using Buffers = std::vector<std::shared_ptr<Buffer>>;
std::shared_ptr<Buffer> convert(Column col, int type, Column rows, bool gather);
// Column copies since load long enough for a thread team (one thread a 65,536 rows: from 131,072
// rows), whatever threads the process has -- tests.
int64_t convert_teams();
// Write the zero-based int64 sequence directly into a caller-owned column.
void sequence(int64_t* rows, int64_t n);
std::shared_ptr<Buffer> sequence(int64_t n, int type, int64_t value, bool increment);
std::shared_ptr<Buffer> offsets(Column sizes);
int64_t reduction(Column col, bool unique);
bool fits(Column col, int type);
Buffers polygon_facts(Column x, Column y, Column sizes);
Buffers gather_rings(Column x, Column y, Column sizes, Column rows);
Buffers local_boxes(Column x, Column y, Column sizes, Column variant, int64_t n);
Buffers graph_columns(Column cell, Column child_variant, Column parent_variant);
Buffers graph_info(Column child, Column parent, int64_t n, Column tops);
std::shared_ptr<Buffer> scoped_rows(Column reachable, Column cell, Column variant);
Buffers matrix_info(Column angle, Column mag, Column mirror, Column cell, int64_t n);
std::shared_ptr<Buffer> checked_rows(Column rows, int64_t size);
std::shared_ptr<Buffer> top_rows(Column child, int64_t n);
int64_t maximum(Column col);
std::shared_ptr<Buffer> name_rows(const std::vector<std::string>& names, const std::string& wanted);
Buffers split_packed_pairs(const p4::PairPayload& pairs, int64_t size, int type, const Column* rows, int side, bool gather);
Buffers split_pairs(const std::vector<Column>& columns, Column symmetric, Column rows, int side);
Buffers transform_points(Column x, Column y, double degrees, double mag, bool mirror, int64_t dx, int64_t dy);
std::shared_ptr<Buffer> rounded_column(Column col, int type, bool up, Column has, bool masked);
Buffers box_ring(const std::vector<int64_t>& coords, int type);
bool equal_columns(Column a, Column b);
int first_box_outside(const Buffers& boxes, int64_t bound);
bool inside_label_window(Column values, int64_t bound);
bool invariant(Column angle, Column mag, bool ortho, bool norot, bool unit);
Buffers point_boxes(Column x, Column y, int64_t left, int64_t bottom, int64_t right, int64_t top);
std::shared_ptr<Buffer> missing_column(int64_t size);
std::shared_ptr<Buffer> numpy_take(Column column, Column rows, int type);
Buffers implicit_edges(Column x, Column y, Column offsets, Column rows);
std::shared_ptr<Buffer> zip_points(Column x, Column y);
Buffers dense_entries(const std::vector<Column>& entries, Column q, Column mirror, Column ortho);
Buffers reverse_rings(Column x, Column y, Column sizes);
std::shared_ptr<Buffer> area_weights(const std::vector<Column>& columns, int64_t count, int64_t top);
std::shared_ptr<Buffer> stable_order(Column keys);
std::vector<int64_t> union_boxes(const std::vector<std::vector<int64_t>>& boxes);
Buffers cell_box_seed(const std::vector<Column>& boxes, const std::vector<Column>& variants);
// Write the calibration pattern in bounded blocks; report syscall errors to the interface.
struct ProbeWrite {
    int64_t nanoseconds = 0;
    int error = 0;
};
ProbeWrite write_probe(int fd, int64_t bytes, int64_t block_size);
}
