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
namespace davinci::port::p8 {
void gather_properties(const std::vector<std::vector<double>>& numbers,
                       const std::vector<std::vector<std::string>>& text,
                       const std::vector<std::vector<uint8_t>>& present,
                       int64_t size, Column rows,
                       std::vector<std::vector<double>>& out_numbers,
                       std::vector<std::vector<std::string>>& out_text,
                       std::vector<std::vector<uint8_t>>& out_present);
std::string escape_note_text(const std::string& text);
Buffers pack_note_rows(const std::vector<std::vector<std::string>>& items, Column rows, bool subset);
std::shared_ptr<Buffer> note_buffer(Column values, int type, const std::vector<int64_t>& shape, const std::vector<int64_t>& strides, int64_t width, bool swapped);

Buffers pack_encoded(const std::vector<std::string>& encoded, Column counts, Column kinds, bool has_kinds);
Buffers tagged_notes(const std::vector<std::string>& names, const std::vector<Column>& numbers,
                     const std::vector<std::vector<std::string>>& strings,
                     const std::vector<std::vector<uint8_t>>& present,
                     const std::vector<int>& kinds, int64_t count, Column rows, bool subset);
Buffers pack_selected(const std::vector<std::string>& encoded, Column counts, Column kinds, bool has_kinds, Column rows, bool subset);
Buffers plain_notes(const std::vector<std::string>& values, const std::vector<uint8_t>& present, Column rows, bool subset);
std::vector<std::string> select_strings(const std::vector<std::string>& values, Column rows);
}
