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

// Per-column operations on the existing property store.
void append_numbers(std::vector<double>& out, size_t count, const std::vector<double>* values);
void append_text(std::vector<std::string>& out, std::vector<uint8_t>& present, size_t count,
                 const std::vector<std::string>* text, const std::vector<uint8_t>* valid);
void check_groups(const int64_t* groups, size_t count, int64_t n_group);
void max_numbers(const std::vector<double>& values, const int64_t* groups,
                 size_t count, size_t n_group, std::vector<double>& out);
void max_text(const std::vector<std::string>& values, const std::vector<uint8_t>& valid,
              const int64_t* groups, size_t count, size_t n_group,
              std::vector<std::string>& out, std::vector<uint8_t>& present);
std::vector<int64_t> first_contributors(const std::vector<int64_t>& groups,
                                        const std::vector<int64_t>& labels);
void masked_numbers(const double* values, const uint8_t* mask, std::vector<double>& out);
void import_numbers(Column values, std::vector<double>& out);
Buffers tagged_store(const std::vector<std::string>& names, const std::vector<size_t>& slots,
                     const std::vector<int>& kinds, const std::vector<std::vector<double>>& numbers,
                     const std::vector<std::vector<std::string>>& text,
                     const std::vector<std::vector<uint8_t>>& present, int64_t size, Column rows, bool subset);
size_t next_invalid_text(const std::vector<std::string>& values, size_t first);
bool valid_text(const std::vector<std::string>& values);
}
