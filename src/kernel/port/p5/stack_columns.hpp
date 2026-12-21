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

#include "port/p5/graph.hpp"
#include "port/p8/columns.hpp"

namespace davinci::port::p5 {

using WordSpan = std::span<const int64_t>;
bool first_key_positions(const Column& keys, Column& order);
bool local_endpoints(const Column& involved, const Column& keys, Column& local);
bool bounds_counts(p8::Column bounds, Column& counts);
bool in_range(WordSpan values, int64_t low, int64_t high);
void net_sizes(WordSpan sizes, int64_t vertices);
std::pair<uint64_t, uint64_t> ring_count(const Column& lengths);
bool layer_ends(const Column& lengths, int64_t first, Column& ends);
int64_t weighted_count(WordSpan owners, WordSpan cells, WordSpan multiplicity);
void projection_starts(WordSpan counts, int64_t* starts);
void concat_columns(const std::vector<p8::Column>& columns, bool boolean,
                    Column& values, std::vector<uint8_t>& flags);
Column torn_layers(p8::Column torn, p8::Column bounds, size_t layers);
Column torn_source_layers(p8::Column torn, const Column& counts, const std::vector<uint8_t>& present);
bool stack_rows(ColumnView labels, ColumnView source, int64_t rows, bool force,
                Column& stored, std::vector<uint8_t>& split);

}  // namespace davinci::port::p5
