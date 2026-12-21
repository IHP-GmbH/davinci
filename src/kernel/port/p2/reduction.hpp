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
#include "port/p2/operations.hpp"
#include "port/p2/row_columns.hpp"
#include "port/p8/numeric_props.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>
namespace davinci::port::p2 {
using GroupCounts = std::array<uint64_t, 5>;
GroupCounts merge_group_work(bool reset);
uint64_t contributor_walks(bool reset);
std::unique_ptr<api::PolygonSet> merge_groups(api::PolygonSet& source, ContributorGroups& groups);
ContributorGroups walk_contributors(api::PolygonSet& source, api::PolygonSet& result, bool component_last);
void export_group_rows(const ContributorGroups& groups, int32_t* dest) noexcept;
void export_property_numbers(p8::Column source, double* dest);
void reduce_properties(const p8::NumericProps& source, const ContributorGroups& groups, p8::NumericProps& out);
void reduce_property(const p8::NumericProps& source, size_t slot, bool textual, const ContributorGroups& groups,
                     p8::NumericProps& out, size_t dest);
std::vector<int64_t> ring_hole_counts(RowSpan x, RowSpan y, RowSpan sizes);
// Per group (rows[start[g] .. start[g + 1]), ContributorGroups' column) the
// largest value of its rows; NaN / not found where it has none.
std::vector<double> reduce_numbers(const std::vector<double>& values,
                                  const std::vector<int64_t>& start, const std::vector<int32_t>& rows);
void reduce_strings(const std::vector<std::string>& values,const std::vector<uint8_t>& present,
                    const std::vector<int64_t>& start, const std::vector<int32_t>& rows,
                    std::vector<std::string>& output,std::vector<uint8_t>& found);
}
