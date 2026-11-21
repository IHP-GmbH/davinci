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
#include "api/polygon_set.hpp"
#include <string>
#include <utility>
#include <vector>
namespace davinci::port::p2 {
struct ExpressionNode {
    std::string op, text;
    double number = 0;
    int64_t column = -1;
    std::vector<int64_t> inputs;
};
struct ExpressionColumn {
    bool text_kind = false;
    bool text_numeric = false;
    std::vector<double> numbers;
    std::vector<std::string> strings;
    std::vector<uint8_t> present;
};
void image_columns(std::vector<ExpressionColumn>& columns, size_t first,
                   const std::vector<int64_t>& original);
// Work counters since load: (whole-column node evaluations of both row
// predicates, edges handed to the whole-layer perimeter pass) -- for scaling
// tests: the first does not grow with the rows.
std::pair<int64_t, int64_t> expression_work();
std::vector<int64_t> expression_rows(api::PolygonSet& source,
                                    const std::vector<ExpressionNode>& program,
                                    const std::vector<ExpressionColumn>& columns,
                                    int64_t dbu, bool rejected);
}
