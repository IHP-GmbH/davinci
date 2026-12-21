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
#include "port/p8/numeric_props.hpp"
#include "port/p5/graph.hpp"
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
// The caller interns syntax identifiers with the language's name equality.
class ExpressionProgram {
public:
    std::vector<ExpressionColumn> columns;
    void property(const p8::NumericProps& store, size_t slot);
    void properties(const p8::NumericProps& store);
    void argument(size_t symbol, ExpressionColumn* value);
    int64_t reference(int64_t symbol);
    int64_t lower(ExpressionNode& syntax);
    std::vector<int64_t> run(api::PolygonSet& source, int64_t dbu, bool rejected) const;
    // run(source, dbu, false) and run(source, dbu, true) from ONE evaluation.
    std::pair<std::vector<int64_t>, std::vector<int64_t>> partition(api::PolygonSet& source, int64_t dbu) const;
private:
    struct Binding { int64_t local = -1, column = -1; };
    std::vector<Binding> symbols_;
    std::vector<ExpressionNode> nodes_;
    Binding& binding(size_t symbol);
};
void variable_numbers(ExpressionColumn& out, p8::Column values, size_t count, bool scalar);
size_t variable_unicode(ExpressionColumn& out, const char* data, ptrdiff_t stride,
                        size_t characters, size_t count, bool swapped);

void image_columns(std::vector<ExpressionColumn>& columns, size_t first,
                   p5::ColumnView original);
// Work counters since load: (whole-column node evaluations of both row
// predicates, edges handed to the whole-layer perimeter pass) -- for scaling
// tests: the first does not grow with the rows.
std::pair<int64_t, int64_t> expression_work();
std::vector<int64_t> expression_rows(api::PolygonSet& source,
                                    const std::vector<ExpressionNode>& program,
                                    const std::vector<ExpressionColumn>& columns,
                                    int64_t dbu, bool rejected);
// The kept rows and the rejected rows, ascending, of one evaluation (the
// rejected are every other row: expression_rows' two answers).
std::pair<std::vector<int64_t>, std::vector<int64_t>> expression_partition(
    api::PolygonSet& source, const std::vector<ExpressionNode>& program,
    const std::vector<ExpressionColumn>& columns, int64_t dbu);
}
