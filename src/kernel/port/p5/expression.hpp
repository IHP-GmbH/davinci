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
#include <map>
#include <string>
namespace davinci::port::p5 {
struct Expr {
    std::string kind, text;
    double number = 0;
    std::vector<Expr> children;
    Expr& append() { return children.emplace_back(); }
};
struct Value { std::vector<double> numbers; std::vector<std::string> strings; bool textual = false; bool object_kind = false; Column string_mask; };
struct NetMeasure { std::string name; Column area, boundary; };
struct ExpressionResult { std::map<std::string, Value> written; Column skipped; };
ExpressionResult evaluate_nets(const Expr& program, ColumnView net, ColumnView area,
    ColumnView boundary, const std::vector<NetMeasure>& secondary, int64_t dbu,
    const std::map<std::string, Value>& variables);
void property_text(const std::vector<std::string>& values, ColumnView mask, ColumnView ids,
                   std::vector<std::string>& text, std::vector<uint8_t>& present);
void check_property_rows(ColumnView ids, size_t count);
void property_numbers(const double* values, ColumnView mask, ColumnView ids, double* out);
void import_variable(p8::Column input, Value& out);
void gather_property_numbers(p8::Column input, ColumnView mask, ColumnView ids, double* out);
bool prepare_written(const Value& value, std::vector<double>& numbers, std::vector<std::string>& text,
                     std::vector<uint8_t>& present);
Column lookup_keys(ColumnView keys, ColumnView ids);
bool same_rings(ColumnView ax, ColumnView ay, ColumnView as,
                 ColumnView bx, ColumnView by, ColumnView bs);
}  // namespace davinci::port::p5
