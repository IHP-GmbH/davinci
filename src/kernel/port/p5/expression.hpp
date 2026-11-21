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
#include <map>
#include <string>
namespace davinci::port::p5 {
struct Expr { std::string kind, text; double number = 0; std::vector<Expr> children; };
struct Value { std::vector<double> numbers; std::vector<std::string> strings; bool textual = false; bool object_kind = false; Column string_mask; };
struct NetMeasure { std::string name; Column area, boundary; };
struct ExpressionResult { std::map<std::string, Value> written; Column skipped; };
ExpressionResult evaluate_nets(const Expr& program, ColumnView net, ColumnView area,
    ColumnView boundary, const std::vector<NetMeasure>& secondary, int64_t dbu,
    const std::map<std::string, Value>& variables);
Column lookup_keys(ColumnView keys, ColumnView ids);
bool same_rings(ColumnView ax, ColumnView ay, ColumnView as,
                 ColumnView bx, ColumnView by, ColumnView bs);
}  // namespace davinci::port::p5
