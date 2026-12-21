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
#include <string>
namespace davinci::port::p5 {
// Keep the submitted groups independent of later argument callbacks.
class NetGroups {
    std::vector<Column> groups_;
public:
    void begin_group() { groups_.emplace_back(); }
    void append(ColumnView values);
    Column remap(int64_t nets, int threads) const { return net_remap(nets, groups_, threads); }
};

struct Fraction { std::string numerator, denominator; double value = 0; };
struct Operand { Column area, perimeter; Fraction af, pf; };
struct Diode { Column area; Fraction factor; };
struct ValueColumn {
    std::string name;
    std::vector<double> values;
    std::vector<std::string> text;
    Column present;
    bool textual = false;
};
Column antenna_verdict(const Fraction& ratio, const Operand& gate, const Operand& metal,
                       const std::vector<Diode>& diodes, int64_t dbu, int threads);
std::vector<ValueColumn> antenna_values(const Fraction& ratio, const Operand& gate,
    const Operand& metal, const std::vector<Diode>& diodes, int64_t dbu,
    ColumnView selected, bool has_selected);
}  // namespace davinci::port::p5
