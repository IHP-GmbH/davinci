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
#include <cstdint>
#include <string>
#include <vector>
namespace davinci::port::p4 {
std::vector<double> measure(p5::ColumnView x, p5::ColumnView y,
    p5::ColumnView sizes, p5::ColumnView offsets, std::int64_t n,
    const std::string& key, std::int64_t dbu);
}
