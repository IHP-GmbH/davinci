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
namespace davinci::port::p6 {
std::string fixed3(const std::string& numerator, const std::string& denominator);
std::vector<int64_t> polygon_boxes(p5::ColumnView rings, p5::ColumnView vertices,
    p5::ColumnView x, p5::ColumnView y, int64_t count);
std::vector<std::string> local_notes(const double* num, const double* den,
    const double* lo, const double* hi, const double* mode,
    const int64_t* x1, const int64_t* y1, const int64_t* x2, const int64_t* y2,
    int64_t count, int64_t dbu);
std::vector<std::string> global_notes(double x1,double y1,double x2,double y2,
    double chip,double layer,double ratio,double limit,bool minimum);
}
