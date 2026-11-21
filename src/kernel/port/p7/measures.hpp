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
#include "port/p7/rows.hpp"
#include "bridge/window_area.hpp"
#include <string>

namespace davinci::port::p7 {
// The sum is a small scalar encoded in decimal so Python can receive an
// exact result even when the signed sum of int64 part areas exceeds int64.
std::string signed_area(const std::vector<api::PolygonSet*>& parts, const std::vector<i64>& signs);
bool signed_windows(const std::vector<api::PolygonSet*>& parts, const std::vector<i64>& signs,
                    const bridge::WindowGrid& grid, std::vector<i64>& out);
}  // namespace davinci::port::p7
