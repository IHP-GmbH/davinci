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
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace davinci::port::p3 {
struct ExprNode {
    std::string kind, text;
    double number = 0;
    std::vector<int> children;
};
// Predicates evaluated on typed numeric columns (every node numeric) and on the general
// number-or-string columns, since load -- for the tests.
inline std::atomic<int64_t> numeric_runs{0}, general_runs{0};
inline int64_t expression_runs(bool numeric, bool reset) {
    auto& runs = numeric ? numeric_runs : general_runs;
    return reset ? runs.exchange(0) : runs.load();
}
std::vector<int64_t> expression(api::PolygonSet& set, const std::vector<ExprNode>& nodes,
    int root, double dbu, const std::vector<std::string>& names,
    const std::vector<std::vector<double>>& values,
    const std::vector<std::vector<std::string>>& strings,
    const std::vector<uint8_t>& is_string, const std::vector<std::vector<uint8_t>>& present);
}
