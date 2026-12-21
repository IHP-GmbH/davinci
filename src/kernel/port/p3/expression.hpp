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
#include "port/p3/column_owner.hpp"
#include "port/p8/numeric_props.hpp"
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
struct ExpressionProperties {
    std::vector<std::string> names;
    std::vector<uint8_t> types;
    void prepare(const p8::NumericProps& store);
    void bind(const p8::NumericProps& store, size_t slot, std::string name);
    std::string bind_native(const p8::NumericProps& store);
    std::vector<int64_t> evaluate(api::PolygonSet& region, const std::vector<ExprNode>& code,
        int root, double dbu, const p8::NumericProps& store, size_t original_rows);
};

struct PayloadMap {
    std::vector<int64_t> groups, labels, net_rows;
    void locate(api::PolygonSet& source, api::PolygonSet& merged, bool nets);
    void properties(const p8::NumericProps& source, int64_t count, p8::NumericProps& result) const;
    RowView net_indices() const { return net_rows; }
};

int64_t implicit_size(InputColumn& starts, InputColumn& sizes);
std::vector<int64_t> implicit_rows(InputColumn& starts, InputColumn& sizes, InputColumn& selected);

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
