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

#include "hier/resolve.hpp"
#include "port/p5/graph.hpp"
#include "port/p8/columns.hpp"

#include <array>
#include <cstring>
#include <span>
#include <stdexcept>

namespace davinci::port::p4 {

using Words = std::vector<std::int64_t>;

template<class T>
void snapshot(std::vector<T>& column, const T* source, std::size_t size) {
    column.resize(size);
    if (size) std::memcpy(column.data(), source, size * sizeof(T));
}

struct PlacementColumn {
    std::span<const std::int64_t> values;
    std::int64_t operator[](std::size_t i) const {
        if (i >= values.size())
            throw std::invalid_argument("edge projection: unequal placement columns");
        return values[i];
    }
};

struct ProjectionPlan {
    std::int64_t n_cells, top, n_single, n_array;
    PlacementColumn s_parent, s_ref_cell, s_ref_ct, s_dx, s_dy;
    PlacementColumn a_parent, a_ref_cell, a_ref_ct, a_x, a_y;
    PlacementColumn a_cols, a_rows, a_csx, a_csy, a_rsx, a_rsy;
};

// The buffers belong to exports pinned by the binding for this call.
struct ProjectionFields {
    std::array<std::span<const std::int64_t>, 16> columns;

    void bind(std::size_t i, const std::int64_t* data, std::size_t size) {
        columns.at(i) = {data, size};
    }

    ProjectionPlan plan(std::int64_t cells, std::int64_t top,
                        std::int64_t singles, std::int64_t arrays) const {
        return {cells, top, singles, arrays,
                {columns[0]}, {columns[1]}, {columns[2]}, {columns[3]}, {columns[4]},
                {columns[5]}, {columns[6]}, {columns[7]}, {columns[8]}, {columns[9]},
                {columns[10]}, {columns[11]}, {columns[12]}, {columns[13]}, {columns[14]}, {columns[15]}};
    }
};

inline p8::Buffers expression_columns(const Words& rows, int width, bool self_owned) {
    const auto n = static_cast<std::int64_t>(rows.size() / 4);
    const auto endpoint = [&](int c) {
        return p8::Column{n ? rows.data() + c : nullptr, n, 4 * sizeof(std::int64_t), p8::I64};
    };
    if (self_owned && width != p8::I64) {
        for (int c = 0; c < 4; ++c) {
            if (!p8::fits(endpoint(c), width))
                throw std::overflow_error("the route's answer has a coordinate that does not fit the run's int32 width");
        }
    }
    p8::Buffers columns;
    columns.reserve(5);
    columns.push_back(p8::sequence(n, p8::I64, 0, self_owned));
    for (int c = 0; c < 4; ++c)
        columns.push_back(p8::convert(endpoint(c), width, {}, false));
    return columns;
}

// The proof indexes logically concatenated operands. Owner and label splits
// are independent, matching concatenation even when their individual lengths differ.
class BothOperands {
public:
    BothOperands(const Words& left, const Words& right) : left_(left), right_(right) {}
    std::size_t size() const { return left_.size() + right_.size(); }
    std::int64_t operator[](std::size_t i) const {
        return i < left_.size() ? left_[i] : right_[i - left_.size()];
    }
private:
    std::span<const std::int64_t> left_, right_;
};

}  // namespace davinci::port::p4
