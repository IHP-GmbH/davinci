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

// WHOLE-COLUMN EXPRESSION EVALUATION, shared by the row predicates (p2
// split_if, p3 selected_if). The release before evaluated a predicate NODE BY
// NODE over whole columns (python/davinci/expressions.py at 7e98fa4d, _eval
// 731-959): every node is one element-wise pass over all rows, and a node
// whose inputs are all constants is computed once and kept as a scalar. The
// callers supply their own value rules (types, truth, operators); this is the
// column machinery and the work counter both share.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

namespace davinci::port::expression_columns {

// Whole-column node evaluations since load, both callers together -- for
// scaling tests: it does not grow with the rows.
inline std::atomic<int64_t> node_passes{0};

// Run `f(r)` for every row in one parallel pass; the first exception wins.
template<class F> void each_row(size_t n, F f) {
    std::exception_ptr failure;
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < static_cast<int64_t>(n); ++r) {
        try { f(static_cast<size_t>(r)); }
        catch (...) {
#pragma omp critical(expression_columns_row_error)
            { if (!failure) failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
}

// One node's values over every row: a column, or one scalar standing for all
// rows (a constant, and anything computed from constants only).
template<class V> struct NodeColumn {
    bool scalar = true;
    V one{};
    std::vector<V> rows;
    const V& at(size_t r) const { return scalar ? one : rows[r]; }
};

// One node's pass: `row_value(r)` once when every input is scalar, else once
// per row in one parallel pass. Counts one node pass.
template<class V, class F> void node_pass(NodeColumn<V>& out, size_t n, bool scalar, F row_value) {
    node_passes.fetch_add(1, std::memory_order_relaxed);
    if (scalar) { out.scalar = true; out.one = row_value(size_t{0}); out.rows.clear(); return; }
    out.scalar = false;
    out.rows.assign(n, V{});
    each_row(n, [&](size_t r) { out.rows[r] = row_value(r); });
}

}  // namespace davinci::port::expression_columns
