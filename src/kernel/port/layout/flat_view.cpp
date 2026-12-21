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
#include "port/layout/flat_view.hpp"

#include "checks/parallel.hpp"
#include <exception>
#include <stdexcept>

namespace davinci::port::layout {
namespace {

// The failure of the lowest row over a parallel pass: exceptions never cross a worker boundary, and
// the one kept is the one a sequential pass would have thrown first.
struct FirstFailure {
    int64_t row = INT64_MAX;
    std::exception_ptr error;
    void note(int64_t at, std::exception_ptr e) {
        if (at < row) {
            row = at;
            error = std::move(e);
        }
    }
};

template <class Row>
FirstFailure over_rows(int64_t n, __int128* total, Row&& row) {
    FirstFailure first;
    const int threads = checks::detail::threads_for(n, checks::detail::kTeamGrain, omp_get_max_threads());
    #pragma omp parallel num_threads(threads) if(threads > 1)
    {
        FirstFailure mine;
        __int128 sum = 0;
        #pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; ++i) {
            if (mine.error) continue;
            try {
                sum += row(i);
            } catch (...) {
                mine.note(i, std::current_exception());
            }
        }
        #pragma omp critical(davinci_flat_view_rows)
        {
            if (total) *total += sum;
            if (mine.error) first.note(mine.row, mine.error);
        }
    }
    return first;
}

} // namespace

p8::Buffers own_columns(const std::vector<p8::Column>& columns) {
    p8::Buffers out;
    out.reserve(columns.size());
    for (const auto& column : columns) out.push_back(p8::convert(column, column.type, {}, false));
    return out;
}

void check_cell_gather(p8::Column cells, p8::Column variants) {
    const auto first = over_rows(variants.size, nullptr, [&](int64_t i) -> int64_t {
        const auto row = variants.integer(i);
        if (row < 0 || row >= cells.size) throw std::out_of_range("column row outside bounds");
        return cells.integer(row);
    });
    if (first.error) std::rethrow_exception(first.error);
}

int64_t weighted_count(p8::Column cells, p8::Column weights, p8::Column variants) {
    __int128 total = 0;
    const auto first = over_rows(variants.size, &total, [&](int64_t i) -> int64_t {
        const auto cell = cells.integer(variants.integer(i));
        if (cell < 0 || cell >= weights.size) throw std::out_of_range("column row outside bounds");
        return weights.integer(cell);
    });
    if (first.error) std::rethrow_exception(first.error);
    if (total > INT64_MAX || total < INT64_MIN) throw std::overflow_error("sum overflow");
    return static_cast<int64_t>(total);
}

} // namespace davinci::port::layout
