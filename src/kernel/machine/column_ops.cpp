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

// Whole-column steps on the math interface (machine/column_ops.hpp).

#include "machine/column_ops.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace davinci::machine::math {
namespace {
std::atomic<Router*> installed{nullptr};
}  // namespace

// The installed run router, if any. O(1).
Router* active_router() { return installed.load(std::memory_order_acquire); }

// Swap the installed router. O(1).
Router* set_active_router(Router* router) { return installed.exchange(router, std::memory_order_acq_rel); }

// Bind the installed router, or make a CPU backend for this call. O(1).
ColumnOps::ColumnOps(int threads) : router_(active_router()) {
    if (!router_) {
#ifdef _OPENMP
        if (threads <= 0) threads = omp_get_max_threads();
#endif
        cpu_ = make_cpu_backend(threads > 0 ? threads : 1);
    }
}

// Sort through the router or the CPU backend. O(n log n).
void ColumnOps::sort_keys(std::int64_t* keys, std::int64_t n) {
    if (router_) { router_->sort_keys(keys, n, &last_); return; }
    std::string why;
    if (!cpu_->sort_keys(keys, n, why)) throw std::runtime_error("sort_keys: " + why);
    last_ = "cpu";
}

// Scan through the router or the CPU backend. O(n).
void ColumnOps::exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n) {
    if (router_) { router_->exclusive_scan(in, out, n, &last_); return; }
    std::string why;
    if (!cpu_->exclusive_scan(in, out, n, why)) throw std::runtime_error("exclusive_scan: " + why);
    last_ = "cpu";
}

// Row sums through the router or the CPU backend. O(rows + entries).
void ColumnOps::segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                              const std::int64_t* x, std::int64_t* y) {
    if (router_) { router_->segmented_sum(row_start, rows, column, x, y, &last_); return; }
    std::string why;
    if (!cpu_->segmented_sum(row_start, rows, column, x, y, why)) throw std::runtime_error("segmented_sum: " + why);
    last_ = "cpu";
}

// Component labels through the router or the CPU backend. O((vertices + edges) a(n)).
void ColumnOps::connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                                     std::uint32_t* labels) {
    if (router_) { router_->connected_components(vertices, pairs, edge_count, labels, &last_); return; }
    std::string why;
    if (!cpu_->connected_components(vertices, pairs, edge_count, labels, why))
        throw std::runtime_error("connected_components: " + why);
    last_ = "cpu";
}

// Index sort through the router or the CPU backend. O(n log n).
void ColumnOps::arg_sort(const std::vector<KeyColumn>& keys, std::int64_t n, std::int64_t* order) {
    if (router_) { router_->arg_sort_wide(keys.data(), static_cast<int>(keys.size()), n, order, &last_); return; }
    std::string why;
    if (!cpu_->arg_sort_wide(keys.data(), static_cast<int>(keys.size()), n, order, why))
        throw std::runtime_error("arg_sort: " + why);
    last_ = "cpu";
}

// Narrow index sort through the router or the CPU backend. O(n log n).
void ColumnOps::arg_sort(const std::vector<KeyColumn>& keys, std::int64_t n, std::uint32_t* order) {
    if (router_) { router_->arg_sort(keys.data(), static_cast<int>(keys.size()), n, order, &last_); return; }
    std::string why;
    if (!cpu_->arg_sort(keys.data(), static_cast<int>(keys.size()), n, order, why))
        throw std::runtime_error("arg_sort: " + why);
    last_ = "cpu";
}

// Sort a copy, keep the distinct values, then one binary search per row. O(n log n).
std::int64_t dense_ranks(ColumnOps& ops, const std::int64_t* values, std::int64_t n, std::int64_t* ranks) {
    if (n <= 0) return 0;
    std::vector<std::int64_t> distinct(values, values + n);
    ops.sort_keys(distinct.data(), n);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    const auto* first = distinct.data();
    const auto* last = first + distinct.size();
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < n; ++i) ranks[i] = std::lower_bound(first, last, values[i]) - first;
    return static_cast<std::int64_t>(distinct.size());
}

// One ArgSort over the columns in place; groups from sorted neighbours and one scan. O(n log n).
std::vector<std::int64_t> lexicographic_order(ColumnOps& ops, const std::vector<const std::int64_t*>& columns,
                                              std::int64_t n, std::vector<std::int64_t>* group,
                                              std::int64_t* groups) {
    std::vector<std::int64_t> order;
    if (n <= 0) {
        if (group) group->clear();
        if (groups) *groups = 0;
        return order;
    }
    if (columns.empty() || columns.size() > static_cast<std::size_t>(kMaxSortKeys))
        throw std::invalid_argument("lexicographic_order: 1 to 8 key columns");
    std::vector<KeyColumn> keys;
    for (const std::int64_t* column : columns) keys.push_back({column, 1});
    order.resize(static_cast<std::size_t>(n));
    ops.arg_sort(keys, n, order.data());
    if (!group && !groups) return order;
    // fresh[i]: the i-th sorted row differs from the one before on some column.
    std::vector<std::int64_t> fresh(static_cast<std::size_t>(n)), at(static_cast<std::size_t>(n));
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < n; ++i) {
        bool differs = i == 0;
        for (std::size_t c = 0; !differs && c < columns.size(); ++c)
            differs = columns[c][order[i]] != columns[c][order[i - 1]];
        fresh[i] = differs;
    }
    ops.exclusive_scan(fresh.data(), at.data(), n);
    if (group) {
        group->resize(static_cast<std::size_t>(n));
#pragma omp parallel for schedule(static)
        for (std::int64_t i = 0; i < n; ++i) (*group)[order[i]] = at[i] + fresh[i] - 1;
    }
    if (groups) *groups = at[n - 1] + fresh[n - 1];
    return order;
}

// One SegmentedSum per stretch of rows whose entries a uint32 column can index. O(rows + entries).
std::vector<std::int64_t> row_totals(ColumnOps& ops, const std::vector<std::int64_t>& row_start,
                                     const std::vector<std::int64_t>& values) {
    const auto rows = static_cast<std::int64_t>(row_start.size()) - 1;
    std::vector<std::int64_t> totals(static_cast<std::size_t>(std::max<std::int64_t>(rows, 0)), 0);
    if (rows <= 0) return totals;
    if (row_start.front() != 0 || row_start.back() != static_cast<std::int64_t>(values.size()))
        throw std::invalid_argument("row_totals: offsets do not span the values");
    constexpr std::int64_t stretch = std::int64_t{1} << 31;
    const std::int64_t widest = std::min<std::int64_t>(row_start.back(), stretch);
    std::vector<std::uint32_t> identity(static_cast<std::size_t>(widest));
    std::iota(identity.begin(), identity.end(), 0u);
    std::vector<std::int64_t> local;
    for (std::int64_t first = 0; first < rows;) {
        // The longest run of rows from `first` whose entries fit the identity column.
        const std::int64_t base = row_start[first];
        const auto limit = std::upper_bound(row_start.begin() + first + 1, row_start.end(), base + widest);
        std::int64_t last = static_cast<std::int64_t>(limit - row_start.begin()) - 1;  // rows [first, last)
        if (last <= first) throw std::overflow_error("row_totals: one row has more than 2^31 entries");
        local.assign(row_start.begin() + first, row_start.begin() + last + 1);
        for (auto& start : local) start -= base;
        ops.segmented_sum(local.data(), last - first, identity.data(), values.data() + base, totals.data() + first);
        first = last;
    }
    return totals;
}

}  // namespace davinci::machine::math
