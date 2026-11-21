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

// WHOLE-COLUMN STEPS FOR KERNELS, built on the math interface (machine/math.hpp).
//
// A kernel that sorts, scans or reduces whole columns calls these instead of writing its own
// loops, so every such step runs on the backend the run's router chooses (the CPU backend when
// no router is installed, or for a call no other backend takes).
//
//   ColumnOps             the routed operations: the installed run router, else a CPU backend
//   dense_ranks           each value's rank among the column's distinct values (one SortKeys)
//   lexicographic_order   the stable order of rows by several int64 columns (one ArgSort) --
//                         the whole-layer sort a lexicographic argsort was, with no per-row work
//   row_totals            per-row sums of a row-contiguous column (one SegmentedSum)
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "machine/math.hpp"

namespace davinci::machine::math {

// The router whole-column kernels route through; nullptr when none is installed. Set by the
// interface for a run (non-owning: the owner clears it before the router is destroyed).
Router* active_router();
// Install `router` as the run's router (nullptr clears). Returns the previous one.
Router* set_active_router(Router* router);

// The routed operations of one kernel call.
class ColumnOps {
public:
    // `threads` sizes the CPU backend used when no router is installed (0: OpenMP's default).
    explicit ColumnOps(int threads = 0);
    ColumnOps(const ColumnOps&) = delete;
    ColumnOps& operator=(const ColumnOps&) = delete;

    // Sort n int64 keys ascending in place.
    void sort_keys(std::int64_t* keys, std::int64_t n);
    // out[i] = in[0] + ... + in[i - 1], modulo 2^64.
    void exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n);
    // y[r] = sum over row r's CSR entries of x[column[k]], modulo 2^64.
    void segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                       const std::int64_t* x, std::int64_t* y);
    // labels[v] = the smallest vertex of v's component over the undirected pairs
    // (pairs[2e], pairs[2e + 1]); vertices <= UINT32_MAX.
    void connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                              std::uint32_t* labels);
    // order = 0..n-1 by (keys..., row): the stable lexicographic index sort (ArgSort).
    void arg_sort(const std::vector<KeyColumn>& keys, std::int64_t n, std::int64_t* order);
    // The same order as uint32 indices (n <= UINT32_MAX): half the order's memory.
    void arg_sort(const std::vector<KeyColumn>& keys, std::int64_t n, std::uint32_t* order);
    // The backend that answered the last call ("cpu", an OpenCL device id, ...).
    const std::string& last_backend() const { return last_; }

private:
    Router* router_;
    std::unique_ptr<Backend> cpu_;
    std::string last_;
};

// ranks[i] = the rank of values[i] among the distinct values (0 = the smallest); returns their
// count. One SortKeys of a copy, one unique pass, one binary search per row. O(n log n).
std::int64_t dense_ranks(ColumnOps& ops, const std::int64_t* values, std::int64_t n, std::int64_t* ranks);

// The rows 0..n-1 ordered by (columns[0], columns[1], ...) ascending, ties by row index (a
// stable lexicographic argsort): ONE ArgSort over the columns read in place (at most
// kMaxSortKeys), no key packed or copied. `group` (optional) receives each row's group: equal
// groups = equal rows on every column, dense from 0 in sorted order; `groups` (optional) their
// count -- from one comparison of sorted neighbours and one ExclusiveScan. O(n log n).
std::vector<std::int64_t> lexicographic_order(ColumnOps& ops, const std::vector<const std::int64_t*>& columns,
                                              std::int64_t n, std::vector<std::int64_t>* group = nullptr,
                                              std::int64_t* groups = nullptr);

// totals[r] = sum of values[row_start[r] .. row_start[r + 1]), modulo 2^64: one SegmentedSum over
// the identity incidence (a uint32 column per entry). Callers guarantee the sums cannot wrap.
std::vector<std::int64_t> row_totals(ColumnOps& ops, const std::vector<std::int64_t>& row_start,
                                     const std::vector<std::int64_t>& values);

}  // namespace davinci::machine::math
