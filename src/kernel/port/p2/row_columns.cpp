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

#include "port/p2/row_columns.hpp"
#include "machine/column_ops.hpp"

#include <algorithm>
#include <ranges>
#include <stdexcept>

namespace davinci::port::p2 {
bool join_indices(RowSpan left, RowSpan right, int64_t* out) noexcept {
    // Only equal heads across the streams refuse the join. Keep each tail verbatim.
    auto a = left.begin();
    auto b = right.begin();
    while (a != left.end() && b != right.end()) {
        if (*a == *b) return false;
        *out++ = *a < *b ? *a++ : *b++;
    }
    if (a != left.end()) std::copy(a, left.end(), out);
    if (b != right.end()) std::copy(b, right.end(), out);
    return true;
}

void check_windows(RowSpan sizes, RowSpan starts, int64_t vertices) {
    const auto rows = std::views::iota(size_t{0}, sizes.size());
    if (std::ranges::any_of(rows, [&](size_t i) { return sizes[i] < 0 || starts[i] < 0; }))
        throw std::invalid_argument("polygon sizes/starts cannot be negative");
    if (std::ranges::any_of(rows, [&](size_t i) {
            return starts[i] > vertices || sizes[i] > vertices - starts[i];
        }))
        throw std::invalid_argument("polygon window lies outside the vertex columns");
    if (std::ranges::any_of(rows, [&](size_t i) { return i && starts[i] < starts[i-1] + sizes[i-1]; }))
        throw std::invalid_argument("polygon windows must be ordered and non-overlapping");
}

void edge_columns(RowSpan x1, RowSpan y1, RowSpan x2, RowSpan y2, int64_t* table) {
    #pragma omp simd
    for (size_t i = 0; i < x1.size(); ++i) {
        table[4*i] = x1[i];
        table[4*i+1] = y1[i];
        table[4*i+2] = x2[i];
        table[4*i+3] = y2[i];
    }
}

void compose_rows(RowSpan parent, RowSpan within, int64_t* out) {
    const auto end = std::copy(within.begin(), within.end(), out);
    if (std::any_of(out, end, [&](int64_t row) { return row < 0 || static_cast<uint64_t>(row) >= parent.size(); }))
        throw std::out_of_range("row position outside its owner");
    std::transform(out, end, out, [&](int64_t row) { return parent[row]; });
}

void join_column(RowSpan left, RowSpan right, bool keep, int64_t* out) {
    if (keep) {
        auto next = std::copy(left.begin(), left.end(), out);
        std::copy(right.begin(), right.end(), next);
    } else {
        std::fill_n(out, left.size() + right.size(), 0);
    }
}

void pack_edges(const int64_t* table, RowSpan variants, int64_t variant_count,
                int64_t* x, int64_t* y, int64_t* starts, int64_t* sizes) {
    if (std::ranges::any_of(variants, [&](int64_t v) { return v < 0 || v > UINT32_MAX || v >= variant_count; }))
        throw std::invalid_argument("edge variant outside its registry");
    #pragma omp simd
    for (size_t i = 0; i < variants.size(); ++i) {
        x[2*i] = table[4*i];
        y[2*i] = table[4*i+1];
        x[2*i+1] = table[4*i+2];
        y[2*i+1] = table[4*i+3];
        starts[i] = 2*i;
        sizes[i] = 2;
    }
}

void unpack_edges(RowSpan x, RowSpan y, int64_t n, int64_t* table) {
    if (static_cast<size_t>(n) > std::min(x.size(), y.size()) / 2)
        throw std::out_of_range("Out of bounds on buffer access (axis 0)");
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) {
        table[4*i] = x[2*i];
        table[4*i+1] = y[2*i];
        table[4*i+2] = x[2*i+1];
        table[4*i+3] = y[2*i+1];
    }
}

int64_t window_offsets(RowSpan starts, RowSpan sizes, int64_t vertices, std::vector<RingWindow>& windows) {
    windows.resize(sizes.size() + 1);
    // This exclusive scan must stop at the first invalid window or overflowing
    // addition. The routed scan wraps and cannot report that first failure.
    int64_t total = 0;
    const auto rows = std::views::iota(size_t{0}, sizes.size());
    std::ranges::for_each(rows, [&](size_t i) {
        const int64_t start = starts[i], size = sizes[i];
        if (size < 0 || start < 0 || start > vertices || size > vertices - start)
            throw std::invalid_argument("ring window outside its vertices");
        if (size > INT64_MAX - total)
            throw std::overflow_error("ring stream exceeds the index width");
        windows[i] = {start, total};
        total += size;
    });
    windows.back() = {0, total};
    return total;
}

void gather_windows(RowSpan x, RowSpan y, const std::vector<RingWindow>& windows, int64_t* out_x, int64_t* out_y) {
    // The checked destinations partition the packed output, including empty
    // slices. Read only the saved descriptors after allocating that output.
    const auto rows = std::views::iota(size_t{0}, windows.size() - 1);
    std::ranges::for_each(rows, [&](size_t i) {
        const auto [source, destination] = windows[i];
        const int64_t size = windows[i+1].destination - destination;
        if (size) {
            std::copy_n(x.data() + source, size, out_x + destination);
            std::copy_n(y.data() + source, size, out_y + destination);
        }
    });
}

std::vector<int64_t> membership_positions(RowSpan values, RowSpan members, bool negate) {
    // One binary-search level for the whole column at a time. Use the same
    // midpoints as the binding, even for unvalidated member order.
    std::vector<int64_t> lo(values.size(), 0), hi(values.size(), members.size());
    for (size_t width = members.size(); width && !values.empty(); width /= 2) {
        #pragma omp simd
        for (size_t i = 0; i < values.size(); ++i) {
            if (lo[i] < hi[i]) {
                const int64_t mid = lo[i] + (hi[i] - lo[i]) / 2;
                if (members[mid] < values[i]) lo[i] = mid + 1;
                else hi[i] = mid;
            }
        }
    }
    #pragma omp simd
    for (size_t i = 0; i < values.size(); ++i) {
        const auto pos = static_cast<size_t>(lo[i]);
        const bool found = pos < members.size() && members[pos] == values[i];
        lo[i] = found != negate ? static_cast<int64_t>(i) : -1;
    }
    std::erase(lo, -1);
    return lo;
}

std::vector<int64_t> first_members(const std::vector<int64_t>& starts, const std::vector<int32_t>& rows) {
    std::vector<int64_t> result(starts.size() - 1);
    if (std::adjacent_find(starts.begin(), starts.end()) != starts.end())
        throw std::invalid_argument("merged polygon has no contributing source");
    std::transform(starts.begin(), starts.end() - 1, result.begin(), [&](int64_t i) { return rows[i]; });
    return result;
}

void region_columns(RowSpan sizes, uint32_t variant, int64_t* starts, uint32_t* owners) {
    if (sizes.empty()) return;
    machine::math::ColumnOps{}.exclusive_scan(sizes.data(), starts, sizes.size());
    std::fill_n(owners, sizes.size(), variant);
}
}
