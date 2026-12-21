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

#include <array>
#include <cstdlib>
#include <memory>
#include <utility>

#include "machine/math.hpp"

namespace davinci::machine::math {

std::pair<std::string, std::string> router_forms(const ResourceBudget& budget, const Router& router,
                                                 bool lane, bool allow_cpu_lane, double scale);
std::string router_sort_keys(Router* router, std::int64_t* private_keys, std::int64_t n);
std::pair<bool, bool> npu_window_sum_exact(const std::int64_t* grid, const WindowSpec& spec);

// Recheck borrowed graph inputs when coercing a backend id ran caller code.
void check_csr(const std::int64_t* starts, std::int64_t start_count, const std::uint32_t* columns,
               std::int64_t entries, std::int64_t value_count, bool ids_fit);
void check_vertices(std::int64_t n, const std::uint32_t* edges, std::int64_t edge_values, bool ids_fit);

// Inspect an output allocation failure in the calling thread's exception handler.
bool router_allocation_failure(std::int64_t& rows, std::int64_t& cols, const char*& dtype) noexcept;

// Borrow views of the key columns while their caller holds the input buffers.
class RouterKeys {
public:
    void table(const std::int64_t* data, std::int64_t rows, std::int64_t cols);
    void append(const std::int64_t* data, std::int64_t rows);
    void require_columns() const;

private:
    friend class RouterArray;
    std::array<KeyColumn, kMaxSortKeys> columns_{};
    std::int64_t rows_ = 0;
    int count_ = 0;  // Saturates one past the router's limit.
    int unaligned_count_ = 0;
    const void* unaligned_table_ = nullptr;
    std::unique_ptr<std::int64_t[]> aligned_storage_;
    void align_columns();
};

// A single call's writable result. An exported array pins this allocation.
class RouterArray {
public:
    std::int64_t rows = 0;
    std::int64_t cols = -1;  // A negative column count denotes a vector.
    bool answered = true;
    std::string backend;

    void* data() const noexcept { return storage_.get(); }
    void exclusive_scan(Router* router, const std::int64_t* values, std::int64_t n);
    void window_sum_2d(Router* router, const std::int64_t* grid, const WindowSpec& spec);
    void orientation_signs(Router* router, const std::int32_t* segments, std::int64_t nsegments,
                           const std::int32_t* points, std::int64_t npoints);
    void arg_sort(Router* router, RouterKeys& keys, bool wide);

    // Shape checks and output allocation precede conversion of the optional backend id.
    void prepare_segmented(const std::int64_t* starts, std::int64_t start_count, const std::uint32_t* columns,
                           std::int64_t entries, std::int64_t value_count, bool ids_fit);
    void segmented_sum(Router* router, const std::int64_t* starts, const std::uint32_t* columns,
                       const std::int64_t* x, const std::string* pin);
    void prepare_components(std::int64_t n, const std::uint32_t* edges, std::int64_t edge_values, bool ids_fit);
    void connected_components(Router* router, const std::uint32_t* edges, std::int64_t edge_values,
                              const std::string* pin);
    void prepare_gemm(std::int64_t m, std::int64_t left_k, std::int64_t right_k, std::int64_t n);
    void dense_gemm(Router* router, const double* a, const double* b, std::int64_t k, const std::string* pin);

private:
    struct DType { std::size_t width; const char* name; };
    static constexpr DType i64{sizeof(std::int64_t), "int64"};
    static constexpr DType u32{sizeof(std::uint32_t), "uint32"};
    static constexpr DType i8{sizeof(std::int8_t), "int8"};
    static constexpr DType f64{sizeof(double), "float64"};
    std::unique_ptr<void, decltype(&std::free)> storage_{nullptr, &std::free};
    void allocate(DType dtype, std::int64_t row_count, std::int64_t column_count = -1);
    void record_pin(const std::string* pin);
};

}  // namespace davinci::machine::math
