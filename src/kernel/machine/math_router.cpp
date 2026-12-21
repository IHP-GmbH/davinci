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

// The math interface's ROUTER (machine/math.hpp): building a run's backends from the machine
// profile and the budget, calibrating every (backend, operation) form against the CPU
// backend, and running each call on the cheapest exact form. Also the BLAS backend.

#include <dlfcn.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <ranges>

#include "machine/library_backend.hpp"
#include "machine/machine_profile.hpp"
#include "machine/math.hpp"
#include "machine/forms.hpp"
#include "machine/npu.hpp"
#include "machine/router_arrays.hpp"
#include "port/geom/geometry_columns.hpp"
#include "machine/checked_shape.hpp"
#include <stdexcept>
#include "machine/atomic_file.hpp"
#include "machine/isolated_call.hpp"
#include "machine/helper_protocol.hpp"
#include "machine/probe_detail.hpp"
#include "machine/resources.hpp"

namespace davinci::machine::math {

// ------------------------------------------------------------------ the router

// Own the selected backends and costs; the first backend supplies the CPU reference.
Router::Router(std::vector<std::unique_ptr<Backend>> backends, std::vector<FormCost> costs)
    : backends_(std::move(backends)), costs_(std::move(costs)) {}

// Borrow the identities of all constructed backends for diagnostics.
std::vector<const BackendInfo*> Router::backends() const {
    std::vector<const BackendInfo*> out;
    for (const auto& backend : backends_) {
        out.push_back(&backend->info());
    }
    return out;
}

// Look a backend up by identity; nullptr when this router holds none of that id. O(backends).
Backend* Router::find(const std::string& id) const {
    for (const auto& backend : backends_) {
        if (backend->info().id == id) return backend.get();
    }
    return nullptr;
}

// Estimate a verified form, using a nominal CPU cost and infinity for other unmeasured forms.
double Router::estimate(Op op, const std::string& backend, std::int64_t items) const {
    for (const FormCost& cost : costs_) {
        if (cost.op == op && cost.backend == backend && cost.measured && cost.exact) {
            return cost.fixed_s + cost.per_item_s * static_cast<double>(items);
        }
    }
    // An uncalibrated CPU form: a nominal 2 ns per item, so it is chosen over nothing else.
    return backend == "cpu" ? 2e-9 * static_cast<double>(items) : std::numeric_limits<double>::infinity();
}

// Choose the least estimated eligible form, retaining the CPU as the default.
Backend& Router::choose(Op op, std::int64_t items) const {
    Backend* best = backends_.front().get();
    double best_seconds = estimate(op, best->info().id, items);
    for (const auto& backend : backends_) {
        if (backend.get() == best || !backend->offers(op)) {
            continue;
        }
        const double seconds = estimate(op, backend->info().id, items);
        if (seconds < best_seconds) {
            best = backend.get();
            best_seconds = seconds;
        }
    }
    return *best;
}

namespace {
// Runs `call` on the chosen backend, and on the CPU backend when that one declines.
template <typename Call>
void routed(const Router& router, Op op, std::int64_t items, std::string* ran_on, Call call) {
    if (ran_on) ran_on->clear();
    Backend& chosen = router.choose(op, items);
    // A thread without its own host allowance takes the router's call grant, if one is set.
    std::optional<DispatchScope> fallback;
    if (DispatchScope::host_remaining() == 0 && router.call_host() > 0) {
        fallback.emplace(router.call_threads(), router.call_host());
    }
    std::string why;
    if (&chosen != &router.cpu() && call(chosen, why)) {
        if (ran_on != nullptr) *ran_on = chosen.info().id;
        return;
    }
    if (!call(router.cpu(), why)) throw std::runtime_error(std::string(op_name(op)) + ": " + why);
    if (ran_on != nullptr) *ran_on = "cpu";
}
}  // namespace

// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::sort_keys(std::int64_t* keys, std::int64_t n, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n))) throw std::invalid_argument("invalid sort_keys shape");
    // A declining device may have reordered the keys partly: sorting from there is still the answer.
    routed(*this, Op::SortKeys, n, ran_on, [&](Backend& b, std::string& why) { return b.sort_keys(keys, n, why); });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n))) throw std::invalid_argument("invalid exclusive_scan shape");
    // In place (in == out), a device that declined after writing would leave `in` changed; such a
    // call goes to the CPU directly.
    if (in == out) {
        std::string why;
        if (ran_on) ran_on->clear();
        if (!cpu().exclusive_scan(in, out, n, why)) throw std::runtime_error("exclusive_scan: " + why);
        if (ran_on != nullptr) *ran_on = "cpu";
        return;
    }
    routed(*this, Op::ExclusiveScan, n, ran_on,
           [&](Backend& b, std::string& why) { return b.exclusive_scan(in, out, n, why); });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
std::int64_t Router::reduce(const std::int64_t* in, std::int64_t n, ReduceKind kind, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n))) throw std::invalid_argument("invalid reduce shape");
    std::int64_t result = 0;
    routed(*this, Op::Reduce, n, ran_on, [&](Backend& b, std::string& why) { return b.reduce(in, n, kind, result, why); });
    return result;
}
// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                           const std::int64_t* x, std::int64_t* y, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(sparse_shape(row_start, rows))) throw std::invalid_argument("invalid segmented_sum shape");
    const std::int64_t entries = rows > 0 ? row_start[rows] : 0;
    routed(*this, Op::SegmentedSum, std::max(rows, entries), ran_on,
           [&](Backend& b, std::string& why) { return b.segmented_sum(row_start, rows, column, x, y, why); });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                                  std::uint32_t* labels, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(vertices >= 0 && vertices <= UINT32_MAX && count_fits(edge_count, 8) && edge_count <= INT64_MAX - vertices)) throw std::invalid_argument("invalid connected_components shape");
    routed(*this, Op::ConnectedComponents, vertices + edge_count, ran_on, [&](Backend& b, std::string& why) {
        return b.connected_components(vertices, pairs, edge_count, labels, why);
    });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::window_sum_2d(const std::int64_t* grid, const WindowSpec& spec, std::int64_t* sums,
                           std::string* ran_on) {
    if (ran_on) ran_on->clear();
    std::int64_t cells = 0, outputs = 0;
    if (!window_shape(spec, cells, outputs)) throw std::invalid_argument("invalid window shape");
    routed(*this, Op::WindowSum2D, cells, ran_on,
           [&](Backend& b, std::string& why) { return b.window_sum_2d(grid, spec, sums, why); });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
void Router::orientation_signs(const std::int32_t* segments, const std::int32_t* points, std::int64_t n,
                               std::int8_t* signs, std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n, 16))) throw std::invalid_argument("invalid orientation_signs shape");
    routed(*this, Op::OrientationSigns, n, ran_on,
           [&](Backend& b, std::string& why) { return b.orientation_signs(segments, points, n, signs, why); });
}
// Validate the key views before dispatch; a declining backend leaves the order to the CPU.
void Router::arg_sort(const KeyColumn* keys, int key_count, std::int64_t n, std::uint32_t* order,
                      std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n, 4) && n <= std::int64_t{UINT32_MAX} && keys && key_count >= 1 && key_count <= kMaxSortKeys))
        throw std::invalid_argument("invalid arg_sort shape");
    routed(*this, Op::ArgSort, n, ran_on,
           [&](Backend& b, std::string& why) { return b.arg_sort(keys, key_count, n, order, why); });
}
// Validate the key views before dispatch; a declining backend leaves the order to the CPU.
void Router::arg_sort_wide(const KeyColumn* keys, int key_count, std::int64_t n, std::int64_t* order,
                           std::string* ran_on) {
    if (ran_on) ran_on->clear();
    if (!(count_fits(n, 8) && keys && key_count >= 1 && key_count <= kMaxSortKeys))
        throw std::invalid_argument("invalid arg_sort shape");
    routed(*this, Op::ArgSort, n, ran_on,
           [&](Backend& b, std::string& why) { return b.arg_sort_wide(keys, key_count, n, order, why); });
}
// Validate shape before dispatch; publish the backend only after a successful answer.
bool Router::dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b, double* c,
                        std::string* ran_on) {
    if (ran_on) ran_on->clear();
    std::int64_t ac, bc, cc, work;
    if (!matrix_shape(m,n,k,ac,bc,cc,work)) return false;
    if (!cc) { if (ran_on) *ran_on = "cpu"; return true; }
    if (!gemm_is_exact(a, ac, b, bc, k)) {
        return false;
    }
    routed(*this, Op::DenseGemm, work, ran_on,
           [&](Backend& backend, std::string& why) { return backend.dense_gemm(m, n, k, a, b, c, why); });
    return true;
}

namespace {
// Runs `call` on the backend `id` alone, under the router's call grant when the thread has no
// host allowance. False with `why` when absent or declined. O(call).
template <typename Call>
bool pinned(const Router& router, const std::string& id, Op op, std::string& why, Call call) {
    Backend* backend = router.find(id);
    if (!backend) { why = "no backend " + id; return false; }
    if (!backend->offers(op)) { why = std::string(op_name(op)) + " is not offered by " + id; return false; }
    std::optional<DispatchScope> fallback;
    if (DispatchScope::host_remaining() == 0 && router.call_host() > 0) {
        fallback.emplace(router.call_threads(), router.call_host());
    }
    why.clear();
    return call(*backend, why);
}
}  // namespace

// Pinned row sums, after the routed form's shape validation.
bool Router::segmented_sum_on(const std::string& id, const std::int64_t* row_start, std::int64_t rows,
                              const std::uint32_t* column, const std::int64_t* x, std::int64_t* y, std::string& why) {
    if (!sparse_shape(row_start, rows)) { why = "invalid segmented_sum shape"; return false; }
    return pinned(*this, id, Op::SegmentedSum, why,
                  [&](Backend& b, std::string& reason) { return b.segmented_sum(row_start, rows, column, x, y, reason); });
}
// Pinned components, after the routed form's shape validation.
bool Router::connected_components_on(const std::string& id, std::int64_t vertices, const std::uint32_t* pairs,
                                     std::int64_t edge_count, std::uint32_t* labels, std::string& why) {
    if (!(vertices >= 0 && vertices <= UINT32_MAX && count_fits(edge_count, 8) && edge_count <= INT64_MAX - vertices)) {
        why = "invalid connected_components shape";
        return false;
    }
    return pinned(*this, id, Op::ConnectedComponents, why, [&](Backend& b, std::string& reason) {
        return b.connected_components(vertices, pairs, edge_count, labels, reason);
    });
}
// Pinned product, only for inputs gemm_is_exact accepts.
bool Router::dense_gemm_on(const std::string& id, std::int64_t m, std::int64_t n, std::int64_t k, const double* a,
                           const double* b, double* c, std::string& why) {
    std::int64_t ac, bc, cc, work;
    if (!matrix_shape(m, n, k, ac, bc, cc, work)) { why = "invalid dense_gemm shape"; return false; }
    if (!cc) return true;
    if (!gemm_is_exact(a, ac, b, bc, k)) { why = "the product is not provably exact"; return false; }
    return pinned(*this, id, Op::DenseGemm, why,
                  [&](Backend& backend, std::string& reason) { return backend.dense_gemm(m, n, k, a, b, c, reason); });
}

// ------------------------------------------------------------------ public array calls

std::pair<std::string, std::string> router_forms(const ResourceBudget& budget, const Router& router,
                                                 bool lane, bool allow_cpu_lane, double scale) {
    LaneCalibration calibration;
    if (lane) calibration = calibrate_lane(budget.threads, scale, allow_cpu_lane);
    return {build_forms(budget, router, calibration).to_json(), to_json(calibration)};
}

std::string router_sort_keys(Router* router, std::int64_t* private_keys, std::int64_t n) {
    std::string backend;
    if (n) router->sort_keys(private_keys, n, &backend);
    return backend;
}

std::pair<bool, bool> npu_window_sum_exact(const std::int64_t* grid, const WindowSpec& spec) {
    if (!spec.rows || !spec.cols) return {true, true};
    return {npu::window_sum_exact_fp16(grid, spec), npu::window_sum_exact_int8(grid, spec)};
}

namespace {
struct OutputAllocationError : std::bad_alloc {
    std::int64_t rows, cols;
    const char* dtype;
    OutputAllocationError(std::int64_t rows, std::int64_t cols, const char* dtype) noexcept
        : rows(rows), cols(cols), dtype(dtype) {}
};
}

bool router_allocation_failure(std::int64_t& rows, std::int64_t& cols, const char*& dtype) noexcept {
    const auto error = std::current_exception();
    if (!error) return false;
    try {
        std::rethrow_exception(error);
    } catch (const OutputAllocationError& allocation) {
        rows = allocation.rows;
        cols = allocation.cols;
        dtype = allocation.dtype;
        return true;
    } catch (...) {
        return false;
    }
}

namespace {
bool unaligned_key(const void* data) {
    return reinterpret_cast<std::uintptr_t>(data) % alignof(std::int64_t) != 0;
}
}  // namespace

void RouterKeys::table(const std::int64_t* data, std::int64_t rows, std::int64_t cols) {
    rows_ = rows;
    count_ = static_cast<int>(std::min<std::int64_t>(cols, kMaxSortKeys + 1));
    if (!rows || count_ > kMaxSortKeys) return;
    if (unaligned_key(data)) {
        unaligned_table_ = data;
        unaligned_count_ = count_;
        return;
    }
    std::ranges::transform(std::views::iota(0, count_), columns_.begin(), [&](int c) {
        return KeyColumn{data + c, cols};
    });
}

void RouterKeys::append(const std::int64_t* data, std::int64_t rows) {
    if (count_ && rows_ != rows) throw std::invalid_argument("key columns differ in length");
    rows_ = rows;
    if (count_ < kMaxSortKeys) {
        columns_[count_] = {data, 1};
        unaligned_count_ += unaligned_key(data);
    }
    if (count_ <= kMaxSortKeys) ++count_;
}

void RouterKeys::require_columns() const {
    if (!count_) throw std::invalid_argument("at least one key column");
}

void RouterKeys::align_columns() {
    if (!unaligned_count_ || count_ > kMaxSortKeys) return;
    // Only the byte-offset inputs need storage. Read them after all user argument conversions.
    std::int64_t words;
    if (!product(rows_, unaligned_count_, words) || !count_fits(words)) throw std::bad_alloc();
    aligned_storage_ = std::make_unique_for_overwrite<std::int64_t[]>(static_cast<std::size_t>(words));
    auto* next = aligned_storage_.get();
    if (unaligned_table_) {
        std::memcpy(next, unaligned_table_, static_cast<std::size_t>(words) * sizeof(*next));
        std::ranges::transform(std::views::iota(0, count_), columns_.begin(), [&](int c) {
            return KeyColumn{next + c, count_};
        });
    } else {
        for (int c = 0; c < count_; ++c) {
            auto& column = columns_[c];
            if (!unaligned_key(column.data)) continue;
            std::memcpy(next, column.data, static_cast<std::size_t>(rows_) * sizeof(*next));
            column.data = next;
            next += rows_;
        }
    }
    unaligned_count_ = 0;
}

void RouterArray::allocate(DType dtype, std::int64_t row_count, std::int64_t column_count) {
    // Check strides as well as total bytes: a zero-sized axis still has a representable shape.
    std::int64_t nonzero_extent;
    if (!product(std::max<std::int64_t>(1, row_count), std::max<std::int64_t>(1, column_count), nonzero_extent) ||
        !count_fits(nonzero_extent, dtype.width)) {
        throw std::invalid_argument(
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum possible size.");
    }
    // calloc leaves untouched pages demand-zero, including a product with zero inner dimension.
    // Empty exports still carry an aligned, non-null base address.
    const auto count = row_count && column_count ? static_cast<std::size_t>(nonzero_extent) : 1;
    storage_.reset(std::calloc(count, dtype.width));
    if (!storage_) throw OutputAllocationError(row_count, column_count, dtype.name);
    rows = row_count;
    cols = column_count;
}

void RouterArray::exclusive_scan(Router* router, const std::int64_t* values, std::int64_t n) {
    allocate(i64, n);
    if (n) router->exclusive_scan(values, static_cast<std::int64_t*>(data()), n, &backend);
}

void RouterArray::window_sum_2d(Router* router, const std::int64_t* grid, const WindowSpec& spec) {
    if (std::min({spec.window_rows, spec.window_cols, spec.step_rows, spec.step_cols}) < 1) {
        throw std::invalid_argument("windows and steps must be positive");
    }
    allocate(i64, spec.out_rows(), spec.out_cols());
    if (rows && cols) router->window_sum_2d(grid, spec, static_cast<std::int64_t*>(data()), &backend);
}

void RouterArray::orientation_signs(Router* router, const std::int32_t* segments, std::int64_t nsegments,
                                    const std::int32_t* points, std::int64_t npoints) {
    if (nsegments != npoints) throw std::invalid_argument("one point per segment");
    allocate(i8, nsegments);
    if (rows) router->orientation_signs(segments, points, rows, static_cast<std::int8_t*>(data()), &backend);
}

void RouterArray::arg_sort(Router* router, RouterKeys& keys, bool wide) {
    allocate(wide ? i64 : u32, keys.rows_);
    if (!rows) return;
    if (wide || rows <= UINT32_MAX) keys.align_columns();
    if (wide) {
        router->arg_sort_wide(keys.columns_.data(), keys.count_, rows, static_cast<std::int64_t*>(data()), &backend);
    } else {
        router->arg_sort(keys.columns_.data(), keys.count_, rows, static_cast<std::uint32_t*>(data()), &backend);
    }
}

void check_csr(const std::int64_t* starts, std::int64_t start_count, const std::uint32_t* columns,
               std::int64_t entries, std::int64_t value_count, bool ids_fit) {
    if (!start_count || starts[0] != 0 || starts[start_count - 1] != entries) {
        throw std::invalid_argument("row_start must run from 0 to len(column)");
    }
    if (!ids_fit || !port::geom::indices_below(columns, entries, value_count)) {
        throw std::invalid_argument("a column indexes past x");
    }
}

void RouterArray::prepare_segmented(const std::int64_t* starts, std::int64_t start_count, const std::uint32_t* columns,
                                    std::int64_t entries, std::int64_t value_count, bool ids_fit) {
    check_csr(starts, start_count, columns, entries, value_count, ids_fit);
    allocate(i64, start_count - 1);
}

void RouterArray::record_pin(const std::string* pin) {
    if (pin && answered) backend = *pin;
}

void RouterArray::segmented_sum(Router* router, const std::int64_t* starts, const std::uint32_t* columns,
                                const std::int64_t* x, const std::string* pin) {
    auto* out = static_cast<std::int64_t*>(data());
    if (rows) {
        if (pin) answered = router->segmented_sum_on(*pin, starts, rows, columns, x, out, backend);
        else router->segmented_sum(starts, rows, columns, x, out, &backend);
    }
    record_pin(pin);
}

void check_vertices(std::int64_t n, const std::uint32_t* edges, std::int64_t edge_values, bool ids_fit) {
    if (edge_values % 2 || !ids_fit || !port::geom::indices_below(edges, edge_values, n)) {
        throw std::invalid_argument("pairs must be (k, 2) vertex numbers below `vertices`");
    }
    if (n > UINT32_MAX) throw std::invalid_argument("invalid connected_components shape");
    if (n < 0) throw std::invalid_argument("negative dimensions are not allowed");
}

void RouterArray::prepare_components(std::int64_t n, const std::uint32_t* edges, std::int64_t edge_values, bool ids_fit) {
    check_vertices(n, edges, edge_values, ids_fit);
    allocate(u32, n);
}

void RouterArray::connected_components(Router* router, const std::uint32_t* edges, std::int64_t edge_values,
                                       const std::string* pin) {
    auto* out = static_cast<std::uint32_t*>(data());
    if (rows) {
        if (pin) answered = router->connected_components_on(*pin, rows, edges, edge_values / 2, out, backend);
        else router->connected_components(rows, edges, edge_values / 2, out, &backend);
    }
    record_pin(pin);
}

void RouterArray::prepare_gemm(std::int64_t m, std::int64_t left_k, std::int64_t right_k, std::int64_t n) {
    if (left_k != right_k) throw std::invalid_argument("inner dimensions differ");
    allocate(f64, m, n);
}

void RouterArray::dense_gemm(Router* router, const double* a, const double* b, std::int64_t k,
                             const std::string* pin) {
    auto* out = static_cast<double*>(data());
    if (rows && cols && k) {
        if (pin) answered = router->dense_gemm_on(*pin, rows, cols, k, a, b, out, backend);
        else answered = router->dense_gemm(rows, cols, k, a, b, out, &backend);
    }
    record_pin(pin);
}

// ------------------------------------------------------------------ calibration

namespace {

struct Rng {  // splitmix64
    std::uint64_t state;
    // Advance the generator and return a reproducible full-width synthetic value.
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// One calibration input of one operation, and the means to run it on a backend and keep the
// output for the comparison.
struct Case {
    Op op;
    std::int64_t items = 0;  // the unit the cost is per (the router's `items` for this op)
    // inputs
    std::vector<std::int64_t> values;       // keys, scan / reduce input, x, grid
    std::vector<std::int64_t> row_start;
    std::vector<std::uint32_t> indices;     // CSR columns, edge pairs
    std::vector<std::int32_t> coords;       // segments
    std::vector<std::int32_t> points;
    std::vector<double> a, b;
    WindowSpec window;
    std::int64_t rows = 0, m = 0, n = 0, k = 0;

    // Runs on `backend`; the output (as bytes) in `out`. False when the backend declined.
    bool run(Backend& backend, std::vector<unsigned char>& out) const {
        std::string why;
        const auto keep = [&](const void* data, std::size_t bytes) {
            out.assign(static_cast<const unsigned char*>(data), static_cast<const unsigned char*>(data) + bytes);
        };
        switch (op) {
            case Op::SortKeys: {
                std::vector<std::int64_t> keys = values;
                if (!backend.sort_keys(keys.data(), items, why)) return false;
                keep(keys.data(), keys.size() * 8);
                return true;
            }
            case Op::ExclusiveScan: {
                std::vector<std::int64_t> result(values.size());
                if (!backend.exclusive_scan(values.data(), result.data(), items, why)) return false;
                keep(result.data(), result.size() * 8);
                return true;
            }
            case Op::Reduce: {
                std::int64_t result[3] = {0, 0, 0};
                for (int kind = 0; kind < 3; ++kind) {
                    if (!backend.reduce(values.data(), items, static_cast<ReduceKind>(kind), result[kind], why)) {
                        return false;
                    }
                }
                keep(result, sizeof(result));
                return true;
            }
            case Op::SegmentedSum: {
                std::vector<std::int64_t> y(static_cast<std::size_t>(rows));
                if (!backend.segmented_sum(row_start.data(), rows, indices.data(), values.data(), y.data(), why)) {
                    return false;
                }
                keep(y.data(), y.size() * 8);
                return true;
            }
            case Op::ConnectedComponents: {
                std::vector<std::uint32_t> labels(static_cast<std::size_t>(rows));
                if (!backend.connected_components(rows, indices.data(), static_cast<std::int64_t>(indices.size() / 2),
                                                  labels.data(), why)) {
                    return false;
                }
                keep(labels.data(), labels.size() * 4);
                return true;
            }
            case Op::WindowSum2D: {
                std::vector<std::int64_t> sums(static_cast<std::size_t>(window.out_rows() * window.out_cols()));
                if (!backend.window_sum_2d(values.data(), window, sums.data(), why)) return false;
                keep(sums.data(), sums.size() * 8);
                return true;
            }
            case Op::OrientationSigns: {
                std::vector<std::int8_t> signs(static_cast<std::size_t>(items));
                if (!backend.orientation_signs(coords.data(), points.data(), items, signs.data(), why)) return false;
                keep(signs.data(), signs.size());
                return true;
            }
            case Op::DenseGemm: {
                std::vector<double> c(static_cast<std::size_t>(m * n));
                if (!backend.dense_gemm(m, n, k, a.data(), b.data(), c.data(), why)) return false;
                keep(c.data(), c.size() * 8);
                return true;
            }
            case Op::ArgSort: {
                // Two keys read in place from interleaved rows (stride 2), the first with few
                // distinct values so the second and the index both decide ties.
                const KeyColumn keys[2] = {{values.data(), 2}, {values.data() + 1, 2}};
                std::vector<std::uint32_t> order(static_cast<std::size_t>(items));
                if (!backend.arg_sort(keys, 2, items, order.data(), why)) return false;
                keep(order.data(), order.size() * 4);
                return true;
            }
        }
        return false;
    }
};

// The calibration input of `op` at `size` (in the op's own unit; see the sizes below).
Case make_case(Op op, std::int64_t size, std::uint64_t seed) {
    Rng rng{seed};
    Case c;
    c.op = op;
    switch (op) {
        case Op::SortKeys:
        case Op::ExclusiveScan:
        case Op::Reduce:
            c.items = size;
            c.values.resize(static_cast<std::size_t>(size));
            for (std::int64_t& v : c.values) v = static_cast<std::int64_t>(rng.next());  // full range: sums wrap
            break;
        case Op::SegmentedSum: {
            c.rows = size;
            c.row_start.resize(static_cast<std::size_t>(size) + 1);
            for (std::int64_t r = 0; r < size; ++r) {
                c.row_start[static_cast<std::size_t>(r) + 1] =
                    c.row_start[static_cast<std::size_t>(r)] + static_cast<std::int64_t>(rng.next() % 8);
            }
            const std::int64_t entries = c.row_start.back();
            c.items = std::max(size, entries);
            c.values.resize(static_cast<std::size_t>(size));
            for (std::int64_t& v : c.values) v = static_cast<std::int64_t>(rng.next() >> 4);
            c.indices.resize(static_cast<std::size_t>(entries));
            for (std::uint32_t& i : c.indices) i = static_cast<std::uint32_t>(rng.next() % static_cast<std::uint64_t>(size));
            break;
        }
        case Op::ConnectedComponents:
            c.rows = size;
            c.items = 2 * size;
            c.indices.resize(static_cast<std::size_t>(2 * size));
            for (std::uint32_t& i : c.indices) i = static_cast<std::uint32_t>(rng.next() % static_cast<std::uint64_t>(size));
            break;
        case Op::WindowSum2D: {
            c.window.rows = c.window.cols = size;
            c.window.window_rows = c.window.window_cols = 8;
            c.window.step_rows = c.window.step_cols = 4;
            c.items = size * size;
            c.values.resize(static_cast<std::size_t>(size * size));
            for (std::int64_t& v : c.values) v = static_cast<std::int64_t>(rng.next() % 1000000);
            break;
        }
        case Op::OrientationSigns:
            c.items = size;
            c.coords.resize(static_cast<std::size_t>(4 * size));
            c.points.resize(static_cast<std::size_t>(2 * size));
            for (std::int32_t& v : c.coords) v = static_cast<std::int32_t>(rng.next() % (1u << 29));
            for (std::int32_t& v : c.points) v = static_cast<std::int32_t>(rng.next() % (1u << 29));
            break;
        case Op::DenseGemm:
            c.m = c.n = c.k = size;
            c.items = size * size * size;
            c.a.resize(static_cast<std::size_t>(size * size));
            c.b.resize(static_cast<std::size_t>(size * size));
            for (double& v : c.a) v = static_cast<double>(static_cast<std::int64_t>(rng.next() % 2001) - 1000);
            for (double& v : c.b) v = static_cast<double>(static_cast<std::int64_t>(rng.next() % 2001) - 1000);
            break;
        case Op::ArgSort:
            c.items = size;
            c.values.resize(static_cast<std::size_t>(2 * size));
            for (std::int64_t i = 0; i < size; ++i) {
                c.values[static_cast<std::size_t>(2 * i)] = static_cast<std::int64_t>(rng.next() % 64) - 32;
                c.values[static_cast<std::size_t>(2 * i + 1)] = static_cast<std::int64_t>(rng.next() % 4096);
            }
            break;
    }
    return c;
}

// The two calibration sizes of each op (before RouterOptions::scale).
void sizes_of(Op op, std::int64_t& small, std::int64_t& large) {
    switch (op) {
        case Op::SortKeys:
        case Op::ArgSort: small = 1 << 16; large = 1 << 20; return;
        case Op::ExclusiveScan:
        case Op::Reduce:
        case Op::OrientationSigns: small = 1 << 18; large = 1 << 22; return;
        case Op::SegmentedSum:
        case Op::ConnectedComponents: small = 1 << 16; large = 1 << 20; return;
        case Op::WindowSum2D: small = 256; large = 1024; return;
        case Op::DenseGemm: small = 64; large = 256; return;
    }
}

// The best of two timed runs after `warm` untimed calls; one warm-up per routine/precision/device
// precedes the first size. Later sizes reuse that warmed form; all calls complete before timing ends.
double timed(const Case& c, Backend& backend, std::vector<unsigned char>& out, int warm, bool& declined) {
    declined = false;
    for (int i = 0; i < warm; ++i) {
        if (!c.run(backend, out)) {
            declined = true;
            return 0.0;
        }
    }
    double best = 1e300;
    for (int i = 0; i < 2; ++i) {
        const double began = detail::now_seconds();
        if (!c.run(backend, out)) {
            declined = true;
            return 0.0;
        }
        best = std::min(best, detail::now_seconds() - began);
    }
    return best;
}

}  // namespace

// Measure one bounded set of backends in the fresh helper; references live for one operation.
// With `reference_only_where_offered`, an op no backend after the CPU reference offers is skipped.
std::string measure_router(std::vector<std::unique_ptr<Backend>>& backends,const std::vector<std::string>& keys,
                           double scale_bound,std::int64_t calibration_cap,std::vector<FormCost> costs,
                           bool reference_only_where_offered = false) {
        for (int index = 0; index < kOpCount; ++index) {
            const Op op = static_cast<Op>(index);
            if (reference_only_where_offered &&
                std::none_of(backends.begin() + 1, backends.end(), [&](const auto& b) { return b->offers(op); })) {
                continue;
            }
            std::int64_t small = 0;
            std::int64_t large = 0;
            sizes_of(op, small, large);
            const double scale = std::max(scale_bound, 1e-6);
            if (op == Op::WindowSum2D || op == Op::DenseGemm) {  // sides of a square: scale the area
                small = std::max<std::int64_t>(8, static_cast<std::int64_t>(small * std::sqrt(scale)));
                large = std::max<std::int64_t>(small + 8, static_cast<std::int64_t>(large * std::sqrt(scale)));
            } else {
                small = std::max<std::int64_t>(64, static_cast<std::int64_t>(small * scale));
                large = std::max<std::int64_t>(small * 4, static_cast<std::int64_t>(large * scale));
            }
            // Both cases, references, outputs and temporary buffers fit this conservative bound.
            const bool square=op==Op::WindowSum2D || op==Op::DenseGemm;
            const auto peak=[&](std::int64_t n) -> __int128 {return square ? __int128(n)*n*256 : __int128(n)*256;};
            const std::int64_t minimum=square ? 16 : 256;
            while(large>minimum && peak(large)>calibration_cap) large=std::max(minimum,large/2);
            small=std::min(small,square ? large/2 : large/4);
            if(peak(large)>calibration_cap || small< (square ? 8 : 64)) {
                FormCost skipped;skipped.op=op;skipped.backend="cpu";skipped.device_key="host";
                skipped.note="calibration skipped: minimum case exceeds remaining host allowance";
                costs.push_back(skipped);continue;
            }
            const Case small_case = make_case(op, small, 1000 + index);
            const Case large_case = make_case(op, large, 2000 + index);
            std::vector<unsigned char> small_reference;
            std::vector<unsigned char> large_reference;
            for (std::size_t b = 0; b < backends.size(); ++b) {
                Backend& backend = *backends[b];
                if (!backend.offers(op)) {
                    continue;
                }
                FormCost cost;
                cost.op = op;
                cost.backend = backend.info().id;
                cost.device_key = keys[b];
                cost.small_items = small_case.items;
                cost.large_items = large_case.items;
                std::vector<unsigned char> small_out;
                std::vector<unsigned char> large_out;
                bool declined_small = false;
                bool declined_large = false;
                cost.small_s = timed(small_case, backend, small_out, 1, declined_small);
                cost.large_s = timed(large_case, backend, large_out, 0, declined_large);
                if (declined_small || declined_large) {
                    cost.note = "declined the calibration input";
                    costs.push_back(cost);
                    continue;
                }
                if (b == 0) {  // the CPU backend: the reference
                    small_reference = small_out;
                    large_reference = large_out;
                }
                cost.exact = small_out == small_reference && large_out == large_reference;
                if (!cost.exact) {
                    cost.note = "its answer differs from the CPU backend's";
                }
                cost.measured = cost.exact;
                const double span = static_cast<double>(cost.large_items - cost.small_items);
                cost.per_item_s = span > 0 ? std::max(0.0, (cost.large_s - cost.small_s) / span) : 0.0;
                cost.fixed_s = std::max(0.0, cost.small_s - cost.per_item_s * static_cast<double>(cost.small_items));
                costs.push_back(cost);
            }
        }
        return costs_json(costs);
}

// Rebuild runtime state from immutable backend descriptions instead of inherited pointers.
std::string router_calibration_task(const std::string& input) {
    detail::TaskReader r(input);const auto threads=r.scalar<int>();const auto cap=r.scalar<std::int64_t>();
    const auto host_grant=r.scalar<std::int64_t>();
    const auto library_only=r.scalar<bool>();
    const auto scale=r.scalar<double>();const auto library=r.text();
    std::vector<FormCost> costs;std::string why;
    if(!parse_costs_json(r.text(),costs,why)) throw std::invalid_argument("invalid initial costs");
    const auto count=r.scalar<std::size_t>();if(!count || count>256)throw std::invalid_argument("invalid backend count");
    // Cases are sized by `cap`; the backends' own helpers (a library's image) get `host_grant`.
    DispatchScope grant(threads,std::max(cap,host_grant));
    std::vector<std::unique_ptr<Backend>> backends;std::vector<std::string> keys;
    for(std::size_t i=0;i<count;++i) {
        const auto id=r.text(),key=r.text(),api=r.text(),backend_library=r.text();
        const auto bytes=r.scalar<std::int64_t>();const auto shared=r.scalar<bool>();
        auto backend=i==0 ? make_cpu_backend(threads) :
            api=="opencl" ? make_opencl_backend(id,library,why) :
            api=="clblast" ? make_clblast_backend(id.substr(id.find(':')+1),library,why) :
            make_library_backend(api,backend_library,why);
        if(!backend)throw std::runtime_error("calibration backend setup failed: "+why);
        backend->memory_budget(bytes,shared);backends.push_back(std::move(backend));keys.push_back(key);
    }
    r.finish();return measure_router(backends,keys,scale,cap,std::move(costs),library_only);
}

// Build budget-selected backends and publish calibrated costs with an exclusive temporary file.
std::unique_ptr<Router> make_router(const MachineProfile& profile, const ResourceBudget& budget,
                                    const RouterOptions& options) {
    if (!std::isfinite(options.scale) || options.scale <= 0 || options.scale > 1)
        throw std::invalid_argument("calibration scale must be finite and in (0,1]");
    const auto live=read_memory("");
    const auto allowance=std::max<std::int64_t>(0,std::min({budget.host_bytes,budget.plan_bytes,
        live.usable_bytes})-live.process_resident_bytes);
    const auto calibration_cap=std::min<std::int64_t>(allowance/2,64ll<<20);
    DispatchScope setup_share(budget.threads,calibration_cap);
    const double setup_began=detail::now_seconds();
    std::vector<std::unique_ptr<Backend>> backends;
    std::vector<std::string> keys;  // device key per backend
    std::vector<FormCost> costs;
    backends.push_back(make_cpu_backend(budget.threads));
    keys.push_back("host");
    std::vector<std::string> notes;  // backends that could not be made, as costs with a note
    if (budget.gpu_on) {
        for (const DeviceBudget& device : budget.devices) {
            if (detail::now_seconds()-setup_began>5.0 || calibration_cap < (8<<20)) break;
            if (!device.usable || device.route.compare(0, 7, "opencl:") != 0) {
                continue;
            }
            std::string why;
            auto backend = make_opencl_backend(device.route, options.opencl_library, why);
            if (backend) {
                backend->memory_budget(device.budget_bytes, device.shares_host_memory);
                backends.push_back(std::move(backend));
                keys.push_back(device.key);
            } else {
                FormCost note;
                note.backend = device.route;
                note.device_key = device.key;
                note.note = "backend not made: " + why;
                costs.push_back(note);
            }
            if (auto clblast = make_clblast_backend(device.route, options.opencl_library, why)) {
                clblast->memory_budget(device.budget_bytes, device.shares_host_memory);
                backends.push_back(std::move(clblast));
                keys.push_back(device.key);
            } else {
                FormCost note;
                note.op = Op::DenseGemm;
                note.backend = "clblast:" + device.route;
                note.device_key = device.key;
                note.note = "backend not made: " + why;
                costs.push_back(note);
            }
        }
    }
    if (budget.gpu_on && options.include_cpu_devices && calibration_cap >= (8<<20)) {
        for (const AcceleratorRecord& record : profile.accelerators) {
            if (record.api == "opencl" && record.kind == DeviceKind::CpuDevice && record.int64_ok) {
                std::string why;
                if (auto backend = make_opencl_backend(record.id, options.opencl_library, why)) {
                    backend->memory_budget(budget.plan_bytes, true);
                    backends.push_back(std::move(backend));
                    keys.push_back("host");
                }
                if (auto clblast = make_clblast_backend(record.id, options.opencl_library, why)) {
                    clblast->memory_budget(budget.plan_bytes, true);
                    backends.push_back(std::move(clblast));
                    keys.push_back("host");
                }
            }
        }
    }
    // Host library backends run in ordinary helpers whose ceiling must hold the library image as
    // well as the call's data: they get their own allowance, at most the helper maximum.
    const auto library_grant = std::min<std::int64_t>(allowance / 2, 512ll << 20);
    const auto library_note = [&](Op op, const std::string& backend, const std::string& why) {
        FormCost note;
        note.op = op;
        note.backend = backend;
        note.device_key = "host";
        note.note = "backend not made: " + why;
        costs.push_back(note);
    };
    // Each family: its candidates, its factory, the op its note is filed under, its name.
    struct LibraryFamily {
        const std::vector<std::string>& candidates;
        std::unique_ptr<Backend> (*make)(const std::vector<std::string>&, std::string&);
        Op op;
        const char* name;
    };
    const LibraryFamily families[] = {
        {options.blas_libraries, make_blas_backend, Op::DenseGemm, "blas"},
        {options.graphblas_libraries, make_graphblas_backend, Op::ConnectedComponents, "graphblas"},
    };
    for (const LibraryFamily& family : families) {
        if (family.candidates.empty()) continue;
        if (library_grant < kLibraryMinimumGrant) {
            library_note(family.op, family.name, "host allowance below the library helper's minimum");
            continue;
        }
        std::string why;
        DispatchScope library_share(budget.threads, library_grant);
        if (auto backend = family.make(family.candidates, why)) {
            backends.push_back(std::move(backend));
            keys.push_back("host");
        } else {
            library_note(family.op, family.name, why);
        }
    }
    // Which backends are host libraries (calibrated in their own, larger helper).
    const auto is_library = [](const Backend& backend) {
        const std::string& api = backend.info().api;
        return api != "host" && api != "opencl" && api != "clblast";
    };
    // Refuse below the smallest useful peak before forking or parsing calibration metadata.
    if (options.calibrate && calibration_cap < (64<<10)) {
        for(int index=0;index<kOpCount;++index) {
            FormCost skipped; skipped.op=static_cast<Op>(index); skipped.backend="cpu";
            skipped.device_key="host";
            skipped.note="calibration skipped: minimum case exceeds remaining host allowance";
            costs.push_back(skipped);
        }
        return std::make_unique<Router>(std::move(backends),std::move(costs));
    }
    // A cache that measured every form these backends offer is taken whole.
    if (options.calibrate && !options.cache_path.empty()) {
        if (const auto text = detail::read_file("", options.cache_path, 4u << 20)) {
            std::vector<FormCost> cached;
            std::string error;
            bool complete = parse_costs_json(*text, cached, error);
            for (std::size_t b = 0; complete && b < backends.size(); ++b) {
                for (int index = 0; complete && index < kOpCount; ++index) {
                    const Op op = static_cast<Op>(index);
                    if (!backends[b]->offers(op)) continue;
                    // A library form's recorded outcome counts even when it failed: it is the
                    // installation, not a passing condition, so measuring again would repeat it.
                    const bool library = is_library(*backends[b]);
                    complete = std::any_of(cached.begin(), cached.end(), [&](const FormCost& c) {
                        return c.op == op && c.backend == backends[b]->info().id && c.device_key == keys[b] &&
                               (c.measured || library);
                    });
                }
            }
            if (complete) {
                // A library backend that could not be made noted it above, and the file holds the
                // note of the run that wrote it: keep this run's note only, so a cached router lists
                // exactly what a measuring one does.
                cached.erase(std::remove_if(cached.begin(), cached.end(), [](const FormCost& c) {
                    return !c.measured && c.note.rfind("backend not made: ", 0) == 0;
                }), cached.end());
                costs.insert(costs.end(), cached.begin(), cached.end());
                return std::make_unique<Router>(std::move(backends), std::move(costs));
            }
        }
    }
    if (options.calibrate) {
        // One calibration helper over the backends `chosen` (the CPU reference first): its cases
        // sized by `case_cap`, its backends' own helpers granted `helper_grant`, the helper itself
        // bounded by `helper_cap`; `initial` are the records it starts from. False with `error`
        // when it did not complete.
        const auto calibrate_set = [&](const std::vector<std::size_t>& chosen, std::int64_t case_cap,
                                       std::int64_t helper_grant, std::int64_t helper_cap,
                                       const std::vector<FormCost>& initial,
                                       std::vector<FormCost>& measured, std::string& error) {
            std::string text;
            bool completed = false;
            try {
                detail::TaskWriter request;
                request.scalar(budget.threads);request.scalar(case_cap);request.scalar(helper_grant);
                // A library set: the CPU reference is measured only where the library offers.
                request.scalar(chosen.size() > 1 && is_library(*backends[chosen[1]]));
                request.scalar(options.scale);
                request.text(options.opencl_library);request.text(costs_json(initial));request.scalar(chosen.size());
                for(const std::size_t b : chosen) {
                    const BackendInfo& info = backends[b]->info();
                    request.text(info.id);request.text(keys[b]);request.text(info.api);request.text(info.library);
                    std::int64_t bytes=budget.plan_bytes;bool shared=true;
                    for(const auto& device:budget.devices)if(device.key==keys[b]) {
                        bytes=device.budget_bytes;shared=device.shares_host_memory;break;
                    }
                    request.scalar(bytes);request.scalar(shared);
                }
                // CPU-only router calibration keeps the ordinary address-space ceiling.
                const bool loads_driver=std::any_of(chosen.begin(),chosen.end(),[&](std::size_t b) {
                    return backends[b]->info().api=="opencl" || backends[b]->info().api=="clblast";
                });
                completed=detail::isolated_request(router_calibration_task,request.data,
                    text,error,4u<<20,5000,static_cast<std::uint64_t>(helper_cap),loads_driver,loads_driver);
            } catch(const std::exception& failure) {error=failure.what();}
            return completed && parse_costs_json(text, measured, error);
        };
        std::vector<std::size_t> main_set, library_set{0};
        for (std::size_t b = 0; b < backends.size(); ++b) {
            (b > 0 && is_library(*backends[b]) ? library_set : main_set).push_back(b);
        }
        std::string measurement_error;
        std::vector<FormCost> measured;
        // The helper's ceiling holds its image, the cases AND the CPU backend's OpenMP team: on a
        // many-core machine the team's stacks alone outgrow the cases' allowance.
        const auto main_cap = std::min<std::int64_t>(
            std::max<std::int64_t>(allowance, calibration_cap),
            calibration_cap + static_cast<std::int64_t>(detail::kHelperImageBytes +
                                                        detail::helper_team_bytes(budget.threads)));
        if (calibrate_set(main_set, calibration_cap, calibration_cap, main_cap, costs, measured,
                          measurement_error))
            costs=std::move(measured);
        else {
            // A failed device helper must not erase the host forms too. Retry only
            // the CPU in an ordinary bounded helper, independently of device admission.
            if (main_set.size()>1) {
                auto host_budget=budget;host_budget.gpu_on=false;
                auto host_options=options;host_options.cache_path.clear();
                host_options.include_cpu_devices=false;
                host_options.graphblas_libraries.clear();
                host_options.blas_libraries.clear();
                auto host=make_router(profile,host_budget,host_options);
                costs.insert(costs.end(),host->costs().begin(),host->costs().end());
            }
            FormCost skipped;skipped.backend=main_set.size()>1 ? "router" : "cpu";skipped.device_key="host";
            skipped.note="calibration helper failed: " + measurement_error;costs.push_back(skipped);
        }
        // The library forms, against the CPU reference again, in a helper that can hold them;
        // only their own costs are kept (the CPU's are the main calibration's).
        // One helper per library: two libraries' images and pools need not fit one ceiling.
        for (std::size_t i = 1; i < library_set.size(); ++i) {
            std::vector<FormCost> library_costs;
            std::string library_error;
            if (calibrate_set({0, library_set[i]}, calibration_cap, library_grant, library_grant, {}, library_costs,
                              library_error)) {
                for (FormCost& cost : library_costs) {
                    if (cost.backend != "cpu") costs.push_back(std::move(cost));
                }
            } else {
                {
                    const Backend& backend = *backends[library_set[i]];
                    for (int index = 0; index < kOpCount; ++index) {
                        if (!backend.offers(static_cast<Op>(index))) continue;
                        FormCost failed;
                        failed.op = static_cast<Op>(index);
                        failed.backend = backend.info().id;
                        failed.device_key = "host";
                        failed.note = "library calibration helper failed: " + library_error;
                        costs.push_back(failed);
                    }
                }
            }
        }
        if (!options.cache_path.empty()) {  // written through a temporary file and a rename
            detail::publish_file(options.cache_path, costs_json(costs));
        }
    }
    return std::make_unique<Router>(std::move(backends), std::move(costs));
}

// The [MATH] lines: backends made, backends not made (with why), and per operation the chosen
// backend at the calibration's large size with every candidate's estimate. O(ops * costs).
std::string router_log_lines(const Router& router) {
    std::string out;
    const auto quoted = [](const std::string& text) {
        std::string result = "\"";
        for (const char ch : text) {
            if (ch == '"' || ch == '\\') result += '\\';
            if (static_cast<unsigned char>(ch) >= 0x20) result += ch;
        }
        return result + "\"";
    };
    const auto seconds = [](double value) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.3g", value);
        return std::string(text);
    };
    for (const BackendInfo* info : router.backends()) {
        out += "[MATH] backend=" + info->id + " api=" + info->api + " device=" +
               (info->device_key.empty() ? "host" : info->device_key) +
               (info->library.empty() ? "" : " library=" + info->library) + "\n";
    }
    for (const FormCost& cost : router.costs()) {
        if (cost.small_items != 0 || cost.note.empty()) continue;
        if (cost.note.compare(0, 18, "backend not made: ") == 0) {
            out += "[MATH] not_made backend=" + cost.backend + " reason=" + quoted(cost.note.substr(18)) + "\n";
        } else {
            out += std::string("[MATH] note op=") + op_name(cost.op) + " backend=" + cost.backend + " reason=" +
                   quoted(cost.note) + "\n";
        }
    }
    for (int index = 0; index < kOpCount; ++index) {
        const Op op = static_cast<Op>(index);
        std::int64_t items = 0;
        for (const FormCost& cost : router.costs()) {
            if (cost.op == op && cost.backend == "cpu" && cost.measured) items = std::max(items, cost.large_items);
        }
        if (!items) items = 1 << 20;
        std::string line = std::string("[MATH] op=") + op_name(op) + " items=" + std::to_string(items) +
                           " chosen=" + router.choose(op, items).info().id;
        for (const BackendInfo* info : router.backends()) {
            const Backend* backend = router.find(info->id);
            if (!backend || !backend->offers(op)) continue;
            line += " " + info->id + "=" + seconds(router.estimate(op, info->id, items)) + "s";
        }
        for (const FormCost& cost : router.costs()) {
            if (cost.op == op && cost.small_items != 0 && !cost.measured && !cost.note.empty()) {
                line += " ineligible:" + cost.backend + "=" + quoted(cost.note);
            }
        }
        out += line + "\n";
    }
    return out;
}

// Serialize complete cost records with escaped identities and precise durations.
std::string costs_json(const std::vector<FormCost>& costs) {
    std::string out = "[";

    for (std::size_t i = 0; i < costs.size(); ++i) {
        const FormCost& c = costs[i];
        std::string note;
        for (const char ch : c.note) {
            if (ch == '"' || ch == '\\') note += '\\';
            if (static_cast<unsigned char>(ch) >= 0x20) note += ch;
        }
        // Identities can contain long device names; grow the record instead of truncating it.
        std::string line;
        const auto append = [&](const char* key, const std::string& value) {
            line += std::string(", \"") + key + "\": " + value;
        };
        // Quote arbitrary backend keys and diagnostics for the costs cache.
        const auto quote = [](const std::string& value) {
            std::string result = "\"";
            for (unsigned char ch : value) {
                if (ch == '"' || ch == '\\') result += '\\';
                if (ch >= 32) result += ch;
            }
            return result + "\"";
        };
        line = std::string(i ? ",\n  {\"op\": " : "\n  {\"op\": ") + quote(op_name(c.op));
        append("backend", quote(c.backend));
        append("device_key", quote(c.device_key));
        append("measured", c.measured ? "true" : "false");
        append("exact", c.exact ? "true" : "false");
        // Keep enough significant digits for small measured durations.
        const auto number = [](double value) {
            char text[48];
            std::snprintf(text, sizeof(text), "%.17g", value);
            return std::string(text);
        };
        append("fixed_s", number(c.fixed_s));
        append("per_item_s", number(c.per_item_s));
        append("small_items", std::to_string(c.small_items));
        append("large_items", std::to_string(c.large_items));
        append("small_s", number(c.small_s));
        append("large_s", number(c.large_s));
        append("note", quote(c.note));
        out += line + "}";
    }
    return out + "\n]\n";
}

}  // namespace davinci::machine::math
