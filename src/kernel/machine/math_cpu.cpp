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

// The math interface's shared pieces (machine/math.hpp) and THE CPU BACKEND: our own OpenMP
// code for every operation -- the reference every other backend is verified against.

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "machine/math.hpp"
#include "machine/checked_shape.hpp"

namespace davinci::machine::math {

namespace {

constexpr const char* kOpNames[kOpCount] = {"sort_keys",          "exclusive_scan", "reduce",
                                            "segmented_sum",      "connected_components",
                                            "window_sum_2d",      "orientation_signs", "dense_gemm",
                                            "arg_sort"};

// Below this many items an operation runs on one thread: a team's start costs more than it saves.
constexpr std::int64_t kParallelItems = 1 << 16;

}  // namespace

// Return a static operation name, or unknown for an invalid id.
const char* op_name(Op op) {
    const int index = static_cast<int>(op);
    return index >= 0 && index < kOpCount ? kOpNames[index] : "unknown";
}

// Resolve an operation name, leaving the output unchanged on failure.
bool op_from_name(const std::string& name, Op& op) {
    for (int i = 0; i < kOpCount; ++i) {
        if (name == kOpNames[i]) {
            op = static_cast<Op>(i);
            return true;
        }
    }
    return false;
}

// Bound all simultaneously live buffers; sums use wide arithmetic before narrowing to bytes.
std::int64_t peak_device_bytes(Op op, const MemoryShape& s) {
    for (auto n : {s.items,s.rows,s.cols,s.depth,s.entries,s.values,s.outputs}) if (n < 0) return -1;
    __int128 bytes = 0;
    switch (op) {
        case Op::ExclusiveScan: bytes = __int128(s.items)*64; break;
        case Op::Reduce: bytes = __int128(s.items)*16 + 16; break;
        case Op::SegmentedSum: bytes = __int128(s.rows)*16 + __int128(s.entries)*4 + __int128(s.values)*8 + 32; break;
        case Op::ConnectedComponents: bytes = __int128(s.items)*4 + __int128(s.entries)*8 + 16; break;
        case Op::WindowSum2D: {
            const __int128 cells = __int128(s.rows)*s.cols;
            if (cells > INT64_MAX/16) return -1;
            bytes = cells*16 + __int128(s.outputs)*8 + 24;
            break;
        }
        case Op::OrientationSigns: bytes = __int128(s.items)*25 + 24; break;
        // An external matrix implementation's private temporaries have no enforceable bound.
        case Op::DenseGemm:
        case Op::SortKeys: return -1;
        default: return -1;
    }
    return bytes <= INT64_MAX ? static_cast<std::int64_t>(bytes) : -1;
}

// ------------------------------------------------------------------ default bodies: decline

namespace {
// Record the unsupported operation and leave caller arrays untouched.
bool decline(Op op, std::string& why) {
    why = std::string(op_name(op)) + " is not offered by this backend";
    return false;
}
}  // namespace

// Default operations decline without reading inputs or writing outputs.
bool Backend::sort_keys(std::int64_t*, std::int64_t, std::string& why) { return decline(Op::SortKeys, why); }
// Default operations decline without reading inputs or writing outputs.
bool Backend::exclusive_scan(const std::int64_t*, std::int64_t*, std::int64_t, std::string& why) {
    return decline(Op::ExclusiveScan, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::reduce(const std::int64_t*, std::int64_t, ReduceKind, std::int64_t&, std::string& why) {
    return decline(Op::Reduce, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::segmented_sum(const std::int64_t*, std::int64_t, const std::uint32_t*, const std::int64_t*,
                            std::int64_t*, std::string& why) {
    return decline(Op::SegmentedSum, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::connected_components(std::int64_t, const std::uint32_t*, std::int64_t, std::uint32_t*,
                                   std::string& why) {
    return decline(Op::ConnectedComponents, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::window_sum_2d(const std::int64_t*, const WindowSpec&, std::int64_t*, std::string& why) {
    return decline(Op::WindowSum2D, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::orientation_signs(const std::int32_t*, const std::int32_t*, std::int64_t, std::int8_t*,
                                std::string& why) {
    return decline(Op::OrientationSigns, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::dense_gemm(std::int64_t, std::int64_t, std::int64_t, const double*, const double*, double*,
                         std::string& why) {
    return decline(Op::DenseGemm, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::arg_sort(const KeyColumn*, int, std::int64_t, std::uint32_t*, std::string& why) {
    return decline(Op::ArgSort, why);
}
// Default operations decline without reading inputs or writing outputs.
bool Backend::arg_sort_wide(const KeyColumn*, int, std::int64_t, std::int64_t*, std::string& why) {
    return decline(Op::ArgSort, why);
}

// Check representable input extents and an exact-integer partial-sum bound.
bool gemm_is_exact(const double* a, std::int64_t a_count, const double* b, std::int64_t b_count, std::int64_t k) {
    constexpr double kLimit = 9007199254740992.0;  // 2^53
    const auto largest = [&](const double* values, std::int64_t count, double& top) {
        top = 0.0;
        for (std::int64_t i = 0; i < count; ++i) {
            const double v = values[i];
            if (!std::isfinite(v) || v != std::nearbyint(v) || std::fabs(v) >= kLimit) {
                return false;
            }
            top = std::max(top, std::fabs(v));
        }
        return true;
    };
    double top_a = 0.0;
    double top_b = 0.0;
    if (!count_fits(a_count) || !count_fits(b_count) || k < 0 || !largest(a, a_count, top_a) || !largest(b, b_count, top_b)) {
        return false;
    }
    // In long double (64-bit mantissa on x86) the bound itself is computed without rounding
    // past the 2^53 line for any k the engine uses.
    return static_cast<long double>(top_a) * top_b * static_cast<long double>(k) < kLimit;
}

// ------------------------------------------------------------------ the CPU backend

namespace {

class CpuBackend final : public Backend {
public:
    // Own a positive maximum team size and immutable host identity.
    explicit CpuBackend(int threads) : threads_(std::max(1, threads)) {
        info_.id = "cpu";
        info_.device_key = "host";
        info_.api = "host";
    }

    // Borrow immutable host identity for this backend lifetime.
    const BackendInfo& info() const override { return info_; }
    // All operations have a checked exact CPU implementation.
    bool offers(Op) const override { return true; }

    // Sorted runs per thread, then pairwise merges: O(n log n) work, log(threads) merge rounds.
    bool sort_keys(std::int64_t* keys, std::int64_t n, std::string& why) override {
        if (!shape_ok(count_fits(n), why)) return false;
        if (!n) return true;
        const int team = team_for(n);
        if (team == 1) {
            std::sort(keys, keys + n);
            return true;
        }
        std::vector<std::int64_t> bounds(static_cast<std::size_t>(team) + 1);
        for (int t = 0; t <= team; ++t) {
            bounds[static_cast<std::size_t>(t)] = n / team * t + n % team * t / team;
        }
#pragma omp parallel for num_threads(team) schedule(static)
        for (int t = 0; t < team; ++t) {
            std::sort(keys + bounds[static_cast<std::size_t>(t)], keys + bounds[static_cast<std::size_t>(t) + 1]);
        }
        for (int width = 1; width < team; width *= 2) {
            const int pairs = (team + 2 * width - 1) / (2 * width);
#pragma omp parallel for num_threads(std::min(team, pairs)) schedule(static)
            for (int p = 0; p < pairs; ++p) {
                const int left = p * 2 * width;
                const int middle = std::min(team, left + width);
                const int right = std::min(team, left + 2 * width);
                if (middle < right) {
                    std::inplace_merge(keys + bounds[static_cast<std::size_t>(left)],
                                       keys + bounds[static_cast<std::size_t>(middle)],
                                       keys + bounds[static_cast<std::size_t>(right)]);
                }
            }
        }
        return true;
    }

    // Scan blocks of the actual team, including serialized or dynamically reduced teams.
    bool exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n, std::string& why) override {
        if (!shape_ok(count_fits(n), why)) return false;
        const int team = team_for(n);
        std::vector<std::uint64_t> block_total(static_cast<std::size_t>(team) + 1, 0);
#pragma omp parallel num_threads(team)
        {
            const int t = omp_get_thread_num();
            const int actual = omp_get_num_threads();
            const std::int64_t begin = n / actual * t + n % actual * t / actual;
            const std::int64_t end = n / actual * (t + 1) + n % actual * (t + 1) / actual;
            std::uint64_t sum = 0;
            for (std::int64_t i = begin; i < end; ++i) {
                sum += static_cast<std::uint64_t>(in[i]);
            }
            block_total[static_cast<std::size_t>(t) + 1] = sum;
#pragma omp barrier
#pragma omp single
            for (int b = 1; b <= actual; ++b) {
                block_total[static_cast<std::size_t>(b)] += block_total[static_cast<std::size_t>(b) - 1];
            }
            std::uint64_t running = block_total[static_cast<std::size_t>(t)];
            for (std::int64_t i = begin; i < end; ++i) {
                const std::uint64_t value = static_cast<std::uint64_t>(in[i]);  // read before `out` may overwrite it
                out[i] = static_cast<std::int64_t>(running);
                running += value;
            }
        }
        return true;
    }

    // Reduce n validated values with modular sums and signed extrema.
    bool reduce(const std::int64_t* in, std::int64_t n, ReduceKind kind, std::int64_t& result,
                std::string& why) override {
        if (!shape_ok(count_fits(n), why)) return false;
        const int team = team_for(n);
        if (kind == ReduceKind::Sum) {
            std::uint64_t sum = 0;
#pragma omp parallel for num_threads(team) reduction(+ : sum) schedule(static)
            for (std::int64_t i = 0; i < n; ++i) {
                sum += static_cast<std::uint64_t>(in[i]);
            }
            result = static_cast<std::int64_t>(sum);
        } else if (kind == ReduceKind::Min) {
            std::int64_t low = std::numeric_limits<std::int64_t>::max();
#pragma omp parallel for num_threads(team) reduction(min : low) schedule(static)
            for (std::int64_t i = 0; i < n; ++i) {
                low = std::min(low, in[i]);
            }
            result = low;
        } else {
            std::int64_t high = std::numeric_limits<std::int64_t>::min();
#pragma omp parallel for num_threads(team) reduction(max : high) schedule(static)
            for (std::int64_t i = 0; i < n; ++i) {
                high = std::max(high, in[i]);
            }
            result = high;
        }
        return true;
    }

    // Validate CSR offsets, then compute independent modular row sums.
    bool segmented_sum(const std::int64_t* row_start, std::int64_t rows, const std::uint32_t* column,
                       const std::int64_t* x, std::int64_t* y, std::string& why) override {
        if (!shape_ok(sparse_shape(row_start, rows), why)) return false;
        const int team = rows > 0 ? team_for(row_start[rows]) : 1;
#pragma omp parallel for num_threads(team) schedule(dynamic, 1024)
        for (std::int64_t r = 0; r < rows; ++r) {
            std::uint64_t sum = 0;
            for (std::int64_t k = row_start[r]; k < row_start[r + 1]; ++k) {
                sum += static_cast<std::uint64_t>(x[column[k]]);
            }
            y[r] = static_cast<std::int64_t>(sum);
        }
        return true;
    }

    // Union-find whose root is always the component's smallest vertex: a union hangs the
    // larger root under the smaller, so the label needs no second pass to normalise.
    bool connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edge_count,
                              std::uint32_t* labels, std::string& why) override {
        if (vertices < 0 || vertices > std::numeric_limits<std::uint32_t>::max() || !count_fits(edge_count, 8)) {
            why = "more vertices than a uint32 label names";
            return false;
        }
        if (!vertices) return edge_count == 0;
        for (std::int64_t e = 0; e < edge_count; ++e)
            if (pairs[2*e] >= vertices || pairs[2*e+1] >= vertices) {
                why = "edge endpoint is outside the vertex array"; return false;
            }
        std::iota(labels, labels + vertices, 0u);
        const auto root = [&](std::uint32_t v) {
            while (labels[v] != v) {
                labels[v] = labels[labels[v]];
                v = labels[v];
            }
            return v;
        };
        for (std::int64_t e = 0; e < edge_count; ++e) {
            const std::uint32_t a = root(pairs[2 * e]);
            const std::uint32_t b = root(pairs[2 * e + 1]);
            if (a != b) {
                labels[std::max(a, b)] = std::min(a, b);
            }
        }
        for (std::int64_t v = 0; v < vertices; ++v) {
            labels[v] = labels[labels[v]];  // parents are smaller, so one pass in order finishes the job
        }
        return true;
    }

    // A summed-area table (unsigned, so the four-corner difference is exact modulo 2^64),
    // then each window from its four corners.
    bool window_sum_2d(const std::int64_t* grid, const WindowSpec& spec, std::int64_t* sums,
                       std::string& why) override {
        std::int64_t cells = 0, outputs = 0;
        if (!shape_ok(window_shape(spec, cells, outputs), why)) return false;
        if (!outputs) return true;
        const std::int64_t width = spec.cols + 1;
        std::vector<std::uint64_t> table(static_cast<std::size_t>((spec.rows + 1) * width), 0);
        const int team = team_for(spec.rows * spec.cols);
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t r = 0; r < spec.rows; ++r) {  // row prefixes
            std::uint64_t running = 0;
            for (std::int64_t c = 0; c < spec.cols; ++c) {
                running += static_cast<std::uint64_t>(grid[r * spec.cols + c]);
                table[static_cast<std::size_t>((r + 1) * width + c + 1)] = running;
            }
        }
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t c = 1; c <= spec.cols; ++c) {  // then column prefixes of those
            for (std::int64_t r = 1; r <= spec.rows; ++r) {
                table[static_cast<std::size_t>(r * width + c)] += table[static_cast<std::size_t>((r - 1) * width + c)];
            }
        }
        const std::int64_t out_rows = spec.out_rows();
        const std::int64_t out_cols = spec.out_cols();
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t i = 0; i < out_rows; ++i) {
            const std::int64_t r0 = i * spec.step_rows;
            const std::int64_t r1 = r0 + spec.window_rows;
            for (std::int64_t j = 0; j < out_cols; ++j) {
                const std::int64_t c0 = j * spec.step_cols;
                const std::int64_t c1 = c0 + spec.window_cols;
                const std::uint64_t value = table[static_cast<std::size_t>(r1 * width + c1)] -
                                            table[static_cast<std::size_t>(r0 * width + c1)] -
                                            table[static_cast<std::size_t>(r1 * width + c0)] +
                                            table[static_cast<std::size_t>(r0 * width + c0)];
                sums[i * out_cols + j] = static_cast<std::int64_t>(value);
            }
        }
        return true;
    }

    // In 128 bits: int32 differences reach 2^32 and their products 2^64, past int64.
    bool orientation_signs(const std::int32_t* segments, const std::int32_t* points, std::int64_t n,
                           std::int8_t* signs, std::string& why) override {
        if (!shape_ok(count_fits(n,16), why)) return false;
        const int team = team_for(n);
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int32_t* s = segments + 4 * i;
            const std::int32_t* p = points + 2 * i;
            const __int128 dx = static_cast<__int128>(s[2]) - s[0];
            const __int128 dy = static_cast<__int128>(s[3]) - s[1];
            const __int128 px = static_cast<__int128>(p[0]) - s[0];
            const __int128 py = static_cast<__int128>(p[1]) - s[1];
            const __int128 cross = dx * py - dy * px;
            signs[i] = static_cast<std::int8_t>((cross > 0) - (cross < 0));
        }
        return true;
    }

    // Row-blocked i-k-j loops; exact inputs only (the router checks), so the order of the
    // additions cannot change a digit.
    bool dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b, double* c,
                    std::string& why) override {
        std::int64_t ac, bc, cc, work;
        if (!shape_ok(matrix_shape(m,n,k,ac,bc,cc,work), why)) return false;
        if (!cc) return true;
        if (!gemm_is_exact(a,ac,b,bc,k)) { why = "matrix product is not provably exact"; return false; }
        const int team = team_for(work / 64);
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t i = 0; i < m; ++i) {
            double* row = c + i * n;
            std::fill(row, row + n, 0.0);
            for (std::int64_t p = 0; p < k; ++p) {
                const double scale = a[i * k + p];
                const double* source = b + p * n;
                for (std::int64_t j = 0; j < n; ++j) {
                    row[j] += scale * source[j];
                }
            }
        }
        return true;
    }

    // Stable lexicographic index sort, uint32 order.
    bool arg_sort(const KeyColumn* keys, int key_count, std::int64_t n, std::uint32_t* order,
                  std::string& why) override {
        if (!shape_ok(valid_keys(keys, key_count, n) && n <= std::int64_t{UINT32_MAX}, why)) return false;
        index_sort(keys, key_count, n, order);
        return true;
    }
    // Stable lexicographic index sort, int64 order.
    bool arg_sort_wide(const KeyColumn* keys, int key_count, std::int64_t n, std::int64_t* order,
                       std::string& why) override {
        if (!shape_ok(valid_keys(keys, key_count, n), why)) return false;
        index_sort(keys, key_count, n, order);
        return true;
    }

private:
    // Key views with data, a positive stride, and an addressable last element. O(keys).
    static bool valid_keys(const KeyColumn* keys, int key_count, std::int64_t n) {
        if (!count_fits(n) || key_count < 1 || key_count > kMaxSortKeys || !keys) return false;
        for (int c = 0; c < key_count; ++c) {
            if (keys[c].stride < 1 || (n && !keys[c].data)) return false;
            if (n && (n - 1) > (INT64_MAX / 8) / keys[c].stride) return false;
        }
        return true;
    }

    // Iota, then sorted runs per thread and pairwise merges (as sort_keys), comparing rows by
    // their keys read in place and then by index -- a total order, so the result is unique and
    // the same as any stable sort's. O(n log n) comparisons, each O(key_count).
    template <typename Index>
    void index_sort(const KeyColumn* keys, int key_count, std::int64_t n, Index* order) const {
        if (!n) return;
        const auto less = [keys, key_count](Index l, Index r) {
            for (int c = 0; c < key_count; ++c) {
                const std::int64_t a = keys[c].data[static_cast<std::int64_t>(l) * keys[c].stride];
                const std::int64_t b = keys[c].data[static_cast<std::int64_t>(r) * keys[c].stride];
                if (a != b) return a < b;
            }
            return l < r;
        };
        const int team = team_for(n);
#pragma omp parallel for num_threads(team) schedule(static)
        for (std::int64_t i = 0; i < n; ++i) order[i] = static_cast<Index>(i);
        if (team == 1) {
            std::sort(order, order + n, less);
            return;
        }
        std::vector<std::int64_t> bounds(static_cast<std::size_t>(team) + 1);
        for (int t = 0; t <= team; ++t) bounds[static_cast<std::size_t>(t)] = n / team * t + n % team * t / team;
#pragma omp parallel for num_threads(team) schedule(static)
        for (int t = 0; t < team; ++t)
            std::sort(order + bounds[static_cast<std::size_t>(t)], order + bounds[static_cast<std::size_t>(t) + 1], less);
        for (int width = 1; width < team; width *= 2) {
            const int pairs = (team + 2 * width - 1) / (2 * width);
#pragma omp parallel for num_threads(std::min(team, pairs)) schedule(static)
            for (int p = 0; p < pairs; ++p) {
                const int left = p * 2 * width;
                const int middle = std::min(team, left + width);
                const int right = std::min(team, left + 2 * width);
                if (middle < right) {
                    std::inplace_merge(order + bounds[static_cast<std::size_t>(left)],
                                       order + bounds[static_cast<std::size_t>(middle)],
                                       order + bounds[static_cast<std::size_t>(right)], less);
                }
            }
        }
    }

    // Respect the dispatch grant and calling thread's runtime limit on every invocation.
    int team_for(std::int64_t items) const {
        const int grant = DispatchScope::threads() > 0 ? DispatchScope::threads() : omp_get_max_threads();
        return items >= kParallelItems ? std::max(1, std::min({threads_, grant, omp_get_max_threads()})) : 1;
    }

    BackendInfo info_;
    int threads_;
};

}  // namespace

// Return an owned exact reference backend with a positive thread ceiling.
std::unique_ptr<Backend> make_cpu_backend(int threads) { return std::make_unique<CpuBackend>(threads); }

}  // namespace davinci::machine::math
