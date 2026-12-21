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

#include "hierarchy/deep_scalar.hpp"
#include "hierarchy/tree_columns.hpp"
#include "io/layout_probe_tree_view.hpp"

#include <algorithm>
#include <cmath>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace davinci::hierarchy {
namespace {
using Integer = __int128;

// Checked scalar arithmetic: overflow refuses before a comparison could give
// the wrong answer. O(1), no allocation; inputs are signed 128-bit integers.
Integer multiply(Integer a, Integer b) {
    Integer out;
    if (__builtin_mul_overflow(a, b, &out)) throw std::overflow_error("frame measure product exceeds int128");
    return out;
}

// Accumulate an exact area or perimeter bracket, refusing int128 overflow.
// O(1), no allocation; both inputs are already exact integers.
Integer add(Integer a, Integer b) {
    Integer out;
    if (__builtin_add_overflow(a, b, &out)) throw std::overflow_error("frame measure sum exceeds int128");
    return out;
}

// Floor square root for nonnegative int128. A monotone binary search with
// divisions avoids overflowing a trial square. O(64), no allocation.
Integer integer_sqrt(Integer square) {
    unsigned __int128 lo = 0, hi = static_cast<unsigned __int128>(1) << 64;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (mid <= static_cast<unsigned __int128>(square) / mid) lo = mid;
        else hi = mid;
    }
    return static_cast<Integer>(lo);
}

// Boundary length of a keyhole ring: collinear opposite traversals cancel.
// Group primitive integer supporting lines, sweep their directed intervals,
// then bracket each surviving segment's length with 16 fractional bits.
// Round only the total. O(vertices log vertices), ~128 B per edge plus allocation overhead, transient;
// refuses an undecided bracket, as the flat row-filter arithmetic does.
using PerimeterEvent = std::tuple<int64_t, int64_t, Integer, int64_t, int>;

// Sweep reusable events by supporting line and scalar position. Inputs are
// transformed ring columns; returns the flat integer boundary length.
template <typename T>
Integer perimeter(const std::vector<T>& x, const std::vector<T>& y,
                  std::vector<PerimeterEvent>& events) {
    events.clear();
    for (size_t k = 0; k < x.size(); ++k) {
        const size_t j = (k + 1) % x.size();
        const Integer delta_x = Integer(x[j]) - x[k], delta_y = Integer(y[j]) - y[k];
        if (delta_x < std::numeric_limits<T>::min() || delta_x > std::numeric_limits<T>::max() ||
            delta_y < std::numeric_limits<T>::min() || delta_y > std::numeric_limits<T>::max())
            throw std::overflow_error("deep perimeter delta exceeds coordinate width");
        if (add(multiply(delta_x, delta_x), multiply(delta_y, delta_y)) > std::numeric_limits<int64_t>::max())
            throw std::overflow_error("deep perimeter edge exceeds the exact length budget");
        int64_t dx = static_cast<int64_t>(delta_x), dy = static_cast<int64_t>(delta_y);
        if (dx == 0 && dy == 0) continue;
        const int64_t divisor = std::gcd(std::abs(dx), std::abs(dy));
        dx /= divisor; dy /= divisor;
        if (dx < 0 || (dx == 0 && dy < 0)) { dx = -dx; dy = -dy; }
        const Integer intercept = Integer(dx) * y[k] - Integer(dy) * x[k];
        const int64_t a = dx != 0 ? x[k] : y[k], b = dx != 0 ? x[j] : y[j];
        const int direction = a < b ? 1 : -1;
        events.emplace_back(dx, dy, intercept, std::min(a, b), direction);
        events.emplace_back(dx, dy, intercept, std::max(a, b), -direction);
    }
    std::sort(events.begin(), events.end());
    Integer lower = 0, upper = 0, manhattan = 0;
    int winding = 0;
    PerimeterEvent previous{};
    for (const auto& event : events) {
        const auto [dx, dy, intercept, position, delta] = event;
        const auto [px, py, pi, start, ignored] = previous;
        (void)ignored;
        if (dx != px || dy != py || intercept != pi) winding = 0;
        if (winding != 0 && position != start) {
            const Integer steps = (Integer(position) - start) / (dx != 0 ? dx : dy);
            const Integer square = multiply(multiply(steps, steps), add(multiply(dx, dx), multiply(dy, dy)));
            manhattan = add(manhattan, steps * (std::abs(dx) + Integer(std::abs(dy))));
            // Match the tensor's int64 square and its scaled-sum budget:
            // 16 fractional bits plus one doubling bit leave 46 magnitude bits.
            if (square > std::numeric_limits<int64_t>::max() || manhattan >= (Integer(1) << 46))
                throw std::overflow_error("deep perimeter exceeds the exact length budget");
            const Integer q = integer_sqrt(square);
            const Integer rem = square - q * q;
            Integer low = q << 16, high = low;
            if (rem != 0) {
                // The tensor bracket shifts an int64 square by 32 bits;
                // 2^31 is the largest exclusive bound that keeps it signed.
                if (square < (Integer(1) << 31)) {
                    low = integer_sqrt(square << 32); high = low + 1;
                } else {
                    low += (rem << 16) / (2 * q + 1);
                    high += ((rem << 16) + 2 * q - 1) / (2 * q);
                }
            }
            lower = add(lower, low); upper = add(upper, high);
        }
        winding += delta;
        previous = event;
    }
    const Integer low = (lower + 32768) >> 16, high = (upper + 32768) >> 16;
    if (low != high) throw std::overflow_error("with_perimeter: the integer bracket does not decide the rounding of this outline -- too many sloped edges for a 16-bit scale");
    return low;
}


// Narrow an exact nonnegative scalar only after proving the carrier fits.
// O(1), no allocation; a negative input is a violated measurement invariant.
int64_t checked_scalar(Integer value) {
    if (value < 0 || value > std::numeric_limits<int64_t>::max())
        throw std::overflow_error("deep scalar exceeds int64");
    return static_cast<int64_t>(value);
}

// Round a finite nonnegative weighted total to nearest, ties to even,
// independently of the ambient rounding mode. The tensor body returns a
// Python integer even beyond int64, so format that one already-rounded
// integer in C++ for the binding. O(1), at most 309 decimal digits of scratch.
DeepScalarResult rounded_scalar(double value) {
    if (!std::isfinite(value) || value < 0)
        throw std::overflow_error("deep weighted scalar is not finite and nonnegative");
    const double base = std::floor(value), fraction = value - base;
    const double rounded = base + (fraction > 0.5 ||
        (fraction == 0.5 && std::fmod(base, 2.0) != 0.0) ? 1.0 : 0.0);
    DeepScalarResult result;
    if (rounded < std::ldexp(1.0, 63)) result.value = static_cast<int64_t>(rounded);
    else {
        // max_exponent10 + 1 digits cover every finite double's integer
        // part; three extra bytes cover formatting without an allocation.
        char buffer[std::numeric_limits<double>::max_exponent10 + 4];
        const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), rounded,
                                              std::chars_format::fixed, 0);
        if (converted.ec != std::errc()) throw std::overflow_error("deep scalar decimal carrier overflow");
        result.integer_text.assign(buffer, converted.ptr);
    }
    return result;
}

// The CPU tensor reduction's double lanes, selected without loading a
// tensor runtime. Honour its explicit capability override as well as the
// host's instruction set. The generic x86 carrier is also 32 bytes;
// the base arm carrier is 16 bytes. O(1), no allocation; 2, 4 or 8 lanes.
std::size_t sum_lanes() {
#if defined(__aarch64__)
    constexpr std::size_t base_lanes = 2;
#else
    constexpr std::size_t base_lanes = 4;
#endif
    const char* capability = std::getenv("ATEN_CPU_CAPABILITY");
    if (capability) {
        if (std::strcmp(capability, "default") == 0) return base_lanes;
        if (std::strcmp(capability, "avx2") == 0 || std::strcmp(capability, "sve256") == 0) return 4;
        if (std::strcmp(capability, "avx512") == 0) return 8;
    }
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) return 8;
    if (__builtin_cpu_supports("avx2")) return 4;
#endif
    return base_lanes;
}

// Match the CPU tensor sum's four interleaved chains and four-level cascade.
// Each level folds groups of 16 partial sums, the CPU tensor reducer's
// radix, limiting serial rounding accumulation. Preserve tail addition order:
// a mathematically equivalent serial sum can change the rounded integer.
// Inputs: count nonnegative terms supplied by value(row); output: their
// float64 sum. O(count), 1024 B fixed scratch, no materialized product column.
template <typename Value>
double fractional_sum(std::size_t count, Value value) {
    const std::size_t width = sum_lanes();
    const std::size_t lanes = count >= 4 * width ? width : 1;
    const std::size_t step = 4 * lanes;
    constexpr std::size_t radix = 16;
    double sums[4][4][8] = {};
    const std::size_t blocks = count / step;
    for (std::size_t block = 0; block < blocks; ++block) {
        for (std::size_t chain = 0; chain < 4; ++chain)
            for (std::size_t lane = 0; lane < lanes; ++lane)
                sums[0][chain][lane] += value(block * step + chain * lanes + lane);
        std::size_t carry = block + 1;
        for (std::size_t level = 0; level < 3 && carry % radix == 0; ++level) {
            for (std::size_t chain = 0; chain < 4; ++chain)
                for (std::size_t lane = 0; lane < lanes; ++lane) {
                    sums[level + 1][chain][lane] += sums[level][chain][lane];
                    sums[level][chain][lane] = 0;
                }
            carry /= radix;
        }
    }
    for (std::size_t level = 1; level < 4; ++level)
        for (std::size_t chain = 0; chain < 4; ++chain)
            for (std::size_t lane = 0; lane < lanes; ++lane)
                sums[0][chain][lane] += sums[level][chain][lane];
    std::size_t end = blocks * step;
    while (lanes > 1 && count - end >= lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) sums[0][0][lane] += value(end + lane);
        end += lanes;
    }
    double tail = 0;
    for (; end < count; ++end) tail += value(end);
    if (lanes == 1) { sums[0][0][0] += tail; tail = 0; }
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        double combined = sums[0][0][lane];
        for (std::size_t chain = 1; chain < 4; ++chain) combined += sums[0][chain][lane];
        tail += combined;
    }
    return tail;
}

template <class Source, class Target>
void convert_pin(const CheckedView& view, std::byte* storage) {
    const auto* first = static_cast<const Source*>(view.data);
    auto* out = reinterpret_cast<Target*>(storage);
    if (view.stride == 1) {
        std::copy_n(first, view.length, out);
    } else {
        #pragma omp parallel for if(view.length >= 32768)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(view.length); ++i)
            out[i] = static_cast<Target>(first[i * view.stride]);
    }
}

template <class Target>
void convert_pin(const CheckedView& view, std::unique_ptr<std::byte[]>& output) {
    if (view.length > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(Target))
        throw std::overflow_error("buffer size overflow");
    if (!view.length) return;
    output.reset(new std::byte[view.length * sizeof(Target)]);
    switch (view.kind) {
        case ColumnKind::Int32: return convert_pin<int32_t, Target>(view, output.get());
        case ColumnKind::Int64: return convert_pin<int64_t, Target>(view, output.get());
        case ColumnKind::UInt8: return convert_pin<uint8_t, Target>(view, output.get());
        case ColumnKind::Bool: return convert_pin<bool, Target>(view, output.get());
        case ColumnKind::UInt32: return convert_pin<uint32_t, Target>(view, output.get());
        case ColumnKind::Float64: return convert_pin<double, Target>(view, output.get());
        case ColumnKind::UInt64: return convert_pin<uint64_t, Target>(view, output.get());
        case ColumnKind::Int8: return convert_pin<int8_t, Target>(view, output.get());
        case ColumnKind::Int16: return convert_pin<int16_t, Target>(view, output.get());
        case ColumnKind::UInt16: return convert_pin<uint16_t, Target>(view, output.get());
    }
}

template <class T>
void snapshot(const void* src, size_t count, std::vector<T>& out) {
    out.resize(count);
    if (count) std::memcpy(out.data(), src, count * sizeof(T));
}

template <class T>
void snapshot_cell_ids(const void* source, std::vector<uint32_t>& owners, size_t cells) {
    const auto* next = static_cast<const std::byte*>(source);
    std::generate(owners.begin(), owners.end(), [&]() -> uint32_t {
        T id;
        std::memcpy(&id, next, sizeof(id));
        next += sizeof(id);
        const auto index = static_cast<uint64_t>(id);
        if (index >= cells || index > UINT32_MAX)
            throw std::invalid_argument("weighted cell outside plan");
        return static_cast<uint32_t>(index);
    });
}
} // namespace

void DeepColumnInput::bind(const TypedSpan& span, ColumnKind target) {
    pin_ = span.view(span.kind(), span.width(), 0, span.length());
    if (target == pin_.kind && (pin_.length < 2 || pin_.stride == 1)) {
        data = pin_.data;
        writable = pin_.writable;
        return;
    }
    switch (target) {
        case ColumnKind::Int32: convert_pin<int32_t>(pin_, converted_); break;
        case ColumnKind::Int64: convert_pin<int64_t>(pin_, converted_); break;
        case ColumnKind::UInt8: convert_pin<uint8_t>(pin_, converted_); break;
        case ColumnKind::Bool: convert_pin<bool>(pin_, converted_); break;
        case ColumnKind::UInt32: convert_pin<uint32_t>(pin_, converted_); break;
        case ColumnKind::Float64: convert_pin<double>(pin_, converted_); break;
        case ColumnKind::UInt64: convert_pin<uint64_t>(pin_, converted_); break;
        case ColumnKind::Int8: convert_pin<int8_t>(pin_, converted_); break;
        case ColumnKind::Int16: convert_pin<int16_t>(pin_, converted_); break;
        case ColumnKind::UInt16: convert_pin<uint16_t>(pin_, converted_); break;
    }
    data = converted_.get();
    writable = true;
}

void WeightedScalarRows::assign(const void* measures, const void* owners, ColumnKind owner_kind,
                                size_t rows, const void* weights, size_t cells) {
    owners_.resize(rows);
    switch (owner_kind) {
        case ColumnKind::Int8: snapshot_cell_ids<int8_t>(owners, owners_, cells); break;
        case ColumnKind::UInt8: snapshot_cell_ids<uint8_t>(owners, owners_, cells); break;
        case ColumnKind::Int16: snapshot_cell_ids<int16_t>(owners, owners_, cells); break;
        case ColumnKind::UInt16: snapshot_cell_ids<uint16_t>(owners, owners_, cells); break;
        case ColumnKind::Int32: snapshot_cell_ids<int32_t>(owners, owners_, cells); break;
        case ColumnKind::UInt32: snapshot_cell_ids<uint32_t>(owners, owners_, cells); break;
        case ColumnKind::Int64: snapshot_cell_ids<int64_t>(owners, owners_, cells); break;
        case ColumnKind::UInt64: snapshot_cell_ids<uint64_t>(owners, owners_, cells); break;
        default: throw std::invalid_argument("weighted cell ids must hold integers");
    }
    snapshot(measures, rows, measures_);
    snapshot(weights, cells, weights_);
}

DeepScalarResult WeightedScalarRows::total() const {
    return scalar_weighted_sum(measures_, owners_, weights_, {}, false);
}

void widen_cell_ids(const std::vector<uint32_t>& ids, int64_t* out) noexcept {
    std::copy(ids.begin(), ids.end(), out);
}

RingLengthError ring_length_error(size_t x, size_t y, size_t starts,
                                  size_t sizes, size_t owners) noexcept {
    if (starts != sizes || owners != sizes) return RingLengthError::Rows;
    if (x != y) return RingLengthError::Vertices;
    return RingLengthError::Valid;
}

double projection_extent(double extent) noexcept {
    return extent * (1.0 + 0x1p-40) + 2.0;
}

ProjectionBytes projection_bytes(uint64_t rings, uint64_t vertices, int width, int ring_columns) noexcept {
    const Integer bytes = 2 * Integer(vertices) * width + 8 * Integer(rings) * ring_columns;
    return {static_cast<int64_t>(bytes >> 64), static_cast<uint64_t>(bytes)};
}

// Measure one row without a vertex-sized owner column. Area uses rebased
// products; the 2^62 budget and width-native deltas match the tensor guard.
// Inputs are valid row windows; complexity/memory are declared in the header.
template <typename T>
int64_t scalar_row_measure(const T* x, const T* y, std::size_t count,
                           ScalarOperation operation) {
    if (count == 0) return 0;
    if (operation == ScalarOperation::Perimeter) {
        std::vector<T> row_x(x, x + count), row_y(y, y + count);
        std::vector<PerimeterEvent> events;
        return checked_scalar(perimeter(row_x, row_y, events));
    }
    const T x0 = x[0], y0 = y[0];
    T xmin = x0, xmax = x0, ymin = y0, ymax = y0;
    for (std::size_t k = 0; k < count; ++k) {
        xmin = std::min(xmin, x[k]); xmax = std::max(xmax, x[k]);
        ymin = std::min(ymin, y[k]); ymax = std::max(ymax, y[k]);
    }
    // Certify BEFORE forming products: a full-width int64 row can exceed
    // even int128 in its cross subtraction. The 2^62 tensor budget also
    // certifies every intermediate; extents at 2^31 already fail its square.
    const Integer extent = std::max(Integer(xmax) - xmin, Integer(ymax) - ymin);
    if (extent > std::numeric_limits<T>::max() || extent >= (Integer(1) << 31) ||
        multiply(multiply(Integer(count), 2), extent * extent) >= (Integer(1) << 62))
        throw std::overflow_error("deep area ring exceeds the exact shoelace budget");
    Integer area = 0;
    for (std::size_t k = 0; k < count; ++k) {
        const auto next = (k + 1) % count;
        const Integer ax = Integer(x[k]) - x0, ay = Integer(y[k]) - y0;
        const Integer bx = Integer(x[next]) - x0, by = Integer(y[next]) - y0;
        area = add(area, multiply(ax, by) - multiply(bx, ay));
    }
    return checked_scalar(area < 0 ? -area : area);
}

// The tensor contract tests whole weights over ROWS, including unreachable
// ones, rather than over every cell. Preserve that choice and row ordering.
// Preconditions, result and storage bounds are specified in the header.
DeepScalarResult scalar_weighted_sum(const std::vector<int64_t>& measures,
                            const std::vector<uint32_t>& cells,
                            const std::vector<double>& weights,
                            const std::vector<uint64_t>& odd, bool area) {
    bool whole = true;
    for (uint32_t cell : cells) {
        const double weight = weights[cell];
        if (!std::isfinite(weight) || weight < 0 || weight >= std::ldexp(1.0, 63))
            throw std::overflow_error("deep scalar weight exceeds int64");
        whole = whole && weight == std::floor(weight);
    }
    if (!whole) {
        // One row's weighted quantity, formed with separate conversion and
        // multiply exactly as the tensor body; O(1), no extra row memory.
        return rounded_scalar(fractional_sum(measures.size(), [&](std::size_t row) {
            return weights[cells[row]] * static_cast<double>(area ? measures[row] >> 1 : measures[row]);
        }));
    }
    Integer exact = 0, deficit = 0;
    for (std::size_t row = 0; row < measures.size(); ++row) {
        const auto cell = cells[row];
        exact = add(exact, multiply(static_cast<int64_t>(weights[cell]), measures[row]));
        if (area && (measures[row] & 1)) deficit = add(deficit, odd[cell]);
    }
    // The tensor body guards the doubled total before area's halving.
    (void)checked_scalar(exact);
    DeepScalarResult result;
    result.value = checked_scalar(area ? (exact - deficit) >> 1 : exact);
    return result;
}

template <typename T>
std::vector<int64_t> scalar_row_measures(const T* x, const T* y, std::size_t vertices,
                                        const int64_t* starts, const int64_t* sizes,
                                        std::size_t rows, ScalarOperation operation) {
    // Validate windows before starting workers; retain arithmetic failures
    // and rethrow on the caller rather than crossing an OpenMP boundary.
    for (std::size_t row = 0; row < rows; ++row) {
        const auto start = starts[row], size = sizes[row];
        if (start < 0 || size < 0 || static_cast<uint64_t>(start) > vertices ||
            static_cast<uint64_t>(size) > vertices - static_cast<uint64_t>(start))
            throw std::invalid_argument("row measure window outside vertices");
    }
    std::vector<int64_t> result(rows);
    std::exception_ptr failure;
    #pragma omp parallel for
    for (std::size_t row = 0; row < rows; ++row) {
        try {
            result[row] = sizes[row] == 0 ? 0 : scalar_row_measure(
                x + starts[row], y + starts[row], static_cast<std::size_t>(sizes[row]), operation);
        } catch (...) {
            #pragma omp critical
            { if (!failure) failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return result;
}

template std::vector<int64_t> scalar_row_measures<int32_t>(const int32_t*, const int32_t*, std::size_t, const int64_t*, const int64_t*, std::size_t, ScalarOperation);
template std::vector<int64_t> scalar_row_measures<int64_t>(const int64_t*, const int64_t*, std::size_t, const int64_t*, const int64_t*, std::size_t, ScalarOperation);

template int64_t scalar_row_measure<int32_t>(const int32_t*, const int32_t*, std::size_t, ScalarOperation);
template int64_t scalar_row_measure<int64_t>(const int64_t*, const int64_t*, std::size_t, ScalarOperation);

TypedSpan tree_levels_column(const PlacementTree& tree) {
    const auto& levels = tree.levels();
    std::vector<int64_t> widened(levels.begin(), levels.end());
    return take_tree_column(widened);
}

TypedSpan tree_reached_column(const PlacementTree& tree) {
    auto reached = tree.reached();
    return take_tree_column(reached);
}

TypedSpan tree_multiplicity_column(const PlacementTree& tree) {
    const auto& counts = tree.multiplicity();
    std::vector<int64_t> column(counts.begin(), counts.end());
    return take_tree_column(column);
}

HierProfile tree_profile(const LayoutDatabase& db, const PlacementTree& tree,
                         HierProfileOptions& options, double& seconds) {
    PlacementTreeProfileView view(tree, db);
    const auto start = std::chrono::steady_clock::now();
    auto result = hierarchy_profile(db, view, std::move(options));
    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

HierProfile tree_neighbours(const LayoutDatabase& db, const PlacementTree& tree,
                            NeighbourProfileCache& cache, std::vector<uint32_t>& keys,
                            HierProfileOptions& options, double& seconds) {
    PlacementTreeProfileView view(tree, db);
    return cache.get(db, view, std::move(keys), std::move(options), seconds);
}

}  // namespace davinci::hierarchy
