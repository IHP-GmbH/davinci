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

#include "hierarchy/placement_tree.hpp"
#include "hierarchy/owner_view.hpp"
#include <string>

namespace davinci::hierarchy {

// A contiguous argument admitted from another extension. Matching columns
// borrow the pinned storage. A width change or strided input takes one pass.
class DeepColumnInput {
public:
    void bind(const TypedSpan& span, ColumnKind target);
    const void* data = nullptr;
    bool writable = false;

private:
    CheckedView pin_;
    std::unique_ptr<std::byte[]> converted_;
};

void widen_cell_ids(const std::vector<uint32_t>& ids, int64_t* out) noexcept;
enum class RingLengthError { Valid, Rows, Vertices };
RingLengthError ring_length_error(size_t x, size_t y, size_t starts,
                                  size_t sizes, size_t owners) noexcept;

double projection_extent(double extent) noexcept;
struct ProjectionBytes { int64_t high; uint64_t low; };
ProjectionBytes projection_bytes(uint64_t rings, uint64_t vertices, int width, int ring_columns) noexcept;

// The four whole-layer reductions; the binding returns only one scalar/box.
enum class ScalarOperation : uint8_t { Bbox, IsEmpty, Area, Perimeter };

struct DeepScalarResult {
    CoordBox box;
    int64_t value = 0;
    // Fractional tensor totals may exceed int64. C++ rounds and formats
    // that single integer; the binding only parses its decimal carrier.
    std::string integer_text;
    bool empty = true;
};

// Copy public writable buffers before releasing the interpreter lock. Unaligned
// external arrays are permitted. Row owner checks precede weight arithmetic.
class WeightedScalarRows {
public:
    void assign(const void* measures, const void* owners, ColumnKind owner_kind,
                size_t rows, const void* weights, size_t cells);
    DeepScalarResult total() const;

private:
    std::vector<int64_t> measures_;
    std::vector<uint32_t> owners_;
    std::vector<double> weights_;
};

// One closed stored/projected ring's nonnegative doubled area or rounded
// boundary length. Windows must be valid, count may be zero. Exact checked
// integer arithmetic; throws on overflow or an undecided perimeter bracket.
// O(count log count), O(count) scratch for perimeter; O(count), O(1) for area.
template <typename T>
[[nodiscard]] int64_t scalar_row_measure(const T* x, const T* y, std::size_t count,
                                        ScalarOperation operation);

// Batch form of the same checked row measure, in caller order. Windows
// are validated before workers start; arithmetic failures return to the
// caller. Row kernels retain their bounds above, plus O(rows) output.
template <typename T>
[[nodiscard]] std::vector<int64_t> scalar_row_measures(
    const T* x, const T* y, std::size_t vertices, const int64_t* starts,
    const int64_t* sizes, std::size_t rows, ScalarOperation operation);

// Sum stored-row measures with per-cell weights in row order. The all-whole
// branch uses exact integer products and the odd-image deficit before area's
// final halving; fractional weights round the weighted total once, to even.
// All columns must cover their indexes. O(rows), O(1) additional memory;
// exact totals refuse outside int64; rounded fractional totals use the
// result's decimal scalar carrier when necessary, matching the tensor body.
[[nodiscard]] DeepScalarResult scalar_weighted_sum(const std::vector<int64_t>& measures,
                                         const std::vector<uint32_t>& cells,
                                         const std::vector<double>& weights,
                                         const std::vector<uint64_t>& odd,
                                         bool area);

// Binding entry: forward valid columns and operation to the owning tree.
// Returns its scalar carrier; preconditions, work and storage are unchanged.
template <typename T>
[[nodiscard]] DeepScalarResult reduce_deep_scalar(const PlacementTree& tree,
                                                 const LayerRings<T>& rings,
                                                 ScalarOperation operation) {
    return tree.scalar_reduce(rings, operation);
}

}  // namespace davinci::hierarchy
