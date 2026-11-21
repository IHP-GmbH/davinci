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
#include <string>

namespace davinci::hierarchy {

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
