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

// One window, decimal integer fractions p/q, inclusive lower bound and optional
// inclusive upper. Empty strings mean open ends. Scalars use denominator 1.
struct FrameWindow {
    std::string lo_num, lo_den, hi_num, hi_den;
    bool inclusive = false;
    bool negate = false;
};

// The class kernel's measurement selector; topology/shape predicates keep the
// existing refusal because rounding can change their combinatorial meaning.
enum class FrameMeasure : int32_t {
    Area, Perimeter, Width, Height, Minimum, Maximum, AreaRatio, Aspect, RelativeHeight
};

// Native answer: reference positions when no verdict differs; otherwise copied
// agreeing rows with their original attribution plus passing images of differing
// rows under the top identity. One byte verdict per row, 8 B reference position;
// generated answers add 12 B per ring and 2*sizeof(T) per emitted vertex. No
// table of images or placements is held; only differing rows are projected.
template <typename T>
struct FrameRows {
    bool generated = false;
    std::vector<int64_t> positions;
    std::vector<T> x, y;
    std::vector<int64_t> sizes;
    std::vector<uint32_t> owners;
};

// Measure each row under its cell's distinct classes and apply window. Inputs
// are validated LayerRings in the tree's width, with identity owner variants;
// the binding retains the legacy refusal for other own-variant frames.
// top_variant is the top identity.
// Work O(sum(row vertices * cell classes) + differing images' vertices).
// Scratch is reused for the whole call: 2*sizeof(T) per largest-row vertex,
// plus two perimeter events per vertex only for that measure; other measures
// allocate no events and compute only their numerator/denominator.
// Temporary coordinate memory: 2*sizeof(T) per vertex of the largest row;
// classes cost 4 B per (cell,class), shared by every layer in PlacementTree.
// A generated answer also holds the differing projection while appending it;
// the binding copies returned vectors once, briefly holding both copies.
template <typename T>
FrameRows<T> filter_frame_rows(const PlacementTree& tree, const LayerRings<T>& rows,
                               FrameMeasure measure, const FrameWindow& window,
                               uint32_t top_variant, uint64_t budget);

// Split a two-operand distance check into a flat patch and regular stored
// positions. Identity variants only. A path with ANY bending placement seeds
// its rows, including cancelling chains; frame classes additionally seed
// skewed composed parts. Reach is d+2 for euclidean/projection, ceil(sqrt(2)*d)
// +2 for square: each accepted near part is within that axis-aligned reach,
// including rounded feet. Fixed-point closure pulls whole stored rows of
// either side, preserving merges and shields; no pair crosses the final gap.
// Memory: 1 B flags + 28 B subset metadata per stored row, 32 B window per
// affected image, 2*sizeof(T) per projected vertex, plus the expansion index.
// No global image/placement table. Work is restricted windowed walks until
// no additional stored row is reached. Output positions name original rows.
template <typename T>
std::pair<FrameRows<T>, FrameRows<T>> partition_frame_checks(
    const PlacementTree& tree, const LayerRings<T>& first,
    const LayerRings<T>& second, int64_t distance, bool square, uint64_t budget);

// All APIs require the run budget in bytes, checked before projections; live
// neighbours, window indexes, vector growth and binding copies count together.
// Conservative preflight allowance: 640 B/stored row, 256 B/cell and
// 416 B/placement row for concurrent indexes; projected rows add 640 B/image
// and 4*sizeof(T)/vertex, including window bin entries and binding copies.
// Driver sorting adds 32*(depth+1)^2 bytes. Count-only validation omits work
// units; actual projections cap units/count scratch before allocation and
// include their reserved bytes in the output check.

}  // namespace davinci::hierarchy
