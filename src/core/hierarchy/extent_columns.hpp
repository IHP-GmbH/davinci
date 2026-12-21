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

#include "hierarchy/layer_reader.hpp"
#include "hierarchy/study_columns.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace davinci::hierarchy {

struct CellBoxInputs {
    TypedSpan boxes[5];     // has, xmin, ymin, xmax, ymax
    TypedSpan variants[4];  // cell, angle, magnification, mirror
};

// The registry may grow during later commands. Copy each column once with
// the same primitives as its public export and pin that independent storage.
inline int64_t snapshot_variant_columns(const CellTransRegistry& registry, TypedSpan (&out)[4]) {
    const size_t n = registry.size();
    auto cells = std::make_shared_for_overwrite<uint32_t[]>(n);
    auto angles = std::make_shared_for_overwrite<double[]>(n);
    auto mags = std::make_shared_for_overwrite<double[]>(n);
    auto mirror = std::make_shared_for_overwrite<bool[]>(n);
    const auto count = variant_columns(registry, n, cells.get(), mags.get(), angles.get(),
                                       reinterpret_cast<uint8_t*>(mirror.get()));
    out[0] = TypedSpan::from_result<OwnerType::CoreLayout>(cells, std::span(cells.get(), n));
    out[1] = TypedSpan::from_result<OwnerType::CoreLayout>(angles, std::span(angles.get(), n));
    out[2] = TypedSpan::from_result<OwnerType::CoreLayout>(mags, std::span(mags.get(), n));
    out[3] = TypedSpan::from_result<OwnerType::CoreLayout>(mirror, std::span(mirror.get(), n));
    return count;
}

inline CellBoxInputs cell_box_inputs(const LayoutDatabase& db) {
    CellBoxInputs result;
    {
        auto boxes = cell_geometry_boxes(db);
        const size_t n = boxes.size();
        if (n > std::numeric_limits<size_t>::max() / 4) throw std::overflow_error("buffer size overflow");
        auto has = std::make_shared_for_overwrite<bool[]>(n);
        auto coordinates = std::make_shared_for_overwrite<int64_t[]>(4 * n);
        box_columns(boxes, reinterpret_cast<uint8_t*>(has.get()), coordinates.get());
        result.boxes[0] = TypedSpan::from_result<OwnerType::CoreLayout>(has, std::span(has.get(), n));
        for (size_t side = 0; side < 4; ++side) {
            result.boxes[side + 1] = TypedSpan::from_result<OwnerType::CoreLayout>(
                coordinates, std::span(coordinates.get() + side * n, n));
        }
    }
    snapshot_variant_columns(db.geometry().design.variants, result.variants);
    return result;
}

inline size_t box_index(int64_t row, size_t size) {
    const auto index = row < 0 ? row + static_cast<int64_t>(size) : row;
    if (index < 0 || static_cast<uint64_t>(index) >= size) {
        throw std::out_of_range("index " + std::to_string(row) + " is out of bounds for axis 0 with size " +
                                std::to_string(size));
    }
    return static_cast<size_t>(index);
}

// Reuse the in-place variant sweep. Box sides and validity are writable,
// and must be independent of one another and the placement indices.
inline std::vector<int64_t> placed_cell_box(const PlacementTree& tree, const TypedSpan* seed, int64_t top_cell) {
    std::array<CheckedView, 11> views;
    const size_t n = seed[6].length();
    for (size_t i = 0; i < views.size(); ++i) {
        const bool flag = i == 4;
        views[i] = seed[i].view(flag ? ColumnKind::UInt8 : ColumnKind::Int64,
                                flag ? sizeof(uint8_t) : sizeof(int64_t), 0, seed[i].length());
        if (views[i].stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
        if (i < 5 && !views[i].writable) throw std::invalid_argument("buffer source array is read-only");
        if (i == 5 ? views[i].length != tree.cell_count() : views[i].length < n) {
            throw std::invalid_argument("variant_boxes: columns shorter than the variant count");
        }
        if (!views[i].length) continue;
        const auto addr = reinterpret_cast<uintptr_t>(views[i].data);
        for (size_t k = 0; k < i && k < 5; ++k) {
            const auto prev = reinterpret_cast<uintptr_t>(views[k].data);
            if (views[k].length && (addr >= prev ? addr - prev < views[k].length * views[k].width
                                                 : prev - addr < views[i].length * views[i].width)) {
                throw std::invalid_argument("variant_boxes: seed columns overlap");
            }
        }
    }
    int64_t* box[4];
    const int64_t* matrix[4];
    for (size_t k = 0; k < 4; ++k) {
        box[k] = static_cast<int64_t*>(const_cast<void*>(views[k].data));
        matrix[k] = static_cast<const int64_t*>(views[7 + k].data);
    }
    auto* has = static_cast<uint8_t*>(const_cast<void*>(views[4].data));
    const auto* ident = static_cast<const int64_t*>(views[5].data);
    const auto* cells = static_cast<const int64_t*>(views[6].data);
    if (n) tree.variant_boxes(box, has, matrix, ident, cells, n);
    const size_t top = box_index(ident[box_index(top_cell, views[5].length)], n);
    if (!has[top]) return {};
    return {box[0][top], box[1][top], box[2][top], box[3][top]};
}

} // namespace davinci::hierarchy
