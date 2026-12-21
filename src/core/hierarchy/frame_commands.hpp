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

#include "hierarchy/row_frames.hpp"
#include "hierarchy/tree_columns.hpp"

namespace davinci::hierarchy {

// The binding keeps the five contiguous columns alive until the call returns.
struct FrameInput {
    const void* x = nullptr;
    const void* y = nullptr;
    const int64_t* start = nullptr;
    const int64_t* size = nullptr;
    const uint32_t* owner = nullptr;
    size_t vertices = 0;
    size_t rows = 0;

    template <typename T>
    LayerRings<T> rings() const noexcept {
        LayerRings<T> result;
        result.x = static_cast<const T*>(x);
        result.y = static_cast<const T*>(y);
        result.start = start;
        result.size = size;
        result.owner_variant = owner;
        result.ring_count = rows;
        result.vertex_count = vertices;
        return result;
    }

    bool identity(const PlacementTree& tree) const {
        return tree.row_variants_are_identity(owner, rows);
    }
};

// Each span owns exactly its writable result column, including after tree release.
struct FrameColumns {
    bool supported = false, pruned = false, generated = false;
    TypedSpan positions, x, y, sizes, owners;
};

template <typename T>
FrameColumns detach_frame(FrameRows<T>& rows, bool filtered) {
    FrameColumns out;
    out.supported = true;
    out.generated = rows.generated;
    out.positions = take_tree_column(rows.positions);
    out.x = take_tree_column(rows.x);
    out.y = take_tree_column(rows.y);
    out.sizes = take_tree_column(rows.sizes);
    if (filtered) out.owners = take_tree_column(rows.owners);
    return out;
}

FrameColumns filter_frame_input(const PlacementTree&, const FrameInput&, bool narrow,
                                FrameMeasure, const FrameWindow&, uint32_t top, uint64_t budget);

bool check_frame_owners(const PlacementTree&, const FrameInput&, const FrameInput&);
std::pair<FrameColumns, FrameColumns> check_frame_inputs(
    const PlacementTree&, const FrameInput&, const FrameInput&, bool narrow,
    int64_t distance, bool square, uint64_t budget);
TypedSpan own_frame_column(const PlacementTree&, const FrameInput&, bool narrow);

struct TreeMultiplicity {
    TypedSpan count, level;
    bool overflow;
    uint16_t depth;
};

TreeMultiplicity frame_multiplicity(const PlacementTree&);
TypedSpan copy_cell_frames(const PlacementTree&);

}  // namespace davinci::hierarchy
