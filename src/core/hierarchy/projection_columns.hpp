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

#include "hierarchy/deep_scalar.hpp"
#include "hierarchy/frame_commands.hpp"
#include "hierarchy/study_columns.hpp"

#include <limits>

namespace davinci::hierarchy::projection {

// Allocate exactly the checked output size. The public view pins each
// allocation independently, including when only one column survives.
template<class T>
TypedSpan output_column(size_t count, T*& dest) {
    if (count > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(T))
        throw std::invalid_argument("array is too big; `arr.size * arr.dtype.itemsize` is larger than "
                                    "the maximum possible size.");
    auto storage = std::make_shared_for_overwrite<T[]>(count);
    dest = storage.get();
    return TypedSpan::from_result<OwnerType::CoreLayout>(storage, std::span(dest, count));
}

struct IndexColumns {
    bool all = false;
    TypedSpan first, second;
};
IndexColumns live_edges(const PlacementTree& tree);
IndexColumns live_rows(const PlacementTree& tree);
TypedSpan carries(const PlacementTree& tree, const uint8_t* flags);

struct PartColumns {
    TypedSpan angle, mag, mirror;
};

// The transposition kernel also serves the public registry queries.
inline PartColumns nonorthogonal_parts(const PlacementTree& tree) {
    const auto parts = tree.nonorthogonal_parts();
    double *angle, *mag;
    bool* mirror;
    PartColumns result{output_column(parts.size(), angle), output_column(parts.size(), mag),
                       output_column(parts.size(), mirror)};
    part_columns(parts, angle, mag, reinterpret_cast<uint8_t*>(mirror));
    return result;
}

struct Options {
    bool project = false, source = false, edges = false, moving = false;
    int64_t dx = 0, dy = 0;
    ProjectionBytes budget{-1, 0};
};

struct ProjectedColumns {
    TypedSpan sizes, x, y, source;
    uint64_t unwindowed = 0;
    double extent = 0, limit = 0;
    ProjectionBytes needed{0, 0};
    bool past_extent = false, past_budget = false;
};

ProjectedColumns project_rows(const PlacementTree&, const FrameInput&, bool narrow, const WindowSet*,
                              const uint8_t* holes, int threads, const Options&, bool validate_only);

} // namespace davinci::hierarchy::projection
