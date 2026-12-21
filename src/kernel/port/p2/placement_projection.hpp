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

#include "owned_column.hpp"
#include "../../../core/hierarchy/placement_tree.hpp"

namespace davinci::port::p2 {

struct ProjectedColumns {
    hierarchy::TypedSpan sizes, x, y, source;
};

// The two P2 commands submit int64 rings. Their views pin all five buffers
// across sizing, the caller's budget check, and the parallel fill.
class PlacementProjection {
    using Span = hierarchy::TypedSpan;
    using View = hierarchy::CheckedView;
    using Kind = hierarchy::ColumnKind;

    static View read(const Span& span, Kind kind, size_t width) {
        auto view = span.view(kind, width, 0, span.length());
        if (view.stride != 1 && view.length > 1)
            throw std::invalid_argument("Buffer not C contiguous.");
        return view;
    }

    View x_, y_, start_, size_, owner_;
    hierarchy::LayerRings<int64_t> rings() const {
        if (start_.length != size_.length || owner_.length != size_.length)
            throw std::invalid_argument("expand: start, size and owner need one entry per ring");
        if (y_.length != x_.length)
            throw std::invalid_argument("expand: x and y hold " + std::to_string(x_.length) + " and " +
                                        std::to_string(y_.length) + " vertices");
        hierarchy::LayerRings<int64_t> r;
        r.x = static_cast<const int64_t*>(x_.data);
        r.y = static_cast<const int64_t*>(y_.data);
        r.start = static_cast<const int64_t*>(start_.data);
        r.size = static_cast<const int64_t*>(size_.data);
        r.owner_variant = static_cast<const uint32_t*>(owner_.data);
        r.ring_count = size_.length;
        r.vertex_count = x_.length;
        return r;
    }

    hierarchy::LayerExpansion<int64_t> plan_;

public:
    PlacementProjection(const hierarchy::PlacementTree& tree, const Span& x, const Span& y,
                        const Span& start, const Span& size, const Span& owner, int threads)
        : x_(read(x, Kind::Int64, sizeof(int64_t))), y_(read(y, Kind::Int64, sizeof(int64_t))),
          start_(read(start, Kind::Int64, sizeof(int64_t))), size_(read(size, Kind::Int64, sizeof(int64_t))),
          owner_(read(owner, Kind::UInt32, sizeof(uint32_t))), plan_(tree, rings(), nullptr, threads) {}

    double extent_bound() const noexcept { return plan_.extent_bound(); }
    uint64_t ring_total() const noexcept { return plan_.ring_total(); }
    uint64_t vertex_total() const noexcept { return plan_.vertex_total(); }

    ProjectedColumns fill(bool with_source, int threads) const {
        int64_t *x, *y, *sizes, *source = nullptr;
        ProjectedColumns out;
        out.x = allocate_column(vertex_total(), x);
        out.y = allocate_column(vertex_total(), y);
        out.sizes = allocate_column(ring_total(), sizes);
        if (with_source) out.source = allocate_column(ring_total(), source);
        plan_.fill(x, y, sizes, source, threads);
        return out;
    }
};

}  // namespace davinci::port::p2
