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

#include "bridge/rings.hpp"
#include "../core/hierarchy/owner_view.hpp"

#include <optional>

namespace davinci::port::region_build {

// Copies share the PolygonSet allocation. Its generation can pin that same
// allocation when a native consumer outlives the binding that supplied it.
class Region {
public:
    Region() = default;
    Region(std::unique_ptr<api::PolygonSet> polygons, uint32_t key,
           const bridge::FlatBuildCounts* counts);
    api::PolygonSet* get() const noexcept { return storage_ ? storage_->polygons.get() : nullptr; }
    uint32_t layer_key() const noexcept { return storage_->key; }
    const bridge::FlatBuildCounts* build_counts() const noexcept {
        return storage_->counts ? &*storage_->counts : nullptr;
    }
    api::PolygonSet& operator*() const noexcept { return *get(); }
    hierarchy::OwnerToken owner_token() const;

private:
    struct Storage {
        hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 0};
        uint32_t key;
        std::unique_ptr<api::PolygonSet> polygons;
        std::optional<bridge::FlatBuildCounts> counts;
    };
    std::shared_ptr<Storage> storage_;
};

// The binding holds the three buffer owners for the duration of one call.
struct Columns {
    const void* x;
    const void* y;
    const int64_t* sizes;
    size_t rings;
    size_t vertices;
    bool narrow;

    std::unique_ptr<api::PolygonSet> from_rings(uint32_t key, bool merge) const;
    std::unique_ptr<api::PolygonSet> from_spans(uint32_t key, bool clockwise,
                                                bridge::FlatBuildCounts& counts) const;
    bool split(uint32_t key, bool clockwise, api::PolygonSet& partner,
               int32_t op, uint64_t most_reached, bool by_outline,
               std::unique_ptr<api::PolygonSet>& rows,
               std::unique_ptr<api::PolygonSet>& view, bool& unmerged) const;
};

}  // namespace davinci::port::region_build
