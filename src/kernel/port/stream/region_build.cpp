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

#include "port/stream/region_build.hpp"

#include "api/polygon_set.hpp"

namespace davinci::port::region_build {

Region::Region(std::unique_ptr<api::PolygonSet> polygons, uint32_t key,
               const bridge::FlatBuildCounts* counts)
    : storage_(std::make_shared<Storage>()) {
    storage_->polygons = std::move(polygons);
    storage_->key = key;
    if (counts) storage_->counts = *counts;
}

hierarchy::OwnerToken Region::owner_token() const {
    if (!storage_) throw std::runtime_error("region has no owner");
    return hierarchy::OwnerToken(
        std::shared_ptr<const hierarchy::OwnerGeneration>(storage_, &storage_->generation));
}

namespace {

template <typename Operation>
auto with_coordinates(const Columns& columns, Operation op) {
    if (columns.narrow) {
        return op(static_cast<const int32_t*>(columns.x), static_cast<const int32_t*>(columns.y));
    }
    return op(static_cast<const int64_t*>(columns.x), static_cast<const int64_t*>(columns.y));
}

}  // namespace

std::unique_ptr<api::PolygonSet> Columns::from_rings(uint32_t key, bool merge) const {
    return with_coordinates(*this, [&](auto xs, auto ys) {
        return bridge::polygon_set_from_rings(key, xs, ys, sizes, rings, vertices, merge);
    });
}

std::unique_ptr<api::PolygonSet> Columns::from_spans(
        uint32_t key, bool clockwise, bridge::FlatBuildCounts& counts) const {
    return with_coordinates(*this, [&](auto xs, auto ys) {
        return bridge::polygon_set_from_spans(key, xs, ys, sizes, rings, vertices, clockwise, &counts);
    });
}

bool Columns::split(uint32_t key, bool clockwise, api::PolygonSet& partner,
                    int32_t op, uint64_t most_reached, bool by_outline,
                    std::unique_ptr<api::PolygonSet>& rows,
                    std::unique_ptr<api::PolygonSet>& view, bool& unmerged) const {
    return with_coordinates(*this, [&](auto xs, auto ys) {
        return bridge::boolean_by_reach_from_spans(key, xs, ys, sizes, rings, vertices,
            clockwise, partner, op, most_reached, by_outline, rows, view, unmerged);
    });
}

}  // namespace davinci::port::region_build
