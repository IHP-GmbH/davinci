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

#include "geometry/packed_rings.hpp"

#include "io/polygon_cache_utils.hpp"
#include "io/stream_reader.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace davinci::geometry {

namespace {

// Bounds of a ring held point-wise, so a fallback ring still answers a bbox
// query without decoding.
void points_bounds(const Clipper2Lib::Point64* points, size_t count, int32_t out[4]) {
    if (count == 0) {
        out[0] = out[1] = out[2] = out[3] = 0;
        return;
    }
    int64_t min_x = points[0].x;
    int64_t max_x = points[0].x;
    int64_t min_y = points[0].y;
    int64_t max_y = points[0].y;
    for (size_t i = 1; i < count; ++i) {
        min_x = std::min(min_x, points[i].x);
        max_x = std::max(max_x, points[i].x);
        min_y = std::min(min_y, points[i].y);
        max_y = std::max(max_y, points[i].y);
    }
    out[0] = static_cast<int32_t>(min_x);
    out[1] = static_cast<int32_t>(min_y);
    out[2] = static_cast<int32_t>(max_x);
    out[3] = static_cast<int32_t>(max_y);
}

} // namespace

size_t PackedRings::ring_point_count(size_t ring) const noexcept {
    if (ring >= codes_.size()) {
        return 0u;
    }
    if (codes_[ring] != kNonRect) {
        return davinci::io::kPolygonCacheRectPoints;
    }
    const FallbackRing* fallback = find_fallback(ring);
    return fallback != nullptr ? fallback->count : 0u;
}

bool PackedRings::ring_is_positive(size_t ring) const noexcept {
    if (ring >= codes_.size()) {
        return false;
    }
    if (codes_[ring] != kNonRect) {
        // The encoder numbers rect corners counter-clockwise from the lower
        // left and records the traversal direction, so the winding is known
        // without reconstructing the points.
        return (static_cast<uint32_t>(codes_[ring]) & davinci::io::kPolygonCacheRectClockwise) == 0u;
    }
    const FallbackRing* fallback = find_fallback(ring);
    if (fallback == nullptr || fallback->count < 3u) {
        return false;
    }
    // Shoelace over the stored int32 points; cheaper than decoding to Path64
    // just to ask Clipper for the sign.
    long double twice_area = 0.0L;
    const int32_t* xy = fallback_xy_.data() + static_cast<size_t>(fallback->begin) * 2u;
    for (size_t i = 0; i < fallback->count; ++i) {
        const size_t j = (i + 1u) % fallback->count;
        twice_area += static_cast<long double>(xy[i * 2u]) * static_cast<long double>(xy[j * 2u + 1u]) -
                      static_cast<long double>(xy[j * 2u]) * static_cast<long double>(xy[i * 2u + 1u]);
    }
    return twice_area >= 0.0L;
}

const PackedRings::FallbackRing* PackedRings::find_fallback(size_t ring) const noexcept {
    const auto it = std::lower_bound(
        fallback_index_.begin(),
        fallback_index_.end(),
        static_cast<uint32_t>(ring),
        [](const FallbackRing& entry, uint32_t value) { return entry.ring < value; }
    );
    if (it == fallback_index_.end() || it->ring != static_cast<uint32_t>(ring)) {
        return nullptr;
    }
    return &*it;
}

const Clipper2Lib::Path64& PackedRings::ring_path(size_t ring, RingScratch& scratch) const {
    auto& path = scratch.path;
    if (ring >= codes_.size()) {
        path.clear();
        return path;
    }

    if (codes_[ring] != kNonRect) {
        path.resize(davinci::io::kPolygonCacheRectPoints);
        davinci::io::polygon_cache_rect_decode(
            bounds_.data() + ring * 4u,
            static_cast<uint32_t>(codes_[ring]),
            path.data()
        );
        return path;
    }

    const FallbackRing* fallback = find_fallback(ring);
    if (fallback == nullptr) {
        path.clear();
        return path;
    }
    path.resize(fallback->count);
    const int32_t* xy = fallback_xy_.data() + static_cast<size_t>(fallback->begin) * 2u;
    for (size_t i = 0; i < fallback->count; ++i) {
        path[i].x = xy[i * 2u];
        path[i].y = xy[i * 2u + 1u];
    }
    return path;
}

size_t PackedRings::approx_bytes() const noexcept {
    return bounds_.capacity() * sizeof(int32_t) +
           codes_.capacity() * sizeof(uint8_t) +
           fallback_index_.capacity() * sizeof(FallbackRing) +
           fallback_xy_.capacity() * sizeof(int32_t) +
           parent_idx_.capacity() * sizeof(int32_t) +
           owner_idx_.capacity() * sizeof(int32_t);
}

void PackedRings::append_rect(const int32_t bounds[4], uint32_t code) {
    bounds_.insert(bounds_.end(), bounds, bounds + 4);
    codes_.push_back(static_cast<uint8_t>(code & 7u));
}

void PackedRings::append_points(const Clipper2Lib::Point64* points, size_t count) {
    const uint32_t ring = static_cast<uint32_t>(codes_.size());
    int32_t bbox[4];
    points_bounds(points, count, bbox);
    bounds_.insert(bounds_.end(), bbox, bbox + 4);
    codes_.push_back(kNonRect);

    FallbackRing entry;
    entry.ring = ring;
    entry.begin = static_cast<uint32_t>(fallback_xy_.size() / 2u);
    entry.count = static_cast<uint32_t>(count);
    fallback_index_.push_back(entry);

    // No reserve() here: reserve(size + n) asks for an exact capacity, which
    // bypasses the vector's geometric growth and reallocates on every ring.
    // That made this quadratic -- a metal1 with 173k non-rect rings spent
    // 141s memcpying ~800GB. push_back grows amortized O(1).
    for (size_t i = 0; i < count; ++i) {
        fallback_xy_.push_back(static_cast<int32_t>(points[i].x));
        fallback_xy_.push_back(static_cast<int32_t>(points[i].y));
    }
}

std::shared_ptr<const PackedRings> PackedRings::from_cache_file(const std::string& cache_path) {
    if (cache_path.empty()) {
        return nullptr;
    }

    std::unique_ptr<davinci::io::StreamReader> reader;
    try {
        reader = std::make_unique<davinci::io::StreamReader>(cache_path);
    } catch (...) {
        return nullptr;
    }
    if (!reader) {
        return nullptr;
    }

    const uint8_t* ptr = reader->data();
    const uint8_t* end = ptr + reader->size();
    davinci::io::PolygonCacheHeader header;
    if (!davinci::io::read_polygon_cache_header(ptr, end, header) || !header.ok) {
        return nullptr;
    }

    auto packed = std::make_shared<PackedRings>();
    packed->bounds_.reserve(header.count * 4u);
    packed->codes_.reserve(header.count);
    packed->parent_idx_.reserve(header.count);
    packed->owner_idx_.reserve(header.count);

    Clipper2Lib::Path64 point_scratch;

    for (size_t i = 0; i < header.count; ++i) {
        davinci::io::PolygonCacheRecordView view;
        if (!davinci::io::read_polygon_cache_record_view(ptr, end, i, view)) {
            return nullptr;
        }

        const uint8_t* payload = view.begin + sizeof(uint32_t);
        if ((view.tag & davinci::io::kPolygonCacheRecordRect) != 0u) {
            int32_t bounds[4];
            std::memcpy(bounds, payload, sizeof(int32_t) * 4u);
            packed->append_rect(bounds, view.tag & davinci::io::kPolygonCacheRectCodeMask);
        } else {
            const size_t point_count =
                static_cast<size_t>(view.tag & davinci::io::kPolygonCacheRecordPointCountMask);
            // The compact fallback stores int32 coordinate pairs. Preserve
            // exactness by declining the packed view when the cache had to
            // use Point64; PolygonSet then takes the existing materializing
            // path instead of narrowing coordinates.
            if ((view.tag & davinci::io::kPolygonCacheRecordCoordinates64) != 0u) {
                return nullptr;
            }
            point_scratch.resize(point_count);
            for (size_t p = 0; p < point_count; ++p) {
                davinci::io::PolygonCachePoint32 packed_point;
                std::memcpy(&packed_point,
                            payload + p * sizeof(davinci::io::PolygonCachePoint32),
                            sizeof(davinci::io::PolygonCachePoint32));
                point_scratch[p].x = packed_point.x;
                point_scratch[p].y = packed_point.y;
            }
            packed->append_points(point_scratch.data(), point_count);
        }

        // A record without a topology suffix is not missing data: the writer
        // omits it exactly when parent is -1 and owner is the ring itself, and
        // read_polygon_cache_record_view has already substituted those. Every
        // ring of a disjoint-rectangle layer takes that path, so requiring the
        // suffix would reject the very layers this exists for.
        packed->parent_idx_.push_back(view.parent_idx);
        packed->owner_idx_.push_back(view.owner_idx);
    }

    packed->fallback_index_.shrink_to_fit();
    packed->fallback_xy_.shrink_to_fit();
    return packed;
}

std::shared_ptr<const PackedRings> PackedRings::from_layer(const LayerPolygons& layer) {
    auto packed = std::make_shared<PackedRings>();
    const size_t count = layer.paths.size();
    packed->bounds_.reserve(count * 4u);
    packed->codes_.reserve(count);

    for (const auto& path : layer.paths) {
        int32_t bounds[4];
        uint32_t code = 0;
        if (davinci::io::polygon_cache_rect_encode(path.data(), path.size(), bounds, code)) {
            packed->append_rect(bounds, code);
        } else {
            for (const auto& point : path) {
                if (!davinci::io::polygon_cache_point_fits_int32(point)) {
                    return nullptr;
                }
            }
            packed->append_points(path.data(), path.size());
        }
    }

    if (layer.parent_idx.size() == count && layer.owner_idx.size() == count) {
        packed->parent_idx_ = layer.parent_idx;
        packed->owner_idx_ = layer.owner_idx;
    }
    return packed;
}

const std::vector<int32_t>& LayerGeometryView::empty_indices() {
    static const std::vector<int32_t> empty;
    return empty;
}

const Clipper2Lib::Path64& LayerGeometryView::empty_path() {
    static const Clipper2Lib::Path64 empty;
    return empty;
}

davinci::common::BBox LayerGeometryView::ring_bounds(size_t ring) const noexcept {
    if (packed_ != nullptr) {
        return packed_->ring_bounds(ring);
    }
    davinci::common::BBox bbox;
    if (layer_ == nullptr || ring >= layer_->paths.size()) {
        return bbox;
    }
    const auto& path = layer_->paths[ring];
    if (path.size() < 2) {
        return bbox;
    }
    const auto bounds = Clipper2Lib::GetBounds(path);
    bbox.min_x = bounds.left;
    bbox.min_y = bounds.top;
    bbox.max_x = bounds.right;
    bbox.max_y = bounds.bottom;
    return bbox;
}

bool LayerGeometryView::ring_is_positive(size_t ring) const noexcept {
    if (packed_ != nullptr) {
        return packed_->ring_is_positive(ring);
    }
    if (layer_ == nullptr || ring >= layer_->paths.size()) {
        return false;
    }
    return Clipper2Lib::IsPositive(layer_->paths[ring]);
}

const Clipper2Lib::Path64& LayerGeometryView::ring_path(size_t ring, RingScratch& scratch) const {
    if (packed_ != nullptr) {
        return packed_->ring_path(ring, scratch);
    }
    if (layer_ == nullptr || ring >= layer_->paths.size()) {
        return empty_path();
    }
    return layer_->paths[ring];
}

const std::vector<int32_t>& LayerGeometryView::owner_idx() const noexcept {
    if (packed_ != nullptr) {
        return packed_->owner_idx();
    }
    return layer_ != nullptr ? layer_->owner_idx : empty_indices();
}

const std::vector<int32_t>& LayerGeometryView::parent_idx() const noexcept {
    if (packed_ != nullptr) {
        return packed_->parent_idx();
    }
    return layer_ != nullptr ? layer_->parent_idx : empty_indices();
}

bool LayerGeometryView::has_valid_topology() const noexcept {
    if (packed_ != nullptr) {
        return packed_->has_topology();
    }
    return layer_ != nullptr && layer_->has_valid_topology();
}

const std::vector<OutputPropertySet>& LayerGeometryView::empty_property_sets() {
    static const std::vector<OutputPropertySet> empty;
    return empty;
}

bool LayerGeometryView::has_output_properties() const noexcept {
    return packed_ == nullptr && layer_ != nullptr && layer_->has_output_properties();
}

const std::vector<int32_t>& LayerGeometryView::path_property_set_idx() const noexcept {
    if (packed_ != nullptr || layer_ == nullptr) {
        return empty_indices();
    }
    return layer_->path_property_set_idx;
}

const std::vector<OutputPropertySet>& LayerGeometryView::property_sets() const noexcept {
    if (packed_ != nullptr || layer_ == nullptr) {
        return empty_property_sets();
    }
    return layer_->property_sets;
}

} // namespace davinci::geometry
