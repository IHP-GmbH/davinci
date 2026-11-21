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

#include "common/types.hpp"
#include "geometry/types.hpp"

#include <clipper2/clipper.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace davinci::geometry {

// Decode buffer owned by whoever is reading rings.
//
// A packed ring has no materialized Path64, so a reader that needs real points
// borrows one of these. It is deliberately caller-owned rather than hidden in
// the view: readers inside an OpenMP region must hold one per thread, and a
// reader comparing two rings at once (the connectivity pair scan holds an
// iterate ring against a probe ring) must hold two, because a second decode
// would otherwise clobber the first.
struct RingScratch {
    Clipper2Lib::Path64 path;
};

// Rings stored the way the spill cache already stores them: an axis-aligned
// rectangle is four int32 bounds plus a corner/winding code, not four Point64
// with their own heap chunk.
//
// A contact layer is 100% rectangles and costs 112 bytes a ring materialized
// against 17 packed, so connectivity reading this form instead of inflating the
// cache is worth over a gigabyte on a large design. Rings that are not
// rectangles keep their points verbatim, indexed off to the side so that a
// layer which is almost entirely rectangles does not pay a per-ring offset
// slot to describe its handful of exceptions.
class PackedRings {
public:
    // Sentinel in codes_ for a ring held point-wise rather than as a rect.
    static constexpr uint8_t kNonRect = 0xFFu;

    size_t ring_count() const noexcept { return codes_.size(); }
    bool empty() const noexcept { return codes_.empty(); }

    bool ring_is_rect(size_t ring) const noexcept {
        return ring < codes_.size() && codes_[ring] != kNonRect;
    }

    // Available for every ring without decoding: for a rect it *is* the
    // geometry, and for a fallback ring it was computed when packing.
    davinci::common::BBox ring_bounds(size_t ring) const noexcept {
        davinci::common::BBox bbox;
        if (ring >= codes_.size()) {
            return bbox;
        }
        const int32_t* b = bounds_.data() + ring * 4u;
        bbox.min_x = b[0];
        bbox.min_y = b[1];
        bbox.max_x = b[2];
        bbox.max_y = b[3];
        return bbox;
    }

    size_t ring_point_count(size_t ring) const noexcept;

    // Winding, without decoding: the rect code carries it directly.
    bool ring_is_positive(size_t ring) const noexcept;

    // Materialize `ring` into `scratch` and return it. The reference is valid
    // until the next call with the same scratch.
    const Clipper2Lib::Path64& ring_path(size_t ring, RingScratch& scratch) const;

    const std::vector<int32_t>& parent_idx() const noexcept { return parent_idx_; }
    const std::vector<int32_t>& owner_idx() const noexcept { return owner_idx_; }
    bool has_topology() const noexcept {
        return parent_idx_.size() == codes_.size() && owner_idx_.size() == codes_.size();
    }

    size_t approx_bytes() const noexcept;
    size_t rect_ring_count() const noexcept { return codes_.size() - fallback_index_.size(); }

    // Read an offload cache file into packed form. Returns nullptr when the
    // file is missing or malformed, which lets the caller fall back to the
    // ordinary materializing path. The bytes are copied out, so the cache file
    // may be removed afterwards.
    static std::shared_ptr<const PackedRings> from_cache_file(const std::string& cache_path);

    // Pack already-resident geometry. Used by tests and by callers that want
    // the packed form of a layer they already hold.
    static std::shared_ptr<const PackedRings> from_layer(const LayerPolygons& layer);

private:
    // Point-wise rings are the exception. Describing them in a side table keyed
    // by ring index costs 12 bytes each, where a dense offset array would cost
    // 4 bytes for every ring in the layer -- 56 MB on a contact layer, to
    // describe two rings.
    struct FallbackRing {
        uint32_t ring = 0;
        uint32_t begin = 0; // index into fallback_xy_, in points
        uint32_t count = 0; // point count
    };

    const FallbackRing* find_fallback(size_t ring) const noexcept;
    void append_rect(const int32_t bounds[4], uint32_t code);
    void append_points(const Clipper2Lib::Point64* points, size_t count);

    std::vector<int32_t> bounds_;               // 4 per ring
    std::vector<uint8_t> codes_;                // rect code 0..7, or kNonRect
    std::vector<FallbackRing> fallback_index_;  // ascending by ring
    std::vector<int32_t> fallback_xy_;          // x,y pairs for fallback rings
    std::vector<int32_t> parent_idx_;
    std::vector<int32_t> owner_idx_;
};

// One way for connectivity to read a layer's geometry, whichever form it is in.
//
// A resident layer is read straight out of its Paths64 and the scratch is never
// touched; an offloaded layer is read from packed rings and decoded into the
// caller's scratch on demand. Packing a layer that is already resident would
// only add a second copy, so the two backings are chosen by which one avoids
// materializing, not by preference.
class LayerGeometryView {
public:
    LayerGeometryView() = default;

    static LayerGeometryView from_resident(const LayerPolygons& layer) {
        LayerGeometryView view;
        view.layer_ = &layer;
        view.layer_key_ = layer.layer_key;
        view.merge_normalized_ = layer.merge_normalized;
        return view;
    }

    static LayerGeometryView from_packed(std::shared_ptr<const PackedRings> packed,
                                         uint32_t layer_key,
                                         bool merge_normalized) {
        LayerGeometryView view;
        view.packed_ = std::move(packed);
        view.layer_key_ = layer_key;
        view.merge_normalized_ = merge_normalized;
        return view;
    }

    bool valid() const noexcept { return layer_ != nullptr || packed_ != nullptr; }
    bool is_packed() const noexcept { return packed_ != nullptr; }
    uint32_t layer_key() const noexcept { return layer_key_; }
    bool merge_normalized() const noexcept { return merge_normalized_; }
    const PackedRings* packed() const noexcept { return packed_.get(); }

    size_t ring_count() const noexcept {
        if (packed_ != nullptr) {
            return packed_->ring_count();
        }
        return layer_ != nullptr ? layer_->paths.size() : 0u;
    }

    size_t ring_point_count(size_t ring) const noexcept {
        if (packed_ != nullptr) {
            return packed_->ring_point_count(ring);
        }
        if (layer_ == nullptr || ring >= layer_->paths.size()) {
            return 0u;
        }
        return layer_->paths[ring].size();
    }

    davinci::common::BBox ring_bounds(size_t ring) const noexcept;
    bool ring_is_positive(size_t ring) const noexcept;

    const Clipper2Lib::Path64& ring_path(size_t ring, RingScratch& scratch) const;

    // Topology sidecars, whichever backing holds them.
    const std::vector<int32_t>& owner_idx() const noexcept;
    const std::vector<int32_t>& parent_idx() const noexcept;
    bool has_valid_topology() const noexcept;

    // Output properties, which only a resident layer can have: offload()
    // refuses to spill a layer carrying them, so a packed view is by
    // construction property-free and these report empty.
    bool has_output_properties() const noexcept;
    const std::vector<int32_t>& path_property_set_idx() const noexcept;
    const std::vector<OutputPropertySet>& property_sets() const noexcept;

private:
    static const std::vector<int32_t>& empty_indices();
    static const Clipper2Lib::Path64& empty_path();
    static const std::vector<OutputPropertySet>& empty_property_sets();

    const LayerPolygons* layer_ = nullptr;
    std::shared_ptr<const PackedRings> packed_;
    uint32_t layer_key_ = 0;
    bool merge_normalized_ = false;
};

} // namespace davinci::geometry
