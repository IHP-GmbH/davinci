/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace davinci::hierarchy {

using CellId = uint32_t;
using PreparedCellId = uint32_t;
using PlacementId = uint32_t;
using InstanceId = uint32_t;
using TransformId = uint32_t;
using RepetitionId = uint32_t;
using GeometryId = uint32_t;

inline constexpr uint32_t kInvalidHierarchyId =
    std::numeric_limits<uint32_t>::max();
inline constexpr CellId kInvalidCellId = kInvalidHierarchyId;
inline constexpr PreparedCellId kInvalidPreparedCellId = kInvalidHierarchyId;
inline constexpr PlacementId kInvalidPlacementId = kInvalidHierarchyId;
inline constexpr InstanceId kInvalidInstanceId = kInvalidHierarchyId;
inline constexpr TransformId kInvalidTransformId = kInvalidHierarchyId;
inline constexpr RepetitionId kInvalidRepetitionId = kInvalidHierarchyId;
inline constexpr GeometryId kInvalidGeometryId = kInvalidHierarchyId;

// WHAT A LAYER HOLDS. A layer's identity includes this: layer 63/0 read as
// geometry and layer 63/0 read as text are two different layers, with two
// ids and two sets of tables. They used to share one, which meant forgetting
// the geometry destroyed the labels.
//
// Mirrors davinci.layer.Layer.lay_type exactly. `Polygon` is what every
// layer read from a file is; the other three are produced by operations.
enum class LayerType : uint8_t {
    Polygon = 0,
    Edge = 1,
    EdgePair = 2,
    Text = 3,
};

[[nodiscard]] inline constexpr const char* layer_type_name(
    LayerType type) noexcept {
    switch (type) {
        case LayerType::Polygon:  return "polygon";
        case LayerType::Edge:     return "edge";
        case LayerType::EdgePair: return "edge_pair";
        case LayerType::Text:     return "text";
    }
    return "?";
}

// A layer or label is addressed by (layer, datatype/texttype) packed into one
// uint32. Packed and unpacked HERE and nowhere else -- the shift and mask were
// written out in five places, which is five chances to disagree about which
// half is which.
//
// The TYPE is not packed in. Sixteen bits are already spent on each half, and
// widening the key to carry two more would put a type on every call site that
// only ever means one. The registry keys on (key, type) as a pair instead.
[[nodiscard]] inline constexpr uint32_t pack_layer_key(
    uint16_t layer, uint16_t datatype) noexcept {
    return (static_cast<uint32_t>(layer) << 16) |
           static_cast<uint32_t>(datatype);
}

[[nodiscard]] inline constexpr uint16_t layer_of(uint32_t key) noexcept {
    return static_cast<uint16_t>(key >> 16);
}

[[nodiscard]] inline constexpr uint16_t datatype_of(uint32_t key) noexcept {
    return static_cast<uint16_t>(key & 0xFFFFu);
}

// OASIS keys its layers in 64 bits -- (layer << 32) | datatype -- because the
// format permits numbers a GDS record cannot express. Everything downstream
// uses the 32-bit packing above, so the crossing happens here, in one place,
// next to the packing it has to agree with.
//
// A layer or datatype past 65535 is DROPPED rather than truncated: wrapping
// it would silently alias one layer onto another, and a layer that cannot be
// named is better absent than wrong.
inline void append_packed_keys(const std::vector<uint64_t>& keys64,
                               std::vector<uint32_t>& out) {
    out.reserve(out.size() + keys64.size());
    for (const uint64_t key : keys64) {
        const uint64_t layer = key >> 32u;
        const uint64_t datatype = key & 0xFFFFFFFFu;
        if (layer > 0xFFFFu || datatype > 0xFFFFu) continue;
        out.push_back(pack_layer_key(static_cast<uint16_t>(layer),
                                     static_cast<uint16_t>(datatype)));
    }
    // Sorted and unique: a layer read binary-searches these.
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

} // namespace davinci::hierarchy
