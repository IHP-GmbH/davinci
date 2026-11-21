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
#include "io/stream_reader.hpp"
#include "io/parsers/oasis_substrate.hpp"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace davinci::io::parsers::oasis {

inline constexpr uint32_t kInvalidIndex = std::numeric_limits<uint32_t>::max();

// Compare a 64-bit OASIS (layer << 32 | datatype) key against a 32-bit packed
// [layer:16 | datatype:16] key.
inline bool layer_key_matches_packed(uint64_t layer_key64, uint32_t packed_key32) {
    const uint32_t layer = static_cast<uint32_t>(layer_key64 >> 32);
    const uint32_t datatype = static_cast<uint32_t>(layer_key64 & 0xFFFFFFFFu);
    if (layer > 0xFFFFu || datatype > 0xFFFFu) {
        return false;
    }
    return ((layer << 16) | datatype) == packed_key32;
}

enum class IndexedRecordKind : uint8_t {
    Placement,
    Rectangle,
    Polygon,
    Path,
    Trapezoid,
    CTrapezoid,
    Circle,
};

enum class RepetitionKind : uint8_t {
    None,
    Rectangular,
    Regular,
    ExplicitX,
    ExplicitY,
    Explicit,
};

struct PointListDescriptor {
    RawSpan span {};
    uint8_t list_type = 0;
    uint64_t point_count = 1;
    bool closed = false;
    common::BBox local_bbox {};
    common::Point final_point {0, 0};
};

struct RepetitionDescriptor {
    RepetitionKind kind = RepetitionKind::None;
    uint64_t columns = 1;
    uint64_t rows = 1;
    int64_t spacing_x = 0;
    int64_t spacing_y = 0;
    int64_t v1_x = 0;
    int64_t v1_y = 0;
    int64_t v2_x = 0;
    int64_t v2_y = 0;
    uint32_t offset_begin = 0;
    uint32_t offset_count = 0;

    [[nodiscard]] uint64_t instance_count() const noexcept {
        switch (kind) {
            case RepetitionKind::Rectangular:
            case RepetitionKind::Regular:
                return columns * rows;
            case RepetitionKind::ExplicitX:
            case RepetitionKind::ExplicitY:
            case RepetitionKind::Explicit:
                return 1u + static_cast<uint64_t>(offset_count);
            case RepetitionKind::None:
                return 1u;
        }
        return 1u;
    }
};

struct PlacementTarget {
    bool valid = false;
    bool by_refnum = false;
    uint64_t refnum = 0;
    std::string name;
    uint32_t target_cell_index = kInvalidIndex;
};

// Kind-specific geometry values share three slots: PATH uses all three,
// TRAPEZOID uses the first two, and CIRCLE uses only the first.
struct GeometryPayload {
    int64_t first = 0;
    int64_t second = 0;
    int64_t third = 0;
};

struct GeometryRecord {
    common::BBox bbox {};
    int64_t origin_x = 0;
    int64_t origin_y = 0;
    int64_t dim_x = 0;
    int64_t dim_y = 0;
    GeometryPayload payload {};
    uint32_t point_list_index = kInvalidIndex;
    uint32_t repetition_index = kInvalidIndex;
    uint32_t packed_layer_key = 0;
    IndexedRecordKind kind = IndexedRecordKind::Polygon;
    uint8_t ctrapezoid_type = 0;
    bool trapezoid_vertical = false;
    bool layer_key_valid = true;

    [[nodiscard]] uint32_t layer() const noexcept {
        return packed_layer_key >> 16u;
    }

    [[nodiscard]] uint32_t datatype() const noexcept {
        return packed_layer_key & 0xFFFFu;
    }

    void set_layer(uint32_t layer_value, uint32_t datatype_value) noexcept {
        layer_key_valid = layer_value <= 0xFFFFu && datatype_value <= 0xFFFFu;
        packed_layer_key =
            ((layer_value & 0xFFFFu) << 16u) | (datatype_value & 0xFFFFu);
    }

    [[nodiscard]] bool matches_layer(uint32_t key) const noexcept {
        return layer_key_valid && packed_layer_key == key;
    }

    [[nodiscard]] uint64_t oasis_layer_key() const noexcept {
        if (!layer_key_valid) return std::numeric_limits<uint64_t>::max();
        return (static_cast<uint64_t>(layer()) << 32u) | datatype();
    }

    [[nodiscard]] int64_t path_halfwidth() const noexcept { return payload.first; }
    [[nodiscard]] int64_t path_extension_start() const noexcept { return payload.second; }
    [[nodiscard]] int64_t path_extension_end() const noexcept { return payload.third; }
    [[nodiscard]] int64_t trapezoid_delta_a() const noexcept { return payload.first; }
    [[nodiscard]] int64_t trapezoid_delta_b() const noexcept { return payload.second; }
    [[nodiscard]] int64_t circle_radius() const noexcept { return payload.first; }

    int64_t& path_halfwidth() noexcept { return payload.first; }
    int64_t& path_extension_start() noexcept { return payload.second; }
    int64_t& path_extension_end() noexcept { return payload.third; }
    int64_t& trapezoid_delta_a() noexcept { return payload.first; }
    int64_t& trapezoid_delta_b() noexcept { return payload.second; }
    int64_t& circle_radius() noexcept { return payload.first; }
};

static_assert(sizeof(GeometryRecord) == 104u);

struct PlacementRecord {
    RawSpan span {};
    uint32_t cell_index = kInvalidIndex;
    PlacementTarget target {};
    common::Transform transform {};
    common::BBox bbox {};
    uint32_t repetition_index = kInvalidIndex;
};

struct CellDescriptor {
    std::string name;
    uint64_t name_ref = 0;
    bool has_name_ref = false;
    common::BBox local_bbox {};
    common::BBox total_bbox {};
    std::vector<uint64_t> local_layer_keys;
    std::vector<uint64_t> subtree_layer_keys;
    std::vector<uint32_t> geometry_record_indices;
    std::vector<uint32_t> placement_record_indices;
    bool bbox_calculated = false;
};

struct OasisLayoutIndex {
    OasisByteStore byte_store;
    double dbu = 1.0;
    std::vector<std::string> top_cells;
    std::vector<std::string> warnings;
    std::vector<std::optional<std::string>> cell_name_table;
    std::vector<PointListDescriptor> point_lists;
    std::vector<RepetitionDescriptor> repetitions;
    std::vector<common::Point> repetition_offsets;
    std::vector<GeometryRecord> geometry_records;
    std::vector<PlacementRecord> placement_records;
    std::vector<CellDescriptor> cells;
    std::unordered_map<std::string, uint32_t> cell_map;
};

inline std::span<const common::Point> repetition_offset_span(
    const OasisLayoutIndex& index,
    const RepetitionDescriptor& repetition) {
    const size_t begin = repetition.offset_begin;
    const size_t count = repetition.offset_count;
    if (begin > index.repetition_offsets.size() ||
        count > index.repetition_offsets.size() - begin) {
        throw std::runtime_error("oasis index: invalid repetition offset range");
    }
    return std::span<const common::Point>(index.repetition_offsets).subspan(begin, count);
}

class OasisHierarchyBuilder {
public:
    static OasisLayoutIndex build_index(const std::filesystem::path& path);
};

} // namespace davinci::io::parsers::oasis
