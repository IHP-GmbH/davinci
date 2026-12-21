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

#include "common/checked_math.hpp"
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
    // PROBE COUNTERS, taken while the points above are walked: what a layer
    // read keeps of this list. `distinct_points` counts the points left
    // after runs of equal adjacent points collapse (a path's centre line as
    // the stroker receives it); `closed_ring_points` drops, in addition, a
    // last point that returns to the first (a polygon's ring as the reader
    // keeps it), and `closed_ring_zero_area` is the reader's zero-area test
    // on that ring. Translation does not change any of them, so they hold
    // for every placement of the list and every repetition of its record.
    uint64_t distinct_points = 1;
    uint64_t closed_ring_points = 1;
    bool closed_ring_zero_area = true;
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

};

// How many copies a repetition makes, the record's own included, counted
// from the descriptor -- never expanded. A null repetition is one copy.
// Products beyond uint64 saturate at UINT64_MAX, preserving a count overflow
// marker for local tallies and downstream totals. O(1).
[[nodiscard]] uint64_t repetition_site_count(
    const RepetitionDescriptor* repetition) noexcept;

// The box of a repetition's site offsets, the record's own (0, 0) included --
// what a copy's box grows by over every copy (the record box is the copy box
// summed with this). kInvalidIndex: the point box at the origin. Never
// expanded for a grid; an explicit list is walked once. Throws on an index
// past the table.
struct OasisLayoutIndex;
[[nodiscard]] common::BBox repetition_extent(const OasisLayoutIndex& index,
                                             uint32_t repetition_index);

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

// One TEXT record, indexed rather than discarded.
//
// The scan already parsed every field of a TEXT record in order to step over
// it correctly -- textlayer, texttype, position, repetition and the string
// itself -- and then threw all of it away. Nothing downstream could read an
// OASIS label as a result: read_labels ran the raw-GDS record walker over
// OASIS bytes and found nothing, so every label in every OASIS design read as
// zero texts. Keeping what the scan already decoded is the whole fix.
//
// A TEXT names its string in one of two ways, and the two live in two tables:
// a REFERENCE NUMBER into the TEXTSTRING table (OasisLayoutIndex::text_strings,
// numbered by the file), or the string CARRIED INLINE
// (OasisLayoutIndex::inline_text_strings, numbered by this reader in the order
// met). One shared table let an inline string take a slot the file numbers
// later -- a cell's inline "A" followed by `TEXTSTRING "B" 0` read the inline
// label as "B" -- so the tables are kept apart. kInlineTextString in
// string_index says which table a row points into; the row stays 32 bytes.
inline constexpr uint32_t kInlineTextString = uint32_t{1} << 31u;

struct TextRecord {
    uint32_t textlayer = 0;
    uint32_t texttype = 0;
    common::Point position {};
    // With kInlineTextString set: the slot in inline_text_strings. Without it:
    // the TEXTSTRING reference number. kInvalidIndex: no string was given.
    uint32_t string_index = kInvalidIndex;
    uint32_t repetition_index = kInvalidIndex;
};

static_assert(sizeof(TextRecord) == 32u);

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
    // Text records this cell owns, and the (textlayer, texttype) keys they
    // cover -- the label equivalent of local_layer_keys, so a text read can
    // prune to the cells that actually carry the layer.
    std::vector<uint32_t> text_record_indices;
    std::vector<uint64_t> local_label_keys;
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
    std::vector<TextRecord> text_records;
    // The TEXTSTRING table, by the file's reference numbers (implicit records
    // number 0, 1, 2 ... in the order met). Nothing else writes into it.
    std::vector<std::string> text_strings;
    // Names whose reference numbers lie beyond the dense tables above. A
    // file may number its names sparsely -- one that was flattened or had
    // cells deleted keeps the survivors' original numbers (a flat caravel
    // holds one cell, numbered 1651) -- and a dense table sized by the
    // largest number would hold a slot per number never used. Such names
    // stay here, keyed by number; look a number up with find_cell_name /
    // find_text_string, never by indexing the tables directly.
    std::unordered_map<uint64_t, std::optional<std::string>> cell_name_overflow;
    std::unordered_map<uint64_t, std::string> text_string_overflow;
    // Strings TEXT records carry inline, in the order met; a TextRecord points
    // here with kInlineTextString set (see TextRecord). Never in the numbered
    // TEXTSTRING table above, dense part or overflow.
    std::vector<std::string> inline_text_strings;
    std::vector<CellDescriptor> cells;
    std::unordered_map<std::string, uint32_t> cell_map;

    // The CELLNAME of reference number `refnum`, or nullptr when the file
    // names none. O(1).
    [[nodiscard]] const std::string* find_cell_name(uint64_t refnum) const {
        if (refnum < cell_name_table.size()) {
            const auto& entry = cell_name_table[static_cast<size_t>(refnum)];
            return entry.has_value() ? &*entry : nullptr;
        }
        const auto it = cell_name_overflow.find(refnum);
        return it != cell_name_overflow.end() && it->second.has_value() ? &*it->second : nullptr;
    }

    // The label string of index `string_index`, or nullptr when there is
    // none. O(1).
    [[nodiscard]] const std::string* find_text_string(uint64_t string_index) const {
        if (string_index < text_strings.size()) {
            return &text_strings[static_cast<size_t>(string_index)];
        }
        const auto it = text_string_overflow.find(string_index);
        return it != text_string_overflow.end() ? &it->second : nullptr;
    }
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

// The string a TEXT record names, or nullptr when it names none (no string
// given, or a reference number the TEXTSTRING table does not hold). An inline
// string is a slot in inline_text_strings; a cited number goes through
// find_text_string, so a sparse number held in the overflow map resolves too.
// O(1).
[[nodiscard]] inline const std::string* text_string_of(const OasisLayoutIndex& index,
                                                       const TextRecord& text) {
    if (text.string_index == kInvalidIndex) return nullptr;
    if ((text.string_index & kInlineTextString) != 0u) {
        const uint32_t slot = text.string_index & ~kInlineTextString;
        return slot < index.inline_text_strings.size() ? &index.inline_text_strings[slot]
                                                        : nullptr;
    }
    return index.find_text_string(text.string_index);
}

// Calls fn(offset) once for every copy a repetition makes, the record's own
// copy first as offset (0, 0), then each further copy's offset from it, in the
// file's order (columns outer, rows inner, for the two grid kinds). With no
// repetition (nullptr, or kind None) only the (0, 0) copy is visited. Shapes
// and labels both expand through here, so a repeated label yields exactly the
// sites a repeated shape does. Every grid offset is computed with checked
// arithmetic: an offset past int64 throws instead of wrapping.
// O(copies); allocates nothing.
template <typename Fn>
void for_each_repetition_offset(const OasisLayoutIndex& index,
                                const RepetitionDescriptor* repetition,
                                Fn&& fn) {
    fn(common::Point {0, 0});
    if (repetition == nullptr) return;
    // c * u + r * v, refusing (not wrapping) a value past int64.
    auto lattice = [](uint64_t c, int64_t u, uint64_t r, int64_t v) {
        const auto column = static_cast<int64_t>(c);
        const auto row = static_cast<int64_t>(r);
        return common::checked_add(common::checked_mul(column, u, "oasis repetition offset"),
                                   common::checked_mul(row, v, "oasis repetition offset"),
                                   "oasis repetition offset");
    };
    switch (repetition->kind) {
        case RepetitionKind::None:
            break;
        case RepetitionKind::Rectangular:
            for (uint64_t c = 0; c < repetition->columns; ++c) {
                for (uint64_t r = 0; r < repetition->rows; ++r) {
                    if (c == 0 && r == 0) continue;
                    fn(common::Point {lattice(c, repetition->spacing_x, 0, 0),
                                      lattice(0, 0, r, repetition->spacing_y)});
                }
            }
            break;
        case RepetitionKind::Regular:
            for (uint64_t c = 0; c < repetition->columns; ++c) {
                for (uint64_t r = 0; r < repetition->rows; ++r) {
                    if (c == 0 && r == 0) continue;
                    fn(common::Point {lattice(c, repetition->v1_x, r, repetition->v2_x),
                                      lattice(c, repetition->v1_y, r, repetition->v2_y)});
                }
            }
            break;
        case RepetitionKind::ExplicitX:
        case RepetitionKind::ExplicitY:
        case RepetitionKind::Explicit:
            for (const common::Point& offset : repetition_offset_span(index, *repetition)) {
                fn(offset);
            }
            break;
    }
}

class OasisHierarchyBuilder {
public:
    // Open a file with the original byte-store loader, then index its records.
    // CBLOCK decoding and retained geometry are identical for both sources.
    static OasisLayoutIndex build_index(const std::filesystem::path& path);

    // Consume an initialized store whose segment zero is the expanded file.
    // The returned index owns the store and all subsequently inflated blocks;
    // no root bytes are copied here. Parsing cost follows the record content.
    static OasisLayoutIndex build_index(OasisByteStore byte_store);
};

} // namespace davinci::io::parsers::oasis
