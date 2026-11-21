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

#include "common/checked_math.hpp"
#include "common/log.hpp"
#include "hierarchy/layout_database.hpp"

#include "hierarchy/hierarchy_reader_shared.hpp"

#include "io/parsers/oasis_index.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace davinci::hierarchy {
namespace {

using io::parsers::oasis::kInvalidIndex;
using io::parsers::oasis::OasisLayoutIndex;
using io::parsers::oasis::PlacementRecord;
using io::parsers::oasis::RepetitionDescriptor;
using io::parsers::oasis::RepetitionKind;

// GDS-shaped AREF grids carry uint16 counts; OASIS lattices are unbounded,
// so oversized ones are emitted as multiple shifted grid instances.
constexpr uint64_t kMaxGridDim = 65535u;

// Recover the GDS-style angle the InstanceRef contract stores. Axis-aligned
// rotations (the overwhelming majority, and everything a plain PLACEMENT
// record can express) snap to exact degrees so the cos/sin round trip in
// make_instance_transform reproduces the index's transform bit for bit.
[[nodiscard]] double transform_angle_degrees(const common::Transform& t) {
    constexpr double kSnap = 1e-9;
    if (std::abs(t.m_sin) <= kSnap) {
        return t.m_cos >= 0.0 ? 0.0 : 180.0;
    }
    if (std::abs(t.m_cos) <= kSnap) {
        return t.m_sin >= 0.0 ? 90.0 : 270.0;
    }
    double degrees = std::atan2(t.m_sin, t.m_cos) * 180.0 / std::acos(-1.0);
    if (degrees < 0.0) degrees += 360.0;
    return degrees;
}

[[nodiscard]] InstanceRef base_instance(const PlacementRecord& placement) {
    InstanceRef instance;
    instance.kind = InstanceKind::Sref;
    instance.child = static_cast<CellId>(placement.target.target_cell_index);
    instance.magnification = placement.transform.magnification;
    instance.angle_degrees = transform_angle_degrees(placement.transform);
    instance.strans_flags =
        placement.transform.x_reflection ? uint16_t {0x8000u} : uint16_t {0u};
    // The offsets ARE integers (common::Transform stores them as int64
    // coordinates, R1); passing them through llround sent an integer out
    // to double and back for nothing -- and lossily past 2^53 (R9).
    instance.origin = common::Point {
        placement.transform.offset_x,
        placement.transform.offset_y,
    };
    return instance;
}

// Lattice offsets are in the PARENT cell's frame, added to the placement
// origin before the child rotation applies -- exactly the GDS AREF contract
// make_instance_transform implements.
void append_grid_instances(const InstanceRef& base,
                           uint64_t columns,
                           uint64_t rows,
                           int64_t v1_x,
                           int64_t v1_y,
                           int64_t v2_x,
                           int64_t v2_y,
                           std::vector<InstanceRef>& out) {
    for (uint64_t column0 = 0; column0 < columns; column0 += kMaxGridDim) {
        for (uint64_t row0 = 0; row0 < rows; row0 += kMaxGridDim) {
            InstanceRef instance = base;
            instance.kind = InstanceKind::Aref;
            const uint64_t grid_columns =
                std::min<uint64_t>(kMaxGridDim, columns - column0);
            const uint64_t grid_rows =
                std::min<uint64_t>(kMaxGridDim, rows - row0);
            // Checked: a sub-grid origin past int64 is refused, not wrapped
            // (column0 and row0 are below the count, itself below 2^64; a
            // count above 2^63 cannot fit the cast and is refused too).
            constexpr const char* kWhat = "oasis hierarchy reader: an array sub-grid origin";
            if (column0 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                row0 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                common::throw_coordinate_overflow(kWhat);
            }
            const int64_t column_index = static_cast<int64_t>(column0);
            const int64_t row_index = static_cast<int64_t>(row0);
            instance.origin.x = common::checked_add(
                instance.origin.x,
                common::checked_add(common::checked_mul(column_index, v1_x, kWhat),
                                    common::checked_mul(row_index, v2_x, kWhat), kWhat),
                kWhat);
            instance.origin.y = common::checked_add(
                instance.origin.y,
                common::checked_add(common::checked_mul(column_index, v1_y, kWhat),
                                    common::checked_mul(row_index, v2_y, kWhat), kWhat),
                kWhat);
            instance.repetition.columns = static_cast<uint16_t>(grid_columns);
            instance.repetition.rows = static_cast<uint16_t>(grid_rows);
            // Steps are COORDINATES: integers in, integers stored. The old
            // static_cast<double> silently round-tripped them through a
            // float on the way into an int64 field (R9 violation).
            instance.repetition.column_step_x = v1_x;
            instance.repetition.column_step_y = v1_y;
            instance.repetition.row_step_x = v2_x;
            instance.repetition.row_step_y = v2_y;
            out.push_back(instance);
        }
    }
}

void append_placement_instances(const OasisLayoutIndex& index,
                                const PlacementRecord& placement,
                                std::vector<InstanceRef>& out) {
    const InstanceRef base = base_instance(placement);

    const RepetitionDescriptor* repetition = nullptr;
    if (placement.repetition_index != kInvalidIndex) {
        if (placement.repetition_index >= index.repetitions.size()) {
            throw std::runtime_error(
                "oasis hierarchy reader: invalid placement repetition index"
            );
        }
        repetition = &index.repetitions[placement.repetition_index];
    }

    if (repetition == nullptr || repetition->kind == RepetitionKind::None) {
        out.push_back(base);
        return;
    }

    switch (repetition->kind) {
        case RepetitionKind::Rectangular:
            append_grid_instances(
                base,
                repetition->columns,
                repetition->rows,
                repetition->spacing_x,
                0,
                0,
                repetition->spacing_y,
                out
            );
            break;
        case RepetitionKind::Regular:
            append_grid_instances(
                base,
                repetition->columns,
                repetition->rows,
                repetition->v1_x,
                repetition->v1_y,
                repetition->v2_x,
                repetition->v2_y,
                out
            );
            break;
        case RepetitionKind::ExplicitX:
        case RepetitionKind::ExplicitY:
        case RepetitionKind::Explicit: {
            out.push_back(base);
            for (const common::Point& offset :
                 io::parsers::oasis::repetition_offset_span(
                     index, *repetition)) {
                InstanceRef instance = base;
                instance.origin.x = common::checked_add(
                    instance.origin.x, offset.x, "oasis hierarchy reader: an explicit-repetition origin");
                instance.origin.y = common::checked_add(
                    instance.origin.y, offset.y, "oasis hierarchy reader: an explicit-repetition origin");
                out.push_back(instance);
            }
        } break;
        case RepetitionKind::None:
            break;
    }
}

// Pack a 64-bit OASIS (layer << 32 | datatype) key into the 32-bit
// [layer:16 | datatype:16] key the hierarchy uses. Keys outside 16-bit
// range cannot be requested through the packed API, so they are simply
// not advertised (the flat path likewise only surfaces them on a decode
// attempt, which a packed request can never trigger).
// append_packed_keys moved to hierarchy_ids.hpp, beside the packing it
// has to agree with -- the probe path needs the same conversion.

} // namespace

namespace reader_detail {

void decode_oasis_cell_instances(const LayoutDatabase& database,
                                 const CellRecord& cell,
                                 std::vector<InstanceRef>& out) {
    const OasisLayoutIndex* index = database.oasis_index();
    if (index == nullptr) return;
    const uint32_t source = database.index_cell_of(cell.id);
    if (source >= index->cells.size()) return;

    for (const uint32_t placement_index :
         index->cells[source].placement_record_indices) {
        if (placement_index >= index->placement_records.size()) continue;
        const PlacementRecord& placement =
            index->placement_records[placement_index];
        if (placement.target.target_cell_index == kInvalidIndex ||
            placement.target.target_cell_index >= index->cells.size()) {
            continue;
        }
        const size_t before = out.size();
        append_placement_instances(*index, placement, out);
        // base_instance() sets `child` to the INDEX's cell number. The
        // database numbers cells as the probe met them, so translate -- the
        // two orders need not agree, and using the raw index number would
        // place the wrong cell.
        const CellId child = database.cell_of_index(
            static_cast<uint32_t>(placement.target.target_cell_index));
        for (size_t i = before; i < out.size(); ++i) out[i].child = child;
    }
}

uint64_t expected_instance_rows(const OasisLayoutIndex& index,
                                const PlacementRecord& placement) {
    if (placement.target.target_cell_index == kInvalidIndex ||
        placement.target.target_cell_index >= index.cells.size()) {
        return 0;   // dropped exactly as decode_oasis_cell_instances drops it
    }
    if (placement.repetition_index == kInvalidIndex) return 1;
    if (placement.repetition_index >= index.repetitions.size()) {
        throw std::runtime_error(
            "oasis hierarchy reader: invalid placement repetition index");
    }
    const RepetitionDescriptor& repetition =
        index.repetitions[placement.repetition_index];
    switch (repetition.kind) {
        case RepetitionKind::None:
            return 1;
        case RepetitionKind::Rectangular:
        case RepetitionKind::Regular: {
            // One Aref row per grid tile -- the same column0/row0 loop
            // append_grid_instances runs, counted instead of walked.
            const uint64_t tiles_c =
                (repetition.columns + kMaxGridDim - 1u) / kMaxGridDim;
            const uint64_t tiles_r =
                (repetition.rows + kMaxGridDim - 1u) / kMaxGridDim;
            return tiles_c * tiles_r;
        }
        case RepetitionKind::ExplicitX:
        case RepetitionKind::ExplicitY:
        case RepetitionKind::Explicit:
            // The base placement plus one single per stored offset.
            return 1u + io::parsers::oasis::repetition_offset_span(
                            index, repetition).size();
    }
    return 1;
}

} // namespace reader_detail

// LayoutDatabase::read_oasis WAS HERE, and it was 159 lines nothing
// called. Python opens a .oas through probe_oasis_alloc; the extern
// block in _core.pyx declared read_oasis_alloc and never invoked it,
// and there is no other build system -- setup.py is the only one, and
// CMakeLists.txt no longer exists. gcov put it, hierarchy_reader_shared
// (its only consumer) and hierarchy/transform.cpp (that file's only
// consumer) all at 0%; a reference audit agreed. Removed 2026-08-23.
//
// It had already begun to drift from the live path: a comment inside it
// noted that OASIS label DISCOVERY works there and not through
// probe_oasis, which is the route every caller takes. That is what an
// unreachable second reader costs -- it accumulates behaviour the real
// one does not have, and nothing fails.
//
// The live half of this file is reader_detail::decode_oasis_cell_instances
// and expected_instance_rows above, called from cell_layer_decoder and
// layout_database_probe.

} // namespace davinci::hierarchy
