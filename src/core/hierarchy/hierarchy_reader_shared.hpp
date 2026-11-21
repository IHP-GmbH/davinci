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

#include "hierarchy/layout_database.hpp"
#include "io/parsers/oasis_index.hpp"

#include <vector>

namespace davinci::hierarchy::reader_detail {

// WHAT WAS HERE AND WENT. This header used to declare a "shared tail of
// every format-specific hierarchy reader" -- validate_acyclic and
// calculate_subtree_metadata, with hierarchy_reader_shared.cpp behind
// them. Their only caller was LayoutDatabase::read_oasis, which python
// never invoked: a .oas is opened through probe_oasis_alloc. gcov put
// the whole chain at 0% and the reference audit agreed, so the two
// functions, their .cpp, and the hierarchy/transform.cpp they were the
// only caller of were removed on 2026-08-23. What is left below are the
// two that a live path does use.

// Decode one cell's placements from the OASIS index.
//
// The GDS twin reads them out of the cell's byte span. OASIS placements live
// in the parsed index instead, so this is the OTHER half of the same dispatch
// decode_cell_rings makes for geometry. The OPEN consumes it record by
// record (one reused scratch) to emit the design tables directly.
void decode_oasis_cell_instances(const LayoutDatabase& database,
                                 const CellRecord& cell,
                                 std::vector<InstanceRef>& out);

// How many InstanceRef rows one OASIS placement record MUST become under the
// conversion above: 1 without a repetition, one lattice row per <=65535-wide
// grid tile, 1 + stored-offset-count for an explicit repetition, 0 when the
// target never resolved. Lives beside the expansion so the two cannot drift;
// the open uses it to PROVE every record is accounted for.
[[nodiscard]] uint64_t expected_instance_rows(
    const io::parsers::oasis::OasisLayoutIndex& index,
    const io::parsers::oasis::PlacementRecord& placement);

} // namespace davinci::hierarchy::reader_detail
