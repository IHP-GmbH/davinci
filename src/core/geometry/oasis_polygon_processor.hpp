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

#include <functional>
#include <vector>

#include "common/types.hpp"
#include "geometry/types.hpp"
#include "io/parsers/oasis_index.hpp"

namespace davinci::geometry {

// Build one record before closed-ring acceptance, using the reader's actual
// corners and stroker. No repetitions; O(points) scratch for point lists,
// constant space for fixed shapes. Invalid indices/ranges throw. When
// stroke_range_refused is supplied, path stroke range refusals instead return
// no rings and set it true; other results set it false. This lets probes
// estimate an unreadable path while reads retain their original refusal.
[[nodiscard]] common::Rings oasis_record_rings(
    const io::parsers::oasis::OasisLayoutIndex& index,
    const io::parsers::oasis::GeometryRecord& record,
    const common::Transform& transform,
    bool* stroke_range_refused = nullptr);

// A POLYGON or PATH record's point list as the file states it, in the cell's
// frame (the record's origin first, no point dropped). O(points). Invalid
// point-list indices throw.
[[nodiscard]] common::Ring oasis_record_points(
    const io::parsers::oasis::OasisLayoutIndex& index,
    const io::parsers::oasis::GeometryRecord& record);

// One layer bucket of a cell's LOCAL OASIS geometry, materialized in the
// cell's own frame: winding-normalized rings plus the per-ring
// precise-union preference the merge machinery expects.
struct OasisCellLocalSubjects {
    common::Rings subjects;
    std::vector<uint8_t> precise_flags;
    // Paths of zero width, dropped rather than read -- see
    // hierarchy::CellLayerRings::zero_width_paths, which this feeds.
    uint64_t zero_width_paths = 0;
    // The same two findings the GDS bucket carries, so one aggregation
    // in layer_reader serves both formats -- see
    // hierarchy::CellLayerRings, which these feed.
    uint64_t degenerate_rings = 0;
    uint64_t collinear_rings = 0;
};

using OasisSubjectConsumer =
    std::function<void(common::Ring&&, size_t, bool)>;

class OasisPolygonProcessor {
public:
    // Materialize one cell's LOCAL geometry (no placements) for a set of
    // packed [layer:16|datatype:16] keys, identity frame, every repetition
    // offset expanded. `out` must be sized like `layer_keys`; slot k
    // receives the rings whose record matches layer_keys[k]. Record
    // decoding (point lists, trapezoids, circles, path stroking) is shared
    // with the GDS decoder's semantics, so both backends agree. When
    // `consume` is set, each accepted ring is delivered immediately instead
    // of being retained in `out`; finding counters still accumulate there.
    // This is the flat-reader lifetime path: repetition expansion and ring
    // normalization stay here while the caller avoids a second full copy.
    static void collect_cell_local_subjects(
        const io::parsers::oasis::OasisLayoutIndex& index,
        const io::parsers::oasis::CellDescriptor& cell,
        const std::vector<uint32_t>& layer_keys,
        std::vector<OasisCellLocalSubjects>& out,
        const OasisSubjectConsumer& consume = {}
    );
};

} // namespace davinci::geometry
