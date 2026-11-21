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

// PER-RING MEASURES OF A WHOLE LAYER, IN WHOLE-COLUMN STEPS (machine/column_ops.hpp).
//
// The rows are closed rings in one vertex stream: ring r is vertices [off[r], off[r + 1]), its
// last vertex joined back to its first; a ring with a hole arrives as one outline with a cut
// stitched to the inner boundary (the keyhole form every merge and both file formats use).
// Every measure is computed for ALL rings at once -- sorts over the whole layer's edges and
// per-ring sums -- never ring by ring.
//
//   ring_perimeters   each ring's boundary length in dbu, rounded once from the exact total.
//                     The boundary is the ring's own winding along each supporting line: edges
//                     are grouped by (ring, line), each line's start / end events are sorted
//                     and scanned, and only the spans the scan leaves wound count -- so a cut
//                     cancels against its retrace (also where a writer fused it into a hole
//                     edge) while two rings sharing a segment each keep it. Lengths are summed
//                     as integer brackets at a 2^-16 scale and the total is rounded from the
//                     bracket, so no float is formed. Throws std::overflow_error when an edge
//                     delta passes int64, a run's squared length passes int64, a ring's
//                     Manhattan length reaches 2^46, or the bracket does not decide.
//   row_hole_loops    each row's hole count, KLayout's: the same wound runs, keyed by row (a
//                     hull and its hole paths are one region), linked into boundary loops --
//                     at a point where loops touch, the link keeps the side opposite the
//                     interior on one hand, so holes touching each other or the hull at a point
//                     stay separate loops -- the loops counted as components of the links
//                     (connected_components) and a loop wound against its row's total a hole.
//                     It sees a hole stitched in by a cut whose retrace the writer fused into
//                     the hole edge, which pairing doubled edges (1.2.0's Python row_hole_count)
//                     did not, and two holes touching at a corner that a merge left as one path,
//                     which counting owned paths (1.2.0's C++ route) did not.

#pragma once

#include <cstdint>
#include <vector>

#include "geometry/types.hpp"
#include "machine/column_ops.hpp"

namespace davinci::port {

// Perimeters in dbu, one per ring; off has rings + 1 entries from 0 to the vertex count.
std::vector<std::int64_t> ring_perimeters(machine::math::ColumnOps& ops, const std::int64_t* x,
                                          const std::int64_t* y, const std::vector<std::int64_t>& off);

// Hole counts, one per ROW (ring_row as for row_perimeters): KLayout's count of the holes of
// the region a row's rings wind.
std::vector<std::int64_t> row_hole_loops(machine::math::ColumnOps& ops, const std::int64_t* x,
                                         const std::int64_t* y, const std::vector<std::int64_t>& off,
                                         const std::vector<std::int64_t>& ring_row, std::int64_t rows);

// Perimeters in dbu, one per ROW: the rings of a row (ring_row ascending, in [0, rows)) are
// measured ring by ring and their brackets summed before the row's one rounding -- 1.2.0's
// perimeter_by(key = row) (7e98fa4d compute/rowfilter.py 977-1029).
std::vector<std::int64_t> row_perimeters(machine::math::ColumnOps& ops, const std::int64_t* x,
                                         const std::int64_t* y, const std::vector<std::int64_t>& off,
                                         const std::vector<std::int64_t>& ring_row, std::int64_t rows);

// THE ROWS OF A STORED POLYGON SET, the one form both row predicates measure: with hole
// ownership (owner_idx), a row is a hull path (a path that owns itself) in path order with the
// paths it owns; without it, every path is a row. The paths are streamed row by row, each row's
// hull first: ring k is path ring_path[k] of row ring_row[k] (ascending). O(vertices).
struct StoredRows {
    std::vector<std::int64_t> x, y, off;          // the rings' vertices, off as above
    std::vector<std::int64_t> ring_path, ring_row;
    std::int64_t rows = 0;
};
StoredRows stored_rows(const geometry::LayerPolygons& set);

// Each stored row's perimeter (dbu): its rings' boundaries, one rounding per row.
std::vector<std::int64_t> stored_perimeters(machine::math::ColumnOps& ops, const StoredRows& rows);

// Each stored row's hole count -- THE hole counter of the row predicates (row_hole_loops over
// the row's hull and owned paths together): holes stored as their own paths and holes stitched
// into a path by a keyhole cut count alike, as KLayout counts the merged polygon's.
std::vector<std::int64_t> stored_hole_counts(machine::math::ColumnOps& ops, const StoredRows& rows);

// Work counter since load: the boundary runs row_hole_loops linked (scaling tests: it grows
// with the boundary, once per call).
std::int64_t hole_loop_work();

}  // namespace davinci::port
