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

// THE ROUTE'S EDGE MEET: `edges.interacting(edges)` and `edges.not_interacting(edges)`
// without a count -- the receiver's own edges, as they are and in their order, that share
// at least one point with some edge of the argument (or with none). Sharing a point is
// closed: a crossing, an end on the other edge, a touch of two ends, a collinear overlap; a
// zero-length edge is the point it stands on. Nothing is merged on either side (the count
// is not asked, and a point lies on the union of the argument exactly when it lies on one
// of its edges).
//
// The argument's edges are indexed by their boxes (bridge/box_grid.hpp); each receiver edge
// reads only the argument edges whose box meets its own and stops at the first that meets
// it, every test exact (128-bit cross products of 32-bit coordinates). The receiver's edges
// are tested in parallel.
//
// WORK. A box too wide for the grid to stamp (over 64 cells) sits on a list EVERY query
// reads, so each such argument edge costs one test per receiver edge: receivers x wide
// edges. Measured before the line indexes below, 1 M receivers against 1k / 4k / 16k
// field-spanning argument edges took 0.77 / 1.86 / 4.77 s against 0.22 s without them.
// The wide edges a deck argument carries are rails -- long horizontal or vertical edges
// -- so those are taken out of the grid and indexed by their row (horizontal) or column
// (vertical), sorted: a receiver edge reads the rails whose row lies within its own y
// extent and whose column lies within its x extent, which for a short receiver are the
// few rails it can touch. Only long SLOPED edges stay on the grid's wide list. So the work
// per receiver edge is the grid cells its box covers, plus the long sloped argument edges,
// plus the rails in its rows and columns.
//
// Memory: 16 B per edge of either side (the int32 rows), 32 B per argument edge (its box)
// plus the grid's cells and stamps (4 B each), 1 B per receiver edge (the verdict), then
// 16 B per kept edge in the answer. When rails are taken out: 16 B per rail (its line
// entry) and 4 B per other argument edge (its row behind the second grid's id), 1 B per
// argument edge while sorting them out, and the grid is built twice, the first freed
// before the second is built.

//
// THE EDGE COVER: `edges.inside(edges)` / `not_inside` and `edges.outside(edges)` /
// `not_outside`. Both sides arrive MERGED (the caller merges them: the reference reads both
// merged, measured -- an edge and its reverse cancel in the argument, and two abutting
// argument edges of opposite directions stay two edges). Then, per receiver edge:
//   COVERED  -- it lies wholly on ONE argument edge (collinear, both its ends within that
//               edge's closed extent; direction does not matter). That is `inside`. A merged
//               argument has joined every same-direction run that touches or overlaps, so one
//               argument edge is the whole cover; two runs of opposite direction meeting end to
//               end do not cover what spans both (measured).
//   SHARING  -- it shares a positive length with an argument edge (collinear overlap), or an
//               argument edge crosses it properly (each strictly on both sides of the other).
//               That is `not_outside`. A touch -- an end on the other edge, ends meeting,
//               a zero-length argument edge -- is not sharing (measured). A zero-length
//               receiver edge is covered when it lies on an argument edge and never shares.
//               KNOWN DIFFERENCE: the reference does not count a crossing of two sloped
//               edges whose crossing point, rounded to the grid, lies more than half a unit
//               from either edge (two 45-degree edges crossing at (1.5, 1.5) are outside
//               for it); this test counts every proper crossing exactly. A crossing with a
//               horizontal or vertical edge is not affected.
// The same argument index as the meet; each receiver edge stops at the first argument edge
// that decides it. Every test exact in 128 bits. Memory as the meet's.
//
// THE POLYGON MEET AGAINST EDGES: `polygons.interacting(edges)` without a count -- which
// polygons of a merged set share at least one point with some edge. The polygons are grouped
// with their holes and indexed by their boxes (one box grid), each polygon of more than 64
// edges gets its own edge index, and the ARGUMENT EDGES are tested in parallel: an edge reads
// the polygons whose box meets its own, skips those already found (a flag per polygon, set
// once), and finds a polygon when one of its boundary edges near the edge's box meets the edge
// or, failing that, when the edge's first end lies in its material (an edge that meets no
// boundary lies wholly inside or wholly outside). Exact (128-bit products), and the answer
// does not depend on the order the threads take the edges in: a flag is set exactly when some
// edge meets that polygon. Memory: 4 B per path plus 4 B per polygon (the grouping), 32 B per
// polygon box plus the grid's stamps, 40 B per edge of a polygon of more than 64 edges (its
// index), 1 B per polygon (the flags), 16 B per argument edge (its int32 row). Work: per
// argument edge, the polygons whose box meets it that are not yet found, and their edges near
// it -- a polygon stops costing anything once found, which on a set whose own short edges are
// the argument is after its first edge.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace davinci::api {
class EdgeSet;
class PolygonSet;
}

namespace davinci::geometry {
struct LayerPolygons;
}

namespace davinci::bridge {

// The edges of `subject` that share a point with an edge of `argument` (`keep_meeting`), or
// that share none (otherwise), in `subject`'s order, as they are stored; a new set keyed like
// `subject`. Neither set is changed. Throws std::length_error when the argument has more
// edges than one box grid can index (bridge::box_grid_fits): the caller answers otherwise.
std::unique_ptr<api::EdgeSet> edges_meeting(api::EdgeSet& subject, api::EdgeSet& argument, bool keep_meeting);

// The edges of `subject` that share a point with the merged region `region` -- its outline
// or its material -- (`keep_meeting`), or that share none (otherwise), in `subject`'s order,
// as stored; a new set keyed like `subject`. Each of the region's rings is read alone (its
// box in one grid, its edges indexed past 64): an edge meets the region when it meets some
// ring's edge, and otherwise when its first end lies inside an odd number of rings. Receiver
// edges run in parallel past 16,384. Neither set is changed. Throws std::length_error past
// one box grid's capacity. Memory: 16 B per receiver edge, 1 B per receiver edge (verdict),
// 32 B per ring box, 40 B per edge of a ring of more than 64 edges.
std::unique_ptr<api::EdgeSet> edges_meeting_region(api::EdgeSet& subject, api::PolygonSet& region,
                                                   bool keep_meeting);

// Which relation of the edge cover a call asks (see above).
enum class EdgeCover : int32_t {
    kCovered = 0,  // lies wholly on one argument edge (`inside`)
    kSharing = 1,  // shares a positive length with one, or is crossed by one (`not_outside`)
};

// The edges of `subject` related to `argument` by `relation` (`keep_related`), or not related
// (otherwise), in `subject`'s order, as they are stored; a new set keyed like `subject`. Both
// sets are read as they are: the caller passes them merged. Neither is changed. Throws
// std::length_error when the argument has more edges than one box grid can index.
std::unique_ptr<api::EdgeSet> edges_by_cover(api::EdgeSet& subject, api::EdgeSet& argument, EdgeCover relation,
                                             bool keep_related);

// Per hull path of `polygons` (a merged set with topology: hulls own their holes), whether
// that polygon shares at least one point with one of `edge_rows`' edges (x1, y1, x2, y2 int32
// rows): 1 at the hull's path index, 0 at every other index. Empty when the set's grouping or
// one of its indexes cannot be built (a path owned by a non-hull, more boxes than one grid
// holds, no valid topology): the caller answers otherwise. The edges run on the OpenMP team
// past 16,384 of them.
std::vector<uint8_t> polygons_meeting_edges(const geometry::LayerPolygons& polygons,
                                            const std::vector<int32_t>& edge_rows);

}  // namespace davinci::bridge
