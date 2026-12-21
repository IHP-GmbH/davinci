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

// THE C++ ROUTE'S SIZER: `sized(d)`, `sized(d, mode)` and `sized(dx, dy)`
// of a MERGED polygon set, answered merged.
//
// Each contour is turned into ONE "swept ring": its edges moved outward,
// joined at every vertex by the corner the mode asks for (convex) or by a
// path back through the vertex (concave). The ring's winding number is the
// input's own plus the number of the specification's edge strips and corner
// pieces covering a point, so a single union with the POSITIVE fill rule is
// the whole answer -- growth and, on the reversed contours, shrink alike.
// The derivation, the corner rules and the numeric types are written down in
// the workstream's design document; the comments below give the reasons
// where the code makes a choice.
//
// BOXES SKIP ALL OF THAT. A merged polygon that is an axis-parallel
// rectangle without holes is sized as a box -- its corners moved, or
// nothing once a side closes -- in a shrink always, and in a growth whose
// corners stay right angles when its grown box meets no other row's reach;
// it gets no swept ring and no part in the union. Contact and via layers
// are almost all boxes: 2,053,530 boxes shrunk to nothing peaked 597 B per
// box above the input through the swept rings and the union, and 22 B this
// way (a growth that keeps them apart: 743 against 30).

#pragma once

#include "bridge/cancellation.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "bridge/rings.hpp"
#include "geometry/types.hpp"

namespace davinci::api {
class PolygonSet;
}

namespace davinci::bridge {

// How far a convex corner's miter may reach before it is cut, by name.
enum class CornerMode : int32_t {
    Diamond = 0,  // always cut at the moved edges' ends
    Octagon = 1,  // miter kept for turns up to 45 degrees
    Square = 2,   // up to 90 degrees (the default)
    Acute = 3,    // up to 135 degrees
    NoLimit = 4,  // up to 2 atan(10), about 168.6 degrees
};

// Why a sizing was refused (the caller takes another path or refuses the
// call). Zero means it was answered.
enum class SizeRefusal : int32_t {
    Answered = 0,
    MixedSigns = 1,       // dx and dy of opposite signs
    CoordinateRange = 2,  // an offset, the input or a point built from it could leave int32
    ShrinkWithoutOwners = 3,  // a shrink whose rings have no polygon owners: it is
                              // unioned per polygon, and only owners say which
};

// Sizes the MERGED polygons of `merged` by (dx, dy) whole dbu with corner
// `mode` (ignored when dx != dy: an anisotropic sizing is square) and writes the
// union into `out`, with its topology sidecar: overlaps fused, rows that
// touch only at a point kept apart (a boolean's rows, KLayout's sizing);
// where stitching such rows changes anything, `*merged_view` receives the
// stitched answer and `*view_differs` is set. Returns Answered, or the
// reason it did not answer, in which case `out` holds no answer (it is left
// as it was, or emptied).
// Preconditions: `merged` holds the geometry core's orientation (outers
// counter-clockwise, holes clockwise) and no two of its polygons overlap.
// Work: O(vertices) for the rings plus the clustered unions of the rows that
// are not sized as boxes; a box costs O(1) and, beyond its answer (one
// 4-vertex path), 26 B (its ring slot and two flags) -- a growth adds a box
// index, 32 B + ~8 B per row, transient.
SizeRefusal size_merged_layer(const geometry::LayerPolygons& merged,
                              int64_t dx, int64_t dy, CornerMode mode,
                              geometry::LayerPolygons& out,
                              geometry::LayerPolygons* merged_view, bool* view_differs, Cancellation cancel = {});

// FOR TESTS AND A/B RUNS ONLY: false makes every shrink a single step, as
// before large shrinks of rectilinear polygons were taken in steps; the
// answers are the same point sets either way (see shrink_in_stages in
// sizer.cpp). Returns the setting in force before.
bool set_staged_shrink(bool staged);

// How many shrinks this process took in steps so far; for tests.
uint64_t staged_shrinks_taken();

// FOR TESTS AND A/B RUNS ONLY: a shrink of a merged layer holding more
// polygons than this is answered in batches of so many polygons, each with
// the transient memory of its own polygons alone (shrink_in_batches in
// sizer.cpp; the answers are the same rows); 0 answers every shrink at once,
// as before. Returns the setting in force before.
size_t set_shrink_batch(size_t polygons);

// How many shrinks this process answered in batches so far; for tests.
uint64_t batched_shrinks_taken();

// FOR TESTS AND A/B RUNS ONLY: false makes a growth's box shortcut test a
// rectangle against every other path's whole box grown by 11 offsets (the
// no_limit miter) in every mode, as before it took the mode's own bound
// (growth_reach in sizer.cpp) and a long path's edges one by one; the
// answers are the same either way. Returns the setting in force before.
bool set_tight_growth_reach(bool tight);

// `size_merged_layer` over a PolygonSet: the rows (no merged view: they are
// the sizing's merged answer, kissing rows apart, as KLayout's), or
// null when the sizing was refused; `*refusal` receives the reason.
// extended_range admits the larger coordinate envelope proven safe for the
// existing 128-bit crossing arithmetic. Default callers retain the int32 gate.
std::unique_ptr<api::PolygonSet> sized_exact(api::PolygonSet& set, int64_t dx, int64_t dy,
                                             int32_t mode, int32_t* refusal, Cancellation cancel = {});
std::unique_ptr<api::PolygonSet> sized_exact(api::PolygonSet& set, int64_t dx, int64_t dy,
                                             int32_t mode, int32_t* refusal, Cancellation cancel,
                                             bool extended_range);

// THE DEEP ROUTE'S SIZING: a ring stream sized FRAME BY FRAME, the hierarchy
// kept. Ring r (`sizes[r]` vertices of x / y, rings back to back, in the
// product's convention) lies in the coordinates of frame `ring_frame[r]` (a
// cell; any order). The rings of each frame are merged together, sized as
// size_merged_layer sizes a merged layer, and exported in the product's
// convention (clockwise outers, holes keyholed in): `answers[k]` is the
// answer of frame `answer_frames[k]`, frames ascending. They are handed
// back per frame so the caller can copy each into its own columns and free
// it before the next, never holding the whole answer twice.
//
// What makes the frames' answers cover the flat answer's AREA exactly is
// the caller's: no ring of one frame may meet, or (for a growth) come within
// 2 max(dx, dy) of, a ring that another frame's answer is placed beside --
// the halo grouping that lifts such rings into one frame does that -- and
// no placement of a frame may magnify it. The answers are NOT fused across
// frames: a corner whose miter reaches beyond the offset (a square-mode
// 90-degree tip reaches d sqrt 2, an acute or no_limit tip farther) can
// grow into another frame's grown ring, and the two rows then overlap. Their
// union is still the flat answer; a consumer that measures merges first.
//
// Returns 0 (answered) or the SizeRefusal of the first frame that refused,
// in which case `answers` and `answer_frames` are left empty. Throws
// std::invalid_argument when the sizes do not tile the `vertex_count`
// vertices or the mode is unknown.
// Work: O(rings log rings) to sort the rings by frame, then each frame's
// merge, sweep and union, frames spread over the threads.
// Memory: the answer is int64 whatever the input's width (16 bytes per
// vertex for x, y and 8 per ring). Beyond it: 16 bytes per input ring (the
// order and the ring starts), about 116 per frame (its FrameRun 24, its
// answer's empty RingStream 72, its refusal, its id in `answer_frames` and
// its schedule index), and per frame being worked on its merged polygons,
// swept rings and, only when its rings are not already back to back in the
// stream, one gathered copy of them. The input stream is read in place.
int32_t sized_rings_per_frame(uint32_t layer_key, const int32_t* x, const int32_t* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
                              std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames);
int32_t sized_rings_per_frame(uint32_t layer_key, const int64_t* x, const int64_t* y,
                              const int64_t* sizes, size_t ring_count, uint64_t vertex_count,
                              const int64_t* ring_frame, int64_t dx, int64_t dy, int32_t mode,
                              std::vector<RingStream>& answers, std::vector<int64_t>& answer_frames);

}  // namespace davinci::bridge
