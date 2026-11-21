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

// Edges cut at a merged region and sorted into inside, on and outside pieces:
// the route's inside_part, outside_part, and the edge-against-polygon & and -.
//
// THE CUT. Every edge is cut at the region vertices lying strictly inside it
// and at the points where it crosses a region edge transversally. A crossing
// is the exact rational point of the two lines, each coordinate rounded to
// the nearest integer with halves toward minus infinity -- the grid point
// release 1.2.0's distance kernels picked for the same crossing, so the cut
// lands on the integer that release's did. The pieces between consecutive cuts are
// not joined again, and a zero-length piece is dropped -- the reference's
// own granularity.
//
// THE SORT. A piece is ON the region's outline when its midpoint lies on a
// region edge; otherwise it is INSIDE when its midpoint lies inside an odd
// number of the region's rings (the region is merged, so its rings do not
// cross and the nesting parity is the material test), else OUTSIDE. The
// midpoint is exact in doubled coordinates; every test is an integer product.
//
// ONE PASS PER EDGE. Only the first piece of an edge that is off the outline
// is located against the region: against the rings the ring grid holds in
// its midpoint's cell, each read along its shortest axis ray. Every other
// piece's parity follows from its neighbour's by the region edges crossing
// the way between their midpoints along the pieces -- moved off the grid by
// an infinitesimal nudge, so a crossing is never a touch -- and a piece is
// on the outline when a region edge holds its midpoint. Those region edges
// are the ones already read for the cuts, kept when they reach within one
// unit of the edge's line (the pieces stay within 0.71 of it).
//
// THE WORK IS BOUNDED BY WHAT MEETS. Each ring of the region is indexed by
// its box, and a ring of many edges by its edges' boxes (bridge/region_probe):
// an edge reads only the rings whose box meets its own, and of a big ring only
// the edges near it. A long edge across N small rings, or across one ring of
// N teeth, costs O(N log N) (the cut sort and the walk's binary searches),
// not O(N^2), and a short edge inside a big ring pays one location along
// that ring's shortest ray. In the walk a region edge tests only the pieces
// within its REACH along the edge -- the stretch where it lies inside the band
// the edge's pieces occupy (the cut points' spread across the line, plus one
// unit of cross product: the line itself for an axis-parallel edge, within
// 0.71 of a sloped one), found by binary search over the pieces' sorted
// positions -- so a long sloped region edge crossing an edge costs
// O(log pieces), not the pieces under its box (a 45-degree mesh of N strips
// crossed by N / 10 edges is O(N^2 log N) in all, not O(N^3)); across an
// axis-parallel edge that holds even at a grazing angle. Only a region edge
// running within the band of a sloped edge for a long stretch still visits
// the pieces along that stretch -- the ones it can truly touch. Where that
// stretch cannot be computed exactly in 128 bits (region coordinates far
// beyond int32 from the edge) the region edge's box bounds it instead.
// No (edge, region edge) candidate list is kept
// beyond the edge being cut: its cuts, the region edges reaching its line
// and its pieces live in per-thread buffers while it is cut.
//
// Memory: the ring index 32 B per ring box (plus the grid's stamps), 40 B per
// edge of a ring of more than 64 edges; the subject edges read once as int32
// rows (16 B per edge); per thread, for the edge being cut, 48 B per cut,
// 32 B per region edge reaching its line and 50 B per piece; the answer
// 16 B per kept piece, built per block of edges and appended in order.
//
// An exception inside the parallel cut (an allocation failure) is carried
// out of it and thrown again by clip_edge_rows, never left to end the
// process.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "geometry/types.hpp"

namespace davinci::connectivity {
struct RingSpan;
}

namespace davinci::api {
class EdgeSet;
class PolygonSet;
}  // namespace davinci::api

namespace davinci::bridge {

// Which pieces a clip keeps.
enum class EdgeClipKeep : int32_t {
    StrictlyInside = 0,     // inside_part
    NotStrictlyInside = 1,  // outside_part: on the outline or outside
    InsideOrOn = 2,         // edges & region
    Outside = 3,            // edges - region
};

// The pieces of `rows` -- n edges as (x1, y1, x2, y2) int32, in the product's
// direction -- that `keep` keeps against the MERGED set `region`, appended to
// `out` as int32 rows in each edge's own direction, edge by edge, each edge's
// pieces from its start to its end. Throws std::length_error when the region
// has more rings, or one ring more edges, than one box grid indexes; throws
// again whatever a worker thread threw (std::bad_alloc). O(n + rings + sum
// over edges of (the ring edges near the edge + cuts log cuts + one
// location)).
void clip_edge_rows(const int32_t* rows, size_t n, const geometry::LayerPolygons& region,
                    EdgeClipKeep keep, std::vector<int32_t>& out);

// clip_edge_rows over a flat-engine edge set and region: a new edge set of
// the kept pieces, under the edges' layer key. `region` must be merged.
std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep);

// The native-only route scans when an optional spatial index cannot fit.
std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep, bool allow_scan);

// Preserve the original polygon boundaries as cuts while classifying against
// their merged material. Covered boundaries still split portion markers.
std::unique_ptr<api::EdgeSet> clip_edges_to_region(api::EdgeSet& edges, api::PolygonSet& region,
                                                   EdgeClipKeep keep, bool allow_scan,
                                                   const geometry::LayerPolygons* cutters);

// The boundary-preserving clip with the cutting layer given as its ring stream (`raw`, the rows
// as drawn) beside its merge (`material`): the same pieces as clip_edges_to_region with those
// rings as `cutters`, but no ring set or ring index is built over them -- their vertices are
// cut points with the subject's endpoints, and only their segments off the merged outline are
// indexed (the only crossings they add). nullptr when a coordinate of `raw` leaves int32 (the
// caller then gives the rings as `cutters`).
std::unique_ptr<api::EdgeSet> clip_edges_with_ring_cutters(api::EdgeSet& edges, api::PolygonSet& material,
                                                           EdgeClipKeep keep, bool allow_scan,
                                                           const connectivity::RingSpan& raw, bool outline = false);

// clip_edges_with_ring_cutters in two calls: prepare_edge_clip reads the edges (a block at a
// time from their edge set's in-memory buffer, by offset; no second copy of them held) and the
// ring stream, and keeps only the cuts
// they make; the caller may then free the stream before run() clips the edges -- each thread
// reading its own blocks from the set, again without a copy -- against the same `material`.
// `edges` must outlive the prepared clip. nullptr where clip_edges_with_ring_cutters answers
// nullptr.
class PreparedEdgeClip {
public:
    struct State;
    explicit PreparedEdgeClip(std::unique_ptr<State> state);
    ~PreparedEdgeClip();
    PreparedEdgeClip(const PreparedEdgeClip&) = delete;
    PreparedEdgeClip& operator=(const PreparedEdgeClip&) = delete;
    // The kept pieces, under the edges' layer key; what they were cut with is released first.
    std::unique_ptr<api::EdgeSet> run(api::PolygonSet& material);

private:
    std::unique_ptr<State> state_;
};

// `outline`: the caller knows `edges` are the edges of a merged polygon set; with every edge
// axis-parallel (checked when the clip runs) their endpoints are then not keyed as cuts, none
// lying strictly inside another of them. `whole`: the caller knows `raw` is all of the rows
// `material` merges, so their box covers it: the outline is read without testing it against it.
std::unique_ptr<PreparedEdgeClip> prepare_edge_clip(api::EdgeSet& edges, api::PolygonSet& material, EdgeClipKeep keep,
                                                    bool allow_scan, const connectivity::RingSpan& raw,
                                                    bool outline = false, bool whole = false);

// THE CUTTING LAYER'S OWN SHARE of the boundary-preserving clip, for every subject: all of the
// cutting segments (the raw rings' pieces off the merged outline, and their sloped edges) and all
// of the raw vertices that can add a cut, found from ALL of the rows `material` merges with no
// subject's near filter. A clip of any subject against that material keeps the ones near its edges
// (prepare_edge_clip_held), which are exactly what prepare_edge_clip keeps for a whole stream.
struct ClipCutters {
    std::vector<int32_t> segments;  // x0, y0, x1, y1 per segment
    std::vector<int32_t> points;    // x, y per raw vertex
    size_t bytes() const { return (segments.capacity() + points.capacity()) * sizeof(int32_t); }
};

// The cutters of ring stream `raw`, which must be all of the rows `material` merges; nullptr when a
// coordinate of `raw` leaves int32 (as prepare_edge_clip). O(bands x edges + edges log edges).
std::unique_ptr<ClipCutters> clip_cutters(api::PolygonSet& material, const connectivity::RingSpan& raw);

// prepare_edge_clip with the cutting layer's share already found: only the cutters near a subject
// edge are copied, then the clip is prepared as from a whole stream (the same cuts, the same
// pieces). `cutters` may be released once this returns. O(cutters + subject edges).
std::unique_ptr<PreparedEdgeClip> prepare_edge_clip_held(api::EdgeSet& edges, const ClipCutters& cutters,
                                                         EdgeClipKeep keep, bool allow_scan, bool outline = false);

// The boundary-preserving clips' counts since the last reset, for tests that count the work:
// {distinct subject endpoints keyed, endpoint cuts found (an endpoint strictly inside another
// subject edge), lookup work (binary searches plus keys walked), cutting-ring edges, segments
// kept, segments considered, segment cuts, subject edges copied whole into memory, bands the
// cutting rings' lines were taken in, raw vertices kept as cut points, subject edges the crossing
// pass tested, subject edges it looked the segments up for, clips whose subject endpoints were not
// keyed (a merged axis-parallel outline), raw vertices found before the near filter and the
// segment ends (the points tested), the material's outline intervals gathered (near the
// stream, on a line holding a raw interval)}. `reset` zeroes them after reading.
std::vector<uint64_t> edge_clip_stats(bool reset);

}  // namespace davinci::bridge
