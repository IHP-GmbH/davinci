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

// THE BRIDGE between the product's ring stream and the geometry core's
// PolygonSet / EdgeSet.
//
// The product holds a polygon layer as ONE ragged vertex stream: x, y and
// a vertex count per ring, outers CLOCKWISE, a hole stitched into its
// outer by a cut line (a keyhole -- neither GDS nor OASIS has a hole
// record). The geometry core holds Clipper2 Paths64 with a topology
// sidecar: outers COUNTER-CLOCKWISE, holes clockwise, each its own path.
// Everything here converts between the two and nothing else; no
// geometry operation lives in this file.

#pragma once

#include "bridge/cancellation.hpp"
#include "bridge/box_grid.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "geometry/types.hpp"
#include "operations/corner_operation.hpp"

namespace davinci::api {
class PolygonSet;
class EdgeSet;
}

namespace davinci::bridge {

// Build counts collected in the merge's existing exportability scan.
struct FlatBuildCounts {
    size_t polygons = 0;
    size_t points = 0;
};

// A ragged ring stream in the product's convention.
struct RingStream {
    std::vector<int64_t> x;
    std::vector<int64_t> y;
    std::vector<int64_t> sizes;
};

// A PolygonSet over a product ring stream. Every ring is reversed to the
// geometry core's orientation; with `merge` the set is merged (exactly, one
// untiled union) before it is returned -- merged semantics, KLayout's
// model -- otherwise it holds the rings as given.
std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, bool merge);

// Read a borrowed ring stream within its admitted vertex extent at either width.
std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int32_t* x, const int32_t* y,
    const int64_t* sizes, size_t ring_count, size_t vertices, bool merge);
std::unique_ptr<api::PolygonSet> polygon_set_from_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, size_t vertices, bool merge);

// A MERGED PolygonSet over a product ring stream at either coordinate width,
// read in place (exact_merge_spans): what polygon_set_from_rings(..., merge)
// answers for the same stream widened to int64, with no widened copy and no
// Paths64 of the input. `clockwise`: every ring is already clockwise, so no
// ring needs its area taken. `vertex_count` is the length of x and y; the
// sizes must add up to it.
std::unique_ptr<api::PolygonSet> polygon_set_from_spans(
    uint32_t layer_key, const int32_t* x, const int32_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count, bool clockwise,
    FlatBuildCounts* counts = nullptr);
std::unique_ptr<api::PolygonSet> polygon_set_from_spans(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count, bool clockwise,
    FlatBuildCounts* counts = nullptr);

// A MERGED PolygonSet held from rings that are a merge's answer already
// (hulls clockwise, holes counter-clockwise, polygons disjoint and apart):
// no union, the topology found by containment
// (exact_polygons_from_merged_rings).
std::unique_ptr<api::PolygonSet> polygon_set_from_merged_rings(
    uint32_t layer_key, const int64_t* x, const int64_t* y,
    const int64_t* sizes, size_t ring_count, uint64_t vertex_count);
// The same over paths in the engine's winding, taken over.
std::unique_ptr<api::PolygonSet> polygon_set_from_merged_paths(uint32_t layer_key, Clipper2Lib::Paths64&& paths);
// The same with each path's polygon known (exact_polygons_from_merged_polygons).
std::unique_ptr<api::PolygonSet> polygon_set_from_merged_polygons(uint32_t layer_key, Clipper2Lib::Paths64&& paths,
                                                                  std::vector<int32_t>&& hull_of);

// `A & B` or `A - B` over a product ring stream A and a small merged B,
// merging only the rings of A that B reaches (exact_split_spans_by_reach).
// `op` is ExactOp's And (1) or Not (2) -- or 0 for the split itself. On
// true: for And, `rows` the pieces of `reached & B` and `view` their merged
// view where it differs (else null); for Not, `rows` the far rings as they
// stand followed by the pieces of `reached - B`, UNMERGED (a piece may
// overlap a far ring), and `view` null; for 0, `rows` the far rings and
// `view` the reached rings' merge; for 3, `rows` the reached rings' merge
// alone (no far ring copied) and `view` null -- the large operand of a
// boolean where the partner is the small one. False, nothing set, when more
// than `most_reached` rings are reached.
// The exact area of a MERGED set, in square dbu, into `area`: per polygon
// (a hull and the holes its owner index gives it) twice the hull's shoelace
// less twice its holes', floored to half, summed -- what the product's area
// reduction gives over the same polygons' rows (each row's doubled shoelace,
// absolute, floored to half). False, `area` meaningless, when the set has
// no topology or the total exceeds int64. Work O(vertices), parallel over
// paths; memory 32 B per path.
bool exact_area_dbu2(api::PolygonSet& set, int64_t& area);

// And / Not with `by_outline` place the rings by B's outline
// (exact_split_spans_by_reach's `by_outline`): a ring wholly inside B is never merged -- Not drops it, And
// answers it as it stands before the pieces, and then sets `unmerged`: `rows`
// are unmerged (as Not's are) and `view` is null.
bool boolean_by_reach_from_spans(
    uint32_t layer_key, const int32_t* x, const int32_t* y, const int64_t* sizes,
    size_t ring_count, uint64_t vertex_count, bool clockwise, api::PolygonSet& partner,
    int32_t op, uint64_t most_reached, bool by_outline, std::unique_ptr<api::PolygonSet>& rows,
    std::unique_ptr<api::PolygonSet>& view, bool& unmerged);
bool boolean_by_reach_from_spans(
    uint32_t layer_key, const int64_t* x, const int64_t* y, const int64_t* sizes,
    size_t ring_count, uint64_t vertex_count, bool clockwise, api::PolygonSet& partner,
    int32_t op, uint64_t most_reached, bool by_outline, std::unique_ptr<api::PolygonSet>& rows,
    std::unique_ptr<api::PolygonSet>& view, bool& unmerged);

// A new set holding `set` merged by one exact, untiled union (see
// merge_exact in rings.cpp for why not the geometry core's tiled merge).
std::unique_ptr<api::PolygonSet> merged_exact(api::PolygonSet& set, Cancellation cancel = {});

// The same merge and its clusters (MergeClusters, bridge/exact.hpp).
struct MergeClusters;
std::unique_ptr<api::PolygonSet> merged_exact_with_clusters(api::PolygonSet& set, MergeClusters& clusters);

// Flag `subset` merged when it is a selection of `source`'s polygons and
// `source` is merged -- so no flat operation re-merges it in place.
void mark_subset_merged(api::PolygonSet& subset, api::PolygonSet& source);

// The holes of a merged set, each a positive polygon of its own: one row
// per hole, UNMERGED and not flagged merged -- the answer KLayout's
// holes() gives (two holes touching at a corner stay two rows).
std::unique_ptr<api::PolygonSet> holes_exact(api::PolygonSet& set);

// `a op b` for two merged sets by the same exact, parallel, seamless
// clustering (bridge/exact.hpp); op 1 and, 2 not, 3 or, 4 xor.
std::unique_ptr<api::PolygonSet> boolean_exact(api::PolygonSet& a,
                                               api::PolygonSet& b,
                                               int32_t op);

// `a op b` as boolean_exact -- the pieces, KLayout's answer -- and its
// MERGED VIEW, the pieces stitched where they touch at a point, which a
// merged-semantics reader must see; null when the pieces are their own
// merged view.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_exact_split(api::PolygonSet& a, api::PolygonSet& b, int32_t op, Cancellation cancel = {});

// The same output contract, with original (possibly overlapping) contours.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_original_split(api::PolygonSet& a, api::PolygonSet& b, int32_t op, Cancellation cancel = {});

// Whether `set` holds an edge that is neither horizontal nor vertical: the
// router's test for whether original contours can matter to a boolean (with
// none, the merged operands answer the same area, in the merged form).
bool has_sloped_edge(api::PolygonSet& set);

// The same test over a product ring stream as it is stored -- `ring_count`
// rings of `sizes[r]` vertices each, the vertices of ring r following
// those of ring r - 1 in `x` / `y` -- without building a set: a read's own
// columns, borrowed. One pass over the vertices (OpenMP over the rings),
// nothing allocated beyond the ring starts (8 B a ring).
bool rings_have_sloped_edge(const int32_t* x, const int32_t* y, const int64_t* sizes, size_t ring_count);
bool rings_have_sloped_edge(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t ring_count);
// A prefix of the available vertices may be consumed. Negative sizes take
// precedence over an overrun, and the checked starts bound every worker read.
bool rings_have_sloped_edge(const int32_t* x, const int32_t* y, const int64_t* sizes, size_t ring_count,
                            size_t available);
bool rings_have_sloped_edge(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t ring_count,
                            size_t available);


// A boolean of two flat operands given both as drawn (`*_rows`, one
// polygon per row) and merged (`*_merged`). Only where sloped edges cross
// does the rounding of a crossing depend on whether the operands were
// merged first, so the groups of touching geometry holding a sloped edge
// are swept as drawn (boolean_original_split) and every other group is the
// merged operands' boolean (boolean_exact_split) -- with no sloped edge at
// all, that boolean alone. The pieces and the merged view (null where the
// pieces are their own), as boolean_exact_split answers them.
std::pair<std::unique_ptr<api::PolygonSet>, std::unique_ptr<api::PolygonSet>>
boolean_contour_split(api::PolygonSet& a_rows, api::PolygonSet& b_rows,
                      api::PolygonSet& a_merged, api::PolygonSet& b_merged, int32_t op, Cancellation cancel = {});

// The polygons of a set -- one per hull, its holes keyholed in -- as a
// product ring stream: outers clockwise, polygon order = hull order.
void rings_from_polygon_set(api::PolygonSet& set, RingStream& out);

// The same over the polygons themselves, for an answer that never becomes
// a PolygonSet (the deep sizer's per-frame answers). `out` is overwritten.
void rings_from_layer_polygons(const geometry::LayerPolygons& data, RingStream& out);

// Thread teams the ring streams (rings_from_polygon_set,
// rings_from_layer_polygons, vertex_keyhole_rings_from_polygon_set) have
// opened in this process -- one per batch whose holes' join work, or whose
// copy, passes its measured line; for tests.
int64_t ring_stream_team_count();

// The polygons of a set as rings_from_polygon_set writes them, one keyhole
// ring per polygon, except that NO CUT IS ROUNDED: a hole whose horizontal
// cut would land on a sloped edge strictly between two grid points is
// joined instead by a cut from its leftmost vertex to a contour vertex it
// sees, so the ring, merged again, is the polygon exactly (the stitch's
// landing bends that edge by up to half a dbu). Polygons whose cuts all land
// on the grid -- no holes, or every edge horizontal, vertical or at 45
// degrees -- come out byte for byte as rings_from_polygon_set writes them,
// and so does a polygon with enough holes for the sweep (bridge/keyhole.hpp)
// whose cuts the sweep lands exactly -- on a grid point, or turned to the end
// of the sloped edge it meets (a turn bends nothing). Cost: O(holes x contour) for each
// polygon joined hole by hole, plus a transient copy of that polygon (16 B a
// vertex). `max_work` (0: no bound) caps that cost for any one polygon, in
// contour vertex visits (holes x vertices); past it `out` is left empty and
// false is returned -- the caller takes another route. `out` is overwritten.
bool vertex_keyhole_rings_from_polygon_set(api::PolygonSet& set, RingStream& out,
                                           uint64_t max_work = 0);

// The polygons of a set as a product ring stream with NO hole stitched:
// each polygon's hull, clockwise, then each of its holes (three vertices or
// more) as a ring of its own, counter-clockwise -- wound against its hull --
// polygon after polygon in hull order. A merge of this stream that reads
// every ring as it is wound (polygon_set_from_spans with `clockwise`) gives
// back the union of the polygons with their holes open; a stitched ring
// re-merged can lose a hole whose corners touch other holes, where the
// union files that hole as a polygon of its own. `out` is overwritten.
// One pass over the paths plus a signed area per path; memory: the stream,
// 16 B per vertex and 8 B per ring.
void hull_and_hole_rings_from_polygon_set(api::PolygonSet& set, RingStream& out);

// Whether rings_from_polygon_set can stitch every hole of a set: each
// hole's cut, from its leftmost vertex leftward, meets its own hull.
bool rings_exportable(api::PolygonSet& set, FlatBuildCounts* counts = nullptr);

// The set with each hull edge routed through any corner of a hole that the
// export cannot place and that lies outside the hull within that edge's
// pixel -- the snapping the reference applies (rings.cpp); then, for the
// polygons whose holes are still not placed, those polygons and every
// polygon whose box touches theirs merged again under the positive fill rule
// (with_polygons_merged_again; not for a set carrying output properties).
// Null when the topology is invalid, or when no corner was inserted and no
// polygon was merged again. Asked only after rings_exportable said no.
std::unique_ptr<api::PolygonSet> with_stranded_holes_placed(api::PolygonSet& set);

// The number of polygons (hulls) of a set.
size_t polygon_count(api::PolygonSet& set);

// The number of vertices of a set, every ring (hulls and holes) counted: the
// edge count of its closed rings, the size a distance check is judged by.
// O(rings), no allocation.
size_t vertex_count(api::PolygonSet& set);

// Prepare a layer once for repeated selections. The source must outlive this
// view and remain unchanged. Selection visits only selected paths, in source
// order, including holes and their topology, properties and source contours.
// With spatial=true, meeting() uses a shared closed-box index of the hulls.
class PolygonRows {
public:
    explicit PolygonRows(api::PolygonSet& set, bool spatial = false);
    size_t size() const { return hulls_.size(); }
    std::unique_ptr<api::PolygonSet> select(const int64_t* rows, size_t count) const;
    GridBox box(size_t row) const;
    std::vector<int64_t> meeting(const GridBox& query) const;
private:
    const geometry::LayerPolygons& data_;
    bool derived_;
    std::vector<size_t> hulls_;
    std::vector<std::vector<size_t>> holes_;
    std::vector<GridBox> boxes_;
    std::unique_ptr<BoxGrid> grid_;
};

// The polygons at the given positions (hull order), holes included.
std::unique_ptr<api::PolygonSet> select_polygons(
    api::PolygonSet& set, const int64_t* rows, size_t row_count);

// Which side of a polygon's bounding box an extent window measures.
enum class BoxExtent : int32_t { Width = 0, Height = 1, Smaller = 2, Larger = 3 };

// The positions (hull order) of the polygons whose bounding box, measured
// as `extent` in dbu, falls in the window [lo, hi) -- [lo, hi] with
// `hi_inclusive` -- or outside it with `negate`. A bound with its `has_`
// flag false is open. A polygon's box is its hull's: its holes lie inside.
// One pass over the paths, no allocation but the answer (8 B per kept row).
std::vector<int64_t> polygon_rows_by_extent(api::PolygonSet& set, BoxExtent extent,
                                            bool has_lo, int64_t lo, bool has_hi, int64_t hi,
                                            bool hi_inclusive, bool negate);

// The positions (hull order) of the polygons of MERGED `set` that may share a
// point with MERGED `partner`: every polygon but those whose hull, without
// holes, has a closed box meeting no closed box of a partner polygon
// (pieces_apart's Outside) -- so each polygon left out shares no point, and
// no area, with the partner. A holed polygon, a set or partner without a
// topology sidecar, or a partner past a box grid's limit counts as near
// (every row, at worst): the caller must treat "near" as "may meet". Work:
// a box grid over the partner's polygons and one query per hull, in
// parallel. Memory: 2 B per path of `set` and the grid (32 B per partner
// polygon), transient; 8 B per row answered.
std::vector<int64_t> polygon_rows_near(api::PolygonSet& set, api::PolygonSet& partner);

// The positions (hull order) in `whole` of the polygons of `subset`, a
// selection of `whole`'s polygons, in `subset`'s order; -1 for a polygon
// whose hull is not one of `whole`'s.
std::vector<int64_t> subset_rows(api::PolygonSet& whole,
                                 api::PolygonSet& subset);

// subset_rows as a selection: the rows ascending, each once, with `found`
// set; or nothing, with `found` cleared, when a polygon of `subset` is not
// one of `whole`'s (the caller answers another way). Work: subset_rows, then
// one sort of the answer.
std::vector<int64_t> selection_rows(api::PolygonSet& whole, api::PolygonSet& subset, bool& found);

// The rows (hull order) of `rows` that an edge of `partner` reaches within
// `reach` dbu, with every row the merge would join to them, ascending; every
// row once more than `most` (>= 0) are reached (exact_boolean's
// rows_within_reach, bridge/exact.hpp). Without `whole_clusters`, only the
// rows a partner edge reaches and those that can cross their sloped edges
// there, whose merge is the whole merge within the reach (up to the union's
// one-dbu scanbeam clamp). A sloped partner edge is grown by `sloped_reach`
// instead, when that is >= 0 (the square metric's wider region).
std::vector<int64_t> rows_in_reach(api::PolygonSet& rows, api::PolygonSet& partner,
                                   int64_t reach, int64_t most, bool whole_clusters = true,
                                   int64_t sloped_reach = -1);

// THE POLYGONS OF MERGED `set` THAT AN EDGE OF `partner` CAN REACH, as a set
// of their own: every polygon (a hull and the holes it owns) whose hull's
// closed box meets the box of a partner edge grown by `reach` dbu
// (`sloped_reach` for a sloped edge; -1 is `reach`), copied as it stands, in
// the set's order, its topology renumbered and its merged flags kept. No
// vertex moves and no edge is cut, so every edge of a kept polygon is the
// set's own, whole -- what a two-layer distance check reads near a partner
// (the pair's receiver edge and the edges shielding it all lie within reach
// of a partner edge, so their polygons' boxes meet a grown edge box).
// Null when it decides nothing and the caller reads the whole set: an empty
// set, one without a topology sidecar or carrying what the copy does not
// (output properties, source provenance), a partner of more edges than a box
// grid holds, or reached hulls of more than `most_vertices` (>= 0) vertices
// in all -- the pass stops asking once the sum passes it. Work: a box grid over the grown partner
// edges (40 B per edge), then per hull its box, formed on the fly, and one
// grid query, in parallel; memory 1 B per path, then 4 B per kept path and
// the kept polygons' copy. Throws std::invalid_argument for a negative reach.
std::unique_ptr<api::PolygonSet> polygons_near_partner_edges(api::PolygonSet& set, api::PolygonSet& partner,
                                                             int64_t reach, int64_t sloped_reach,
                                                             int64_t most_vertices);

// The rows (hull order) of `rows` whose polygon shares non-zero area with
// `partner`'s material -- with `negate`, those sharing none -- ascending,
// into `out` (polygons_sharing_area, bridge/piece_sort.hpp). A hull of
// fewer than three vertices is in neither answer, as in the geometry core's
// relation. Answers false, `out` untouched, when it decides nothing: either
// set not flagged merged (the relation merges an unmerged receiver first,
// which renumbers its rows), without a topology sidecar, or past a box
// grid's limit; the caller then asks the geometry core's relation.
bool rows_sharing_area(api::PolygonSet& rows, api::PolygonSet& partner, bool negate,
                       std::vector<int64_t>& out);

// THE SAME ROWS WITH THE DEVICE LANE'S CANDIDATES (`not_outside` / `outside` / `overlapping`,
// both sides merged): the polygon pairs sharing a POINT come from the nets' device join
// (filtering::device_polygon_pairs: every device pair re-derived on the host), and only the
// receiver polygons in some pair are decided -- by polygons_sharing_area's own test, B read
// whole (its `only_flagged` form) -- the rest sharing no area. Exact: sharing area is sharing a
// point, and that test answers "shares" only for a polygon holding a point of B (piece_sort.hpp),
// so `out` is rows_sharing_area's, byte for byte. False (`out` untouched; the caller then calls
// rows_sharing_area) where rows_sharing_area decides nothing, where a ring of either set has
// fewer than three vertices (no ring to the join, an edge to the area test), and wherever
// device_polygon_pairs declines (`lane_min_rings` 0, fewer rings than the join's minimum, holes
// the lane does not take, a coordinate past +-2^29, the admission, the budget). The admission
// compares the device path's host bytes with the area test's (area_test_host_bytes); in an
// automatic run a call whose int32 columns alone pass them is refused before anything is
// built (checks::lane::automatic_run). Work:
// O(vertices) for the columns, the device join, then the area test of the candidate polygons;
// memory: the join's (released before the test), then the test's, with the flags in its own
// 1 B a path.
bool rows_sharing_area_on_device(api::PolygonSet& rows, api::PolygonSet& partner, bool negate,
                                 int64_t lane_budget, int64_t lane_min_rings, int64_t lane_min_join_rings,
                                 int threads, std::vector<int64_t>& out);

// The host bytes polygons_sharing_area holds for `a` against `b` (piece_sort.hpp's account): 1 B
// a path of A and 8 B a hole of it; 4 B a path of B, 45 B a polygon of it (grouping, box grid,
// stamps, a cell, the rectilinear flag) and 40 B an edge of each polygon of B past
// kIndexedEdges edges. O(paths); 4 B a path of B while it counts.
int64_t area_test_host_bytes(const geometry::LayerPolygons& a, const geometry::LayerPolygons& b);

// The positions in `whole` of the edges of `subset`, an in-order selection
// of `whole`'s edges; -1 from the first edge the forward walk cannot find.
std::vector<int64_t> subset_edge_rows(api::EdgeSet& whole,
                                      api::EdgeSet& subset);

// The edges of a set as (x1, y1, x2, y2) int32 rows. With `reverse` each
// edge's endpoints are swapped: the geometry core walks outers
// counter-clockwise, the product and KLayout clockwise.
void edges_from_edge_set(api::EdgeSet& set, bool reverse,
                         std::vector<int32_t>& out);

// An EdgeSet over (x1, y1, x2, y2) int64 rows, endpoints swapped with
// `reverse`. Refuses coordinates beyond int32: the geometry core stores
// edges at 32 bits.
std::unique_ptr<api::EdgeSet> edge_set_from_rows(
    uint32_t layer_key, const int64_t* rows, size_t edge_count,
    bool reverse);

// The corners a window keeps, as (incoming, outgoing) edge sets with row
// i of each forming one corner -- PolygonSet::corners_as_edge_pairs with
// the full option set, which that method does not pass through.
std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
corner_edge_pairs(api::PolygonSet& set,
                  const operations::CornerOptions& options);

}  // namespace davinci::bridge
