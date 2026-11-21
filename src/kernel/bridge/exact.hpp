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

// EXACT, PARALLEL, SEAMLESS booleans for the C++ route.
//
// The geometry core's BooleanEngine tiles a layer above 2,048 items, runs
// Clipper2 per tile and stitches the seams; the covered area comes out
// right but a seam can leave vertices in the rings (measured on trident:
// off-grid psd vertices and a metal2 spike read as an acute corner, both
// absent from KLayout's answer and from the geometry core's own reader).
// Here the parallelism comes from INDEPENDENCE instead of from tiles: the
// paths of both operands are grouped into clusters whose bounding boxes
// touch (closed boxes, so a kissing pair stays together), no two clusters
// can interact, and each cluster is one exact Clipper2 call. No seam
// exists to stitch. Output order is the clusters' order of first
// appearance, so it does not depend on the thread count.

#pragma once

#include "bridge/cancellation.hpp"

#include <cstdint>
#include <utility>
#include <vector>

#include <clipper2/clipper.h>

#include "geometry/types.hpp"

namespace davinci::bridge {

// MergePositive is the Merge with the POSITIVE fill rule: the sizer's swept
// rings (bridge/sizer.hpp) are not a merged operand, and their union is the
// region of positive winding. MergePositiveEach is the same with every
// polygon (item) a task of its own, never clustered with another: a
// shrink's rings of one polygon must not cancel another polygon's cover.
enum class ExactOp : int32_t {
    Merge = 0, And = 1, Not = 2, Or = 3, Xor = 4, MergePositive = 5, MergePositiveEach = 6
};

// The merged answer of `op` over `a` (and `b`, unused for Merge), with the
// topology sidecar (parent/owner per path) and merge_normalized set. The
// operands of a boolean are MERGED sets with their topology, so a polygon
// (outer + holes) is the unit of work; a set without topology counts each
// path as a polygon, which is what a Merge of raw rows needs.
geometry::LayerPolygons exact_boolean(const geometry::LayerPolygons& a,
                                      const geometry::LayerPolygons* b,
                                      ExactOp op, uint32_t layer_key, Cancellation cancel = {});

// The same, and for a boolean its MERGED VIEW: KLayout keeps the pieces of
// a boolean's answer that touch at a point apart (the rows returned), but a
// merged-semantics reader merges them first. Where stitching those pieces
// changes anything, `*merged_view` receives the stitched answer and
// `*view_differs` is set; otherwise the rows are their own merged view and
// both are left alone (`*view_differs` false).
//
// ROWS ANSWERED ALREADY (`answered`, for MergePositive / MergePositiveEach
// only; ignored otherwise): per path of `a`, nonzero for a hull without
// holes that is its own answer and touches no other polygon of `a`, not even
// at a point (the sizer's boxes, bridge/sizer.hpp). Such a row is never
// clustered or unioned: it is copied into the answer as it stands, at its
// own place in `a`'s order, and is its own merged view. 1 B per path, the
// caller's.
geometry::LayerPolygons exact_boolean_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs = nullptr,
                                            const std::vector<uint8_t>* answered = nullptr, Cancellation cancel = {});

// THE MERGE'S CLUSTERS, handed back with its answer (exact_merge_with_clusters).
// Cluster c lists the source rows it was built from -- polygon rows of the
// operand, in its hull order; ascending -- in rows[start[c] .. start[c + 1]),
// and wrote outputs[c] polygons of the answer, consecutive and in cluster
// order (the answer's order is the clusters' order of first appearance).
// A rectangle the merge took out before clustering because another row holds
// it (rectangles_inside_other_rows) is listed with the cluster of the row
// that holds it. degenerate[c] is set when a row of the cluster bounds no
// area (fewer than three vertices, or a signed area of zero).
struct MergeClusters {
    std::vector<int32_t> start{0};
    std::vector<int32_t> rows;
    std::vector<int32_t> outputs;
    std::vector<uint8_t> degenerate;
};

// The Merge of `a` (exact_boolean with ExactOp::Merge: the same answer, path
// for path) and its clusters. Throws std::length_error when `a` has more
// paths than an int32 numbers. Memory: 4 B per row and 9 B per cluster kept,
// and transient 4 B per path (a hull's row, with holes; a held row's holder)
// and 4 B per cluster.
geometry::LayerPolygons exact_merge_with_clusters(const geometry::LayerPolygons& a, uint32_t layer_key,
                                                  MergeClusters& clusters, Cancellation cancel = {});

// THE LONE RECTANGLES OF A MERGE PASS THROUGH: a polygon of one path that is
// a positive axis-aligned rectangle, whose closed box meets no other path's
// closed box, is copied into the answer at its own place without becoming an
// item, a cluster, a task or a part (the same answer, path for path).
// How many merges passed rows through and how many rows, since the process
// began; for tests.
std::pair<uint64_t, uint64_t> merge_passthrough_counts();
// Whether lone rectangles pass through (the default) or take the full path;
// returns the setting it replaces. For tests only: call it while no merge
// runs.
bool set_merge_passthrough(bool enabled);

// Boolean original contours without a separate operand merge. Each connected
// group is swept together, retaining the crossings' original pixel history.
geometry::LayerPolygons exact_boolean_original_split(const geometry::LayerPolygons& a,
                                            const geometry::LayerPolygons* b,
                                            ExactOp op, uint32_t layer_key,
                                            geometry::LayerPolygons* merged_view,
                                            bool* view_differs = nullptr, Cancellation cancel = {});

// Whether any path of `set` has an edge that is neither horizontal nor
// vertical -- the only kind of edge whose crossings round, and so the only
// case where sweeping original contours can answer differently from
// sweeping merged operands. O(vertices), no allocation.
bool exact_has_sloped_edge(const geometry::LayerPolygons& set);

// THE POLYGONS A BOOLEAN OF ORIGINAL CONTOURS SWEEPS AS DRAWN, and those it
// reads merged. The rows of both operands and the polygons of their merged
// forms are grouped together by touching boxes, so a group holds rows and
// the merged polygons covering exactly the rows' union, and no group's
// geometry touches another's. A group with a sloped edge among its rows
// keeps its rows (`a_rows`, `b_rows`: polygon positions in the row sets);
// every other group is answered from its merged polygons (`a_merged`,
// `b_merged`: positions in the merged sets), as merged operands are.
// Ascending positions. O(items log items) for the grouping, one pass over
// the rows' vertices; 4 B per item plus the boxes, transient.
struct ContourGroups {
    std::vector<int64_t> a_rows, b_rows, a_merged, b_merged;
};
ContourGroups exact_contour_groups(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                   const geometry::LayerPolygons& a_merged, const geometry::LayerPolygons& b_merged,
                                   Cancellation cancel = {});

// THE ORDER OF A CONTOUR BOOLEAN'S ANSWER: the positions of `answer`'s
// polygons, stably sorted by the group each lies in, the groups in the
// order the merged operands' boolean answers its clusters -- by the first
// merged polygon in each (merged A in order, then merged B). An answer
// polygon lies in its group's geometry, so the box grouping of exact_
// contour_groups, run with the answer's polygons as items too, finds it.
// O(items log items); 8 B per item, transient.
std::vector<int64_t> exact_contour_order(const geometry::LayerPolygons& a_rows, const geometry::LayerPolygons& b_rows,
                                         const geometry::LayerPolygons& a_merged,
                                         const geometry::LayerPolygons& b_merged,
                                         const geometry::LayerPolygons& answer, Cancellation cancel = {});

// THE ROWS A PARTNER CAN REACH, and the rows the merge would join to them.
//
// A two-layer distance check pairs an edge of the merged receiver with an
// edge of the partner only where the two come within the rule value, and
// every point of such a receiver edge lies in the box of a partner edge grown
// by that value -- under the euclidean and projection metrics. The square
// metric's region around a SLOPED edge is the edge stretched by the value
// along itself and across it, a rotated rectangle whose corners lie up to
// value * sqrt(2) from the edge's box along an axis; the caller grows sloped
// edges by `sloped_reach` for it (an axis-parallel edge's square region is
// its box grown by the value). So a receiver polygon none of whose rows'
// boxes meets a grown partner edge box answers no pair and shields none, and
// its merge can be skipped. Returned: the rows (hull order) of `rows` that
// the merge puts in one cluster of touching boxes with a row whose box meets
// the box of a partner edge grown by `reach` (dbu, >= 0) -- by
// `sloped_reach` for a sloped edge, `reach` when that is negative --
// ascending. Taking whole
// clusters makes the merge of the returned rows, polygon for polygon and in
// the same order, the polygons the merge of all rows makes of them -- the
// same edges, so every option of the check (whole edges, projection windows,
// shielding) sees what it saw. Work: one box per row and the clustering the
// merge itself runs, plus a box index of the partner's edges; memory 32 B
// per row (box) + 4 B (cluster) + 2 B (flags) transient, 40 B per partner
// edge. A partner of more edges than a box grid holds (box_grid.hpp,
// 67,108,863) reaches every row: nothing is decided, and the caller merges
// the whole receiver. Throws std::invalid_argument for a negative reach.
//
// THE CALLER'S BOUND: with `most` >= 0, once more than `most` rows meet a
// grown edge box the answer is settled -- the clusters only add rows -- so
// the pass stops asking and answers every row, as for the grid limit, with
// no clustering at all. A caller that merges the whole receiver above some
// share of its rows learns that for the price of the box test alone.
//
// WITHOUT THE CLUSTERS (`whole_clusters` false) no clustering is run: the
// rows returned are those whose own box meets a grown partner edge box (the
// seeds) and those whose box meets the box of a sloped seed edge that enters
// the reach zone W (the union of the grown edge boxes). Their merge is then
// NOT the whole merge's polygons, but inside W it covers exactly what the
// whole merge covers -- a point of W that any row covers lies in that row's
// box, so that row's box meets W and the row is a seed -- and its edges in W
// lie where the whole merge's lie: a merge rounds every crossing to the grid,
// and a crossing rounded even outside W moves a sloped edge's part inside W,
// so every row that can cross such an edge is merged with it (an
// axis-parallel edge keeps its line whatever crosses it). The two merges
// differ by edges, or parts of edges, outside W -- farther than the reach
// from every partner edge -- and, by at most a dbu, where the union clamps a
// crossing into its scanbeam: the beams come from the y of every vertex in
// one union call, so rows far away can move a crossing on a seed's sloped
// edge by a dbu in the whole merge. Measured on random scenes of a sloped
// bar, a crossing row and a comb of far vertices: 224 placements where the
// pairs of the two merges differ by a dbu, and on the 12 run as layouts
// against KLayout 0.30.9 the partial merge's pairs were KLayout's every
// time. That is the answer for a check that reads receiver edges only near
// partner edges (pairs and their shields), provided W holds the check's
// region (the square metric's `sloped_reach`); whole_edges and projection
// windows read an edge's full length and need the
// clusters. Taken where clusters chain most of a layer together -- 3.4 M of
// 4.8 M rows of an IHP design's `activ.join(gatpoly).join(cont)...` through
// its implant boxes, against 31,736 placed filler rectangles -- and the
// whole merge was one single-threaded union of millions of rings. Work: the
// box test, one pass over the paths, and one box query per sloped seed edge
// and per row; memory 32 B per row (box) + 1 B (flag) + 4 B per path, and 32
// B per sloped seed edge in W, transient.
std::vector<int64_t> rows_within_reach(const geometry::LayerPolygons& rows,
                                       const geometry::LayerPolygons& partner, int64_t reach,
                                       int64_t most = -1, bool whole_clusters = true,
                                       int64_t sloped_reach = -1);

// A ragged ring stream in the product's convention, READ WHERE IT LIES: ring
// r is `sizes[r]` vertices of x / y, rings back to back, `vertex_count`
// vertices in all. `clockwise` says every ring is already clockwise (the
// placement tree's projection settles each one as it writes it); otherwise
// each ring's way round is decided here, as polygon_set_from_rings does.
template <typename Coord>
struct RingSpans {
    const Coord* x = nullptr;
    const Coord* y = nullptr;
    const int64_t* sizes = nullptr;
    size_t ring_count = 0;
    uint64_t vertex_count = 0;
    bool clockwise = false;
};

// The exact merge of a ring stream, path for path the answer exact_boolean
// gives (op Merge) over the Paths64 polygon_set_from_rings would build from
// the same stream -- without building them: boxes and clusters come from
// the stream itself, a lone rectangle goes straight into the answer, and a
// Path64 exists only inside a cluster's union or in the answer. Throws
// std::invalid_argument when the sizes do not tile the columns and
// std::overflow_error past +-2^60 or 2^31 rings.
geometry::LayerPolygons exact_merge_spans(const RingSpans<int32_t>& rings, uint32_t layer_key);
geometry::LayerPolygons exact_merge_spans(const RingSpans<int64_t>& rings, uint32_t layer_key);

// A MERGED answer held from its rings, without a union: the rings are the
// hulls and holes of polygons that are already disjoint and apart (a
// merge's answer, placed -- the hierarchical read merge's flat view), hulls
// clockwise and holes counter-clockwise (`rings.clockwise` must be set).
// Each ring becomes one path; the holes' owners and the islands' parents
// are found by containment, as a merge's own answer is assembled. Flagged
// merged. Throws as exact_merge_spans does for a malformed stream, and
// std::invalid_argument for a stream not marked clockwise. O(rings +
// vertices) plus one containment scan per contained ring.
geometry::LayerPolygons exact_polygons_from_merged_rings(const RingSpans<int64_t>& rings, uint32_t layer_key);
// The same over paths already in the engine's winding (hulls
// counter-clockwise, holes clockwise), taken over.
geometry::LayerPolygons exact_polygons_from_merged_paths(Clipper2Lib::Paths64&& paths, uint32_t layer_key);
// The same when each path's polygon is known: `hull_of[k]` is -1 for a
// hull and the index of its hull for a hole. Only the islands (a hull
// inside another polygon's hole) are searched for, among the holes' boxes:
// O(paths + holes log holes + candidate tests), against a containment
// search over every path. Falls back to that search when a candidate
// island has no vertex off the hole's boundary.
geometry::LayerPolygons exact_polygons_from_merged_polygons(Clipper2Lib::Paths64&& paths,
                                                            std::vector<int32_t>&& hull_of, uint32_t layer_key);

// A ring stream split by a small partner's reach: the rings whose box meets
// the box of one of `partner`'s polygons are merged into `reached` (what
// exact_merge_spans gives over those rings alone); every other ring goes to
// `far_rows` as it stands, positive, one polygon per ring, in stream order
// -- or nowhere when `far_rows` is null (an `A & B`, to which a far ring adds
// nothing: building them would hold a path per far ring only to drop it).
// A far ring shares no point with the partner, so `A - B` is the far rows
// plus `reached - B`, and `A & B` is `reached & B`, as point sets. Returns
// false, leaving the outputs untouched, when more than `most_reached` rings
// are reached (or the partner is too large to index). Throws as
// exact_merge_spans does for a malformed stream.
// With `by_outline`, a ring whose box meets a partner box but no partner
// edge is placed by the partner's outline: apart from the partner it goes to
// `far_rows`, wholly inside it to `within_rows` (as it stands, positive, one
// polygon per ring; dropped when `within_rows` is null); only the rings
// across the outline are reached. `A - B` is then the far rows plus
// `reached - B`, and `A & B` the within rows plus `reached & B`.
bool exact_split_spans_by_reach(const RingSpans<int32_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline = false, geometry::LayerPolygons* within_rows = nullptr);
bool exact_split_spans_by_reach(const RingSpans<int64_t>& rings, const geometry::LayerPolygons& partner,
                                uint64_t most_reached, uint32_t layer_key,
                                geometry::LayerPolygons* far_rows, geometry::LayerPolygons& reached,
                                bool by_outline = false, geometry::LayerPolygons* within_rows = nullptr);

// The ring count from which exact_merge_spans coalesces a cluster of
// rectangles before its union (256 unless changed; at least 2); returns the
// count it replaces. For tests only: call it while no merge runs.
uint32_t set_coalesced_cluster_rings(uint32_t rings);

// The ring count from which exact_merge_spans merges one cluster in strips
// with exact seams rather than in bands (32,768 unless changed); returns
// the count it replaces. For tests only: call it while no merge runs.
uint32_t set_strip_merge_rings(uint32_t rings);

// How many clusters exact_merge_spans has cut in strips since the process
// began (a cluster whose sloped edges leave fewer than four seams is merged
// in bands instead and not counted). For tests only.
uint64_t strip_merges_cut_count();

// How many clusters cut in strips exact_merge_spans could not glue along
// the seams since the process began, each merged in bands instead (the
// safety net). The Python entry points read it around each merge and warn
// when it rose; a test reads it too.
uint64_t strip_merge_fallbacks_count();

// The rings of those clusters, summed since the process began: the size
// the warning names.
uint64_t strip_merge_fallback_rings_count();

// With `refuse` true, the strips' glue refuses every cluster, so that the
// safety net answers; returns the setting it replaces. For tests only:
// call it while no merge runs.
bool set_strip_seam_fault(bool refuse);

// The ring count from which exact_merge_spans merges one cluster in bands
// (131,072 unless changed; at least 2) and the rings per band (16,384; at
// least 1); returns the pair it replaces. For tests only: call it while no
// merge runs.
std::pair<uint32_t, uint32_t> set_band_merge_rings(uint32_t cluster_rings, uint32_t rings_per_band);

// The input vertices exact_merge_spans' large unions (clusters of 1,024
// rings or more, and the last passes of banded clusters) may hold at once
// (4,194,304 unless changed; at least 1; one union larger than it still runs,
// alone); returns the budget it replaces. For tests only: call it while no
// merge runs.
uint64_t set_large_union_vertex_budget(uint64_t vertices);

// How many threads of exact_merge_spans' cluster loop take its large unions
// (the whole team unless changed; UINT32_MAX denotes no thread limit;
// at least 1; the first threads of the team, others merging small clusters); returns the count it replaces. For tests
// only: call it while no merge runs.
uint32_t set_large_union_threads(uint32_t threads);

// The listed vertices exact_boolean_split's heavy tasks (those listing more
// than budget / (2 x threads) vertices) may hold at once (16,777,216 unless
// changed; at least 1; one task larger than it still runs, alone); returns
// the budget it replaces. It bounds the tasks' memory, never the answer. For
// tests only: call it while no boolean runs.
uint64_t set_heavy_task_vertex_budget(uint64_t vertices);

// How many threads of exact_boolean_split's task loop take its heavy tasks
// (4 unless changed; at least 1; the first threads of the team, the others
// running the light tasks only); returns the count it replaces. For tests
// only: call it while no boolean runs.
uint32_t set_heavy_task_threads(uint32_t threads);

// How many clusters exact_merge_spans has merged in two bands or more since
// the process began, and how many band cuts it moved forward to keep a
// polygon's hull and holes in one band. For tests only.
std::pair<uint64_t, uint64_t> band_merge_counts();

// How many top-level rings of negative area the exact union's tree held
// since the process began, as (placed as holes of the material covering
// them, dropped as loops the rounding turned inside out). For tests only.
std::pair<uint64_t, uint64_t> stray_hole_counts();

// Whether those rings are offered for placement (the default) or all
// dropped; returns the setting it replaces. For tests only: call it while
// no merge runs.
bool set_stray_hole_placement(bool offered);

// Whether a big `and` / `not` task reads Clipper2's flat answer when that
// answer has no hole (the default) or always its tree; returns the setting
// it replaces. For tests only: call it while no boolean runs.
bool set_flat_boolean_answers(bool enabled);

// How many `and` / `not` tasks took the flat answer, and how many had a
// hole and were computed again as a tree, since the process began. For
// tests only.
std::pair<uint64_t, uint64_t> flat_boolean_answer_counts();

// The exact tasks' work since the process began: (tasks that reached a
// Clipper2 pass other than a plain merge's, vertices their passes were
// given). For tests only: a scaling test counts work rather than timing it.
std::pair<uint64_t, uint64_t> boolean_task_counts();

// Ring clustering on a thread team since the process began: (calls, team
// regions they opened) -- one region a call. For tests only.
std::pair<uint64_t, uint64_t> cluster_team_counts();

// How many box pairs the clustering of boxes tested inside its grid's cells
// since the process began (one per pair of boxes stamped into one cell). For
// tests: the grid's cells are about square on the layout, so boxes in one
// long row are tested against their neighbours only.
uint64_t cluster_cell_pair_tests_count();

// Whether the closed ring of `count` points (x[k], y[k]) crosses itself:
// whether its winding number can leave {0, s} for one sign s. When false,
// the ring winds 0 or s around every point off it (a ring that only
// touches itself -- a keyhole's cut line, a spike -- is false); when true,
// the span merge replaces it by its own union before any union reads it
// alongside another ring. The merge's own test, exposed so tests can hold
// it to that guarantee. Coordinates within +-2^60.
bool exact_ring_crosses_itself(const int64_t* x, const int64_t* y, size_t count);

// Replace only rings whose winding can leave {0,s} by their own NonZero
// support, exported as clockwise keyholes. Each output row names its source
// ring; pieces of one source have disjoint interiors, so it contributes at
// most one to an overlap count. Ordinary input returns false and no columns.
// The checked columns are supplied by the binding, as for exact_join_at_points.
bool exact_source_coverage(const int64_t* x, const int64_t* y, const int64_t* sizes,
                           size_t rings, std::vector<int64_t>& out_x,
                           std::vector<int64_t>& out_y, std::vector<int64_t>& out_sizes,
                           std::vector<int64_t>& source);

// Merged rings joined where they touch, as every merge joins its union's
// answer: with `stitch`, rings touching at a point stitched first (an answer
// of several outers); then each edge split where a vertex lies strictly
// inside it, and the boundary walked so that material touching at a point is
// one polygon and an empty region it encloses a hole of its own (an answer
// of one outer takes only these). In: `rings` rings, ring r the next
// sizes[r] points of x, y, wound with the material on their left (outers
// counter-clockwise, holes clockwise), coordinates within +-2^60. Out: the
// joined rings, wound the same way, appended to out_x / out_y / out_sizes.
// For tests only: a merge reaches this with whatever its union answered, and
// the union rarely draws some of the forms it must handle (two rings
// overlapping along a line).
void exact_join_at_points(const int64_t* x, const int64_t* y, const int64_t* sizes, size_t rings, bool stitch,
                          std::vector<int64_t>& out_x, std::vector<int64_t>& out_y,
                          std::vector<int64_t>& out_sizes);

// A Clipper2 answer mended where it traces a stretch of a row out and back.
// `paths` is a union's or an intersection's answer, material on the left of
// every edge (outers counter-clockwise, holes clockwise). Where two of its
// horizontal edges overlap over a positive length -- a keyhole cut Clipper2
// 2.0.1's pairing of horizontal runs left unsplit -- the runs on that row are
// summed along x, the stretches they cancel dropped, and the boundary walked
// again (material touching at a point joined), collinear joints dropped; and
// the same for two vertical edges overlapping on one column. Returns true
// when `paths` was replaced (rebuild any topology from the paths); false,
// `paths` untouched, when no row or column is traced twice. Work: the sorts
// of the horizontal and of the vertical edges (32 B each, transient); a
// repair walks all the edges. The merge applies it to every cluster's union
// itself.
bool mend_rows_traced_twice(Clipper2Lib::Paths64& paths);

}  // namespace davinci::bridge
