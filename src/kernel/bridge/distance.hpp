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

// THE DISTANCE CHECKS ON THE C++ ROUTE: a merged region's edges handed to the
// distance kernels (checks/distance_checks.hpp) without leaving memory, and the
// kernels' marker pairs handed back as eight coordinate columns at the run's
// width, ready to be viewed -- not copied -- as the product's EdgePairArray.
//
// Memory per element (budgeted for 5 / 2 nm designs):
//   kernel edges   16 B per edge (int32 rows) + 4 B polygon id, or 32 + 4 B when a
//                  coordinate lies past int32 -- the smallest width that holds the
//                  region, decided once per region from its bounding box;
//   marker pairs   32 B per pair at an int32 run (eight int32 columns), 64 B at an
//                  int64 run. The kernel's own result (two int64 (rows, 4) arrays,
//                  64 B per pair) lives only until the columns are written.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "checks/distance_checks.hpp"

namespace davinci::api {
class EdgeSet;
class PolygonSet;
}

namespace davinci::bridge {

// The edges of one merged region in the form the distance kernels read: (n, 4)
// rows [x1 y1 x2 y2], the polygon interior to the LEFT of each edge (the geometry
// core's outers run counter-clockwise, its holes clockwise), and the polygon row
// (hull order, as Region::count counts) of every edge.
struct KernelEdges {
    std::vector<std::int32_t> narrow_rows;  // used when every coordinate fits int32
    std::vector<std::int64_t> wide_rows;    // used otherwise
    std::vector<std::int32_t> polygon_ids;
    std::int64_t count = 0;
    bool wide = false;

    // The span the kernels take over these rows (valid while this object lives).
    checks::EdgeSpan span() const;
};

// Collects the edges of `region` into `out`, polygon by polygon (a hull's edges,
// then its holes'), dropping zero-length edges. Precondition: the region is merged
// (the route's handles are). Parallel over polygons: one pass counts each polygon's
// edges, a prefix sum places them, a second pass writes them -- O(vertices), no
// temporary file, no copy beyond the rows themselves.
// Poll during collection; partial columns are discarded on cancellation.
void collect_kernel_edges(api::PolygonSet& region, KernelEdges& out, Cancellation cancel = {});

// The merged edge-collection reading used by ordinary checks and expressions.
// Every surviving edge is an independent body; point edges follow the bridge's
// existing distance-check policy. The collection's stored direction is retained.
void collect_kernel_edges(api::EdgeSet& edges, KernelEdges& out);

// Marker pairs as eight columns: first edge x1 y1 x2 y2, then second edge x1 y1
// x2 y2, column-major (`rows` values per column), int32 or int64 (`is_wide`).
//
// ONE malloc'ed block, so its ownership can be handed to Python as it is: the
// binding wraps the pointer `release()` returns in an array that frees it with
// free(), and the product's columns are views of it -- the only copy between the
// kernel and the EdgePairArray is the narrowing write of the columns themselves.
class PairColumns {
public:
    PairColumns() = default;
    PairColumns(const PairColumns&) = delete;
    PairColumns& operator=(const PairColumns&) = delete;
    // Frees the block unless release() handed it on.
    ~PairColumns();

    // Allocates `rows` x 8 values of the chosen width; throws std::bad_alloc.
    void allocate(std::int64_t rows, bool wide);
    // The block, owned by the caller from now on (null when there are no rows).
    void* release();

    void* data() const { return block_; }
    std::int64_t rows() const { return rows_; }
    bool is_wide() const { return wide_; }

private:
    void* block_ = nullptr;
    std::int64_t rows_ = 0;
    bool wide_ = false;
};

// A positive distance check ("<" or "<=") of `subject` against `intruder` (null for
// the single-layer checks: width, notch, space, isolated), with the kernel options
// `options` (relation, pool, metric, limits, shielding ...). The answer is the
// kernels' marker pairs, interior to the RIGHT of each edge (the product's and the
// reference's clockwise reading), written into `out` at int64 when `wide_output`,
// else int32 (the caller guarantees the run's coordinates fit).
//
// Under a net constraint (options.net_match Same / Different) `subject_nets` and
// `intruder_nets` hold the net of every polygon row (hull order) of their region --
// `intruder_nets` is unused by a single-layer check -- and each subject polygon meets
// only the polygons the constraint admits (checks::NetMatch). Null otherwise.
void region_distance_pairs(api::PolygonSet& subject, api::PolygonSet* intruder,
                           checks::CompareOp op, const checks::CheckOptions& options,
                           bool wide_output, PairColumns& out,
                           const std::vector<std::int64_t>* subject_nets = nullptr,
                           const std::vector<std::int64_t>* intruder_nets = nullptr);

// Copy the subject polygon's net to every marker when `marker_nets` is non-null.
// Symmetric self-pairs between different nets appear once per net, with identical
// geometry. The ordinary overload retains the bridge's existing binary interface.
void region_distance_pairs(api::PolygonSet& subject, api::PolygonSet* intruder,
                           checks::CompareOp op, const checks::CheckOptions& options,
                           bool wide_output, PairColumns& out,
                           const std::vector<std::int64_t>* subject_nets,
                           const std::vector<std::int64_t>* intruder_nets,
                           std::vector<std::int64_t>* marker_nets);

// The label of every polygon row (hull order) of a MERGED `region` made from the ring
// stream `x`, `y`, `sizes` (`ring_count` rings in the product's convention, clockwise
// outers with keyholed holes), read from the rings that drew it: a polygon takes the
// label `ring_labels[r]` of a source ring r whose closed area holds one of the
// polygon's outer vertices. Every vertex of a merged polygon lies on the boundary of
// a ring it was merged from, so one exists unless the merge rounded every vertex.
//
// WHY ONE PROBE IS ENOUGH: rings that share a point are one net (the connectivity
// joins a layer's touching shapes), and a merge joins only rings that share points, so
// all rings of one merged polygon carry one label, and a ring of another label cannot
// hold a point of the polygon's boundary without touching it.
//
// Cost: a box index over the rings (32 B per ring plus its cells), then per polygon
// one point query per vertex tried -- usually the first -- and an exact closed
// point-in-ring test per candidate ring; parallel over polygons. Throws
// std::range_error when a polygon's every vertex misses every ring,
// std::invalid_argument for sizes that do not tile the stream, and
// std::overflow_error for more rings than one box index holds (box_grid_limit).
std::vector<std::int64_t> polygon_labels_from_rings(api::PolygonSet& region, const std::int64_t* x,
                                                   const std::int64_t* y, const std::int64_t* sizes,
                                                   std::size_t ring_count, std::uint64_t vertex_count,
                                                   const std::int64_t* ring_labels);

// The single-layer positive check of an EDGE receiver: every edge of `edges` is a
// body of its own (the pool "self", so every pair of edges closer than d is asked once),
// as the reference checks an edge collection -- no polygon ties two edges together, and
// `options` must not ask for shielding, which needs polygons. The edges are read as the
// geometry core stores them (interior to the LEFT, the kernels' reading); the answer is
// written into `out` as region_distance_pairs writes it. The edges are read as MERGED
// edges first -- each line's signed cover: collinear edges of the same direction that
// touch or overlap become one (so an edge cut into pieces at a region vertex pairs as
// one edge, and a duplicate adds nothing), an edge and its reverse cancel where they
// overlap, and zero-length edges are dropped -- the reference drops one only where a
// merged stretch holds it, and keeps a lone one (a known difference; no edge this engine
// makes has zero length). 25 B per edge while merging, plus the groups that merge.
// Memory while the kernels run:
// 20 B per edge (its int32 row and body id), then 32 B (int32) or 64 B per marker.
void edge_set_distance_pairs(api::EdgeSet& edges, checks::CompareOp op,
                             const checks::CheckOptions& options, bool wide_output,
                             PairColumns& out);

// The two-layer positive check (separation, overlap, enclosing, enclosed) of an EDGE
// receiver `subject` against an EDGE partner `partner`: every subject edge against every
// partner edge closer than d, nothing shielding (an edge collection has no polygons, and
// the reference shields nothing here). BOTH collections are read as merged edges, as
// edge_set_distance_pairs reads its one, and as the reference reads both sides of this
// check. `options` must ask for the pool "two_layer" without shielding, properties or
// source ids (std::invalid_argument otherwise). The answer -- the subject's edge first --
// is written into `out` as region_distance_pairs writes it.
// Since nothing shields and the two sides are distinct, no pair depends on how a side's
// edges are grouped into kernel bodies: nearby edges share one (at most 32, their box a
// bounded multiple of the largest member's), so the kernels gather one partner pool per
// neighbourhood instead of per edge. Memory while the kernels run, per edge of either
// side: 16 B (int32 row) + 4 B (body id) + the kernels' 32 B (int64 row), plus 48 B per
// body (box, offset, group id) -- about 64 B per edge on the edges of rectangles, against
// 100 B with a body per edge; then 32 B (int32) or 64 B per marker. Merging the edges
// first takes 25 B per edge of the side being merged.
void edge_sets_two_layer_pairs(api::EdgeSet& subject, api::EdgeSet& partner, checks::CompareOp op,
                               const checks::CheckOptions& options, bool wide_output,
                               PairColumns& out);

}  // namespace davinci::bridge
