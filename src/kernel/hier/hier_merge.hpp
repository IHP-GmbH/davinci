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

// THE HIERARCHICAL READ MERGE of one layer, first stage: merge per cell, then
// find -- per cell, never per placement -- which merged polygons touch a
// polygon of ANOTHER placed instance.
//
// 1. PER-CELL MERGE. Every cell's own stored rows are merged in the cell's
//    frame through the span merge (bridge::exact_merge_spans): one task per
//    cell, biggest first. A cell's merged polygons are disjoint, so nothing
//    of ONE instance needs merging again.
//
// 2. THE INTERACTION SEARCH. A pair of merged polygons from two different
//    instances that touch (closed: a shared edge or corner counts) or share
//    area has exactly one lowest cell P where their placement paths part:
//    there the two belong to different ITEMS -- an own polygon of P, or a
//    member of one of P's placements. So every reached cell is searched once,
//    in its own frame: own polygons against the members whose subtree boxes
//    they touch, members against members (each pair of placements once,
//    an array against itself by member offset). A box hit is REFINED inside
//    the common box W: the polygons of each side's subtree that reach W
//    (the index's descent), each pair whose placed boxes touch tested
//    exactly (an edge pair meeting, or one polygon holding a vertex of the
//    other). Both polygons of a touching pair are MARKED.
//
//    A mark is a property of the (cell, polygon), not of a path: a polygon
//    that touches in one placement leaves its cell in every placement (the
//    promotion rule; per-path variants would duplicate geometry). So two
//    members whose children and relative transform repeat are the SAME
//    constellation and their refinement marks the same polygons: it is
//    searched once (the constellation memo, keyed by both children and the
//    one's transform seen from the other). The descent into a child under a
//    window is cached too (the window memo, per (child, window)): a rail of
//    the parent crossing a row of identical cells meets each cell in the
//    same window of its own frame.
//
//    Every touching pair is also RECORDED with the placement path of each
//    side from the cell where it was found (a constellation's pairs once, in
//    its children's frames, and every member pair that repeats it as a hit).
//
// 3. CLUSTERS AT THE LOWEST COMMON LEVEL. A cell's ITEMS are its own merged
//    polygons and the images of its children's items that leave them. A
//    touching pair found at P joins the two P-level items that hold its
//    sides; every item on each side's path below P leaves its cell. An
//    item's image in a parent is made only where a touch reaches it; every
//    other image of a leaving item is a singleton of that parent, kept
//    implicit. Per cell, bottom-up, the items joined there form CLUSTERS:
//    a cluster of one item is that item's geometry (a reference, placed);
//    a larger one is unioned once, in the cell's frame, and every instance
//    of the cell reuses it. A cluster that holds a leaving item leaves the
//    cell (the promotion rule, per cell), the rest are ROOTS: final
//    polygons of the flat merge, in every placement of their cell.
//
//    A subtree lying wholly inside a polygon of another instance is not
//    listed: its cell's whole content becomes one item (its flat content
//    unioned once), in every placement.
//
// 4. THE FLAT VIEW. Every cell occurrence places its root clusters and the
//    implicit images of its children's leaving clusters: the flat merge's
//    answer, polygon for polygon, with only the clusters unioned -- except
//    where sloped edges of two placements cross between grid points: the
//    cluster's union rounds that crossing in the frame of the cell where
//    they meet, the flat merge in the top's, and under a mirror or a
//    quarter turn the two may lie 1 dbu apart (KLayout 0.30.9's deep and
//    flat merges differ there the same way).
//
// Orthogonal placements only (the index refuses others); every row in an
// identity frame of its cell.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "hier/index.hpp"

namespace davinci::api {
class PolygonSet;
}

namespace davinci::hier {

struct HierMergeStats {
    i64 stored_rows = 0;           // stored rows of the layer
    i64 merged_polygons = 0;       // per-cell merged polygons (hulls)
    i64 merged_holes = 0;          // their hole rings
    i64 carrying_cells = 0;        // cells holding rows
    i64 reached_cells = 0;         // cells the top reaches with layer content below
    i64 item_pairs = 0;            // item pairs whose boxes touch (own x member, member x member)
    i64 constellations = 0;        // member pairs refined (distinct constellations searched)
    i64 memo_hits = 0;             // member pairs skipped: their constellation was searched already
    i64 lattice_offsets = 0;       // array member offsets searched
    i64 dual_descents = 0;         // constellations of two large subtrees, refined by splitting the larger
    i64 ties = 0;                  // placement pairs skipped as exact copies
    i64 window_queries = 0;        // descents into a child under a window
    i64 window_hits = 0;           // of those, answered by the window memo
    i64 polygon_pairs = 0;         // polygon pairs whose placed boxes touch, tested exactly
    i64 touching_pairs = 0;        // of those, touching or overlapping
    i64 marked_polygons = 0;       // merged polygons that leave their cell
    i64 largest_descent = 0;       // the most polygons one descent under a window answered
    i64 memo_constellations = 0;   // constellations the memo held at the end
    i64 memo_windows = 0;          // descents the window memo held at the end
    i64 memo_window_refs = 0;      // polygon references those held
    i64 memo_bytes_held = 0;       // what both memos held at the end, entries and references (<= memo_bytes)
    i64 path_nodes = 0;            // distinct placement paths recorded
    i64 pair_records = 0;          // touching pairs recorded (a constellation's once)
    i64 hit_records = 0;           // member pairs recorded as repeating a constellation
    i64 lattice_records = 0;       // array offsets recorded (every member pair of the offset)
    i64 content_cells = 0;         // cells whose whole content is one item
    i64 image_items = 0;           // images of leaving items made where a touch reaches them
    i64 clusters_unioned = 0;      // clusters of two or more items (each unioned once)
    i64 union_rings = 0;           // rings those unions read
    i64 hier_shapes = 0;           // polygons the answer holds per cell (roots + implicit images)
    i64 top_shapes = 0;            // of those, in the top cells
    i64 placed_polygons = 0;       // per-cell merged polygons placed by every occurrence
    i64 top_pooled = 0;            // of those, inside a cluster unioned in a top cell
    double t_merge = 0;            // seconds: the per-cell merge
    double t_index = 0;            // seconds: the index over the merged polygons
    double t_search = 0;           // seconds: the interaction search
    double t_resolve = 0;          // seconds: items, clusters and their leaving
    double t_union = 0;            // seconds: the clusters' unions
};

// What the flat view builds.
enum class FlatViewMode {
    kClusters = 0,       // clusters at the lowest common level (the answer)
    kEveryResident = 1,  // nothing merged: a deliberately WRONG answer wherever two instances touch
    kTopPool = 2,        // every polygon that leaves its cell merged in one pool at the top
};

class HierMerge {
public:
    // Merge `rows` (cells resolved, every row in an identity frame of its
    // cell) per cell and search the interactions under the placements `h`
    // with `threads` OpenMP threads (0: the default). `layer_key` is the
    // span merge's key. The arrays the views point into are read during
    // construction only. `memo_bytes` bounds what the search's two memos
    // hold (they stop growing past it; the search then only repeats work).
    // Throws what the index and the span merge throw.
    HierMerge(const HierarchyView& h, const RowsView& rows, uint32_t layer_key, int threads,
              SharedPlacements placements = nullptr, i64 memo_bytes = i64{256} << 20);
    ~HierMerge();

    const HierMergeStats& stats() const { return stats_; }

    // The per-cell merged polygons: hull rings (clockwise) in `hx`, `hy`,
    // `hsizes`, one per polygon, with the polygon's cell in `hcell`; hole
    // rings (counter-clockwise) in `ox`, `oy`, `osizes`, with their polygon
    // in `oowner`, grouped by polygon. 8 B a coordinate.
    const std::vector<i64>& hull_x() const { return hx_; }
    const std::vector<i64>& hull_y() const { return hy_; }
    const std::vector<i64>& hull_sizes() const { return hsizes_; }
    const std::vector<i64>& hull_cell() const { return hcell_; }
    const std::vector<i64>& hole_x() const { return ox_; }
    const std::vector<i64>& hole_y() const { return oy_; }
    const std::vector<i64>& hole_sizes() const { return osizes_; }
    const std::vector<i64>& hole_owner() const { return oowner_; }
    // Per merged polygon, 1 when it touches a polygon of another instance
    // in some placement (it leaves its cell), else 0.
    std::vector<std::uint8_t> marks() const;

    // The flat view: the flat merge's polygons as a ring stream (hull
    // clockwise, then its holes counter-clockwise, polygon after polygon).
    // kClusters places every cell occurrence's roots and implicit images;
    // kTopPool places every unmarked polygon and merges the marked ones
    // once; kEveryResident places every polygon and merges nothing (the
    // instrument's own check that it can fail).
    void flat_view(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                   FlatViewMode mode = FlatViewMode::kClusters) const;

    // The kClusters view held as a MERGED flat-engine set, built straight
    // from the clusters (one path a ring, no ring stream between, no
    // union): what the route's read merge answers, polygon for polygon
    // (the sloped-crossing exception above aside).
    std::unique_ptr<api::PolygonSet> flat_region() const;

private:
    struct Resolved;                       // items, clusters and their geometry (hier_merge.cpp)
    struct Found;                          // the search's records

    HierMergeStats stats_;
    uint32_t layer_key_ = 0;
    int threads_ = 0;
    i64 memo_bytes_ = 0;
    std::vector<i64> hx_, hy_, hsizes_, hcell_;
    std::vector<i64> ox_, oy_, osizes_, oowner_;
    std::vector<i64> hvoff_, ovoff_;       // vertex offsets (n + 1)
    std::vector<i64> hole_off_;            // per polygon, its hole rings [hole_off_[p], hole_off_[p + 1])
    std::unique_ptr<std::atomic<std::uint8_t>[]> mark_;
    std::unique_ptr<std::atomic<std::uint8_t>[]> subtree_marked_;  // per cell: its whole subtree is marked
    std::vector<i64> flat_count_;          // per cell: placed polygons in its subtree (saturating)
    std::shared_ptr<Index> index_;         // over the hull rings (row = polygon)
    std::vector<i32> reached_;             // cells the search visits
    std::unique_ptr<Resolved> resolved_;

    void merge_cells(const RowsView& rows);
    void search(Found& found);
    void resolve(Found& found);
    void union_clusters(i32 cell);
    void content_of(i32 cell);
    void count_shapes();
    // Every ring of the kClusters view, placed: ring(xs, ys, v0, v1, t) for
    // ring [v0, v1) of `xs`, `ys` placed by `t`.
    void emit_clusters(const std::function<void(const std::vector<i64>&, const std::vector<i64>&, i64, i64,
                                                const Trans&)>& ring) const;
    void flat_view_top_pool(std::vector<i64>& x, std::vector<i64>& y, std::vector<i64>& sizes,
                            bool every_polygon_resident) const;
    friend class InteractionSearch;
};

}  // namespace davinci::hier
