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

// THE MERGE AUDIT of one hierarchical layer: is every stored row, in every
// placement, already one whole merged polygon?
//
// When it is, the merged layer IS the stored layer -- up to identical
// copies, which a merge folds into one -- and every per-polygon question
// (squares, bbox and area windows) is answered once per STORED row in its
// own cell, however many times the cell is placed. A cut layer is the case
// this is for: on an IHP test chip 18,927 stored via squares stand for
// 5,357,445 flat ones.
//
// WHAT IS PROVED. Every pair of row occurrences that touch (closed: a shared
// edge or corner counts) is found in the one cell where the two belong to
// different ITEMS -- an own row, or a placement of a child -- and judged:
//
//   - a TWIN: both rows are axis-parallel rectangles on the same box. The
//     merge keeps one; neither row changes.
//   - a CROSSING: anything else. Both rows go FLAT (row_dirty), in every
//     placement, with every row twin-connected to them; what stays is, in
//     every placement, one whole merged polygon that touches nothing but
//     identical copies of itself, and the flat rows' images touch only each
//     other. A seal ring's corners abutting its bars are the usual case:
//     one cell placed once, and the rest of the layer stays stored.
//
// A pair is searched only where the items' boxes touch, descending through
// the index into the subtrees (only what the window reaches). Two placement
// records of one parent that are identical (child, orientation, offset,
// lattice) are TIES: one is the other's exact copy, so the pair is skipped
// unsearched -- the stacked via cells of the test chip are ties, and
// searching them member by member is the whole flat work again. Members of
// one array meet only at the lattice offsets where their boxes touch, and
// every member pair at one offset is the same pair translated, so each
// offset is searched once. So are two records on ONE LATTICE (orientation,
// offset, steps, counts) placing different children: member i of one and
// member i + k of the other meet the same way for every i.
//
// A twin pair of two distinct rows is kept ONCE PER PAIR, not once per
// occurrence (8 B a distinct pair, per thread, during the search only):
// two arrays of different cells drawing one square would otherwise record
// it at every member.
//
// A row that is not an axis-parallel rectangle stays only when it is a
// SIMPLE polygon (at most 64 vertices, no self-touch: a self-crossing ring
// would merge into two) that does not fill its box, and then only alone: any
// touch involving it is a crossing. Any other row -- zero area included --
// goes flat.
//
// Orthogonal placements only (the index refuses others). Parallel over cells;
// an array too dense to search or too many twin pairs REFUSES the layer and
// stops every thread.
//
// THE INDEX CAN BE RELEASED and is rebuilt when a query next needs it. It
// holds every placement record of the layout (about 110 B a record: the
// record, its box, its grid entry), so an audit kept for a read's life kept
// a copy of the placement table per audited layer -- 1.2 GB a layer on a
// 6.3 x 5.6 mm digital chip, never returned while the read lived. The
// per-row answers (kinds, areas, flat marks, twin groups, boxes) and the
// per-cell ones (axis classes, multiplicity) need no index and stay.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "hier/index.hpp"

namespace davinci::hier {

struct MergeAuditStats {
    i64 rows = 0;               // stored rows of the layer
    i64 degenerate_rows = 0;    // rows of zero area (absent from the merged layer)
    i64 plain_rows = 0;         // simple polygons that are not rectangles (proved alone or not at all)
    i64 non_rect_rows = 0;      // rows of positive area neither rectangles nor plain (go flat)
    i64 reached_cells = 0;      // cells the tops reach
    i64 flat_rows = 0;          // sum of own rows x occurrences, saturating at 2^63 - 1
    i64 item_pairs = 0;         // item pairs whose boxes touch, searched
    i64 ties = 0;               // placement pairs skipped as exact copies
    i64 lattice_offsets = 0;    // array member offsets searched
    i64 twins = 0;              // touching row pairs that are one rectangle
    i64 crossings = 0;          // touching row pairs that are not
    i64 dirty_rows = 0;         // rows that go flat (crossed, not provable, or twins of such)
    i64 dirty_flat_rows = 0;    // their occurrences, saturating
    double t_index = 0;         // seconds: the index
    double t_audit = 0;         // seconds: the pair search
};

class MergeAudit {
public:
    // Index the layer's rows (`rows`, cells resolved, every row in an
    // identity frame of its cell) under the placements `h` and run the
    // audit with `threads` OpenMP threads (0 = the default). The arrays the
    // views point into must outlive the audit. Throws what the index throws.
    // `placements`: the table of `h`'s placements, shared with other
    // indexes over the same layout (null: the audit builds its own).
    MergeAudit(const HierarchyView& h, const RowsView& rows, int threads, SharedPlacements placements = nullptr);

    // Whether the search gave up (an array too dense to search, or too many
    // twin pairs to keep): then nothing below is proved.
    bool refused() const { return refused_; }
    // Whether every stored row is one whole merged polygon in every placement.
    bool isolated() const { return !refused_ && stats_.dirty_rows == 0; }
    // Per row, 1 when it must go flat: it is in a crossing, it is neither a
    // rectangle nor a simple polygon, or it is twin-connected to such a row.
    // Every other row is, in every placement, one whole merged polygon that
    // touches no flat row's image (only identical copies of itself).
    const std::vector<std::uint8_t>& row_dirty() const { return dirty_; }
    const MergeAuditStats& stats() const { return stats_; }

    // Per row, its box in its own cell's frame (x0, y0, x1, y1). ONE BUFFER
    // for the audit's life -- the index's own until the index is first
    // released, which hands that buffer over with its address unchanged --
    // so a view of its data stays valid; the vector object returned is
    // valid until the next release_index().
    const std::vector<Box>& row_boxes() const;
    // The allocation stays at the same address when release_index moves the vector.
    std::span<const Box> box_span() const;
    // What a row is: kRect an axis-parallel rectangle of positive area;
    // kPlain a simple polygon of positive area that is not one (it must
    // touch nothing); kZeroArea a row the merged layer does not hold;
    // kOther anything else (it ends the audit).
    static constexpr std::uint8_t kOther = 0, kRect = 1, kPlain = 2, kZeroArea = 3;
    const std::vector<std::uint8_t>& row_kinds() const { return kinds_; }
    // Per row, twice its area (exact; 0 for kOther and kZeroArea).
    const std::vector<i64>& row_area2() const { return area2_; }
    // Per cell, the axis classes its occurrences take: bit 0 (1) some
    // occurrence keeps the axes (an even quarter turn), bit 1 (2) some
    // occurrence swaps them (an odd one); 0 for a cell no top reaches.
    const std::vector<std::uint8_t>& axis_classes() const { return axes_; }
    // Per cell, how many times it occurs flat (saturating at 2^63 - 1).
    const std::vector<i64>& multiplicity() const { return mult_; }

    // The boxes, in the top's frame, of the row occurrences that touch one
    // of `queries` (top frame), for the rows `keep` marks (one byte per row;
    // null: every row). Stops after `cap` + 1 boxes (more than `cap` back:
    // the caller's budget is exceeded). Descends only into subtrees whose
    // boxes touch a query. Rebuilds a released index first (index()).
    std::vector<Box> placed_rows_touching(const std::vector<Box>& queries, const std::uint8_t* keep,
                                          i64 cap);

    // The index the audit searched (rows = its layer 0), for passes that
    // walk the same placements (hier/image_relation.hpp); rebuilt from the
    // views the audit was made from when it was released (the time of
    // stats().t_index again). The handle keeps it alive however the audit
    // releases it meanwhile. Any thread: one build at a time.
    std::shared_ptr<const Index> index();
    // Free the index when nothing but the audit holds it (true: freed).
    // The row boxes stay (row_boxes()). O(1) beyond the frees.
    bool release_index();
    // Whether the index is built now, and the bytes it holds (0: released).
    bool index_held() const;
    std::size_t index_bytes() const;
    // The box, in the top's frame, of every placed row (empty: none).
    Box image_box();
    // Per stored clean row, select corners once, then place only rows with
    // markers. Grid mode tests vertices against both grids before placing;
    // angle mode uses the flat route's selector and clockwise marker pairs.
    // Returns distinct sorted 8-coordinate pairs; never walks rings in Python.
    std::vector<i64> polygon_markers(const i64* rows, i64 count, bool grid,
                                     i64 gx, i64 gy, double lo, double hi, bool negate);
    // Merged vertex counts for clean rows, with straight-through vertices removed.
    std::vector<i64> polygon_vertex_counts(const i64* rows, i64 count);
    // Per row, its twin group: rows with one group id draw one rectangle
    // on one spot somewhere (twin-connected, transitively). A row that goes
    // flat must take its whole group along, or the group's clean rows would
    // draw that rectangle again beside the flat part. 4 B a row.
    const std::vector<i32>& twin_groups() const { return twin_group_; }

private:
    MergeAuditStats stats_;
    HierarchyView hier_;     // the views the index is (re)built from; the
    RowsView rows_;          // caller keeps their arrays for the audit's life
    SharedPlacements placements_;   // the shared placement table (null: each build makes its own)
    std::shared_ptr<Index> index_;  // null once released, until the next index()
    mutable std::mutex index_lock_;
    std::vector<Box> boxes_;        // the row boxes, once taken from the first index
    bool boxes_taken_ = false;
    std::vector<std::uint8_t> axes_;
    std::vector<i64> mult_;
    std::vector<std::uint8_t> kinds_;  // 1 B a row
    std::vector<i64> area2_;           // 8 B a row
    std::vector<std::uint8_t> dirty_;  // 1 B a row
    std::vector<std::pair<i32, i32>> twin_pairs_;  // during the audit only
    std::vector<i32> twin_group_;                  // 4 B a row
    bool refused_ = false;

    void classify_cells();
    void count_rows();
    void search(int threads);
    void spread_dirt();
};

}  // namespace davinci::hier
