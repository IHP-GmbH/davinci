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

// THE HALO MAP of one hierarchical layer: which STORED rows come within a
// distance of each other somewhere in the flat projection -- found without
// flattening, cell by cell.
//
// THE FLAT PROJECTION is the contract: a pair {p, q}, p != q, is in the map
// when some image of p and some image of q have boxes within `halo` of each
// other (closed: each axis gap at most `halo`), and the LATTICE table holds,
// for every two PLACEMENT items of one parent cell (sibling placements --
// identical ones too --, or members of one array, on one site too) that bring
// two rows within `halo`, the rows and that parent (p == q included: a row
// meeting its own sibling image). A resolve groups on the pairs and raises a
// group's frame to every lattice cell it meets. Release 1.2.0's Python walk
// (`polygon_interactions` with `sibling_pairs`) answered a subset: it missed
// some real pairs and lattice rows, so the tests hold this map to a brute
// force over the flat images, not to that walk.
//
// HOW: the search of the merge audit (hier/merge_audit.hpp) with every query
// grown by the halo. Each pair of row occurrences is met in the one cell where
// the two belong to different ITEMS -- own rows, or placements of children --
// descending through the index into the subtrees only where grown boxes reach.
// Members of one array meet at the lattice offsets their grown boxes allow,
// each offset searched once; two records on one lattice likewise -- two
// identical records (a tie) at offset zero, every row against its twin. Own rows meet in EVERY cell (each
// cell's rows are paired); everything across items only in the
// cells the top reaches.
//
// Orthogonal placements only (the index refuses others). Parallel over cells.
// An array too dense to search refuses the layer (the binding answers None
// and the command refuses the call). Memory: the index (hier/index.hpp), then 8 B a distinct pair and
// 12 B a distinct lattice row, about twice that during the search.

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "hier/index.hpp"

namespace davinci::hier {

struct HaloMap {
    bool refused = false;                     // an array too dense to search: nothing below holds
    std::vector<std::pair<i32, i32>> pairs;   // distinct, first < second, sorted
    std::vector<std::array<i32, 3>> lattice;  // distinct (p, q, cell), p <= q, sorted
};

struct DetailedHaloMap : HaloMap {
    // Optional port metadata, filled only for detailed=true: each pair's
    // relative orthogonal transform, and full lattice records.
    std::vector<std::array<i64, 5>> frames;  // p, q, code, dx, dy
    std::vector<std::array<i64, 6>> lattice_details;  // p, q, array, dcol, drow, cell
};

DetailedHaloMap halo_map_details(const HierarchyView& h, const RowsView& rows, i64 top,
    i64 halo, int threads, SharedPlacements placements, bool exact, bool detailed, const i64* side = nullptr);

// The halo map of `rows` (cells resolved, every row in an identity frame of
// its cell) under the placements of `h`, seen from `top` (the cell whose
// projection counts), with `threads` OpenMP threads (0 = the default).
// `placements`: the layout's shared placement table (null: built here).
// Throws what the index throws (non-orthogonal placements among them).
// With `exact` and a zero halo, two rows pair only when their closed polygons
// share a point (an edge meets an edge, or a vertex lies inside the other) --
// an exact contact map -- rather than when their boxes touch.
HaloMap halo_map(const HierarchyView& h, const RowsView& rows, i64 top, i64 halo, int threads,
                 SharedPlacements placements = nullptr, bool exact = false);

// halo_map() as flat columns for the binding: `first`, `second` the pairs,
// `lattice` three values (p, q, cell) a row. Returns false when refused.
bool halo_map_columns(const HierarchyView& h, const RowsView& rows, i64 top, i64 halo, int threads,
                      SharedPlacements placements, std::vector<i64>& first, std::vector<i64>& second,
                      std::vector<i64>& lattice, bool exact = false);

// Segment-against-segment tests the exact contact (`exact`, zero halo) has
// made in this process so far; for tests (the work is near-linear in the
// edges near each contact, not the product of the two polygons' sizes).
std::uint64_t exact_contact_segment_tests();

}  // namespace davinci::hier
