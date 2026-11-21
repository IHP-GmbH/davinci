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

// EDGES ON THEIR SUPPORTING LINES: the one-dimensional view every edge-collection
// question shares -- the merged reading of a collection (each line's signed cover) and
// the booleans between two collections ask only about edges that lie on one line and
// touch or overlap there.
//
// A LINE is named exactly: the edge's direction reduced by the gcd and made canonical
// (x > 0, or x = 0 and y > 0), and the offset across it (the cross product of the
// direction with any point of the line). A POSITION along the line is the dot product
// of the canonical direction with a point -- it grows the canonical way. Every value is
// an integer in 128 bits; nothing is rounded.
//
// A CHAIN is a maximal run of the edges of one line whose stretches touch or overlap,
// in order of their low ends: outside a chain no edge of it covers the line, so a sweep
// over one chain's ends answers everything about that stretch of the line.
//
// THE ORDER. Horizontal and vertical edges -- every edge of a Manhattan layout -- are
// ordered by one 64-bit line key and their low end (24 B per edge, plain integer
// compares); every other edge by its reduced direction, offset and low end computed
// exactly in the comparison (24 B per edge). Zero-length edges lie on no line and are
// listed apart. O(n log n); past 65,536 keys the sort runs on the OpenMP team, in place
// (no second key buffer; the order is total, so the answer does not depend on the split).

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::bridge {

// One chain of edges on one line.
struct LineChain {
    std::int64_t ux = 0, uy = 0;            // the line's canonical reduced direction
    const std::uint32_t* members = nullptr;  // the edges' rows, in order of their low ends
    std::size_t count = 0;

    // The position of point (x, y) along the line.
    __int128 along(std::int64_t x, std::int64_t y) const {
        return static_cast<__int128>(ux) * x + static_cast<__int128>(uy) * y;
    }
};

// Where row `row` starts in an array of (x1, y1, x2, y2) int32 rows: 4 x row, computed in
// std::size_t -- in 32 bits the product wraps from row 2^30 on, well inside the 2^32 - 1
// rows a row number can name.
constexpr std::size_t row_start(std::uint32_t row) { return std::size_t{4} * row; }

// Calls `visit` once per chain of the edges of `rows` ((x1, y1, x2, y2) int32 rows, row r
// at rows[4r .. 4r + 4)), horizontal and vertical lines first, then the others; within a
// line, chains in order along it. `members` is valid only during the call. Appends the
// rows of zero-length edges to `degenerate` (when not null). Precondition: fewer than
// 2^32 rows. Memory: 24 B per edge for the order, plus one chain's rows while it is visited.
void for_each_line_chain(const std::vector<std::int32_t>& rows,
                         const std::function<void(const LineChain&)>& visit,
                         std::vector<std::uint32_t>* degenerate);

// Rewrites, in place, the edges of `rows` ((x1, y1, x2, y2) int32 rows) as MERGED edges --
// a signed cover of each line. On its line an edge covers the stretch between its ends,
// counted +1 when it runs the line's own way and -1 when it runs against it; the merged
// edges are the maximal stretches where that count is not zero, each running the way of
// the count's sign. So collinear edges of one direction that touch or overlap become one
// edge, an exact or partial duplicate adds nothing, an edge and its reverse cancel where
// they overlap (a stretch with material on both sides bounds nothing), two edges of
// opposite directions that only meet end to end stay two. A ZERO-LENGTH edge (a point:
// `start_segments(0, 0)`, `end_segments(0, 0)` and `centers(0, 0)` make them) lies on no
// line: it is dropped where a merged edge holds its point -- inside or at an end -- and
// kept otherwise, one copy per point, as the reference does (measured on KLayout 0.30.9).
// Rows: a lone edge (nothing on its line touches it) stays as it is. A chain of two or
// more members is rewritten; the survivors keep their order, so nothing moves when
// nothing merges, and a chain of one direction lands at its earliest member's row.
// Returns whether any row changed (rewritten, removed or added); `rows` is untouched when
// it returns false. Precondition: fewer than 2^32 rows.
// Memory while it runs: 24 B per edge (the order), 1 B per edge (the removal mark) once a
// chain is found, and per chain 48 B per member (its two ends) plus 64 B per merged edge
// and 8 B per (merged edge, overlapping member); when zero-length rows exist, 8 B per point
// twice (two sorted orders) and 1 B per row, and per edge a binary search plus the points it
// holds (a sloped edge: the fewer of its lattice points and the points in its x range).
// O(n log n), plus per chain the merged edges each member overlaps.
bool merge_edges_on_lines(std::vector<std::int32_t>& rows);

// The default memory budget of merged_edge_set's first step: 64 MiB of probes at a time.
constexpr std::size_t kMergeCheckBudgetBytes = std::size_t{64} << 20;

// The edge set `edges` read with merged semantics: a new set keyed like `edges`, holding
// merge_edges_on_lines' answer in its row order -- or null when the merge changes nothing
// (the set is merged already, and the caller keeps it). `edges` is not changed. Throws
// std::length_error past 2^32 - 1 edges.
// FIRST, "DOES ANYTHING MERGE?", without a copy of the rows: the set's cache is mapped
// read-only (its pages are resident already), and the lines are checked in partitions of
// about `check_budget_bytes` of probes each (16 B per horizontal / vertical edge, 24 B per
// sloped edge, a line never split) -- a line changes exactly when two of its edges, in
// order along it, share a positive length or meet end to end running the same way.
// THEN: nothing changes -> null, having held one partition's probes and nothing per edge;
// some lines change and they hold at most half the edges -> only those lines' edges are
// gathered (20 B each) and merged, and the new set is written from the mapping a 1 MiB
// block at a time; otherwise (or with a zero-length edge, or a cache that cannot be
// mapped) the whole merge over a copy: 16 B per edge read plus the merge's transient.
// The answer is the same set, row for row, whichever way it is computed.
// `check_budget_bytes == 0` skips the check and runs the whole merge (the reference path).
// The new set holds 16 B per merged edge. Time: about 16 B x n / budget scans of the rows
// plus the sorts, O(n log n).
std::unique_ptr<api::EdgeSet> merged_edge_set(api::EdgeSet& edges,
                                              std::size_t check_budget_bytes = kMergeCheckBudgetBytes);

}  // namespace davinci::bridge
