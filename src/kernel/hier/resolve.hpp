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

// THE DEEP RESOLVE of one stored layer: every row lifted into the frame of its
// group -- the rows that come close somewhere in the projection (the halo map,
// hier/halo_map.hpp) -- one copy per placement path from the row's cell up to
// that frame.
//
// Release 1.2.0's Python resolve (`resolved_operand`, with its dominator tree,
// lift and materialise) is the contract, row for row and in its order:
//
//   1. the DOMINATOR TREE of the live cell graph: by ascending level, a cell's
//      immediate dominator is the tree LCA of its distinct parents (the top and
//      every unreached cell: the top, depth 0);
//   2. the GROUPS: connected components of the pairs, numbered by their smallest
//      row, members in ascending row order; a group's frame is the LCA of its
//      members' cells, raised to the LCA with the cell of every lattice row one
//      of its members is in (a lattice row never joins groups);
//   3. the LIFT, in rounds: rows already in their frame first (identity copies),
//      then each round the rows that arrived keep their order in front and every
//      other row is replaced by one copy per placement of its cell -- single
//      placements in table order, then array elements by array and element
//      (column index fastest) -- composing the transforms;
//   4. the MATERIALISE: each copy's ring transformed (mirror about x first, then
//      the quarter turn, then the offset), a mirrored copy reversed whole.
//
// Quarter turns and unit magnification only (the caller refuses others before
// it gets here); every coordinate operation at the run's width, wrapping two's
// complement. Errors are release 1.2.0's: a member cell with no placement on
// the climb, or a climb that does not end, throws std::runtime_error.
//
// Memory: the dominator tree and groups (about 40 B a cell and 16 B a row), the
// copies (48 B each during the lift), then the answer. Work: the pairs, the
// copies, and the answer's vertices; the materialise is parallel over copies.

#pragma once

#include <cstdint>
#include <vector>

namespace davinci::hier {

// The plan's columns (placement.host_plan), host views. Placement offsets are
// at the width `W` (the binding instantiates int64 only: an int32 run's columns
// are widened, and the answer narrowed by the caller), the rest int64; `vq` /
// `vm` per variant: quarter turn 0..3 and mirror 0/1.
template <class W>
struct ResolvePlan {
    std::int64_t n_cells = 0;
    std::int64_t top = 0;
    const std::int64_t* level = nullptr;     // per cell
    const std::int64_t* e_parent = nullptr;  // live cell edges (duplicates allowed)
    const std::int64_t* e_child = nullptr;
    std::int64_t n_edges = 0;
    const std::uint8_t* vq = nullptr;  // per variant
    const std::uint8_t* vm = nullptr;
    std::int64_t n_single = 0;
    const std::int64_t* s_parent = nullptr;
    const std::int64_t* s_ref_cell = nullptr;
    const std::int64_t* s_ref_ct = nullptr;
    const W* s_dx = nullptr;
    const W* s_dy = nullptr;
    std::int64_t n_array = 0;
    const std::int64_t* a_parent = nullptr;
    const std::int64_t* a_ref_cell = nullptr;
    const std::int64_t* a_ref_ct = nullptr;
    const W* a_x = nullptr;
    const W* a_y = nullptr;
    const std::int64_t* a_cols = nullptr;
    const std::int64_t* a_rows = nullptr;
    const W* a_csx = nullptr;
    const W* a_csy = nullptr;
    const W* a_rsx = nullptr;
    const W* a_rsy = nullptr;
};

// The stored rows: vertices at the run's width, vertices per row, first vertex
// per row, and the row's cell.
template <class W>
struct ResolveRows {
    std::int64_t n = 0;
    const W* x = nullptr;
    const W* y = nullptr;
    const std::int64_t* sizes = nullptr;
    const std::int64_t* starts = nullptr;
    const std::int64_t* cell = nullptr;
};

template <class W>
struct ResolveAnswer {
    std::vector<W> x, y;
    std::vector<std::int64_t> sizes, frame, pid;
};

// The resolve of `rows` under `plan`, grouped on the pairs (`first[k]`,
// `second[k]`) and raised by the lattice rows (`lattice`: p, q, cell per row).
template <class W>
void resolve_rows(const ResolvePlan<W>& plan, const ResolveRows<W>& rows, const std::int64_t* first,
                  const std::int64_t* second, std::int64_t n_pairs, const std::int64_t* lattice,
                  std::int64_t n_lattice, int threads, ResolveAnswer<W>& out);

extern template void resolve_rows<std::int64_t>(const ResolvePlan<std::int64_t>&, const ResolveRows<std::int64_t>&,
                                                const std::int64_t*, const std::int64_t*, std::int64_t,
                                                const std::int64_t*, std::int64_t, int,
                                                ResolveAnswer<std::int64_t>&);

}  // namespace davinci::hier
