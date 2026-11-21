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
#pragma once

// The hierarchy BOOKKEEPING of the lift (release 1.2.0's
// python/davinci/hier/lift.py), compiled: the subtree-box fold and the descent
// that finds every intruder row a query box reaches. No geometry is decided
// here -- the sweeps, cuts and windings are the geometry core's. The tables
// come in as numpy columns, one flat column each at the run's coordinate
// width, and the answers go back the same way: fixed-size answers into buffers
// the caller owns, answers whose size is only known at the end into vectors
// the caller wraps without a copy.
//
// The class algebra: a transform is a CLASS 0..7 -- 2 * quarter_turn +
// mirror -- and a displacement, the encoding release 1.2.0's
// quarter_turn_class used.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace davinci::hierarchy::liftwalk {

// The placement table of the relevant cells: one row per placement, lattices
// expanded, child frame into parent frame.
template <typename T>
struct Placements {
    const int64_t* parent = nullptr;
    const int64_t* child = nullptr;
    const int64_t* cls = nullptr;     // 0..7
    const T* dx = nullptr;
    const T* dy = nullptr;
    const int64_t* plevel = nullptr;  // the parent's level
    std::size_t n = 0;
    int64_t n_cells = 0;
    int64_t depth = 0;
};

// A box set: four columns and the cell each box is in.
template <typename T>
struct Boxes {
    const T* x0 = nullptr;
    const T* y0 = nullptr;
    const T* x1 = nullptr;
    const T* y1 = nullptr;
    const int64_t* cell = nullptr;
    std::size_t n = 0;
};

// Per cell, the box of two item sets over its whole subtree, deepest parents
// first (lift._fold_both). `out_box` are four buffers of 2 * n_cells entries
// (set A in the first n_cells, set B in the second), `out_has` one byte per
// entry. Where `out_has` is 0 the box is the sentinel and meaningless.
template <typename T>
void fold_both(const Placements<T>& h, const Boxes<T>& a, const Boxes<T>& b,
               T* const out_box[4], std::uint8_t* out_has);

// Every intruder row under each query cell whose placed box overlaps the
// query box with positive area (lift._descend). `reach_sel` lists the
// placements whose child subtree holds intruder rows, `reach` their subtree
// boxes placed in the parent (one per sel entry, cell = the parent). Queries
// stand in `q_cell` with `q_box` in that cell's frame and skip placement
// `q_skip` (or -1). Hits go to the five vectors in this order: level by
// level, frontier order, then a cell's rows before its placements.
template <typename T>
void descend(const Placements<T>& h, const Boxes<T>& rows,
             const int64_t* reach_sel, const Boxes<T>& reach,
             const Boxes<T>& q, const int64_t* q_skip,
             std::vector<int64_t>& qid, std::vector<int64_t>& row,
             std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy);

// The placement questions' hits once per (placement, row, transform)
// (lift._outside_hits): `hits` are a descent's answers, `qe` the placement
// each query stands for. Distinct triples come out in this order
// -- ascending ((e * n_rows + row) * 8 + c, dx, dy), the first occurrence of
// each -- with the row's box placed into the parent's frame.
template <typename T>
void outside_hits(const int64_t* qe, const int64_t* hit_qid, const int64_t* hit_row,
                  const int64_t* hit_cls, const T* hit_dx, const T* hit_dy, std::size_t n_hits,
                  const Boxes<T>& rows, std::vector<int64_t>& e, std::vector<int64_t>& row,
                  std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy,
                  std::vector<T> box[4]);

// Every cell's context region, top down (lift._contexts): the outside hits
// carried into the placed child, then each level's placement questions
// (`qe`, boxes `qbox` in the parents' frames) carrying the parent's entries
// that reach them into the child. Entries are made distinct per
// (cell, row, transform) at every level (release 1.2.0 did so only past a
// size threshold; only the touched test reads the region, and a repeated
// entry only repeats a box test, so the answers are the same).
template <typename T>
void contexts(const Placements<T>& h, const int64_t* level, const int64_t* out_e,
              const int64_t* out_row, const int64_t* out_cls, const T* out_dx, const T* out_dy,
              const Boxes<T>& out_box, std::size_t n_out, const int64_t* qe, const Boxes<T>& qbox,
              std::size_t n_q, int64_t n_rows, std::vector<int64_t>& cell, std::vector<int64_t>& row,
              std::vector<int64_t>& cls, std::vector<T>& dx, std::vector<T>& dy,
              std::vector<T> box[4]);

// Which rings the context region of their cell reaches (lift._touched): a
// ring's bounding box shares positive area with an entry's box. `x`, `y`
// are the rings' vertices, `sizes` their vertex counts, `cell` per ring;
// `cx` the region's boxes with their cells. `out` is one byte per ring.
template <typename T>
void touched(const T* x, const T* y, const int64_t* sizes, const int64_t* cell, std::size_t n_rings,
             const Boxes<T>& cx, int64_t n_cells, std::uint8_t* out);

}  // namespace davinci::hierarchy::liftwalk
