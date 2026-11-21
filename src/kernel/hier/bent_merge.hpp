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

// THE DEEP MERGE UNDER BENDING PLACEMENTS: one layer's merged polygons, cluster by cluster, level by level, as the
// hierarchical reference answers its deep merged() when a placement turns off the quarter turn or magnifies.
//
// ITEMS, cell by cell from the leaves up. A cell's items are its own rows merged in its frame and the images of
// its children's items under each of its placements -- the child item's polygons placed with that ONE placement,
// rounded at this level (round half away of the linear part plus the exact displacement): what a merge reads. Contact
// reads an item by its PARTS instead -- the own polygons of every cell it gathers, each placed from that cell's frame
// by the composed transform (one rounding) -- and each part by its RAW rows, as read (not merged). Contact (shared
// area, a shared stretch of boundary, or a single shared point) is decided shape pair by shape pair, as randomized
// twins against the reference fix it; of the two members one is FIRST:
//   - an own polygon and an image: the own polygon is first;
//   - two images of different placement records: the image of the record read first; two members of ONE array
//     are in contact when they meet with either one first;
//   - two own polygons: in this cell's frame; two images of one placement: never (they met, or not, inside that
//     child already).
// Raw shape r of the first and s of the second are in contact when their boxes, each placed into this cell as a box,
// touch; s's box touches the box of r taken into s's frame; and r meets s taken into r's frame -- or, for an own
// polygon against an image only, both being axis-parallel rectangles, r taken into s's frame meets s. Every frame
// change is one rounding.
// Each connected group is one item. A group of one image alone PASSES that image up (it may meet something above),
// its polygons merged again in this cell (rounded into it, two of them may overlap).
// Any other group is FORMED: its polygons merged in this cell's frame; every image in it LIFTS its child item, and a
// lifted item that passed lifts what it passed, down the chain.
// ROOTS: a formed item not lifted, and a passed item not lifted whose source was lifted (lifted into every placement,
// it is alone here). Each root is emitted in its cell's frame; the consumer places it with one composed rounding.
//
// Memory: every item's polygons are held (a passed item holds its placed image), so a cell's items cost what its
// subtree's unlifted polygons cost placed into it; bending plans are the rare case (quarter-turn plans take
// HierMerge). Contact adds every raw row once more (its ring and a flag) and, per member, one transform per part
// (about 100 bytes) and one placed box per raw shape of its parts (48 bytes). O(items log items) for the sweeps,
// plus, per candidate member pair, a sweep over their shapes' placed boxes (only shapes whose boxes touch are
// tested exactly), plus the merges of the formed groups.

#pragma once

#include <cstdint>
#include <vector>

#include "hier/index.hpp"

namespace davinci::bridge {
struct RingStream;
}

namespace davinci::hier {

// The placements, one row each (an array's members expanded), every parent's rows in the order the reference lists
// its instances (the order they are read in), with the linear part of the placement itself (not composed).
struct BentPlacements {
    const i64* parent = nullptr;
    const i64* child = nullptr;
    const double* angle = nullptr;       // degrees
    const double* magnification = nullptr;
    const std::uint8_t* mirror = nullptr;  // about the x axis, before the rotation
    const i64* dx = nullptr;             // the displacement, in the parent's frame
    const i64* dy = nullptr;
    // Optional: per row, the placement record it was expanded from (an array's members share one value). Null: every
    // row is its own record. Only the contact of two members of one array reads it.
    const i64* instance = nullptr;
    i64 count = 0;
};

// One layer's rows, each in its cell's own frame: a product ring stream (outers clockwise, holes keyholed), the cell
// of each ring.
struct BentRows {
    const i64* x = nullptr;
    const i64* y = nullptr;
    const i64* sizes = nullptr;
    const i64* cell = nullptr;
    i64 rings = 0;
};

struct BentMergeStats {
    i64 cells = 0;          // cells holding an item
    i64 items = 0;          // every item made
    i64 passed = 0;         // of them, passed images
    i64 formed = 0;         // of them, formed groups
    i64 lifted = 0;         // items lifted
    i64 pairs_tested = 0;   // candidate pairs given the exact contact test
    i64 contacts = 0;       // of them, in contact
    i64 shape_pairs = 0;    // raw shape pairs given the exact contact test (their placed boxes touch)
    i64 roots = 0;          // items emitted
    // the work of the three searches (each was quadratic in a ring's or a cell's size before it was indexed)
    i64 candidates = 0;     // member pairs the pairing search read, before the exact contact test
    i64 edge_pairs = 0;     // edge pairs given the exact segment test in a polygon contact (polygons_meet)
    i64 edge_visits = 0;    // edges a point location read (holder: a raw ring's vertices against its polygon)
};

// The merge: `out` gets the roots' polygons as a product ring stream (one clockwise ring per polygon, holes
// keyholed), `out_cell` the cell whose frame each ring is in, cells ascending. `cell_count` bounds every cell id.
// Throws std::invalid_argument for a placement graph with a cycle or a cell id out of range, and what the span merge
// throws.
void bent_merge(const BentRows& rows, const BentPlacements& placements, i64 cell_count, std::uint32_t layer_key,
                bridge::RingStream& out, std::vector<i64>& out_cell, BentMergeStats& stats);

}  // namespace davinci::hier
