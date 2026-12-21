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

#include "hierarchy/lift_walk.hpp"
#include "hierarchy/tree_columns.hpp"

namespace davinci::hierarchy::liftwalk {

// Column addresses remain pinned by the call that admitted the input table.
struct WalkPlacements {
    const int64_t *parent = nullptr, *child = nullptr, *cls = nullptr, *plevel = nullptr;
    const void *dx = nullptr, *dy = nullptr;
    size_t n = 0;
    int64_t cells = 0, depth = 0;

    template<class T> Placements<T> typed() const {
        return {parent, child, cls, static_cast<const T*>(dx), static_cast<const T*>(dy),
                plevel, n, cells, depth};
    }
};

struct WalkBoxes {
    const void* sides[4];
    const int64_t* cell;
    size_t n = 0;

    template<class T> Boxes<T> typed() const {
        return {static_cast<const T*>(sides[0]), static_cast<const T*>(sides[1]),
                static_cast<const T*>(sides[2]), static_cast<const T*>(sides[3]), cell, n};
    }
};

struct WalkHits {
    TypedSpan group, row, cls, dx, dy;
};

void fold_columns(bool wide, const WalkPlacements&, const WalkBoxes&, const WalkBoxes&,
                  void* const sides[4], uint8_t* has);

WalkHits descend_columns(bool wide, const WalkPlacements&, const WalkBoxes& rows,
                         const int64_t* selected, const WalkBoxes& reach,
                         const WalkBoxes& queries, const int64_t* skip);

// A completed walk releases each side independently to its caller.
template<class T>
struct WalkBoxStorage {
    std::vector<T> sides[4];

    TypedSpan take(size_t side) { return take_tree_column(sides[side]); }
};

struct WalkHitInput {
    const int64_t *group, *row, *cls;
    const void *dx, *dy;
    size_t n;
};

struct WalkRegion {
    WalkHits hits;
    TypedSpan sides[4];
};

WalkRegion outside_columns(bool wide, const int64_t* qe, const WalkHitInput&, const WalkBoxes&);
WalkRegion context_columns(bool wide, const WalkPlacements&, const int64_t* level, const WalkHitInput&,
                           const WalkBoxes&, const int64_t* qe, const WalkBoxes&, size_t queries, int64_t rows);
void touched_column(bool wide, const void* x, const void* y, const int64_t* sizes, const int64_t* cells,
                    size_t rings, const WalkBoxes&, int64_t cell_count, uint8_t* result);

struct WalkMatrix {
    TypedSpan entries[4];
};
WalkMatrix matrix_columns(const double* angle, const double* mag, const uint8_t* mirror, size_t n);

} // namespace davinci::hierarchy::liftwalk
