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

#include <clipper2/clipper.h>

namespace davinci::geometry {

// THE MERGE'S SNAPPING RULE, read from the reference DRC tool's edge
// processor (its scan line finds every crossing and every vertex that lies
// within half a dbu of an edge BEFORE the merge, and cuts the edges there):
//
//  1. Every pair of edges that share no endpoint and are not collinear gives
//     its intersection point, rounded to the grid (nearest, a tie downwards).
//     When an endpoint of one edge lies exactly on the other's line, the
//     point reported is the first endpoint of the four -- the smaller edge's
//     partner first -- that the other edge holds within half a dbu.
//  2. That point is cut into EVERY sloped edge whose line passes through the
//     open unit pixel around it (strongly when the point is off the edge).
//  3. A vertex exactly inside a sloped edge cuts it strongly; a vertex whose
//     pixel the edge's line crosses is a weak attractor: it cuts the edge
//     only once that edge, or an edge sharing an attractor with it, is cut
//     strongly.
//  4. A sloped edge is split at its cut points in their order along it; a
//     cut point that would make an axis-parallel "z" with its neighbours is
//     dropped.
//
// Horizontal and vertical edges are cut only at points exactly on them, which
// changes nothing, so only sloped edges are rewritten; a ring set without a
// sloped edge is left untouched at the cost of one scan. The orientation the
// reference gives its edges (material on the right) decides rule 1's order:
// a ring whose signed area has the sign of the set's total is a hull, the
// others are holes. Returns true when a ring changed.
bool snap_rings_for_merge(Clipper2Lib::Paths64& paths);

}  // namespace davinci::geometry
