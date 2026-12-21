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

// THE MERGES' DEVICE WORK, the host's half (checks/lane/lane.hpp, MergeWork): the box
// clusters' thresholds and the Manhattan union of a coalesced cluster of rectangles.
//
// THE UNION ON A COMPRESSED GRID. A coalesced cluster (bridge/exact_detail.hpp, merge_spans:
// 256 rings or more, every one a positive rectangle, joined into fewer rectangles) is unioned
// by the CPU with Clipper2 and each answer ring turned to END at its lowest, then leftmost
// vertex (end_at_lowest_leftmost). Here the same union is made exactly on the grid of the
// rectangles' distinct x and y values: the nets' device lane counts the rectangles over every
// cell and lists the grid vertices where the union's boundary turns (one or three of the four
// cells around it covered); the host walks those corners into rings, material on the left
// (outers counter-clockwise, holes clockwise -- the union's own windings), each from the vertex
// after its lowest-leftmost one to that one.
//
// ONLY A CANONICAL ANSWER IS TAKEN. Clipper2 orders the rings of a union by its sweep, which
// no rule of the region alone reproduces; one ring has no order to keep, and neither has one
// ring with one hole (the hole follows its outer). So the union answers a cluster only where
// its union is one ring, or one ring and one hole, and no ring touches another or itself at a
// point (two cells meeting only diagonally); every other cluster -- and any cluster the device
// does not take -- goes to Clipper2 as before. What is answered is the CPU's answer, ring for
// ring and vertex for vertex (testing/unit/test_cpproute_manhattan_union.py, with the corners
// from a host raster; testing/gpu/test_device_merges.py on the device).

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "geometry/types.hpp"

namespace davinci::bridge {

// The fewest boxes the device clusters: DAVINCI_LANE_MERGE_MIN_BOXES (tests only), else
// 65,536 (below it the CPU's grid answers within a device round trip). O(text).
std::size_t device_cluster_min_boxes();

// The union of `n` positive rectangles (four int64 per box: x0 < x1, y0 < y1), appended to
// `out` as the coalesced cluster's CPU union would append it -- its rings, their parents and
// owners shifted past what `out` holds -- and true; false, with `out` untouched, when the
// union is not canonical (see above), its grid is past the budget (2^24 vertices), there are
// fewer than DAVINCI_LANE_UNION_MIN_BOXES boxes (tests only; else 64), or the device does not
// take it. DAVINCI_LANE_UNION_HOST=1 (tests only) lists the corners on the host instead of
// the device. Counts each call it answers or gives back (lane counters). O(n log n + the
// grid's vertices on the device + corners log corners).
bool manhattan_union(const std::int64_t* boxes, std::size_t n, geometry::LayerPolygons& out);

// The corners of the union of `n` boxes given as vertex indices of an nx x ny grid (four
// int32 per box), as the device lists them (checks/lane/lane.hpp, merge_union_corners) but in
// vertex order, from a host raster. Tests and the host mode only. O(n + nx * ny).
void host_union_corners(const std::int32_t* boxes, std::size_t n, std::int64_t nx, std::int64_t ny,
                        std::vector<std::int32_t>& corners, std::uint64_t& pinches);

}  // namespace davinci::bridge
