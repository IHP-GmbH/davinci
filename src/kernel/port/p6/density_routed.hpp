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

// DENSITY'S WINDOW SUMS ON THE DEVICE: the nets' lane, or the run's math router (WindowSum2D).
//
// The CPU scan (bridge/window_area.hpp) integrates every edge into every window it opens into;
// it forms no grid of per-tile sums. Overlapping windows (a step that is a fraction of the size,
// IHP's 800 / 400 um) can be cut into CELLS instead: cell pitch gcd(step, size) per axis, so a
// window is exactly kw x kh cells placed every sx x sy cells. The cells' twice areas come from the
// same in-place integral on the cell grid; the windows are their kw x kh window sums, a
// summed-area table and four corners per window, on a device (below).
//
// EXACT BY CONSTRUCTION. Only rectilinear paths reach it (a sloped edge's share is rounded once
// per window by the CPU, so cells would round differently: refused), so every cell's twice area
// is an exact integer and a window's is the sum of its cells' (area is additive over the cells,
// which meet only on their sides). The device sums modulo 2^64; the host proves before the call
// that the sum of every cell's |twice area| is at most INT64_MAX, so no window's sum can leave
// int64 and the modular answer IS the integer one -- the CPU scan's, which the same bound shows it
// computes without refusing. Where any premise fails nothing is written and the caller scans the
// windows as before.
//
// WHERE THE SUMS RUN, in order:
//   1. the nets' device lane (checks/lane/lane.hpp, density_window_sums: the same summed-area
//      table in the lane's OpenCL C source, so the CUDA routes' build compiles it too), wherever
//      that lane is ALREADY open in the process and free -- the merges' rule: no device is opened
//      for it, so it costs no context's host memory, and an exact path is taken by "auto"
//      (DAVINCI_LANE_DENSITY_MIN_CELLS raises its floor, for tests);
//   2. a math router the run INSTALLED (MathRouter.install; nothing in a deck run does today),
//      where its measured choice for this many cells is a device (OpenCL only: the math layer has
//      no CUDA form); DAVINCI_DENSITY_WINDOWS_HOST=1 also takes its CPU form (the tests' host form).
// A run with neither (gpu off, a host-only device, no lane open and no router) stops before any
// cell is planned and keeps the CPU scan unchanged; a busy lane or a failed launch falls back.

#pragma once

#include "bridge/window_area.hpp"
#include "machine/math.hpp"

#include <cstdint>
#include <vector>

namespace davinci::api {
class PolygonSet;
}

namespace davinci::port::p6 {

// A window grid cut into cells: `cells` is the cell grid (cell = pitch = gcd(step, size) per
// axis) and `spec` the window sum that turns its (nx_cells x ny_cells, row i along x) twice areas
// into the windows' (nx x ny, index i * ny + j, as the window scan's).
struct CellPlan {
    bridge::WindowGrid cells;
    machine::math::WindowSpec spec;
};

// The cell plan of `grid`; false when every window is one cell (nothing to sum), the grid is
// malformed or outside the window scan's own domain (more than 2^28 windows, an extent past
// 2^45), or the cells would number more than four times the windows plus 64. O(1).
bool cell_plan(const bridge::WindowGrid& grid, CellPlan& plan);

// Whether the sum of |cells[k]| is at most INT64_MAX, so every window sum of the cells is an
// int64 and its value modulo 2^64 is exact. O(cells).
bool cells_bounded(const std::vector<std::int64_t>& cells);

// The windows' twice areas of `set` (the paths `skip` flags left out, as bridge::window_twice_areas)
// into `twice_area` through the open lane or the installed router, when the premises above hold; false otherwise,
// `twice_area` then meaningless and the caller scans the windows itself. O(edges x cells spanned
// + cells) on the host, the window sum where the router sends it.
bool routed_window_twice_areas(api::PolygonSet& set, const bridge::WindowGrid& grid,
                               std::vector<std::int64_t>& twice_area,
                               const std::vector<std::uint8_t>* skip = nullptr);

// {routed, device, declined}: the window scans answered from cells, of those the ones a device
// answered (the lane, or a router's device), and the scans declined once a lane or a router was
// there (no plan, a sloped path, past the bound, neither taker for this many cells, a failure). O(1).
std::vector<std::uint64_t> routed_stats(bool reset);

}  // namespace davinci::port::p6
