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

// THE ROUTE'S TILED AREA: twice the area of a MERGED region inside every window of a regular
// grid, the measurement `with_density` / `without_density` compare against their bounds --
// read from the region in place, never a polygon clipped, copied or united per window.
//
// The Python form (`_command_bodies/density.py`, `_tiled_area`) is the contract:
//
// - the answer is an (nx, ny) int64 grid, window (i, j) covering
//   [ox + i*px, ox + i*px + sw] x [oy + j*py, oy + j*py + sh], index i*ny + j;
// - on rectilinear polygons it is exact and equal to the Python form's closed form;
// - a sloped edge's share is the exact area rounded once per window to the nearest integer
//   (the Python form clips such rings by a boolean whose crossings land on the grid, so the two
//   may differ by a few square dbu in a window a sloped edge crosses at an angle other than 45
//   degrees; at 45 degrees every crossing with a window side is on the grid and both are exact).
//
// HOW: the region's area inside a window W is -(closed integral over the boundary of
// [x in W's x-range] * (clamp(y, y0, y1) - y0) dx), which holds for any polygon -- the
// integrand's y-derivative is W's indicator. Each edge therefore adds to the windows of the
// columns its x-range opens into: the full window height to every window wholly below it (one
// term, carried down the column by a running sum), and a partial term only to the few rows the
// edge passes through. Vertical edges add nothing. Holes enter with their own sign, taken from
// each path's winding and its role in the topology, so no orientation is assumed.
//
// Memory: per thread 48 B per window (two 128-bit integer grids and one long double grid);
// nothing per polygon or edge. Work: per edge, the columns it spans times the rows it passes
// through, plus one term per column. Parallel over chunks of at most 65,536 edges, so one
// chip-wide polygon is not one thread's work.

#pragma once

#include <cstdint>
#include <vector>

namespace davinci::api {
class PolygonSet;
}

namespace davinci::bridge {

// The window grid of a tiled scan, in dbu: the first window's lower left corner, the window
// counts, the window size and the pitch. Preconditions: nx, ny >= 1; 0 < px <= sw and
// 0 < py <= sh.
struct WindowGrid {
    int64_t ox = 0;   // first window's left
    int64_t oy = 0;   // first window's bottom
    int64_t nx = 0;   // windows along x
    int64_t ny = 0;   // windows along y
    int64_t sw = 0;   // window width
    int64_t sh = 0;   // window height
    int64_t px = 0;   // pitch along x
    int64_t py = 0;   // pitch along y
};

// Twice the area of MERGED `set` inside every window of `grid`, into `twice_area` (resized to
// nx * ny, window (i, j) at i * ny + j). Returns false, `twice_area` meaningless, when the set
// carries no topology (so holes cannot be told from hulls), the grid is malformed or holds
// more than 2^28 windows, a coordinate offset from the grid leaves +-2^45, or a window's total
// leaves int64; the caller then answers otherwise.
//
// `skip`, when given, holds one flag per path of `set`: a flagged path adds nothing, so the
// answer is the sum over the other paths -- what the same call gives on a copy holding only
// those paths (each edge adds to the windows on its own), without making the copy. Its size
// must be the path count; a mismatch returns false.
bool window_twice_areas(api::PolygonSet& set, const WindowGrid& grid,
                        std::vector<int64_t>& twice_area,
                        const std::vector<uint8_t>* skip = nullptr);

}  // namespace davinci::bridge
