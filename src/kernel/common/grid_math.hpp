/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#pragma once

// CHECKED ARITHMETIC FOR TABLES SIZED FROM COORDINATES. Every uniform grid,
// tile set or bucket table in the geometry core is dimensioned from a bbox span
// divided by a cell edge. Coordinates are int64 (int32 layouts at their
// extremes already span ~2^32), so a span does not fit int64 in general, a
// per-axis count plus one can wrap, and a product of two counts can wrap into
// a small number that passes a "too many cells" test and then sizes a table
// the indexing runs far past. These helpers are the one place that arithmetic
// is done; each is exact for every int64 input and never overflows.

#include <algorithm>
#include <cstdint>

namespace davinci::common {

// hi - lo for hi >= lo, exact for EVERY pair of int64 values. The difference
// can reach 2^64 - 1, which int64 cannot hold (the plain subtraction is signed
// overflow, undefined) but uint64 can: unsigned subtraction is modulo 2^64 and
// the true difference is below 2^64, so the result is the difference itself.
inline uint64_t coordinate_offset(int64_t hi, int64_t lo) noexcept {
    return static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo);
}

// The cells per axis a grid of edge cell_size (> 0) needs over spans span_x,
// span_y: span / cell_size + 1 on each axis. Returns false, leaving cells_x /
// cells_y untouched, when cells_x * cells_y would exceed max_cells. Each axis
// is bounded before the +1 and the product is tested by division, so nothing
// can wrap however large the spans are.
inline bool grid_dimensions(uint64_t span_x, uint64_t span_y, uint64_t cell_size,
                            uint64_t max_cells, uint64_t& cells_x, uint64_t& cells_y) noexcept {
    const uint64_t steps_x = span_x / cell_size;
    const uint64_t steps_y = span_y / cell_size;
    if (steps_x >= max_cells || steps_y >= max_cells) return false;
    const uint64_t along_x = steps_x + 1;
    const uint64_t along_y = steps_y + 1;
    if (along_x > max_cells / along_y) return false;
    cells_x = along_x;
    cells_y = along_y;
    return true;
}

// The largest cell edge a grid needs: any span (< 2^64) is at most 4 cells of
// this edge per axis, 16 in all, so doubling a cell edge up to here always
// ends with a grid that fits any max_cells >= 16.
inline constexpr uint64_t kMaxGridCellEdge = uint64_t{1} << 62;

// The cell edge, starting at initial_edge (clamped to [1, kMaxGridCellEdge]),
// doubled until a grid over span_x x span_y fits max_cells (>= 16), and the
// resulting cells per axis. Always succeeds (see kMaxGridCellEdge).
inline uint64_t fit_grid_cell_edge(uint64_t span_x, uint64_t span_y, uint64_t initial_edge,
                                   uint64_t max_cells, uint64_t& cells_x, uint64_t& cells_y) noexcept {
    uint64_t edge = std::clamp<uint64_t>(initial_edge, 1, kMaxGridCellEdge);
    while (!grid_dimensions(span_x, span_y, edge, max_cells, cells_x, cells_y) &&
           edge < kMaxGridCellEdge) {
        edge *= 2;
    }
    return edge;
}

// The index of the cell holding value on an axis of `cells` cells (>= 1) of
// edge cell_size starting at origin, clamped to [0, cells - 1]. Any int64
// value is accepted: one below the origin clamps to 0 before anything is
// subtracted, and the offset is unsigned.
inline uint64_t clamped_cell_index(int64_t value, int64_t origin, uint64_t cell_size,
                                   uint64_t cells) noexcept {
    if (value <= origin) return 0;
    return std::min<uint64_t>(coordinate_offset(value, origin) / cell_size, cells - 1);
}

} // namespace davinci::common
