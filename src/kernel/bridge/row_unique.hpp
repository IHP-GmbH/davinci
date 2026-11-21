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

// THE DISTINCT ROWS OF A FOUR-COLUMN INT64 TABLE, SORTED.
//
// A hierarchical distance check gathers each tile's placed images from
// several grid cells, so one image can come back more than once; the tile
// keeps each once, in ascending order of its box row (x0, y0, x1, y1). numpy
// answers that (`unique(rows, axis=0)`) by sorting the rows as a structured
// type, one generic comparison call per compare: measured on an IHP design
// (OpenTestChip_R1), 17 such calls of one contact rule took 6.4 s of its 12 s.
// The same order from a plain sort of 32-byte keys takes a small fraction of
// that.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace davinci::bridge {

// Writes the distinct rows of `rows` (n rows of four int64, row-major) into
// `out` (room for n rows), in ascending lexicographic order of the signed
// columns -- numpy's `unique(rows, axis=0)` -- and returns how many it wrote.
// Work: O(n log n) comparisons of four integers; memory: one 32-byte copy per
// row, freed on return. Single-threaded: the callers' tables are at most a
// few million rows.
inline std::size_t unique_sorted_rows4(const std::int64_t* rows, std::size_t n, std::int64_t* out) {
    using Row = std::array<std::int64_t, 4>;
    std::vector<Row> keys(n);
    if (n) std::memcpy(keys.data(), rows, n * sizeof(Row));
    std::sort(keys.begin(), keys.end());
    const auto end = std::unique(keys.begin(), keys.end());
    const std::size_t kept = static_cast<std::size_t>(end - keys.begin());
    if (kept) std::memcpy(out, keys.data(), kept * sizeof(Row));
    return kept;
}

}  // namespace davinci::bridge
