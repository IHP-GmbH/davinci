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

#include "bridge/manhattan_union.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "checks/lane/lane.hpp"

namespace davinci::bridge {

namespace {

// The vertices of the compressed grid a union may take on the device: 2^24 (its counts, 64 MiB).
constexpr std::int64_t kUnionGridVertices = std::int64_t{1} << 24;

// A count from the environment (tests only): its value when it parses to a positive count,
// else `fallback`. O(text).
std::size_t knob(const char* name, std::size_t fallback) {
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    return end != nullptr && *end == '\0' && value > 0 ? static_cast<std::size_t>(value) : fallback;
}

// The boundary edge leaving a corner, material on its left, from the four cells around it
// (bit 0 below-left, 1 below-right, 2 above-left, 3 above-right): 0 along +x, 1 along -x,
// 2 along +y, 3 along -y; -1 where the cells make no corner. Exactly one edge leaves a vertex
// with one or three cells covered. O(1).
int leaving(int cells) {
    const bool a = (cells & 1) != 0, b = (cells & 2) != 0, c = (cells & 4) != 0, d = (cells & 8) != 0;
    if (d && !b) return 0;
    if (a && !c) return 1;
    if (c && !d) return 2;
    if (b && !a) return 3;
    return -1;
}

// One ring of the union: its corners (numbers into the corner list) in walking order, from
// the one after its lowest-leftmost corner to that corner, and whether it is a hole.
struct WalkedRing {
    std::vector<std::uint32_t> corners;
    bool hole = false;
};

// The rings `corners` (four int32 each: i, j, cells, 0) close into, at most `most` of them,
// in order of their lowest-leftmost corners. Each corner's successor is the next corner along
// its leaving edge on the same grid line (no corner lies inside a boundary edge: its cells
// would be two adjacent ones). False when a successor is missing, a walk runs into another
// ring, or there are more than `most` rings. O(m log m) for m corners.
bool walk_rings(const std::vector<std::int32_t>& corners, std::size_t most, std::vector<WalkedRing>& rings) {
    const std::size_t m = corners.size() / 4;
    if (m < 4 || m >= std::numeric_limits<std::uint32_t>::max()) return false;
    const auto column = [&](std::uint32_t k) { return corners[4 * static_cast<std::size_t>(k)]; };
    const auto row = [&](std::uint32_t k) { return corners[4 * static_cast<std::size_t>(k) + 1]; };
    std::vector<std::uint32_t> by_row(m), by_column(m);
    std::iota(by_row.begin(), by_row.end(), 0u);
    std::iota(by_column.begin(), by_column.end(), 0u);
    std::sort(by_row.begin(), by_row.end(), [&](std::uint32_t p, std::uint32_t q) {
        return row(p) != row(q) ? row(p) < row(q) : column(p) < column(q);
    });
    std::sort(by_column.begin(), by_column.end(), [&](std::uint32_t p, std::uint32_t q) {
        return column(p) != column(q) ? column(p) < column(q) : row(p) < row(q);
    });
    std::vector<std::uint32_t> row_at(m), column_at(m);
    for (std::size_t r = 0; r < m; ++r) {
        row_at[by_row[r]] = static_cast<std::uint32_t>(r);
        column_at[by_column[r]] = static_cast<std::uint32_t>(r);
    }
    std::vector<std::uint32_t> next(m);
    for (std::uint32_t k = 0; k < m; ++k) {
        const int way = leaving(corners[4 * static_cast<std::size_t>(k) + 2]);
        const bool along_x = way == 0 || way == 1;
        const std::vector<std::uint32_t>& line = along_x ? by_row : by_column;
        const std::uint32_t at = along_x ? row_at[k] : column_at[k];
        if (way < 0 || (way % 2 == 0 ? at + 1 >= m : at == 0)) return false;
        const std::uint32_t to = line[way % 2 == 0 ? at + 1 : at - 1];
        if (along_x ? row(to) != row(k) : column(to) != column(k)) return false;
        next[k] = to;
    }
    // The first corner in row order not walked yet is the lowest-leftmost corner of its ring:
    // every corner of the rings walked before it is walked.
    std::vector<std::uint8_t> walked(m, 0);
    for (std::size_t r = 0; r < m; ++r) {
        const std::uint32_t first = by_row[r];
        if (walked[first]) continue;
        if (rings.size() == most) return false;
        WalkedRing ring;
        std::uint32_t k = first;
        do {
            if (walked[k]) return false;
            walked[k] = 1;
            k = next[k];
            ring.corners.push_back(k);
        } while (k != first);
        // an outer's lowest-leftmost corner is left along +x, a hole's along +y
        const int way = leaving(corners[4 * static_cast<std::size_t>(first) + 2]);
        if (way != 0 && way != 2) return false;
        ring.hole = way == 2;
        rings.push_back(std::move(ring));
    }
    return true;
}

}  // namespace

std::size_t device_cluster_min_boxes() { return knob("DAVINCI_LANE_MERGE_MIN_BOXES", 65536); }

void host_union_corners(const std::int32_t* boxes, std::size_t n, std::int64_t nx, std::int64_t ny,
                        std::vector<std::int32_t>& corners, std::uint64_t& pinches) {
    corners.clear();
    pinches = 0;
    std::vector<std::int32_t> grid(static_cast<std::size_t>(nx * ny), 0);
    for (std::size_t k = 0; k < n; ++k) {
        const std::int32_t* b = boxes + 4 * k;
        grid[static_cast<std::size_t>(b[1] * nx + b[0])] += 1;
        grid[static_cast<std::size_t>(b[1] * nx + b[2])] -= 1;
        grid[static_cast<std::size_t>(b[3] * nx + b[0])] -= 1;
        grid[static_cast<std::size_t>(b[3] * nx + b[2])] += 1;
    }
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 1; i < nx; ++i) grid[static_cast<std::size_t>(j * nx + i)] += grid[static_cast<std::size_t>(j * nx + i - 1)];
    }
    for (std::int64_t j = 1; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) grid[static_cast<std::size_t>(j * nx + i)] += grid[static_cast<std::size_t>((j - 1) * nx + i)];
    }
    const auto covered = [&](std::int64_t i, std::int64_t j) {
        return i >= 0 && j >= 0 && i < nx - 1 && j < ny - 1 && grid[static_cast<std::size_t>(j * nx + i)] > 0 ? 1 : 0;
    };
    for (std::int64_t j = 0; j < ny; ++j) {
        for (std::int64_t i = 0; i < nx; ++i) {
            const int a = covered(i - 1, j - 1), b = covered(i, j - 1), c = covered(i - 1, j), d = covered(i, j);
            const int count = a + b + c + d;
            if (count == 2 && a == d) {
                ++pinches;
                continue;
            }
            if (count != 1 && count != 3) continue;
            corners.insert(corners.end(), {static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                                           a | (b << 1) | (c << 2) | (d << 3), 0});
        }
    }
}

bool manhattan_union(const std::int64_t* boxes, std::size_t n, geometry::LayerPolygons& out) {
    if (n < knob("DAVINCI_LANE_UNION_MIN_BOXES", 64)) return false;
    const auto give_back = [] {
        checks::lane::count_merge_union(false);
        return false;
    };
    // the grid: the distinct x and y values
    std::vector<std::int64_t> xs(2 * n), ys(2 * n);
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t* b = boxes + 4 * k;
        xs[2 * k] = b[0];
        xs[2 * k + 1] = b[2];
        ys[2 * k] = b[1];
        ys[2 * k + 1] = b[3];
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    const auto nx = static_cast<std::int64_t>(xs.size()), ny = static_cast<std::int64_t>(ys.size());
    if (nx * ny > kUnionGridVertices) return give_back();
    std::vector<std::int32_t> index(4 * n);
    const auto at = [](const std::vector<std::int64_t>& values, std::int64_t v) {
        return static_cast<std::int32_t>(std::lower_bound(values.begin(), values.end(), v) - values.begin());
    };
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t* b = boxes + 4 * k;
        index[4 * k] = at(xs, b[0]);
        index[4 * k + 1] = at(ys, b[1]);
        index[4 * k + 2] = at(xs, b[2]);
        index[4 * k + 3] = at(ys, b[3]);
    }
    std::vector<std::int32_t> corners;
    std::uint64_t pinches = 0;
    const char* host_mode = std::getenv("DAVINCI_LANE_UNION_HOST");
    if (host_mode != nullptr && std::string(host_mode) == "1") {
        host_union_corners(index.data(), n, nx, ny, corners, pinches);
    } else {
        std::string reason;
        if (!checks::lane::merge_union_corners(static_cast<std::int64_t>(n), index.data(), nx, ny, corners, pinches,
                                                reason)) {
            return give_back();
        }
    }
    std::vector<WalkedRing> rings;
    if (pinches != 0 || !walk_rings(corners, 2, rings) || rings.empty() || rings[0].hole ||
        (rings.size() == 2 && !rings[1].hole)) {
        return give_back();
    }
    // the outer, then its hole: the hole's parent and owner the outer, the outer its own owner
    const auto base = static_cast<std::int32_t>(out.paths.size());
    for (std::size_t t = 0; t < rings.size(); ++t) {
        Clipper2Lib::Path64 path;
        path.reserve(rings[t].corners.size());
        for (const std::uint32_t k : rings[t].corners) {
            path.emplace_back(xs[static_cast<std::size_t>(corners[4 * static_cast<std::size_t>(k)])],
                              ys[static_cast<std::size_t>(corners[4 * static_cast<std::size_t>(k) + 1])]);
        }
        out.paths.push_back(std::move(path));
        out.parent_idx.push_back(t == 0 ? -1 : base);
        out.owner_idx.push_back(base);
    }
    checks::lane::count_merge_union(true);
    return true;
}

}  // namespace davinci::bridge
