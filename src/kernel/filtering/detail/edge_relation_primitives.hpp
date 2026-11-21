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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace davinci::filtering::detail {

using I128 = __int128_t;

// Exact 2D orientation predicate (b - a) x (c - a). Sign indicates which side
// of line AB point C lies on; zero iff collinear. Operands are int64
// differences so the product fits comfortably in __int128 for any 32-bit GDS
// coordinate.
inline I128 orient_i64(
    int64_t ax, int64_t ay,
    int64_t bx, int64_t by,
    int64_t cx, int64_t cy
) {
    return (static_cast<I128>(bx) - static_cast<I128>(ax)) *
               (static_cast<I128>(cy) - static_cast<I128>(ay)) -
           (static_cast<I128>(by) - static_cast<I128>(ay)) *
               (static_cast<I128>(cx) - static_cast<I128>(ax));
}

inline bool count_in_range(int64_t count, int64_t min_count, int64_t max_count) {
    return count >= min_count && count <= max_count;
}

// Axis-aligned bbox in int64 coords. `valid` doubles as a "first iteration"
// sentinel for callers that grow a bbox over a point set; edge_bbox64 and
// segment_bbox always return valid=true so callers needing the sentinel
// behavior should default-construct a BBox64 first.
struct BBox64 {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    bool valid = false;
};

// Line segment in int64 coords. Shared between edge-edge and edge-polygon
// spatial indexes; both store their boundary segments as Segment64.
struct Segment64 {
    int64_t ax = 0;
    int64_t ay = 0;
    int64_t bx = 0;
    int64_t by = 0;
};

inline BBox64 edge_bbox64(int32_t x1, int32_t y1, int32_t x2, int32_t y2) {
    return BBox64{
        std::min<int64_t>(x1, x2),
        std::min<int64_t>(y1, y2),
        std::max<int64_t>(x1, x2),
        std::max<int64_t>(y1, y2),
        true,
    };
}

inline BBox64 segment_bbox(const Segment64& s) {
    return BBox64{
        std::min(s.ax, s.bx),
        std::min(s.ay, s.by),
        std::max(s.ax, s.bx),
        std::max(s.ay, s.by),
        true,
    };
}

inline bool segment_bbox_overlaps(const Segment64& s, const BBox64& q) {
    const BBox64 sb = segment_bbox(s);
    return !(sb.max_x < q.min_x || q.max_x < sb.min_x ||
             sb.max_y < q.min_y || q.max_y < sb.min_y);
}

// Geometry of a uniform spatial grid: world bounds, cell size, and per-axis
// cell counts. Owns no cell storage -- callers attach their own CellGrid(s).
// Shared between EdgeSpatialIndex (single grid) and PolyBoundaryIndex
// (separate seg_grid + ring_grid sharing one geometry).
struct UniformGridGeometry {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    int64_t cell_size = 1;
    int nx = 1;
    int ny = 1;

    bool query_intersects(const BBox64& q) const {
        return !(q.max_x < min_x || q.max_y < min_y || q.min_x > max_x || q.min_y > max_y);
    }

    // Invokes cb(cell_idx) for every grid cell overlapping the query bbox.
    template <typename Callback>
    void walk_bbox_cells(
        int64_t bmin_x, int64_t bmin_y,
        int64_t bmax_x, int64_t bmax_y,
        Callback&& cb
    ) const {
        if (bmin_x > bmax_x || bmin_y > bmax_y) return;
        // Clamp before subtracting the grid origin. Queries may be expanded
        // with saturating arithmetic, so subtracting INT64_MIN directly from
        // an ordinary layout coordinate would otherwise overflow before the
        // cell indices themselves are clamped.
        bmin_x = std::max(min_x, std::min(bmin_x, max_x));
        bmax_x = std::max(min_x, std::min(bmax_x, max_x));
        bmin_y = std::max(min_y, std::min(bmin_y, max_y));
        bmax_y = std::max(min_y, std::min(bmax_y, max_y));
        int ix0 = static_cast<int>((bmin_x - min_x) / cell_size);
        int ix1 = static_cast<int>((bmax_x - min_x) / cell_size);
        int iy0 = static_cast<int>((bmin_y - min_y) / cell_size);
        int iy1 = static_cast<int>((bmax_y - min_y) / cell_size);
        ix0 = std::max(0, std::min(ix0, nx - 1));
        ix1 = std::max(0, std::min(ix1, nx - 1));
        iy0 = std::max(0, std::min(iy0, ny - 1));
        iy1 = std::max(0, std::min(iy1, ny - 1));
        for (int gy = iy0; gy <= iy1; ++gy) {
            const int row_base = gy * nx;
            for (int gx = ix0; gx <= ix1; ++gx) {
                cb(static_cast<size_t>(row_base + gx));
            }
        }
    }
};

// Returns true if (px, py) lies within the closed bbox of segment AB.
inline bool point_on_segment_bbox(
    int64_t px, int64_t py,
    int64_t ax, int64_t ay, int64_t bx, int64_t by
) {
    return px >= std::min(ax, bx) && px <= std::max(ax, bx) &&
           py >= std::min(ay, by) && py <= std::max(ay, by);
}

// Overlap test for collinear segments on AB's dominant axis; allow_touch picks <= (Interacting) vs < (Outside).
inline bool collinear_overlap_on_dominant_axis(
    int64_t ax, int64_t ay, int64_t bx, int64_t by,
    int64_t cx, int64_t cy, int64_t dx, int64_t dy,
    bool allow_touch
) {
    int64_t a0, a1, c0, c1;
    if (std::llabs(bx - ax) >= std::llabs(by - ay)) {
        a0 = std::min(ax, bx); a1 = std::max(ax, bx);
        c0 = std::min(cx, dx); c1 = std::max(cx, dx);
    } else {
        a0 = std::min(ay, by); a1 = std::max(ay, by);
        c0 = std::min(cy, dy); c1 = std::max(cy, dy);
    }
    const int64_t lo = std::max(a0, c0);
    const int64_t hi = std::min(a1, c1);
    return allow_touch ? lo <= hi : lo < hi;
}

// Returns true if segments AB and CD share any point including endpoint-only touches.
inline bool edges_share_any_point_i64(
    int64_t ax, int64_t ay,
    int64_t bx, int64_t by,
    int64_t cx, int64_t cy,
    int64_t dx, int64_t dy
) {
    if (ax == bx && ay == by) {
        if (cx == dx && cy == dy) return ax == cx && ay == cy;
        if (orient_i64(cx, cy, dx, dy, ax, ay) != 0) return false;
        return point_on_segment_bbox(ax, ay, cx, cy, dx, dy);
    }
    if (cx == dx && cy == dy) {
        if (orient_i64(ax, ay, bx, by, cx, cy) != 0) return false;
        return point_on_segment_bbox(cx, cy, ax, ay, bx, by);
    }

    const I128 o1 = orient_i64(ax, ay, bx, by, cx, cy);
    const I128 o2 = orient_i64(ax, ay, bx, by, dx, dy);

    if (o1 == 0 && o2 == 0) {
        return collinear_overlap_on_dominant_axis(
            ax, ay, bx, by, cx, cy, dx, dy, /*allow_touch=*/true);
    }
    if ((o1 > 0 && o2 > 0) || (o1 < 0 && o2 < 0)) return false;
    if (o1 == 0) return point_on_segment_bbox(cx, cy, ax, ay, bx, by);
    if (o2 == 0) return point_on_segment_bbox(dx, dy, ax, ay, bx, by);

    const I128 o3 = orient_i64(cx, cy, dx, dy, ax, ay);
    const I128 o4 = orient_i64(cx, cy, dx, dy, bx, by);
    if ((o3 > 0 && o4 > 0) || (o3 < 0 && o4 < 0)) return false;
    if (o3 == 0) return point_on_segment_bbox(ax, ay, cx, cy, dx, dy);
    if (o4 == 0) return point_on_segment_bbox(bx, by, cx, cy, dx, dy);
    return true;
}

// CSR-style spatial grid: flat offsets[] points into entries[]. Each cell owns
// the slice entries[offsets[c] .. offsets[c+1]].
struct CellGrid {
    std::vector<uint32_t> offsets;
    std::vector<int32_t> entries;

    void clear() {
        offsets.clear();
        entries.clear();
    }

    bool empty() const {
        return offsets.size() <= 1u || entries.empty();
    }
};

// Epoch-based "seen" mask: stamps an entry on first sighting so subsequent
// queries on the same edge skip already-collected candidates in O(1) without
// resetting the buffer across edges. Wrap of the epoch counter only matters
// after ~4 billion queries and is handled by the begin_query() reset.
struct SeenEpoch {
    std::vector<uint32_t> stamps;
    uint32_t epoch = 0;

    void reset_size(size_t n) {
        if (stamps.size() != n) {
            stamps.assign(n, 0u);
            epoch = 0;
        }
    }

    void begin_query() {
        ++epoch;
        if (epoch == 0) {
            std::fill(stamps.begin(), stamps.end(), 0u);
            epoch = 1;
        }
    }

    bool mark(size_t idx) {
        if (idx >= stamps.size()) return false;
        if (stamps[idx] == epoch) return false;
        stamps[idx] = epoch;
        return true;
    }
};

} // namespace davinci::filtering::detail
