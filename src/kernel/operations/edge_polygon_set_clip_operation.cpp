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

#include "operations/edge_polygon_set_clip_operation.hpp"

#include "api/edge_set.hpp"
#include "geometry/boolean_engine.hpp"
#include "io/stream_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr size_t kClipChunkEdges = 262144;
constexpr long double kParamEps = 1e-15L;

// Phase timing for edge/polygon clipping, enabled with DAVINCI_CLIP_PROF=1.
// The work splits across index builds and the per-group clip loop; attributing
// a slow run without this breakdown means guessing.
struct ClipProfiler {
    bool on;
    std::chrono::steady_clock::time_point last;

    ClipProfiler() : on(false), last(std::chrono::steady_clock::now()) {
        const char* v = std::getenv("DAVINCI_CLIP_PROF");
        on = v != nullptr && *v != '\0' && *v != '0';
    }

    void step(const char* tag) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - last).count();
        std::fprintf(stderr, "[CLIP-PROF] %-28s %8.2fs\n", tag, secs);
        std::fflush(stderr);
        last = now;
    }

    void note(const char* tag, size_t value) {
        if (!on) return;
        std::fprintf(stderr, "[CLIP-PROF] %-28s %8zu\n", tag, value);
        std::fflush(stderr);
    }
};

struct PathBBox {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    bool valid = false;
};

constexpr size_t kMaxGridCells = 4u * 1024u * 1024u;
constexpr size_t kGridInsertionSlack = 1024u * 1024u;

// Picks the cell size for a uniform grid over `count` shapes.
//
// Sizing from the layer extent alone (the old `sqrt(area) / 32`) yields a
// fixed ~32x32 grid no matter how many shapes are in it: on a chip-sized
// layer that is ~1k cells for ~200k rings, so every query scans thousands of
// unrelated shapes. Start from the density target instead (~1 shape per
// cell) and grow only while the cell table or the registration count exceeds
// its budget.
template <typename BBoxAt>
int64_t choose_grid_cell_size(
    int64_t span_x,
    int64_t span_y,
    size_t count,
    BBoxAt&& bbox_at) {
    const long double target_area =
        (static_cast<long double>(span_x) * static_cast<long double>(span_y)) /
        static_cast<long double>(std::max<size_t>(count, 1));
    int64_t cell = static_cast<int64_t>(std::sqrt(static_cast<double>(target_area)));
    if (cell < 1) {
        cell = 1;
    }

    const size_t max_insertions = 4u * count + kGridInsertionSlack;
    const int64_t max_span = std::max<int64_t>(span_x, span_y);

    while (true) {
        const size_t nx = static_cast<size_t>(span_x / cell) + 1u;
        const size_t ny = static_cast<size_t>(span_y / cell) + 1u;
        if (nx <= kMaxGridCells && ny <= kMaxGridCells && nx * ny <= kMaxGridCells) {
            size_t insertions = 0;
            bool within_budget = true;
            for (size_t i = 0; i < count; ++i) {
                const PathBBox& bb = bbox_at(i);
                if (!bb.valid) continue;
                const size_t w = static_cast<size_t>((bb.max_x - bb.min_x) / cell) + 1u;
                const size_t h = static_cast<size_t>((bb.max_y - bb.min_y) / cell) + 1u;
                insertions += w * h;
                if (insertions > max_insertions) {
                    within_budget = false;
                    break;
                }
            }
            if (within_budget) {
                return cell;
            }
        }
        if (cell >= max_span) {
            return cell;
        }
        cell *= 2;
    }
}

// Scanline index over one ring's segments, keyed by y.
//
// A segment can only affect `classify_point_against_ring_ld` if its y-range
// contains the query py: the winding test needs it to straddle py, and the
// on-boundary test needs its bbox to contain the point. Restricting to that
// set is therefore exact, not an approximation.
//
// Only worth building for rings large enough that a full scan hurts. On the
// IHP OTC design the Activ layer has 203,874 rings whose 99th percentile is
// 4 vertices -- and one ring of 1,008,388 vertices. Every gate group inside
// that ring's 279x238um bbox was walking a million vertices in long double
// per sub-segment, per edge (~0.2s each).
struct RingScanIndex {
    int64_t min_y = 0;
    int64_t bucket_h = 1;
    int32_t n_buckets = 0;
    std::vector<int64_t> starts;  // CSR over buckets
    std::vector<int32_t> items;   // index of segment's first vertex

    bool valid() const { return n_buckets > 0; }
};

constexpr size_t kRingScanIndexMinVertices = 512;

void build_ring_scan_index(const Clipper2Lib::Path64& ring, RingScanIndex& out) {
    const size_t n = ring.size();
    out = RingScanIndex{};
    if (n < kRingScanIndexMinVertices) {
        return;
    }

    int64_t lo = ring[0].y;
    int64_t hi = ring[0].y;
    for (const auto& p : ring) {
        lo = std::min<int64_t>(lo, p.y);
        hi = std::max<int64_t>(hi, p.y);
    }
    const int64_t span = std::max<int64_t>(1, hi - lo);

    // Aim at a handful of segments per bucket, and grow the bucket height
    // until the registrations fit their budget so a ring of tall segments
    // cannot blow the index up.
    int64_t bucket_h = std::max<int64_t>(1, span / static_cast<int64_t>(n / 4u + 1u));
    const size_t max_items = 4u * n + 1024u;
    int32_t n_buckets = 0;
    while (true) {
        const int64_t count = span / bucket_h + 1;
        if (count <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            size_t items = 0;
            bool ok = true;
            for (size_t i = 0; i < n; ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % n];
                const int64_t ylo = std::min<int64_t>(a.y, b.y);
                const int64_t yhi = std::max<int64_t>(a.y, b.y);
                items += static_cast<size_t>((yhi - ylo) / bucket_h) + 1u;
                if (items > max_items) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                n_buckets = static_cast<int32_t>(count);
                break;
            }
        }
        if (bucket_h >= span) {
            n_buckets = 1;
            break;
        }
        bucket_h *= 2;
    }

    out.min_y = lo;
    out.bucket_h = bucket_h;
    out.n_buckets = n_buckets;
    out.starts.assign(static_cast<size_t>(n_buckets) + 1u, 0);

    auto bucket_range = [&](size_t i, int32_t& b0, int32_t& b1) {
        const auto& a = ring[i];
        const auto& b = ring[(i + 1) % n];
        const int64_t ylo = std::min<int64_t>(a.y, b.y);
        const int64_t yhi = std::max<int64_t>(a.y, b.y);
        b0 = static_cast<int32_t>((ylo - lo) / bucket_h);
        b1 = static_cast<int32_t>((yhi - lo) / bucket_h);
        b0 = std::max(0, std::min(b0, n_buckets - 1));
        b1 = std::max(0, std::min(b1, n_buckets - 1));
    };

    for (size_t i = 0; i < n; ++i) {
        int32_t b0, b1;
        bucket_range(i, b0, b1);
        for (int32_t b = b0; b <= b1; ++b) {
            ++out.starts[static_cast<size_t>(b) + 1u];
        }
    }
    for (int32_t b = 0; b < n_buckets; ++b) {
        out.starts[static_cast<size_t>(b) + 1u] += out.starts[static_cast<size_t>(b)];
    }
    out.items.resize(static_cast<size_t>(out.starts[static_cast<size_t>(n_buckets)]));
    std::vector<int64_t> cursor(out.starts.begin(), out.starts.end() - 1);
    for (size_t i = 0; i < n; ++i) {
        int32_t b0, b1;
        bucket_range(i, b0, b1);
        for (int32_t b = b0; b <= b1; ++b) {
            out.items[static_cast<size_t>(cursor[static_cast<size_t>(b)]++)] =
                static_cast<int32_t>(i);
        }
    }
}

struct RegionGrid {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    int64_t cell_size = 1;
    int nx = 1;
    int ny = 1;
    // CSR cell table: cell c holds cell_items[cell_starts[c] .. cell_starts[c+1]).
    // A vector-of-vectors here means one heap allocation per cell, which the
    // density-sized grid would multiply by hundreds of thousands.
    std::vector<int64_t> cell_starts;
    std::vector<int32_t> cell_items;
    std::vector<PathBBox> bboxes;
    std::vector<int32_t> owners;
    // CSR sibling-ring lookup, replacing an unordered_map whose per-candidate
    // hash probe sat in the innermost query loop.
    std::vector<int64_t> owner_starts;
    std::vector<int32_t> owner_items;
    // Scanline indexes for the few rings large enough that a full vertex walk
    // dominates point classification. Stored sparsely: one entry per big ring,
    // not one object per ring -- a dense vector would allocate millions of
    // empty index objects on a layer of small rings.
    std::vector<int32_t> scan_index_rings;      // sorted ring ids
    std::vector<RingScanIndex> scan_index_data;

    const RingScanIndex* scan_index_for(size_t ring) const {
        if (scan_index_rings.empty()) return nullptr;
        const auto it = std::lower_bound(
            scan_index_rings.begin(), scan_index_rings.end(), static_cast<int32_t>(ring));
        if (it == scan_index_rings.end() || *it != static_cast<int32_t>(ring)) {
            return nullptr;
        }
        const size_t k = static_cast<size_t>(it - scan_index_rings.begin());
        return scan_index_data[k].valid() ? &scan_index_data[k] : nullptr;
    }

    bool empty() const { return cell_starts.empty(); }

    void build(const davinci::geometry::LayerPolygons& layer) {
        const auto& paths = layer.paths;
        const size_t n_paths = paths.size();
        if (n_paths > 0 && !layer.has_valid_topology()) {
            throw std::runtime_error("edge polygon-set clipping requires topology metadata for non-empty polygon_set");
        }

        bboxes.assign(n_paths, PathBBox{});
        owners.assign(n_paths, -1);
        cell_starts.clear();
        cell_items.clear();
        owner_starts.clear();
        owner_items.clear();
        scan_index_rings.clear();
        scan_index_data.clear();

        bool has_any = false;
        int64_t gmin_x = std::numeric_limits<int64_t>::max();
        int64_t gmin_y = std::numeric_limits<int64_t>::max();
        int64_t gmax_x = std::numeric_limits<int64_t>::min();
        int64_t gmax_y = std::numeric_limits<int64_t>::min();

        for (size_t i = 0; i < n_paths; ++i) {
            const auto& path = paths[i];
            if (path.size() < 3) continue;

            auto bounds = Clipper2Lib::GetBounds(path);
            bboxes[i] = PathBBox{bounds.left, bounds.top, bounds.right, bounds.bottom, true};

            int32_t owner = layer.owner_idx[i];
            if (owner < 0 || static_cast<size_t>(owner) >= n_paths) {
                owner = static_cast<int32_t>(i);
            }
            owners[i] = owner;

            if (!has_any) {
                has_any = true;
                gmin_x = bounds.left;
                gmin_y = bounds.top;
                gmax_x = bounds.right;
                gmax_y = bounds.bottom;
            } else {
                gmin_x = std::min(gmin_x, bounds.left);
                gmin_y = std::min(gmin_y, bounds.top);
                gmax_x = std::max(gmax_x, bounds.right);
                gmax_y = std::max(gmax_y, bounds.bottom);
            }
        }

        if (!has_any) {
            min_x = min_y = max_x = max_y = 0;
            cell_size = 1;
            nx = ny = 1;
            cell_starts.clear();
            cell_items.clear();
            owner_starts.clear();
            owner_items.clear();
            return;
        }

        min_x = gmin_x;
        min_y = gmin_y;
        max_x = gmax_x;
        max_y = gmax_y;

        const int64_t span_x = std::max<int64_t>(1, max_x - min_x);
        const int64_t span_y = std::max<int64_t>(1, max_y - min_y);
        cell_size = choose_grid_cell_size(
            span_x,
            span_y,
            n_paths,
            [this](size_t i) -> const PathBBox& { return bboxes[i]; }
        );
        nx = std::max<int>(1, static_cast<int>((span_x / cell_size) + 1));
        ny = std::max<int>(1, static_cast<int>((span_y / cell_size) + 1));

        const size_t cell_count = static_cast<size_t>(nx) * static_cast<size_t>(ny);

        // Two-pass CSR fill: count per cell, prefix-sum, then scatter.
        cell_starts.assign(cell_count + 1u, 0);
        auto cell_span = [&](const PathBBox& bb, int& ix0, int& ix1, int& iy0, int& iy1) {
            ix0 = static_cast<int>((bb.min_x - min_x) / cell_size);
            ix1 = static_cast<int>((bb.max_x - min_x) / cell_size);
            iy0 = static_cast<int>((bb.min_y - min_y) / cell_size);
            iy1 = static_cast<int>((bb.max_y - min_y) / cell_size);
            ix0 = std::max(0, std::min(ix0, nx - 1));
            ix1 = std::max(0, std::min(ix1, nx - 1));
            iy0 = std::max(0, std::min(iy0, ny - 1));
            iy1 = std::max(0, std::min(iy1, ny - 1));
        };

        for (size_t i = 0; i < n_paths; ++i) {
            const auto& bb = bboxes[i];
            if (!bb.valid) continue;
            int ix0, ix1, iy0, iy1;
            cell_span(bb, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                const int row_base = gy * nx;
                for (int gx = ix0; gx <= ix1; ++gx) {
                    ++cell_starts[static_cast<size_t>(row_base + gx) + 1u];
                }
            }
        }
        for (size_t c = 0; c < cell_count; ++c) {
            cell_starts[c + 1u] += cell_starts[c];
        }

        cell_items.resize(static_cast<size_t>(cell_starts[cell_count]));
        std::vector<int64_t> cursor(cell_starts.begin(), cell_starts.end() - 1);
        for (size_t i = 0; i < n_paths; ++i) {
            const auto& bb = bboxes[i];
            if (!bb.valid) continue;
            int ix0, ix1, iy0, iy1;
            cell_span(bb, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                const int row_base = gy * nx;
                for (int gx = ix0; gx <= ix1; ++gx) {
                    const size_t c = static_cast<size_t>(row_base + gx);
                    cell_items[static_cast<size_t>(cursor[c]++)] = static_cast<int32_t>(i);
                }
            }
        }

        // CSR owner -> sibling rings, keyed by owner ring index.
        owner_starts.assign(n_paths + 1u, 0);
        for (size_t i = 0; i < n_paths; ++i) {
            if (!bboxes[i].valid) continue;
            const int32_t owner = owners[i];
            if (owner < 0 || static_cast<size_t>(owner) >= n_paths) continue;
            ++owner_starts[static_cast<size_t>(owner) + 1u];
        }
        for (size_t i = 0; i < n_paths; ++i) {
            owner_starts[i + 1u] += owner_starts[i];
        }
        owner_items.resize(static_cast<size_t>(owner_starts[n_paths]));
        std::vector<int64_t> owner_cursor(owner_starts.begin(), owner_starts.end() - 1);
        for (size_t i = 0; i < n_paths; ++i) {
            if (!bboxes[i].valid) continue;
            const int32_t owner = owners[i];
            if (owner < 0 || static_cast<size_t>(owner) >= n_paths) continue;
            owner_items[static_cast<size_t>(owner_cursor[static_cast<size_t>(owner)]++)] =
                static_cast<int32_t>(i);
        }

        // Rings big enough to make a full vertex walk expensive get a scanline
        // index. There are very few, so collect their ids first and build only
        // those.
        for (size_t i = 0; i < n_paths; ++i) {
            if (paths[i].size() >= kRingScanIndexMinVertices) {
                scan_index_rings.push_back(static_cast<int32_t>(i));
            }
        }
        scan_index_data.resize(scan_index_rings.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t k = 0; k < static_cast<int64_t>(scan_index_rings.size()); ++k) {
            const size_t ring = static_cast<size_t>(scan_index_rings[static_cast<size_t>(k)]);
            build_ring_scan_index(paths[ring], scan_index_data[static_cast<size_t>(k)]);
        }
    }

    template <typename Callback>
    void for_each_candidate(
        int64_t qmin_x,
        int64_t qmin_y,
        int64_t qmax_x,
        int64_t qmax_y,
        Callback&& callback) const {
        if (cell_starts.empty()) return;
        if (qmax_x < min_x || qmax_y < min_y || qmin_x > max_x || qmin_y > max_y) {
            return;
        }

        int ix0 = static_cast<int>((qmin_x - min_x) / cell_size);
        int ix1 = static_cast<int>((qmax_x - min_x) / cell_size);
        int iy0 = static_cast<int>((qmin_y - min_y) / cell_size);
        int iy1 = static_cast<int>((qmax_y - min_y) / cell_size);

        ix0 = std::max(0, std::min(ix0, nx - 1));
        ix1 = std::max(0, std::min(ix1, nx - 1));
        iy0 = std::max(0, std::min(iy0, ny - 1));
        iy1 = std::max(0, std::min(iy1, ny - 1));

        for (int gy = iy0; gy <= iy1; ++gy) {
            const int row_base = gy * nx;
            for (int gx = ix0; gx <= ix1; ++gx) {
                const size_t c = static_cast<size_t>(row_base + gx);
                const int64_t lo = cell_starts[c];
                const int64_t hi = cell_starts[c + 1u];
                for (int64_t k = lo; k < hi; ++k) {
                    callback(cell_items[static_cast<size_t>(k)]);
                }
            }
        }
    }
};

// A segment's bbox is derivable from its endpoints; storing it would add 40
// bytes to every segment (~73 MB on a chip-sized Activ layer) for arithmetic
// the query already has to do.
struct SegmentRef {
    Clipper2Lib::Point64 a;
    Clipper2Lib::Point64 b;
};

inline PathBBox segment_bbox(const SegmentRef& seg) {
    return PathBBox{
        std::min<int64_t>(seg.a.x, seg.b.x),
        std::min<int64_t>(seg.a.y, seg.b.y),
        std::max<int64_t>(seg.a.x, seg.b.x),
        std::max<int64_t>(seg.a.y, seg.b.y),
        true
    };
}

struct SegmentGrid {
    int64_t min_x = 0;
    int64_t min_y = 0;
    int64_t max_x = 0;
    int64_t max_y = 0;
    int64_t cell_size = 1;
    int nx = 1;
    int ny = 1;
    std::vector<SegmentRef> segments;
    std::vector<int64_t> cell_starts;
    std::vector<int32_t> cell_items;

    bool empty() const { return cell_starts.empty(); }

    void build(
        const davinci::geometry::LayerPolygons& layer,
        const RegionGrid& ring_grid) {
        segments.clear();
        cell_starts.clear();
        cell_items.clear();

        if (ring_grid.empty()) {
            min_x = min_y = max_x = max_y = 0;
            cell_size = 1;
            nx = ny = 1;
            return;
        }

        min_x = ring_grid.min_x;
        min_y = ring_grid.min_y;
        max_x = ring_grid.max_x;
        max_y = ring_grid.max_y;
        const int64_t span_x = std::max<int64_t>(1, max_x - min_x);
        const int64_t span_y = std::max<int64_t>(1, max_y - min_y);

        size_t segment_estimate = 0;
        for (const auto& ring : layer.paths) {
            if (ring.size() >= 2) segment_estimate += ring.size();
        }
        segments.reserve(segment_estimate);

        for (const auto& ring : layer.paths) {
            const size_t n = ring.size();
            if (n < 2) continue;
            for (size_t i = 0; i < n; ++i) {
                const auto& a = ring[i];
                const auto& b = ring[(i + 1) % n];
                if (a.x == b.x && a.y == b.y) continue;
                segments.push_back(SegmentRef{a, b});
            }
        }

        // Sized from segment density rather than inherited from the ring grid:
        // segments outnumber rings several-fold, so the ring cell size leaves
        // the segment index far coarser than its own population warrants.
        cell_size = choose_grid_cell_size(
            span_x,
            span_y,
            segments.size(),
            [this](size_t i) -> PathBBox {
                return segment_bbox(segments[i]);
            }
        );
        nx = std::max<int>(1, static_cast<int>((span_x / cell_size) + 1));
        ny = std::max<int>(1, static_cast<int>((span_y / cell_size) + 1));

        const size_t cell_count = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        cell_starts.assign(cell_count + 1u, 0);

        auto cell_span = [&](const PathBBox& bb, int& ix0, int& ix1, int& iy0, int& iy1) {
            ix0 = static_cast<int>((bb.min_x - min_x) / cell_size);
            ix1 = static_cast<int>((bb.max_x - min_x) / cell_size);
            iy0 = static_cast<int>((bb.min_y - min_y) / cell_size);
            iy1 = static_cast<int>((bb.max_y - min_y) / cell_size);
            ix0 = std::max(0, std::min(ix0, nx - 1));
            ix1 = std::max(0, std::min(ix1, nx - 1));
            iy0 = std::max(0, std::min(iy0, ny - 1));
            iy1 = std::max(0, std::min(iy1, ny - 1));
        };

        for (const auto& seg : segments) {
            const PathBBox bb = segment_bbox(seg);
            int ix0, ix1, iy0, iy1;
            cell_span(bb, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                const int row_base = gy * nx;
                for (int gx = ix0; gx <= ix1; ++gx) {
                    ++cell_starts[static_cast<size_t>(row_base + gx) + 1u];
                }
            }
        }
        for (size_t c = 0; c < cell_count; ++c) {
            cell_starts[c + 1u] += cell_starts[c];
        }

        cell_items.resize(static_cast<size_t>(cell_starts[cell_count]));
        std::vector<int64_t> cursor(cell_starts.begin(), cell_starts.end() - 1);
        for (size_t s = 0; s < segments.size(); ++s) {
            const PathBBox bb = segment_bbox(segments[s]);
            int ix0, ix1, iy0, iy1;
            cell_span(bb, ix0, ix1, iy0, iy1);
            for (int gy = iy0; gy <= iy1; ++gy) {
                const int row_base = gy * nx;
                for (int gx = ix0; gx <= ix1; ++gx) {
                    const size_t c = static_cast<size_t>(row_base + gx);
                    cell_items[static_cast<size_t>(cursor[c]++)] = static_cast<int32_t>(s);
                }
            }
        }
    }

    template <typename Callback>
    void for_each_candidate(
        int64_t qmin_x,
        int64_t qmin_y,
        int64_t qmax_x,
        int64_t qmax_y,
        Callback&& callback) const {
        if (cell_starts.empty()) return;
        if (qmax_x < min_x || qmax_y < min_y || qmin_x > max_x || qmin_y > max_y) {
            return;
        }

        int ix0 = static_cast<int>((qmin_x - min_x) / cell_size);
        int ix1 = static_cast<int>((qmax_x - min_x) / cell_size);
        int iy0 = static_cast<int>((qmin_y - min_y) / cell_size);
        int iy1 = static_cast<int>((qmax_y - min_y) / cell_size);

        ix0 = std::max(0, std::min(ix0, nx - 1));
        ix1 = std::max(0, std::min(ix1, nx - 1));
        iy0 = std::max(0, std::min(iy0, ny - 1));
        iy1 = std::max(0, std::min(iy1, ny - 1));

        for (int gy = iy0; gy <= iy1; ++gy) {
            const int row_base = gy * nx;
            for (int gx = ix0; gx <= ix1; ++gx) {
                const size_t c = static_cast<size_t>(row_base + gx);
                const int64_t lo = cell_starts[c];
                const int64_t hi = cell_starts[c + 1u];
                for (int64_t k = lo; k < hi; ++k) {
                    callback(cell_items[static_cast<size_t>(k)]);
                }
            }
        }
    }
};

enum class PointFillRelation : uint8_t {
    Outside,
    Inside,
    OnBoundary,
};

inline bool mode_keeps_relation(
    davinci::operations::EdgePolygonSetClipMode mode,
    PointFillRelation relation) {
    switch (mode) {
        case davinci::operations::EdgePolygonSetClipMode::InsideOnly:
            return relation == PointFillRelation::Inside;
        case davinci::operations::EdgePolygonSetClipMode::InsideOrBoundary:
            return relation == PointFillRelation::Inside ||
                   relation == PointFillRelation::OnBoundary;
        case davinci::operations::EdgePolygonSetClipMode::OutsideOnly:
            return relation == PointFillRelation::Outside;
        case davinci::operations::EdgePolygonSetClipMode::OutsideOrBoundary:
            return relation == PointFillRelation::Outside ||
                   relation == PointFillRelation::OnBoundary;
    }
    return false;
}

inline int32_t round_to_int32(long double value) {
    const long long rounded = std::llround(value);
    if (rounded < static_cast<long long>(std::numeric_limits<int32_t>::min())) {
        return std::numeric_limits<int32_t>::min();
    }
    if (rounded > static_cast<long long>(std::numeric_limits<int32_t>::max())) {
        return std::numeric_limits<int32_t>::max();
    }
    return static_cast<int32_t>(rounded);
}

inline void emit_edge_to_buffers(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    int32_t polygon_id,
    std::vector<int32_t>& out_coords,
    std::vector<int32_t>* out_ids) {
    out_coords.push_back(x1);
    out_coords.push_back(y1);
    out_coords.push_back(x2);
    out_coords.push_back(y2);
    if (out_ids) {
        out_ids->push_back(polygon_id);
    }
}

inline bool bboxes_overlap(const PathBBox& a, const PathBBox& b) {
    if (!a.valid || !b.valid) return false;
    return !(a.max_x < b.min_x || b.max_x < a.min_x ||
             a.max_y < b.min_y || b.max_y < a.min_y);
}

inline int orient_sign_i128(
    const Clipper2Lib::Point64& a,
    const Clipper2Lib::Point64& b,
    const Clipper2Lib::Point64& c) {
    const __int128 abx = static_cast<__int128>(b.x) - static_cast<__int128>(a.x);
    const __int128 aby = static_cast<__int128>(b.y) - static_cast<__int128>(a.y);
    const __int128 acx = static_cast<__int128>(c.x) - static_cast<__int128>(a.x);
    const __int128 acy = static_cast<__int128>(c.y) - static_cast<__int128>(a.y);
    const __int128 cross = abx * acy - aby * acx;
    if (cross > 0) return 1;
    if (cross < 0) return -1;
    return 0;
}

inline bool on_segment_i64(
    const Clipper2Lib::Point64& a,
    const Clipper2Lib::Point64& b,
    const Clipper2Lib::Point64& p) {
    const int64_t min_x = std::min(a.x, b.x);
    const int64_t max_x = std::max(a.x, b.x);
    const int64_t min_y = std::min(a.y, b.y);
    const int64_t max_y = std::max(a.y, b.y);
    return p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y;
}

inline bool segment_bbox_overlap_i64(
    const Clipper2Lib::Point64& a,
    const Clipper2Lib::Point64& b,
    const Clipper2Lib::Point64& c,
    const Clipper2Lib::Point64& d) {
    const int64_t ab_min_x = std::min(a.x, b.x);
    const int64_t ab_max_x = std::max(a.x, b.x);
    const int64_t ab_min_y = std::min(a.y, b.y);
    const int64_t ab_max_y = std::max(a.y, b.y);
    const int64_t cd_min_x = std::min(c.x, d.x);
    const int64_t cd_max_x = std::max(c.x, d.x);
    const int64_t cd_min_y = std::min(c.y, d.y);
    const int64_t cd_max_y = std::max(c.y, d.y);
    return !(ab_max_x < cd_min_x || cd_max_x < ab_min_x ||
             ab_max_y < cd_min_y || cd_max_y < ab_min_y);
}

inline PathBBox edge_bbox(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2) {
    return PathBBox{
        std::min<int64_t>(x1, x2),
        std::min<int64_t>(y1, y2),
        std::max<int64_t>(x1, x2),
        std::max<int64_t>(y1, y2),
        true
    };
}

// Collects candidate rings for a query bbox.
//
// Dedup is query-local (sort + unique on the small result) rather than a
// population-sized stamp array. A stamp array costs one slot per ring *per
// thread*: on a 4.5M-ring layer that is ~18MB/thread for rings and ~72MB for
// segments, which dwarfs the results it protects.
void collect_candidate_rings(
    const RegionGrid& grid,
    const PathBBox& query_bbox,
    std::vector<int32_t>& out_indices) {
    out_indices.clear();
    if (!query_bbox.valid || grid.empty()) return;

    const size_t ring_count = grid.bboxes.size();
    grid.for_each_candidate(
        query_bbox.min_x,
        query_bbox.min_y,
        query_bbox.max_x,
        query_bbox.max_y,
        [&](int32_t ring_idx) {
            const size_t r = static_cast<size_t>(ring_idx);
            if (r >= ring_count) return;
            if (!bboxes_overlap(query_bbox, grid.bboxes[r])) {
                return;
            }
            out_indices.push_back(ring_idx);
            if (r >= grid.owners.size()) return;
            int32_t owner = grid.owners[r];
            if (owner < 0 || static_cast<size_t>(owner) + 1u >= grid.owner_starts.size()) return;
            const int64_t lo = grid.owner_starts[static_cast<size_t>(owner)];
            const int64_t hi = grid.owner_starts[static_cast<size_t>(owner) + 1u];
            for (int64_t k = lo; k < hi; ++k) {
                const int32_t owner_ring = grid.owner_items[static_cast<size_t>(k)];
                const size_t owner_r = static_cast<size_t>(owner_ring);
                if (owner_r >= ring_count) continue;
                if (!bboxes_overlap(query_bbox, grid.bboxes[owner_r])) continue;
                out_indices.push_back(owner_ring);
            }
        }
    );
    std::sort(out_indices.begin(), out_indices.end());
    out_indices.erase(
        std::unique(out_indices.begin(), out_indices.end()), out_indices.end());
}

void collect_candidate_segments(
    const SegmentGrid& grid,
    const PathBBox& query_bbox,
    std::vector<int32_t>& out_indices) {
    out_indices.clear();
    if (!query_bbox.valid || grid.empty()) return;

    const size_t segment_count = grid.segments.size();
    grid.for_each_candidate(
        query_bbox.min_x,
        query_bbox.min_y,
        query_bbox.max_x,
        query_bbox.max_y,
        [&](int32_t seg_idx) {
            if (seg_idx < 0) return;
            const size_t sg = static_cast<size_t>(seg_idx);
            if (sg >= segment_count) return;
            if (!bboxes_overlap(query_bbox, segment_bbox(grid.segments[sg]))) {
                return;
            }
            out_indices.push_back(seg_idx);
        }
    );
    std::sort(out_indices.begin(), out_indices.end());
    out_indices.erase(
        std::unique(out_indices.begin(), out_indices.end()), out_indices.end());
}

inline bool point_on_segment_ld(
    long double px,
    long double py,
    const Clipper2Lib::Point64& a,
    const Clipper2Lib::Point64& b) {
    const long double ax = static_cast<long double>(a.x);
    const long double ay = static_cast<long double>(a.y);
    const long double bx = static_cast<long double>(b.x);
    const long double by = static_cast<long double>(b.y);
    const long double dx = bx - ax;
    const long double dy = by - ay;
    const long double cross = (px - ax) * dy - (py - ay) * dx;
    const long double tol = 1e-12L * (std::abs(dx) + std::abs(dy) + 1.0L);
    if (std::abs(cross) > tol) return false;

    const long double min_x = std::min(ax, bx) - tol;
    const long double max_x = std::max(ax, bx) + tol;
    const long double min_y = std::min(ay, by) - tol;
    const long double max_y = std::max(ay, by) + tol;
    return px >= min_x && px <= max_x && py >= min_y && py <= max_y;
}

PointFillRelation classify_point_against_ring_ld(
    long double px,
    long double py,
    const Clipper2Lib::Path64& ring,
    const RingScanIndex* scan_index = nullptr) {
    if (ring.size() < 3) {
        return PointFillRelation::Outside;
    }

    int winding = 0;
    const size_t n = ring.size();

    if (scan_index != nullptr && scan_index->valid()) {
        // Same rule as the full scan below, over the only segments that can
        // contribute: those whose y-range covers py.
        const long double rel = py - static_cast<long double>(scan_index->min_y);
        if (rel < 0.0L) {
            return PointFillRelation::Outside;
        }
        const int64_t bucket_i =
            static_cast<int64_t>(rel / static_cast<long double>(scan_index->bucket_h));
        if (bucket_i < 0 || bucket_i >= scan_index->n_buckets) {
            return PointFillRelation::Outside;
        }
        const size_t b = static_cast<size_t>(bucket_i);
        const int64_t from = scan_index->starts[b];
        const int64_t to = scan_index->starts[b + 1u];
        for (int64_t k = from; k < to; ++k) {
            const size_t i = static_cast<size_t>(scan_index->items[static_cast<size_t>(k)]);
            const auto& a = ring[i];
            const auto& b_pt = ring[(i + 1) % n];
            if (a.x == b_pt.x && a.y == b_pt.y) continue;

            if (point_on_segment_ld(px, py, a, b_pt)) {
                return PointFillRelation::OnBoundary;
            }

            const long double ay = static_cast<long double>(a.y);
            const long double by = static_cast<long double>(b_pt.y);
            if (ay <= py) {
                if (by > py) {
                    const long double cross =
                        (static_cast<long double>(b_pt.x - a.x) * (py - ay)) -
                        (static_cast<long double>(b_pt.y - a.y) *
                         (px - static_cast<long double>(a.x)));
                    if (cross > 0.0L) {
                        ++winding;
                    }
                }
            } else if (by <= py) {
                const long double cross =
                    (static_cast<long double>(b_pt.x - a.x) * (py - ay)) -
                    (static_cast<long double>(b_pt.y - a.y) *
                     (px - static_cast<long double>(a.x)));
                if (cross < 0.0L) {
                    --winding;
                }
            }
        }
        return (winding == 0) ? PointFillRelation::Outside : PointFillRelation::Inside;
    }

    for (size_t i = 0; i < n; ++i) {
        const auto& a = ring[i];
        const auto& b = ring[(i + 1) % n];
        if (a.x == b.x && a.y == b.y) continue;

        if (point_on_segment_ld(px, py, a, b)) {
            return PointFillRelation::OnBoundary;
        }

        const long double ay = static_cast<long double>(a.y);
        const long double by = static_cast<long double>(b.y);
        if (ay <= py) {
            if (by > py) {
                const long double cross =
                    (static_cast<long double>(b.x - a.x) * (py - ay)) -
                    (static_cast<long double>(b.y - a.y) *
                     (px - static_cast<long double>(a.x)));
                if (cross > 0.0L) {
                    ++winding;
                }
            }
        } else if (by <= py) {
            const long double cross =
                (static_cast<long double>(b.x - a.x) * (py - ay)) -
                (static_cast<long double>(b.y - a.y) *
                 (px - static_cast<long double>(a.x)));
            if (cross < 0.0L) {
                --winding;
            }
        }
    }

    return (winding == 0) ? PointFillRelation::Outside : PointFillRelation::Inside;
}

// Classifies a point against the polygon set using a *point-local* ring query.
//
// This used to take a candidate list collected from the enclosing group's
// bbox. For a long metal wire over a dense region that list holds thousands
// of rings, every one of them re-tested on every classification, even though
// only the rings covering this single point can matter.
PointFillRelation classify_point_against_rings_ld(
    long double px,
    long double py,
    const davinci::geometry::LayerPolygons& polygon_set,
    const RegionGrid& grid,
    const std::vector<uint8_t>& ring_is_positive,
    std::vector<int32_t>& scratch_rings) {
    const int64_t ix = static_cast<int64_t>(std::floor(static_cast<double>(px)));
    const int64_t iy = static_cast<int64_t>(std::floor(static_cast<double>(py)));
    const PathBBox point_bb{ix, iy, ix + 1, iy + 1, true};
    collect_candidate_rings(grid, point_bb, scratch_rings);

    int32_t winding = 0;
    bool on_boundary = false;

    for (int32_t ridx : scratch_rings) {
        if (ridx < 0) continue;
        const size_t r = static_cast<size_t>(ridx);
        if (r >= polygon_set.paths.size() || r >= ring_is_positive.size() ||
            r >= grid.bboxes.size()) {
            continue;
        }

        const auto& bb = grid.bboxes[r];
        if (bb.valid) {
            if (px < static_cast<long double>(bb.min_x) ||
                px > static_cast<long double>(bb.max_x) ||
                py < static_cast<long double>(bb.min_y) ||
                py > static_cast<long double>(bb.max_y)) {
                continue;
            }
        }

        const RingScanIndex* scan = grid.scan_index_for(r);
        const auto pip =
            classify_point_against_ring_ld(px, py, polygon_set.paths[r], scan);
        if (pip == PointFillRelation::Outside) {
            continue;
        }
        if (pip == PointFillRelation::OnBoundary) {
            on_boundary = true;
        }
        winding += ring_is_positive[r] ? 1 : -1;
    }

    if (on_boundary) return PointFillRelation::OnBoundary;
    return (winding != 0) ? PointFillRelation::Inside : PointFillRelation::Outside;
}

inline void append_t(std::vector<long double>& ts, long double t) {
    if (!std::isfinite(static_cast<double>(t))) return;
    if (t < 0.0L) {
        if (t > -kParamEps) {
            t = 0.0L;
        } else {
            return;
        }
    }
    if (t > 1.0L) {
        if (t < 1.0L + kParamEps) {
            t = 1.0L;
        } else {
            return;
        }
    }
    ts.push_back(t);
}

inline long double project_t_for_point(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    const Clipper2Lib::Point64& p) {
    const int64_t dx = static_cast<int64_t>(x2) - static_cast<int64_t>(x1);
    const int64_t dy = static_cast<int64_t>(y2) - static_cast<int64_t>(y1);
    if (std::llabs(dx) >= std::llabs(dy)) {
        if (dx == 0) return 0.0L;
        return static_cast<long double>(static_cast<int64_t>(p.x) - static_cast<int64_t>(x1)) /
               static_cast<long double>(dx);
    }
    if (dy == 0) return 0.0L;
    return static_cast<long double>(static_cast<int64_t>(p.y) - static_cast<int64_t>(y1)) /
           static_cast<long double>(dy);
}

inline void add_collinear_overlap(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    const Clipper2Lib::Point64& c,
    const Clipper2Lib::Point64& d,
    std::vector<long double>& ts) {
    long double t0 = project_t_for_point(x1, y1, x2, y2, c);
    long double t1 = project_t_for_point(x1, y1, x2, y2, d);
    if (t1 < t0) {
        std::swap(t0, t1);
    }
    t0 = std::max<long double>(0.0L, t0);
    t1 = std::min<long double>(1.0L, t1);
    if ((t1 - t0) <= kParamEps) {
        return;
    }
    append_t(ts, t0);
    append_t(ts, t1);
}

inline void add_intersection_t(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    const Clipper2Lib::Point64& c,
    const Clipper2Lib::Point64& d,
    std::vector<long double>& ts) {
    const long double ax = static_cast<long double>(x1);
    const long double ay = static_cast<long double>(y1);
    const long double bx = static_cast<long double>(x2);
    const long double by = static_cast<long double>(y2);
    const long double cx = static_cast<long double>(c.x);
    const long double cy = static_cast<long double>(c.y);
    const long double dx = static_cast<long double>(d.x);
    const long double dy = static_cast<long double>(d.y);

    const long double r_x = bx - ax;
    const long double r_y = by - ay;
    const long double s_x = dx - cx;
    const long double s_y = dy - cy;
    const long double denom = r_x * s_y - r_y * s_x;
    if (std::abs(denom) <= 1e-18L) {
        return;
    }

    const long double qp_x = cx - ax;
    const long double qp_y = cy - ay;
    const long double t = (qp_x * s_y - qp_y * s_x) / denom;
    append_t(ts, t);
}

inline bool segment_hits_edge(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    const SegmentRef& seg) {
    const Clipper2Lib::Point64 a(x1, y1);
    const Clipper2Lib::Point64 b(x2, y2);
    if (!segment_bbox_overlap_i64(a, b, seg.a, seg.b)) {
        return false;
    }

    const int o1 = orient_sign_i128(a, b, seg.a);
    const int o2 = orient_sign_i128(a, b, seg.b);
    const int o3 = orient_sign_i128(seg.a, seg.b, a);
    const int o4 = orient_sign_i128(seg.a, seg.b, b);

    if (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0) {
        const long double t0 = project_t_for_point(x1, y1, x2, y2, seg.a);
        const long double t1 = project_t_for_point(x1, y1, x2, y2, seg.b);
        const long double lo = std::max<long double>(0.0L, std::min(t0, t1));
        const long double hi = std::min<long double>(1.0L, std::max(t0, t1));
        return (hi - lo) > kParamEps;
    }

    return ((o1 > 0) != (o2 > 0) && (o3 > 0) != (o4 > 0)) ||
           (o1 == 0 && on_segment_i64(a, b, seg.a)) ||
           (o2 == 0 && on_segment_i64(a, b, seg.b)) ||
           (o3 == 0 && on_segment_i64(seg.a, seg.b, a)) ||
           (o4 == 0 && on_segment_i64(seg.a, seg.b, b));
}

void interpolate_at_t(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    long double t,
    long double& out_x,
    long double& out_y) {
    const long double ax = static_cast<long double>(x1);
    const long double ay = static_cast<long double>(y1);
    out_x = ax + (static_cast<long double>(x2) - ax) * t;
    out_y = ay + (static_cast<long double>(y2) - ay) * t;
}

// A source edge contained by one polygon-boundary segment has the Boundary
// relation over its full positive-length span. Resolve that case before
// building split parameters or running point-in-polygon queries.
//
// Requiring one segment to cover both endpoints is deliberately conservative:
// adjacent collinear segments may cover the edge as a union, but proving that
// needs interval merging and remains on the generic exact path.
inline bool edge_is_covered_by_one_boundary_segment(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    const SegmentGrid& segment_grid,
    const std::vector<int32_t>& candidate_segments) {
    const Clipper2Lib::Point64 a(x1, y1);
    const Clipper2Lib::Point64 b(x2, y2);
    for (int32_t seg_idx : candidate_segments) {
        if (seg_idx < 0) continue;
        const size_t s = static_cast<size_t>(seg_idx);
        if (s >= segment_grid.segments.size()) continue;
        const auto& seg = segment_grid.segments[s];
        if (on_segment_i64(seg.a, seg.b, a) &&
            on_segment_i64(seg.a, seg.b, b)) {
            return true;
        }
    }
    return false;
}

void clip_single_edge_partition_with_candidates(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    int32_t polygon_id,
    const davinci::geometry::LayerPolygons& polygon_set,
    const RegionGrid& grid,
    const SegmentGrid& segment_grid,
    const std::vector<uint8_t>& ring_is_positive,
    std::vector<int32_t>& scratch_rings,
    std::vector<int32_t>& candidate_segments,
    std::vector<long double>& split_t,
    std::vector<int32_t>& inside_coords,
    std::vector<int32_t>* inside_ids,
    std::vector<int32_t>& outside_coords,
    std::vector<int32_t>* outside_ids) {
    if (x1 == x2 && y1 == y2) {
        return;
    }

    auto emit_whole_edge = [&](PointFillRelation relation) {
        if (relation == PointFillRelation::Inside) {
            emit_edge_to_buffers(
                x1,
                y1,
                x2,
                y2,
                polygon_id,
                inside_coords,
                inside_ids
            );
        } else {
            emit_edge_to_buffers(
                x1,
                y1,
                x2,
                y2,
                polygon_id,
                outside_coords,
                outside_ids
            );
        }
    };

    if (candidate_segments.empty()) {
        const long double mid_x =
            (static_cast<long double>(x1) + static_cast<long double>(x2)) * 0.5L;
        const long double mid_y =
            (static_cast<long double>(y1) + static_cast<long double>(y2)) * 0.5L;
        emit_whole_edge(
            classify_point_against_rings_ld(
                mid_x,
                mid_y,
                polygon_set,
                grid,
                ring_is_positive,
                scratch_rings
            )
        );
        return;
    }

    if (edge_is_covered_by_one_boundary_segment(
            x1, y1, x2, y2, segment_grid, candidate_segments)) {
        emit_whole_edge(PointFillRelation::OnBoundary);
        return;
    }

    split_t.clear();
    split_t.reserve(candidate_segments.size() * 2u + 2u);
    split_t.push_back(0.0L);
    split_t.push_back(1.0L);

    const Clipper2Lib::Point64 a(x1, y1);
    const Clipper2Lib::Point64 b(x2, y2);

    for (int32_t seg_idx : candidate_segments) {
        if (seg_idx < 0) continue;
        const size_t s = static_cast<size_t>(seg_idx);
        if (s >= segment_grid.segments.size()) continue;
        const auto& seg = segment_grid.segments[s];
        if (!segment_bbox_overlap_i64(a, b, seg.a, seg.b)) continue;

        const int o1 = orient_sign_i128(a, b, seg.a);
        const int o2 = orient_sign_i128(a, b, seg.b);
        const int o3 = orient_sign_i128(seg.a, seg.b, a);
        const int o4 = orient_sign_i128(seg.a, seg.b, b);

        if (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0) {
            add_collinear_overlap(x1, y1, x2, y2, seg.a, seg.b, split_t);
            continue;
        }

        const bool hits =
            ((o1 > 0) != (o2 > 0) && (o3 > 0) != (o4 > 0)) ||
            (o1 == 0 && on_segment_i64(a, b, seg.a)) ||
            (o2 == 0 && on_segment_i64(a, b, seg.b)) ||
            (o3 == 0 && on_segment_i64(seg.a, seg.b, a)) ||
            (o4 == 0 && on_segment_i64(seg.a, seg.b, b));
        if (!hits) continue;

        add_intersection_t(x1, y1, x2, y2, seg.a, seg.b, split_t);
    }

    std::sort(split_t.begin(), split_t.end());
    size_t out_count = 0;
    for (size_t i = 0; i < split_t.size(); ++i) {
        if (out_count == 0 ||
            std::abs(split_t[i] - split_t[out_count - 1u]) > kParamEps) {
            split_t[out_count++] = split_t[i];
        }
    }
    split_t.resize(out_count);
    if (split_t.size() < 2u) {
        return;
    }

    for (size_t i = 0; i + 1u < split_t.size(); ++i) {
        const long double t0 = split_t[i];
        const long double t1 = split_t[i + 1u];
        if ((t1 - t0) <= kParamEps) continue;

        const long double mid_t = (t0 + t1) * 0.5L;
        long double mid_x = 0.0L;
        long double mid_y = 0.0L;
        interpolate_at_t(x1, y1, x2, y2, mid_t, mid_x, mid_y);

        const auto relation = classify_point_against_rings_ld(
            mid_x,
            mid_y,
            polygon_set,
            grid,
            ring_is_positive,
            scratch_rings
        );

        long double sx = 0.0L;
        long double sy = 0.0L;
        long double ex = 0.0L;
        long double ey = 0.0L;
        interpolate_at_t(x1, y1, x2, y2, t0, sx, sy);
        interpolate_at_t(x1, y1, x2, y2, t1, ex, ey);

        const int32_t out_x1 = round_to_int32(sx);
        const int32_t out_y1 = round_to_int32(sy);
        const int32_t out_x2 = round_to_int32(ex);
        const int32_t out_y2 = round_to_int32(ey);
        if (out_x1 == out_x2 && out_y1 == out_y2) {
            continue;
        }

        if (relation == PointFillRelation::Inside) {
            emit_edge_to_buffers(
                out_x1,
                out_y1,
                out_x2,
                out_y2,
                polygon_id,
                inside_coords,
                inside_ids
            );
        } else {
            emit_edge_to_buffers(
                out_x1,
                out_y1,
                out_x2,
                out_y2,
                polygon_id,
                outside_coords,
                outside_ids
            );
        }
    }
}

bool clip_single_edge_with_candidates(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    int32_t polygon_id,
    const davinci::geometry::LayerPolygons& polygon_set,
    const RegionGrid& grid,
    const SegmentGrid& segment_grid,
    const std::vector<uint8_t>& ring_is_positive,
    davinci::operations::EdgePolygonSetClipMode mode,
    std::vector<int32_t>& scratch_rings,
    std::vector<int32_t>& candidate_segments,
    std::vector<long double>& split_t,
    std::vector<int32_t>& out_coords,
    std::vector<int32_t>* out_ids) {
    if (x1 == x2 && y1 == y2) {
        return false;
    }


    auto emit_whole_edge_if_kept = [&](PointFillRelation relation) -> bool {
        const bool keep = mode_keeps_relation(mode, relation);
        if (!keep) return false;
        out_coords.push_back(x1);
        out_coords.push_back(y1);
        out_coords.push_back(x2);
        out_coords.push_back(y2);
        if (out_ids) {
            out_ids->push_back(polygon_id);
        }
        return true;
    };

    if (candidate_segments.empty()) {
        const long double mid_x = (static_cast<long double>(x1) + static_cast<long double>(x2)) * 0.5L;
        const long double mid_y = (static_cast<long double>(y1) + static_cast<long double>(y2)) * 0.5L;
        const auto relation = classify_point_against_rings_ld(
            mid_x,
            mid_y,
            polygon_set,
            grid,
            ring_is_positive,
            scratch_rings
        );
        return emit_whole_edge_if_kept(relation);
    }

    if (edge_is_covered_by_one_boundary_segment(
            x1, y1, x2, y2, segment_grid, candidate_segments)) {
        return emit_whole_edge_if_kept(PointFillRelation::OnBoundary);
    }

    split_t.clear();
    split_t.reserve(candidate_segments.size() * 2u + 2u);
    split_t.push_back(0.0L);
    split_t.push_back(1.0L);

    const Clipper2Lib::Point64 a(x1, y1);
    const Clipper2Lib::Point64 b(x2, y2);

    for (int32_t seg_idx : candidate_segments) {
        if (seg_idx < 0) continue;
        const size_t s = static_cast<size_t>(seg_idx);
        if (s >= segment_grid.segments.size()) continue;
        const auto& seg = segment_grid.segments[s];
        if (!segment_bbox_overlap_i64(a, b, seg.a, seg.b)) continue;

        const int o1 = orient_sign_i128(a, b, seg.a);
        const int o2 = orient_sign_i128(a, b, seg.b);
        const int o3 = orient_sign_i128(seg.a, seg.b, a);
        const int o4 = orient_sign_i128(seg.a, seg.b, b);

        if (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0) {
            add_collinear_overlap(x1, y1, x2, y2, seg.a, seg.b, split_t);
            continue;
        }

        const bool hits =
            ((o1 > 0) != (o2 > 0) && (o3 > 0) != (o4 > 0)) ||
            (o1 == 0 && on_segment_i64(a, b, seg.a)) ||
            (o2 == 0 && on_segment_i64(a, b, seg.b)) ||
            (o3 == 0 && on_segment_i64(seg.a, seg.b, a)) ||
            (o4 == 0 && on_segment_i64(seg.a, seg.b, b));
        if (!hits) continue;

        add_intersection_t(x1, y1, x2, y2, seg.a, seg.b, split_t);
    }

    std::sort(split_t.begin(), split_t.end());
    size_t out_count = 0;
    for (size_t i = 0; i < split_t.size(); ++i) {
        if (out_count == 0 ||
            std::abs(split_t[i] - split_t[out_count - 1u]) > kParamEps) {
            split_t[out_count++] = split_t[i];
        }
    }
    split_t.resize(out_count);
    if (split_t.size() < 2u) {
        return false;
    }

    bool emitted = false;
    for (size_t i = 0; i + 1u < split_t.size(); ++i) {
        const long double t0 = split_t[i];
        const long double t1 = split_t[i + 1u];
        if ((t1 - t0) <= kParamEps) continue;

        const long double mid_t = (t0 + t1) * 0.5L;
        long double mid_x = 0.0L;
        long double mid_y = 0.0L;
        interpolate_at_t(x1, y1, x2, y2, mid_t, mid_x, mid_y);

        const auto relation = classify_point_against_rings_ld(
            mid_x,
            mid_y,
            polygon_set,
            grid,
            ring_is_positive,
            scratch_rings
        );
        const bool keep = mode_keeps_relation(mode, relation);
        if (!keep) continue;

        long double sx = 0.0L;
        long double sy = 0.0L;
        long double ex = 0.0L;
        long double ey = 0.0L;
        interpolate_at_t(x1, y1, x2, y2, t0, sx, sy);
        interpolate_at_t(x1, y1, x2, y2, t1, ex, ey);

        const int32_t out_x1 = round_to_int32(sx);
        const int32_t out_y1 = round_to_int32(sy);
        const int32_t out_x2 = round_to_int32(ex);
        const int32_t out_y2 = round_to_int32(ey);
        if (out_x1 == out_x2 && out_y1 == out_y2) {
            continue;
        }

        out_coords.push_back(out_x1);
        out_coords.push_back(out_y1);
        out_coords.push_back(out_x2);
        out_coords.push_back(out_y2);
        if (out_ids) {
            out_ids->push_back(polygon_id);
        }
        emitted = true;
    }

        return emitted;
    }

bool clip_single_edge(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    int32_t polygon_id,
    const davinci::geometry::LayerPolygons& polygon_set,
    const RegionGrid& grid,
    const SegmentGrid& segment_grid,
    const std::vector<uint8_t>& ring_is_positive,
    davinci::operations::EdgePolygonSetClipMode mode,
    std::vector<int32_t>& scratch_rings,
    std::vector<int32_t>& candidate_segments,
    std::vector<long double>& split_t,
    std::vector<int32_t>& out_coords,
    std::vector<int32_t>* out_ids) {
    if (x1 == x2 && y1 == y2) {
        return false;
    }

    const PathBBox query_bb = edge_bbox(x1, y1, x2, y2);
    collect_candidate_segments(segment_grid,
        query_bb,
        candidate_segments);
    return clip_single_edge_with_candidates(
        x1,
        y1,
        x2,
        y2,
        polygon_id,
        polygon_set,
        grid,
        segment_grid,
        ring_is_positive,
        mode,
        scratch_rings,
        candidate_segments,
        split_t,
        out_coords,
        out_ids
    );
}

void clip_single_edge_partition(
    int32_t x1,
    int32_t y1,
    int32_t x2,
    int32_t y2,
    int32_t polygon_id,
    const davinci::geometry::LayerPolygons& polygon_set,
    const RegionGrid& grid,
    const SegmentGrid& segment_grid,
    const std::vector<uint8_t>& ring_is_positive,
    std::vector<int32_t>& scratch_rings,
    std::vector<int32_t>& candidate_segments,
    std::vector<long double>& split_t,
    std::vector<int32_t>& inside_coords,
    std::vector<int32_t>* inside_ids,
    std::vector<int32_t>& outside_coords,
    std::vector<int32_t>* outside_ids) {
    if (x1 == x2 && y1 == y2) {
        return;
    }

    const PathBBox query_bb = edge_bbox(x1, y1, x2, y2);

    collect_candidate_segments(segment_grid,
        query_bb,
        candidate_segments);
    clip_single_edge_partition_with_candidates(
        x1,
        y1,
        x2,
        y2,
        polygon_id,
        polygon_set,
        grid,
        segment_grid,
        ring_is_positive,
        scratch_rings,
        candidate_segments,
        split_t,
        inside_coords,
        inside_ids,
        outside_coords,
        outside_ids
    );
}

struct EdgeGroupRingRange {
    size_t begin = 0;
    size_t end = 0;
};

struct EdgeGroup {
    size_t start = 0;
    size_t count = 0;
    int32_t polygon_id = -1;
    PathBBox bbox{};
};

// Splits a group's edge run into index ranges that each close a ring.
//
// Returns false when the edges do not chain into closed rings; the caller then
// falls back to per-edge clipping. Ranges are contiguous and cover every edge
// in the group, so degenerate (zero-length) edges stay with their ring.
//
// This replaces the old bulk "fully inside" mask, which asked the boolean
// engine to difference every group against the polygon set at once. That was
// unsafe: the engine collapses overlapping subjects and attributes each
// surviving fragment to a single group, so duplicate or overlapping groups
// were left marked fully inside and their edges were wrongly emitted.
bool split_group_into_ring_ranges(
    const int32_t* edge_coords,
    const EdgeGroup& group,
    std::vector<EdgeGroupRingRange>& ranges) {
    ranges.clear();
    if (group.count == 0) {
        return false;
    }

    size_t range_start = 0;
    bool ring_open = false;
    int32_t sx = 0, sy = 0, lx = 0, ly = 0;

    for (size_t i = 0; i < group.count; ++i) {
        const size_t off = (group.start + i) * 4u;
        const int32_t x1 = edge_coords[off];
        const int32_t y1 = edge_coords[off + 1u];
        const int32_t x2 = edge_coords[off + 2u];
        const int32_t y2 = edge_coords[off + 3u];
        if (x1 == x2 && y1 == y2) {
            continue;  // carried along with the ring it sits in
        }

        if (!ring_open) {
            sx = x1;
            sy = y1;
            lx = x2;
            ly = y2;
            ring_open = true;
        } else {
            if (x1 != lx || y1 != ly) {
                return false;
            }
            lx = x2;
            ly = y2;
        }

        if (lx == sx && ly == sy) {
            ranges.push_back(EdgeGroupRingRange{range_start, i + 1u});
            range_start = i + 1u;
            ring_open = false;
        }
    }

    if (ring_open || ranges.empty()) {
        return false;
    }
    if (range_start < group.count) {
        ranges.back().end = group.count;  // trailing degenerate edges
    }
    return true;
}

// True when any edge in [lo, hi) actually meets the polygon boundary. Each
// edge is bbox-filtered against the candidate list first, so edges that
// cannot touch the boundary cost a few integer compares instead of a full
// orientation test per candidate.
// True when any edge in [lo, hi) actually meets the polygon boundary.
//
// Queries the segment index with each edge's own bbox. Taking a group-wide
// candidate list instead made this O(edges x group candidates): a long metal
// wire's bbox covers thousands of contacts, none of which the individual
// edges can reach.
bool edge_range_hits_boundary(
    const int32_t* edge_coords,
    const EdgeGroup& group,
    size_t lo,
    size_t hi,
    const SegmentGrid& segment_grid,
    std::vector<int32_t>& scratch_segments,
    size_t& hit_edge) {
    hit_edge = hi;
    for (size_t i = lo; i < hi; ++i) {
        const size_t off = (group.start + i) * 4u;
        const int32_t x1 = edge_coords[off];
        const int32_t y1 = edge_coords[off + 1u];
        const int32_t x2 = edge_coords[off + 2u];
        const int32_t y2 = edge_coords[off + 3u];
        collect_candidate_segments(
            segment_grid, edge_bbox(x1, y1, x2, y2), scratch_segments);
        if (scratch_segments.empty()) continue;

        const Clipper2Lib::Point64 a(x1, y1);
        const Clipper2Lib::Point64 b(x2, y2);
        for (int32_t seg_idx : scratch_segments) {
            if (seg_idx < 0) continue;
            const size_t sidx = static_cast<size_t>(seg_idx);
            if (sidx >= segment_grid.segments.size()) continue;
            const auto& seg = segment_grid.segments[sidx];
            if (!segment_bbox_overlap_i64(a, b, seg.a, seg.b)) continue;
            if (segment_hits_edge(x1, y1, x2, y2, seg)) {
                hit_edge = i;
                return true;
            }
        }
    }
    return false;
}

} // namespace

namespace davinci::operations {

std::unique_ptr<api::EdgeSet> clip_edges_against_polygon_set(
    api::EdgeSet& source,
    const davinci::geometry::LayerPolygons& polygon_set,
    EdgePolygonSetClipMode mode
) {
    source.finalize_writes();

    if (source.size() == 0) {
        auto output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());
        output->finalize_writes();
        return output;
    }
    if (polygon_set.paths.empty()) {
        if (mode_keeps_relation(mode, PointFillRelation::Outside)) {
            return source.moved(0.0, 0.0);
        }
        auto output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());
        output->finalize_writes();
        return output;
    }

    auto output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());

    RegionGrid grid;
    grid.build(polygon_set);
    if (grid.empty()) {
        if (mode_keeps_relation(mode, PointFillRelation::Outside)) {
            return source.moved(0.0, 0.0);
        }
        output->finalize_writes();
        return output;
    }
    SegmentGrid segment_grid;
    segment_grid.build(polygon_set, grid);

    std::vector<uint8_t> ring_is_positive(polygon_set.paths.size(), 0);
    for (size_t i = 0; i < polygon_set.paths.size(); ++i) {
        if (polygon_set.paths[i].size() >= 3) {
            ring_is_positive[i] = static_cast<uint8_t>(Clipper2Lib::IsPositive(polygon_set.paths[i]));
        }
    }

    davinci::io::StreamReader edge_reader(source.path());
    const size_t edge_words = source.size() * 4u;
    if (edge_reader.size() < edge_words * sizeof(int32_t)) {
        throw std::runtime_error("edge polygon-set clipping encountered truncated edge cache");
    }
    const int32_t* edge_coords = reinterpret_cast<const int32_t*>(edge_reader.data());

    const bool has_poly_ids = source.has_poly_ids();
    const int32_t* poly_ids = nullptr;
    std::unique_ptr<davinci::io::StreamReader> ids_reader;
    if (has_poly_ids) {
        ids_reader = std::make_unique<davinci::io::StreamReader>(source.poly_ids_path());
        if (ids_reader->size() < source.size() * sizeof(int32_t)) {
            throw std::runtime_error("edge polygon-set clipping encountered truncated polygon-id cache");
        }
        poly_ids = reinterpret_cast<const int32_t*>(ids_reader->data());
    }

    const int thread_count =
#ifdef _OPENMP
        std::max(1, omp_get_max_threads());
#else
        1;
#endif

    if (has_poly_ids) {
        std::vector<EdgeGroup> groups;
        groups.reserve(source.size() / 4u + 1u);
        size_t edge_idx = 0;
        while (edge_idx < source.size()) {
            const int32_t polygon_id = poly_ids[edge_idx];
            const size_t start = edge_idx;
            PathBBox bbox{};
            while (edge_idx < source.size() && poly_ids[edge_idx] == polygon_id) {
                const size_t off = edge_idx * 4u;
                const PathBBox edge_bb = edge_bbox(
                    edge_coords[off],
                    edge_coords[off + 1u],
                    edge_coords[off + 2u],
                    edge_coords[off + 3u]
                );
                if (!bbox.valid) {
                    bbox = edge_bb;
                } else {
                    bbox.min_x = std::min(bbox.min_x, edge_bb.min_x);
                    bbox.min_y = std::min(bbox.min_y, edge_bb.min_y);
                    bbox.max_x = std::max(bbox.max_x, edge_bb.max_x);
                    bbox.max_y = std::max(bbox.max_y, edge_bb.max_y);
                }
                ++edge_idx;
            }
            groups.push_back(EdgeGroup{
                start,
                edge_idx - start,
                polygon_id,
                bbox,
            });
        }

        std::vector<std::vector<int32_t>> tls_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_ids(static_cast<size_t>(thread_count));

#pragma omp parallel
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            auto& local_coords = tls_coords[static_cast<size_t>(tid)];
            auto& local_ids = tls_ids[static_cast<size_t>(tid)];
            local_coords.reserve(source.size() * 2u / static_cast<size_t>(thread_count) + 1024u);
            local_ids.reserve(source.size() / static_cast<size_t>(thread_count) + 256u);

            std::vector<int32_t> candidate_rings;
            std::vector<int32_t> candidate_segments;
            std::vector<int32_t> edge_segments;
            std::vector<long double> split_t;
            std::vector<EdgeGroupRingRange> ring_ranges;

// Per-group cost is heavily skewed -- most groups are trivial, a small
// cluster dominates -- so a static split strands threads on stragglers
// while the rest idle. Dynamic chunks keep every thread fed.
#pragma omp for schedule(dynamic, 64)
            for (int64_t gi = 0; gi < static_cast<int64_t>(groups.size()); ++gi) {
                const auto& group = groups[static_cast<size_t>(gi)];

                auto clip_range = [&](size_t lo, size_t hi, size_t cached_edge) {
                    for (size_t k = lo; k < hi; ++k) {
                        const size_t edge_off = (group.start + k) * 4u;
                        const int32_t x1 = edge_coords[edge_off];
                        const int32_t y1 = edge_coords[edge_off + 1u];
                        const int32_t x2 = edge_coords[edge_off + 2u];
                        const int32_t y2 = edge_coords[edge_off + 3u];
                        // Query the segment index with this edge's own bbox.
                        // The group-wide list is a superset that every edge
                        // would otherwise rescan in full.
                        std::vector<int32_t>* segments = &candidate_segments;
                        if (k != cached_edge) {
                            collect_candidate_segments(segment_grid,
                                edge_bbox(x1, y1, x2, y2),
                                edge_segments);
                            segments = &edge_segments;
                        }
                        clip_single_edge_with_candidates(
                            x1, y1, x2, y2,
                            group.polygon_id,
                            polygon_set,
                            grid,
                            segment_grid,
                            ring_is_positive,
                            mode,
                            candidate_rings,
                            *segments,
                            split_t,
                            local_coords,
                            &local_ids
                        );
                    }
                };

                // A ring that never meets the boundary is uniformly inside or
                // outside, so a single point classification settles all of it.
                auto resolve_range = [&](size_t lo, size_t hi) {
                    size_t boundary_edge = hi;
                    if (!edge_range_hits_boundary(
                            edge_coords,
                            group,
                            lo,
                            hi,
                            segment_grid,
                            edge_segments,
                            boundary_edge)) {
                        const size_t off = (group.start + lo) * 4u;
                        const long double mid_x =
                            (static_cast<long double>(edge_coords[off]) +
                             static_cast<long double>(edge_coords[off + 2u])) * 0.5L;
                        const long double mid_y =
                            (static_cast<long double>(edge_coords[off + 1u]) +
                             static_cast<long double>(edge_coords[off + 3u])) * 0.5L;
                        const auto relation = classify_point_against_rings_ld(
                            mid_x, mid_y, polygon_set, grid, ring_is_positive, candidate_rings);
                        if (mode_keeps_relation(mode, relation)) {
                            for (size_t k = lo; k < hi; ++k) {
                                const size_t eo = (group.start + k) * 4u;
                                local_coords.push_back(edge_coords[eo]);
                                local_coords.push_back(edge_coords[eo + 1u]);
                                local_coords.push_back(edge_coords[eo + 2u]);
                                local_coords.push_back(edge_coords[eo + 3u]);
                                local_ids.push_back(group.polygon_id);
                            }
                        }
                        return;
                    }
                    // Reuse the candidates retained by the boundary probe for
                    // the edge that triggered the fallback to exact clipping.
                    candidate_segments = edge_segments;
                    clip_range(lo, hi, boundary_edge);
                };

                if (split_group_into_ring_ranges(edge_coords, group, ring_ranges)) {
                    for (const auto& r : ring_ranges) {
                        resolve_range(r.begin, r.end);
                    }
                } else {
                    // Edges that do not chain into rings have no shared
                    // interior, so one midpoint cannot speak for the group.
                    // Each edge must be clipped on its own.
                    clip_range(0, group.count, group.count);
                }
            }
        }

        for (int tid = 0; tid < thread_count; ++tid) {
            auto& coords = tls_coords[static_cast<size_t>(tid)];
            if (coords.empty()) continue;
            output->append_raw_edges(
                coords.data(),
                coords.size() / 4u,
                tls_ids[static_cast<size_t>(tid)].data()
            );
        }

        output->finalize_writes();
        return output;
    }

    for (size_t base = 0; base < source.size(); base += kClipChunkEdges) {
        const size_t chunk_edges = std::min(kClipChunkEdges, source.size() - base);
        std::vector<std::vector<int32_t>> tls_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_ids;
        if (has_poly_ids) {
            tls_ids.resize(static_cast<size_t>(thread_count));
        }

#pragma omp parallel
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            auto& local_coords = tls_coords[static_cast<size_t>(tid)];
            std::vector<int32_t>* local_ids = has_poly_ids
                ? &tls_ids[static_cast<size_t>(tid)]
                : nullptr;
            local_coords.reserve(chunk_edges * 2u);
            if (local_ids) {
                local_ids->reserve(chunk_edges / 2u + 1u);
            }

            std::vector<int32_t> candidate_rings;
            std::vector<int32_t> candidate_segments;
            std::vector<int32_t> edge_segments;
            std::vector<long double> split_t;
            std::vector<EdgeGroupRingRange> ring_ranges;

#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(chunk_edges); ++i) {
                const size_t edge_idx = base + static_cast<size_t>(i);
                const size_t off = edge_idx * 4u;
                const int32_t polygon_id = has_poly_ids ? poly_ids[edge_idx] : -1;
                clip_single_edge(
                    edge_coords[off],
                    edge_coords[off + 1u],
                    edge_coords[off + 2u],
                    edge_coords[off + 3u],
                    polygon_id,
                    polygon_set,
                    grid,
                    segment_grid,
                    ring_is_positive,
                    mode,
                    candidate_rings,
                    candidate_segments,
                    split_t,
                    local_coords,
                    local_ids
                );
            }
        }

        for (int tid = 0; tid < thread_count; ++tid) {
            auto& coords = tls_coords[static_cast<size_t>(tid)];
            if (coords.empty()) continue;
            output->append_raw_edges(
                coords.data(),
                coords.size() / 4u,
                has_poly_ids ? tls_ids[static_cast<size_t>(tid)].data() : nullptr
            );
        }
    }

    output->finalize_writes();
    return output;
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
clip_edges_inside_outside_polygon_set(
    api::EdgeSet& source,
    const davinci::geometry::LayerPolygons& polygon_set
) {
    source.finalize_writes();

    auto inside_output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());
    if (source.size() == 0) {
        auto outside_output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());
        inside_output->finalize_writes();
        outside_output->finalize_writes();
        return {std::move(inside_output), std::move(outside_output)};
    }
    if (polygon_set.paths.empty()) {
        inside_output->finalize_writes();
        return {
            std::move(inside_output),
            source.moved(0.0, 0.0),
        };
    }

    auto outside_output = std::make_unique<api::EdgeSet>(source.layer_key(), source.has_poly_ids());

    RegionGrid grid;
    grid.build(polygon_set);
    if (grid.empty()) {
        inside_output->finalize_writes();
        return {
            std::move(inside_output),
            source.moved(0.0, 0.0),
        };
    }
    SegmentGrid segment_grid;
    segment_grid.build(polygon_set, grid);

    std::vector<uint8_t> ring_is_positive(polygon_set.paths.size(), 0);
    for (size_t i = 0; i < polygon_set.paths.size(); ++i) {
        if (polygon_set.paths[i].size() >= 3) {
            ring_is_positive[i] = static_cast<uint8_t>(Clipper2Lib::IsPositive(polygon_set.paths[i]));
        }
    }

    davinci::io::StreamReader edge_reader(source.path());
    const size_t edge_words = source.size() * 4u;
    if (edge_reader.size() < edge_words * sizeof(int32_t)) {
        throw std::runtime_error("edge polygon-set clipping encountered truncated edge cache");
    }
    const int32_t* edge_coords = reinterpret_cast<const int32_t*>(edge_reader.data());

    const bool has_poly_ids = source.has_poly_ids();
    const int32_t* poly_ids = nullptr;
    std::unique_ptr<davinci::io::StreamReader> ids_reader;
    if (has_poly_ids) {
        ids_reader = std::make_unique<davinci::io::StreamReader>(source.poly_ids_path());
        if (ids_reader->size() < source.size() * sizeof(int32_t)) {
            throw std::runtime_error("edge polygon-set clipping encountered truncated polygon-id cache");
        }
        poly_ids = reinterpret_cast<const int32_t*>(ids_reader->data());
    }

    const int thread_count =
#ifdef _OPENMP
        std::max(1, omp_get_max_threads());
#else
        1;
#endif

    auto append_group_to_buffers = [&](const EdgeGroup& group,
                                       std::vector<int32_t>& coords,
                                       std::vector<int32_t>& ids) {
        for (size_t i = 0; i < group.count; ++i) {
            const size_t edge_off = (group.start + i) * 4u;
            coords.push_back(edge_coords[edge_off]);
            coords.push_back(edge_coords[edge_off + 1u]);
            coords.push_back(edge_coords[edge_off + 2u]);
            coords.push_back(edge_coords[edge_off + 3u]);
            ids.push_back(group.polygon_id);
        }
    };

    if (has_poly_ids) {
        std::vector<EdgeGroup> groups;
        groups.reserve(source.size() / 4u + 1u);
        size_t edge_idx = 0;
        while (edge_idx < source.size()) {
            const int32_t polygon_id = poly_ids[edge_idx];
            const size_t start = edge_idx;
            PathBBox bbox{};
            while (edge_idx < source.size() && poly_ids[edge_idx] == polygon_id) {
                const size_t off = edge_idx * 4u;
                const PathBBox edge_bb = edge_bbox(
                    edge_coords[off],
                    edge_coords[off + 1u],
                    edge_coords[off + 2u],
                    edge_coords[off + 3u]
                );
                if (!bbox.valid) {
                    bbox = edge_bb;
                } else {
                    bbox.min_x = std::min(bbox.min_x, edge_bb.min_x);
                    bbox.min_y = std::min(bbox.min_y, edge_bb.min_y);
                    bbox.max_x = std::max(bbox.max_x, edge_bb.max_x);
                    bbox.max_y = std::max(bbox.max_y, edge_bb.max_y);
                }
                ++edge_idx;
            }
            groups.push_back(EdgeGroup{
                start,
                edge_idx - start,
                polygon_id,
                bbox,
            });
        }


        std::vector<std::vector<int32_t>> tls_inside_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_inside_ids(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_outside_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_outside_ids(static_cast<size_t>(thread_count));

#pragma omp parallel
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            auto& local_inside_coords = tls_inside_coords[static_cast<size_t>(tid)];
            auto& local_inside_ids = tls_inside_ids[static_cast<size_t>(tid)];
            auto& local_outside_coords = tls_outside_coords[static_cast<size_t>(tid)];
            auto& local_outside_ids = tls_outside_ids[static_cast<size_t>(tid)];

            local_inside_coords.reserve(source.size() * 2u / static_cast<size_t>(thread_count) + 1024u);
            local_inside_ids.reserve(source.size() / static_cast<size_t>(thread_count) + 256u);
            local_outside_coords.reserve(source.size() * 2u / static_cast<size_t>(thread_count) + 1024u);
            local_outside_ids.reserve(source.size() / static_cast<size_t>(thread_count) + 256u);

            std::vector<int32_t> candidate_rings;
            std::vector<int32_t> candidate_segments;
            std::vector<int32_t> edge_segments;
            std::vector<long double> split_t;
            std::vector<EdgeGroupRingRange> ring_ranges;

// Same skewed per-group cost as the single-output path.
#pragma omp for schedule(dynamic, 64)
            for (int64_t gi = 0; gi < static_cast<int64_t>(groups.size()); ++gi) {
                const auto& group = groups[static_cast<size_t>(gi)];

                auto clip_range = [&](size_t lo, size_t hi, size_t cached_edge) {
                    for (size_t k = lo; k < hi; ++k) {
                        const size_t edge_off = (group.start + k) * 4u;
                        const int32_t x1 = edge_coords[edge_off];
                        const int32_t y1 = edge_coords[edge_off + 1u];
                        const int32_t x2 = edge_coords[edge_off + 2u];
                        const int32_t y2 = edge_coords[edge_off + 3u];
                        // Query the segment index with this edge's own bbox.
                        // The group-wide list is a superset that every edge
                        // would otherwise rescan in full.
                        std::vector<int32_t>* segments = &candidate_segments;
                        if (k != cached_edge) {
                            collect_candidate_segments(segment_grid,
                                edge_bbox(x1, y1, x2, y2),
                                edge_segments);
                            segments = &edge_segments;
                        }
                        clip_single_edge_partition_with_candidates(
                            x1, y1, x2, y2,
                            group.polygon_id,
                            polygon_set,
                            grid,
                            segment_grid,
                            ring_is_positive,
                            candidate_rings,
                            *segments,
                            split_t,
                            local_inside_coords,
                            &local_inside_ids,
                            local_outside_coords,
                            &local_outside_ids
                        );
                    }
                };

                // A ring that never meets the boundary is uniformly inside or
                // outside, so a single point classification settles all of it.
                auto resolve_range = [&](size_t lo, size_t hi) {
                    size_t boundary_edge = hi;
                    if (!edge_range_hits_boundary(
                            edge_coords,
                            group,
                            lo,
                            hi,
                            segment_grid,
                            edge_segments,
                            boundary_edge)) {
                        const size_t off = (group.start + lo) * 4u;
                        const long double mid_x =
                            (static_cast<long double>(edge_coords[off]) +
                             static_cast<long double>(edge_coords[off + 2u])) * 0.5L;
                        const long double mid_y =
                            (static_cast<long double>(edge_coords[off + 1u]) +
                             static_cast<long double>(edge_coords[off + 3u])) * 0.5L;
                        const auto relation = classify_point_against_rings_ld(
                            mid_x, mid_y, polygon_set, grid, ring_is_positive, candidate_rings);
                        auto& dst_coords = (relation == PointFillRelation::Inside)
                            ? local_inside_coords
                            : local_outside_coords;
                        auto& dst_ids = (relation == PointFillRelation::Inside)
                            ? local_inside_ids
                            : local_outside_ids;
                        for (size_t k = lo; k < hi; ++k) {
                            const size_t eo = (group.start + k) * 4u;
                            dst_coords.push_back(edge_coords[eo]);
                            dst_coords.push_back(edge_coords[eo + 1u]);
                            dst_coords.push_back(edge_coords[eo + 2u]);
                            dst_coords.push_back(edge_coords[eo + 3u]);
                            dst_ids.push_back(group.polygon_id);
                        }
                        return;
                    }
                    // Preserve the triggering edge's candidates before later
                    // per-edge queries overwrite the probe scratch vector.
                    candidate_segments = edge_segments;
                    clip_range(lo, hi, boundary_edge);
                };

                if (split_group_into_ring_ranges(edge_coords, group, ring_ranges)) {
                    for (const auto& r : ring_ranges) {
                        resolve_range(r.begin, r.end);
                    }
                } else {
                    // Edges that do not chain into rings have no shared
                    // interior, so one midpoint cannot speak for the group.
                    // Each edge must be clipped on its own.
                    clip_range(0, group.count, group.count);
                }
            }
        }

        for (int tid = 0; tid < thread_count; ++tid) {
            auto& inside_coords = tls_inside_coords[static_cast<size_t>(tid)];
            if (!inside_coords.empty()) {
                inside_output->append_raw_edges(
                    inside_coords.data(),
                    inside_coords.size() / 4u,
                    tls_inside_ids[static_cast<size_t>(tid)].data()
                );
            }

            auto& outside_coords = tls_outside_coords[static_cast<size_t>(tid)];
            if (!outside_coords.empty()) {
                outside_output->append_raw_edges(
                    outside_coords.data(),
                    outside_coords.size() / 4u,
                    tls_outside_ids[static_cast<size_t>(tid)].data()
                );
            }
        }

        inside_output->finalize_writes();
        outside_output->finalize_writes();
        return {std::move(inside_output), std::move(outside_output)};
    }

    for (size_t base = 0; base < source.size(); base += kClipChunkEdges) {
        const size_t chunk_edges = std::min(kClipChunkEdges, source.size() - base);
        std::vector<std::vector<int32_t>> tls_inside_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_outside_coords(static_cast<size_t>(thread_count));
        std::vector<std::vector<int32_t>> tls_inside_ids;
        std::vector<std::vector<int32_t>> tls_outside_ids;
        if (has_poly_ids) {
            tls_inside_ids.resize(static_cast<size_t>(thread_count));
            tls_outside_ids.resize(static_cast<size_t>(thread_count));
        }

#pragma omp parallel
        {
            const int tid =
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            auto& local_inside_coords = tls_inside_coords[static_cast<size_t>(tid)];
            auto& local_outside_coords = tls_outside_coords[static_cast<size_t>(tid)];
            std::vector<int32_t>* local_inside_ids = has_poly_ids
                ? &tls_inside_ids[static_cast<size_t>(tid)]
                : nullptr;
            std::vector<int32_t>* local_outside_ids = has_poly_ids
                ? &tls_outside_ids[static_cast<size_t>(tid)]
                : nullptr;

            local_inside_coords.reserve(chunk_edges * 2u);
            local_outside_coords.reserve(chunk_edges * 2u);
            if (local_inside_ids) {
                local_inside_ids->reserve(chunk_edges / 2u + 1u);
                local_outside_ids->reserve(chunk_edges / 2u + 1u);
            }

            std::vector<int32_t> candidate_rings;
            std::vector<int32_t> candidate_segments;
            std::vector<int32_t> edge_segments;
            std::vector<long double> split_t;
            std::vector<EdgeGroupRingRange> ring_ranges;

#pragma omp for schedule(static)
            for (int64_t i = 0; i < static_cast<int64_t>(chunk_edges); ++i) {
                const size_t edge_idx = base + static_cast<size_t>(i);
                const size_t off = edge_idx * 4u;
                const int32_t polygon_id = has_poly_ids ? poly_ids[edge_idx] : -1;
                clip_single_edge_partition(
                    edge_coords[off],
                    edge_coords[off + 1u],
                    edge_coords[off + 2u],
                    edge_coords[off + 3u],
                    polygon_id,
                    polygon_set,
                    grid,
                    segment_grid,
                    ring_is_positive,
                    candidate_rings,
                    candidate_segments,
                    split_t,
                    local_inside_coords,
                    local_inside_ids,
                    local_outside_coords,
                    local_outside_ids
                );
            }
        }

        for (int tid = 0; tid < thread_count; ++tid) {
            auto& inside_coords = tls_inside_coords[static_cast<size_t>(tid)];
            if (!inside_coords.empty()) {
                inside_output->append_raw_edges(
                    inside_coords.data(),
                    inside_coords.size() / 4u,
                    has_poly_ids ? tls_inside_ids[static_cast<size_t>(tid)].data() : nullptr
                );
            }

            auto& outside_coords = tls_outside_coords[static_cast<size_t>(tid)];
            if (!outside_coords.empty()) {
                outside_output->append_raw_edges(
                    outside_coords.data(),
                    outside_coords.size() / 4u,
                    has_poly_ids ? tls_outside_ids[static_cast<size_t>(tid)].data() : nullptr
                );
            }
        }
    }

    inside_output->finalize_writes();
    outside_output->finalize_writes();
    return {std::move(inside_output), std::move(outside_output)};
}

} // namespace davinci::operations
