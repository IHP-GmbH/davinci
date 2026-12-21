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

// What the parts of polygon_healer.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: polygon_healer.cpp, polygon_healer_paths.cpp, polygon_healer_heal.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "geometry/polygon_healer.hpp"
#include "geometry/polygon_stitcher.hpp"
#include "geometry/polygon_merger.hpp"
#include "geometry/clipper_topology.hpp"
#include "geometry/exact_predicates.hpp"
#include "geometry/staircase45_canonicalizer.hpp"
#include "geometry/topology.hpp"
#include "io/memory_cache.hpp"
#include "io/stream_reader.hpp"
#include "common/utils.hpp"
#include <stdexcept>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <iostream>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <unordered_map>
#include <optional>
#include <cstring>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <omp.h>

namespace davinci::geometry {

namespace polygon_healer_detail {}
using namespace polygon_healer_detail;

namespace polygon_healer_detail {

        // Bounding-box pad matching sqrt(kSeamVertexTolSq). Source restoration
        // accepts a point at most this far from an original source edge.
        static constexpr int64_t kSeamVertexBBoxPad = 2;

        static constexpr int64_t kSeamCapCoordTol = 1;

        inline bool is_internal_vertical_seam(int64_t x, const SeamGridInfo& grid) {
            if (!grid.enabled || grid.tile_width <= 0 || grid.cols <= 1) return false;
            const int64_t dx = x - grid.grid_min_x;
            if (dx <= 0 || dx % grid.tile_width != 0) return false;
            const int64_t seam_idx = dx / grid.tile_width;
            return seam_idx > 0 && seam_idx < grid.cols;
        }

        inline bool is_internal_horizontal_seam(int64_t y, const SeamGridInfo& grid) {
            if (!grid.enabled || grid.tile_height <= 0 || grid.rows <= 1) return false;
            const int64_t dy = y - grid.grid_min_y;
            if (dy <= 0 || dy % grid.tile_height != 0) return false;
            const int64_t seam_idx = dy / grid.tile_height;
            return seam_idx > 0 && seam_idx < grid.rows;
        }

        inline bool within_seam_cap_tolerance(int64_t a, int64_t b) {
            return a >= b ? (a - b) <= kSeamCapCoordTol : (b - a) <= kSeamCapCoordTol;
        }

        void normalize_paired_seam_caps(Clipper2Lib::Paths64& paths, const SeamGridInfo& grid);

        void normalize_seam_adjacent_orthogonal_endpoints(
            Clipper2Lib::Path64& path,
            const SeamGridInfo& grid);

        inline void normalize_seam_adjacent_orthogonal_endpoints(
            Clipper2Lib::Paths64& paths,
            const SeamGridInfo& grid) {
            for (auto& path : paths) {
                normalize_seam_adjacent_orthogonal_endpoints(path, grid);
            }
        }

        inline uint64_t hash_path64(const Clipper2Lib::Path64& path) {
            constexpr uint64_t kOffset = 1469598103934665603ull;
            constexpr uint64_t kPrime = 1099511628211ull;
            uint64_t h = kOffset;
            auto mix = [&](uint64_t v) {
                h ^= v;
                h *= kPrime;
            };
            mix(static_cast<uint64_t>(path.size()));
            for (const auto& pt : path) {
                mix(static_cast<uint64_t>(pt.x));
                mix(static_cast<uint64_t>(pt.y));
            }
            return h == 0 ? 1 : h;
        }

        bool try_restore_source_endpoint_at_seam(
            const Clipper2Lib::Point64& prev,
            const Clipper2Lib::Point64& curr,
            const Clipper2Lib::Point64& next,
            const Clipper2Lib::Path64& source_path,
            const SeamGridInfo& grid,
            Clipper2Lib::Point64* restored);

        inline void restore_source_endpoints_at_seams(
            Clipper2Lib::Path64& path,
            const Clipper2Lib::Path64& source_path,
            const SeamGridInfo& grid) {
            if (grid.enabled == false || path.size() < 3 || source_path.size() < 2) return;

            const size_t n = path.size();
            for (size_t i = 0; i < n; ++i) {
                Clipper2Lib::Point64 restored;
                if (try_restore_source_endpoint_at_seam(
                        path[(i + n - 1) % n], path[i], path[(i + 1) % n],
                        source_path, grid, &restored)) {
                    path[i] = restored;
                }
            }
        }

        bool try_collapse_seam_vertex_against_source(
            const Clipper2Lib::Point64& prev,
            const Clipper2Lib::Point64& curr,
            const Clipper2Lib::Point64& next,
            const Clipper2Lib::Path64& source_path,
            const SeamGridInfo& grid);

        inline void collapse_seam_vertices_against_source(
            Clipper2Lib::Path64& path,
            const Clipper2Lib::Path64& source_path,
            const SeamGridInfo& grid) {
            if (!grid.enabled || path.size() < 3 || source_path.size() < 2) return;

            bool changed = true;
            while (changed && path.size() >= 3) {
                changed = false;
                const size_t n = path.size();
                for (size_t i = 0; i < n; ++i) {
                    const size_t ip = (i + n - 1) % n;
                    const size_t in = (i + 1) % n;
                    if (try_collapse_seam_vertex_against_source(
                            path[ip], path[i], path[in], source_path, grid)) {
                        path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                        changed = true;
                        break;
                    }
                }
            }
        }

        void remove_seam_only_vertices(
            Clipper2Lib::Path64& path,
            const SeamGridInfo& grid,
            bool allow_sloped_cleanup = false);

        inline bool is_seam_spike_apex(const Clipper2Lib::Point64& prev,
                                const Clipper2Lib::Point64& curr,
                                const Clipper2Lib::Point64& next,
                                const SeamGridInfo& grid) {
            if (!grid.enabled) return false;

            if (is_internal_vertical_seam(curr.x, grid) &&
                prev.y == next.y &&
                curr.y != prev.y &&
                within_seam_cap_tolerance(prev.x, curr.x) &&
                within_seam_cap_tolerance(next.x, curr.x)) {
                return true;
            }

            if (is_internal_horizontal_seam(curr.y, grid) &&
                prev.x == next.x &&
                curr.x != prev.x &&
                within_seam_cap_tolerance(prev.y, curr.y) &&
                within_seam_cap_tolerance(next.y, curr.y)) {
                return true;
            }

            return false;
        }

        inline void remove_seam_spikes(Clipper2Lib::Path64& path, const SeamGridInfo& grid) {
            if (!grid.enabled || path.size() < 3) return;

            bool changed = true;
            while (changed && path.size() >= 3) {
                changed = false;
                const size_t n = path.size();

                for (size_t i = 0; i < n; ++i) {
                    const size_t ip = (i + n - 1) % n;
                    const size_t in = (i + 1) % n;
                    if (is_seam_spike_apex(path[ip], path[i], path[in], grid)) {
                        path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                        changed = true;
                        break;
                    }
                }
            }

            if (!path.empty()) {
                Clipper2Lib::StripDuplicates(path, true);
            }
        }

        inline void remove_seam_spikes(Clipper2Lib::Paths64& paths, const SeamGridInfo& grid) {
            for (auto& path : paths) {
                remove_seam_spikes(path, grid);
            }
        }

        inline void remove_seam_only_vertices(
            Clipper2Lib::Paths64& paths,
            const SeamGridInfo& grid,
            bool allow_sloped_cleanup = false) {
            for (auto& path : paths) {
                remove_seam_only_vertices(path, grid, allow_sloped_cleanup);
            }
        }

}  // namespace polygon_healer_detail

    struct UnionFind {
        std::vector<size_t> parent;
        void init(size_t n) {
            parent.resize(n);
            std::iota(parent.begin(), parent.end(), 0);
        }
        size_t find(size_t i) {
            size_t root = i;
            while (root != parent[root]) root = parent[root];
            // Path compression
            while (i != root) {
                size_t next = parent[i];
                parent[i] = root;
                i = next;
            }
            return root;
        }
        bool unite(size_t i, size_t j) {
            size_t root_i = find(i);
            size_t root_j = find(j);
            if (root_i != root_j) {
                parent[root_i] = root_j;
                return true;
            }
            return false;
        }
    };

    struct FragmentWrapper {
        int file_id;
        FragmentIndex info;
    };

namespace polygon_healer_detail {

    inline Clipper2Lib::Path64 read_path_from_memory(const uint8_t* base_ptr, const FragmentIndex& info) {
        if (!base_ptr) return {};
        const uint8_t* ptr = base_ptr + info.file_offset;
        const int64_t* raw_coords = reinterpret_cast<const int64_t*>(ptr);
        Clipper2Lib::Path64 path;
        path.reserve(info.point_count);
        for (size_t i = 0; i < info.point_count; ++i) {
            path.emplace_back(raw_coords[i*2], raw_coords[i*2+1]);
        }
        return path;
    }

    LayerPolygons build_topology_for_paths(uint32_t layer_key, Clipper2Lib::Paths64&& stitched_paths);

    void append_layer_with_shift(LayerPolygons& dst, LayerPolygons&& src);

    std::optional<Clipper2Lib::Path64> canonical_preserved_source_path(
        const Clipper2Lib::Path64& source_path);

    inline void restore_canonical_source_paths_or_collapse_seams(
        Clipper2Lib::Paths64& paths,
        const Clipper2Lib::Path64& source_path,
        const SeamGridInfo& grid) {
        // Restoring the canonical source contour is only meaningful when this
        // cluster actually healed back into geometry. Degenerate seam slivers
        // (zero-area RectClip residue on a tile boundary) stitch away to
        // nothing while still carrying their source hash; resurrecting the
        // full source polygon from them re-injects a shape that the tile
        // union had already merged into its neighbours, corrupting the layer.
        if (paths.empty()) {
            return;
        }
        if (auto canonical_source = canonical_preserved_source_path(source_path)) {
            paths.clear();
            paths.push_back(std::move(*canonical_source));
            return;
        }
        for (auto& path : paths) {
            collapse_seam_vertices_against_source(path, source_path, grid);
        }
    }

    inline std::vector<uint64_t> fragment_source_hashes(
        const std::vector<size_t>& fragment_indices,
        const std::vector<FragmentWrapper>& fragments) {
        std::vector<uint64_t> source_hashes;
        source_hashes.reserve(fragment_indices.size());
        for (size_t fragment_idx : fragment_indices) {
            if (fragment_idx >= fragments.size()) continue;
            const auto& info = fragments[fragment_idx].info;
            if (info.has_source_path) {
                source_hashes.push_back(info.source_path_hash);
            }
        }
        std::sort(source_hashes.begin(), source_hashes.end());
        source_hashes.erase(
            std::unique(source_hashes.begin(), source_hashes.end()),
            source_hashes.end()
        );
        return source_hashes;
    }

    void collapse_seam_vertices_against_source_sequence(
        Clipper2Lib::Paths64& paths,
        const std::vector<uint64_t>& source_hashes,
        const std::unordered_map<uint64_t, Clipper2Lib::Path64>& source_paths,
        const SeamGridInfo& grid);

    inline void collapse_seam_vertices_against_fragment_sources(
        Clipper2Lib::Paths64& paths,
        const std::vector<size_t>& fragment_indices,
        const std::vector<FragmentWrapper>& fragments,
        const std::unordered_map<uint64_t, Clipper2Lib::Path64>& source_paths,
        const SeamGridInfo& grid) {
        if (paths.empty() || fragment_indices.empty() || source_paths.empty()) {
            return;
        }

        // Mixed-source clusters cannot restore one complete source contour:
        // the sources may overlap or have already merged. Their original
        // edges are still sufficient to identify rounded RectClip vertices,
        // though. Collapse a seam point only when its neighbours also lie on
        // that exact source edge. This recovers real off-seam junctions without
        // rebuilding the union or retaining another copy of its geometry.
        const std::vector<uint64_t> source_hashes =
            fragment_source_hashes(fragment_indices, fragments);
        collapse_seam_vertices_against_source_sequence(
            paths, source_hashes, source_paths, grid);
    }

}  // namespace polygon_healer_detail

    struct HealingJob {
        uint32_t layer_key;
        bool is_chunk;
        size_t chunk_cluster_id;      
        std::vector<size_t> chunk_indices; 
        bool is_batch;
        std::vector<std::vector<size_t>> batch_clusters; 
        uint64_t source_path_hash = 0;
        bool has_source_path = false;
    };


    struct OverlapEdge {
        size_t u, v;
    };

    inline bool separated_by_internal_horizontal_seam_unit_gap(
        const FragmentIndex& a,
        const FragmentIndex& b,
        const SeamGridInfo& grid) {
        if (!grid.enabled) return false;
        const bool x_overlap = !(a.max_x < b.min_x || a.min_x > b.max_x);
        if (!x_overlap) return false;

        if (a.max_y < std::numeric_limits<int64_t>::max() &&
            a.max_y + 1 == b.min_y &&
            is_internal_horizontal_seam(b.min_y, grid)) {
            return true;
        }
        if (b.max_y < std::numeric_limits<int64_t>::max() &&
            b.max_y + 1 == a.min_y &&
            is_internal_horizontal_seam(a.min_y, grid)) {
            return true;
        }
        return false;
    }

    inline bool separated_by_internal_vertical_seam_unit_gap(
        const FragmentIndex& a,
        const FragmentIndex& b,
        const SeamGridInfo& grid) {
        if (!grid.enabled) return false;
        const bool y_overlap = !(a.max_y < b.min_y || a.min_y > b.max_y);
        if (!y_overlap) return false;

        if (a.max_x < std::numeric_limits<int64_t>::max() &&
            a.max_x + 1 == b.min_x &&
            is_internal_vertical_seam(b.min_x, grid)) {
            return true;
        }
        if (b.max_x < std::numeric_limits<int64_t>::max() &&
            b.max_x + 1 == a.min_x &&
            is_internal_vertical_seam(a.min_x, grid)) {
            return true;
        }
        return false;
    }

    inline bool check_overlap(
        const FragmentIndex& a,
        const FragmentIndex& b,
        const SeamGridInfo& grid) {
        if (!(a.max_x < b.min_x || a.min_x > b.max_x ||
              a.max_y < b.min_y || a.min_y > b.max_y)) {
            return true;
        }
        return separated_by_internal_horizontal_seam_unit_gap(a, b, grid) ||
               separated_by_internal_vertical_seam_unit_gap(a, b, grid);
    }

    void parallel_detect_overlaps(
        const std::vector<FragmentWrapper>& fragments,
        const SeamGridInfo& seam_grid,
        std::vector<OverlapEdge>& out_edges);

}  // namespace davinci::geometry
