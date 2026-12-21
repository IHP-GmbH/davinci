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

#include "geometry/polygon_healer_detail.hpp"

namespace davinci::geometry {

namespace polygon_healer_detail {

    LayerPolygons build_topology_for_paths(uint32_t layer_key, Clipper2Lib::Paths64&& stitched_paths) {
        LayerPolygons out;
        out.layer_key = layer_key;
        if (stitched_paths.empty()) {
            return out;
        }

        if (!topology::has_negative_ring(stitched_paths)) {
            out.paths = std::move(stitched_paths);
            topology::assign_self_topology(out);
            out.merge_normalized = true;
            return out;
        }

        std::vector<int32_t> parent_idx;
        std::vector<int32_t> owner_idx;
        if (topology::build_sidecar_from_paths(stitched_paths, parent_idx, owner_idx)) {
            out.paths = std::move(stitched_paths);
            out.parent_idx = std::move(parent_idx);
            out.owner_idx = std::move(owner_idx);
            out.topology_valid = true;
            out.merge_normalized = true;
            return out;
        }

        Clipper2Lib::Clipper64 c;
        c.PreserveCollinear(false);
        c.AddSubject(stitched_paths);
        execute_clipper64_with_topology(
            c,
            Clipper2Lib::ClipType::Union,
            Clipper2Lib::FillRule::NonZero,
            out
        );
        if (!out.has_valid_topology()) {
            throw std::runtime_error(
                "build_topology_for_paths: failed to build topology for stitched non-empty geometry"
            );
        }
        return out;
    }

    void append_layer_with_shift(LayerPolygons& dst, LayerPolygons&& src) {
        if (src.paths.empty()) {
            return;
        }

        if (dst.layer_key == 0) {
            dst.layer_key = src.layer_key;
        }

        if (!src.has_valid_topology()) {
            throw std::runtime_error(
                "append_layer_with_shift: source layer topology is required for non-empty input"
            );
        }

        const int32_t base = static_cast<int32_t>(dst.paths.size());
        dst.paths.insert(
            dst.paths.end(),
            std::make_move_iterator(src.paths.begin()),
            std::make_move_iterator(src.paths.end())
        );

        if (dst.source_path_idx.size() != static_cast<size_t>(base)) {
            dst.source_path_idx.assign(static_cast<size_t>(base), -1);
        }

        const int32_t source_base = static_cast<int32_t>(dst.source_paths.size());
        if (!src.source_paths.empty()) {
            dst.source_paths.insert(
                dst.source_paths.end(),
                std::make_move_iterator(src.source_paths.begin()),
                std::make_move_iterator(src.source_paths.end())
            );
        }
        if (src.source_path_idx.empty()) {
            dst.source_path_idx.insert(dst.source_path_idx.end(), src.parent_idx.size(), -1);
        } else {
            dst.source_path_idx.reserve(dst.paths.size());
            for (int32_t idx : src.source_path_idx) {
                dst.source_path_idx.push_back(idx >= 0 ? idx + source_base : -1);
            }
        }

        if (dst.parent_idx.size() != static_cast<size_t>(base) ||
            dst.owner_idx.size() != static_cast<size_t>(base)) {
            dst.parent_idx.assign(static_cast<size_t>(base), -1);
            dst.owner_idx.resize(static_cast<size_t>(base));
            for (int32_t i = 0; i < base; ++i) {
                dst.owner_idx[static_cast<size_t>(i)] = i;
            }
        }

        dst.parent_idx.reserve(dst.paths.size());
        dst.owner_idx.reserve(dst.paths.size());
        for (size_t i = 0; i < src.parent_idx.size(); ++i) {
            int32_t parent = src.parent_idx[i];
            int32_t owner = src.owner_idx[i];
            if (parent >= 0) parent += base;
            if (owner >= 0) owner += base;
            dst.parent_idx.push_back(parent);
            dst.owner_idx.push_back(owner);
        }
        dst.topology_valid = true;

        // Carry property metadata across the append: re-key src indices
        // into the appended block (property_set_base offset) and pad
        // existing dst paths' indices with -1 when needed.
        const bool src_has_props = !src.property_sets.empty();
        const bool dst_has_props = !dst.property_sets.empty();
        if (src_has_props || dst_has_props) {
            if (dst.path_property_set_idx.size() < static_cast<size_t>(base)) {
                dst.path_property_set_idx.resize(static_cast<size_t>(base), -1);
            }
            const int32_t property_set_base = static_cast<int32_t>(dst.property_sets.size());
            if (src_has_props) {
                dst.property_sets.insert(
                    dst.property_sets.end(),
                    std::make_move_iterator(src.property_sets.begin()),
                    std::make_move_iterator(src.property_sets.end())
                );
            }
            for (size_t i = 0; i < src.parent_idx.size(); ++i) {
                int32_t src_prop = -1;
                if (i < src.path_property_set_idx.size()) {
                    src_prop = src.path_property_set_idx[i];
                }
                dst.path_property_set_idx.push_back(
                    src_prop >= 0 ? src_prop + property_set_base : -1
                );
            }
        }
    }

}  // namespace polygon_healer_detail

    static bool path_matches_cycle(const Clipper2Lib::Path64& candidate,
                                   const Clipper2Lib::Path64& reference) {
        if (candidate.size() != reference.size()) {
            return false;
        }
        if (candidate.empty()) {
            return true;
        }

        const size_t n = candidate.size();
        for (size_t start = 0; start < n; ++start) {
            if (reference[start] != candidate[0]) {
                continue;
            }

            for (int direction = 0; direction < 2; ++direction) {
                const bool reverse = direction != 0;
                bool matches = true;
                for (size_t i = 0; i < n; ++i) {
                    const size_t ref_idx = reverse ? (start + n - i) % n : (start + i) % n;
                    if (candidate[i] != reference[ref_idx]) {
                        matches = false;
                        break;
                    }
                }
                if (matches) {
                    return true;
                }
            }
        }

        return false;
    }

    static Clipper2Lib::Path64 strip_duplicate_closure(const Clipper2Lib::Path64& path) {
        if (path.size() > 1 && path.front() == path.back()) {
            return Clipper2Lib::Path64(path.begin(), path.end() - 1);
        }
        return path;
    }

namespace polygon_healer_detail {

    std::optional<Clipper2Lib::Path64> canonical_preserved_source_path(
        const Clipper2Lib::Path64& source_path) {
        if (source_path.size() < 3) {
            return std::nullopt;
        }

        Clipper2Lib::Clipper64 clipper;
        clipper.PreserveCollinear(false);
        clipper.AddSubject(Clipper2Lib::Paths64{source_path});

        LayerPolygons canonical;
        execute_clipper64_with_topology(
            clipper,
            Clipper2Lib::ClipType::Union,
            Clipper2Lib::FillRule::NonZero,
            canonical
        );

        if (canonical.paths.size() != 1) {
            return std::nullopt;
        }

        // GDS boundary XY lists usually repeat the first vertex at the end,
        // while Clipper/KLayout canonical region output does not. Only preserve
        // the source when canonicalization changes nothing except that closure.
        const Clipper2Lib::Path64 comparable_source = strip_duplicate_closure(source_path);
        if (!path_matches_cycle(comparable_source, canonical.paths[0])) {
            return std::nullopt;
        }

        return std::move(canonical.paths[0]);
    }

}  // namespace polygon_healer_detail

    struct SourceRestoreBounds {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        bool valid = false;
    };

    static SourceRestoreBounds source_restore_bounds(
        const Clipper2Lib::Path64& path,
        bool expand_for_tolerance) {
        SourceRestoreBounds bounds;
        if (path.empty()) {
            return bounds;
        }

        bounds.min_x = path.front().x;
        bounds.min_y = path.front().y;
        bounds.max_x = path.front().x;
        bounds.max_y = path.front().y;
        for (const auto& point : path) {
            bounds.min_x = std::min(bounds.min_x, point.x);
            bounds.min_y = std::min(bounds.min_y, point.y);
            bounds.max_x = std::max(bounds.max_x, point.x);
            bounds.max_y = std::max(bounds.max_y, point.y);
        }
        bounds.valid = true;

        if (expand_for_tolerance) {
            const int64_t low_limit =
                std::numeric_limits<int64_t>::min() + kSeamVertexBBoxPad;
            const int64_t high_limit =
                std::numeric_limits<int64_t>::max() - kSeamVertexBBoxPad;
            bounds.min_x = bounds.min_x < low_limit
                ? std::numeric_limits<int64_t>::min()
                : bounds.min_x - kSeamVertexBBoxPad;
            bounds.min_y = bounds.min_y < low_limit
                ? std::numeric_limits<int64_t>::min()
                : bounds.min_y - kSeamVertexBBoxPad;
            bounds.max_x = bounds.max_x > high_limit
                ? std::numeric_limits<int64_t>::max()
                : bounds.max_x + kSeamVertexBBoxPad;
            bounds.max_y = bounds.max_y > high_limit
                ? std::numeric_limits<int64_t>::max()
                : bounds.max_y + kSeamVertexBBoxPad;
        }
        return bounds;
    }

    static bool source_restore_bounds_overlap(
        const SourceRestoreBounds& first,
        const SourceRestoreBounds& second) {
        return first.valid && second.valid &&
               first.max_x >= second.min_x && second.max_x >= first.min_x &&
               first.max_y >= second.min_y && second.max_y >= first.min_y;
    }

namespace polygon_healer_detail {

    void collapse_seam_vertices_against_source_sequence(
        Clipper2Lib::Paths64& paths,
        const std::vector<uint64_t>& source_hashes,
        const std::unordered_map<uint64_t, Clipper2Lib::Path64>& source_paths,
        const SeamGridInfo& grid) {
        if (paths.empty() || source_hashes.empty() || source_paths.empty()) {
            return;
        }

        // Restoring an endpoint only moves it along an existing output edge,
        // and collapsing removes vertices, so these initial bounds remain a
        // conservative cover after every source in the sequence. Preserve the
        // exact historical source order while rejecting source/path pairs that
        // cannot meet even under the existing 2-DBU edge tolerance.
        std::vector<SourceRestoreBounds> path_bounds;
        path_bounds.reserve(paths.size());
        for (const auto& path : paths) {
            path_bounds.push_back(source_restore_bounds(path, false));
        }

        for (uint64_t source_hash : source_hashes) {
            auto source_it = source_paths.find(source_hash);
            if (source_it == source_paths.end()) continue;
            const SourceRestoreBounds source_bounds =
                source_restore_bounds(source_it->second, true);
            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                if (!source_restore_bounds_overlap(
                        path_bounds[path_idx], source_bounds)) {
                    continue;
                }
                restore_source_endpoints_at_seams(
                    paths[path_idx], source_it->second, grid);
                collapse_seam_vertices_against_source(
                    paths[path_idx], source_it->second, grid);
            }
        }
    }

}  // namespace polygon_healer_detail

    void parallel_detect_overlaps(
        const std::vector<FragmentWrapper>& fragments,
        const SeamGridInfo& seam_grid,
        std::vector<OverlapEdge>& out_edges) {
        size_t N = fragments.size();
        if (N == 0) return;

        int64_t g_min_x = std::numeric_limits<int64_t>::max();
        int64_t g_min_y = std::numeric_limits<int64_t>::max();
        int64_t g_max_x = std::numeric_limits<int64_t>::min();
        int64_t g_max_y = std::numeric_limits<int64_t>::min();

        #pragma omp parallel for reduction(min:g_min_x, g_min_y) reduction(max:g_max_x, g_max_y)
        for(size_t i=0; i<N; ++i) {
            const auto& f = fragments[i].info;
            if (f.min_x < g_min_x) g_min_x = f.min_x;
            if (f.min_y < g_min_y) g_min_y = f.min_y;
            if (f.max_x > g_max_x) g_max_x = f.max_x;
            if (f.max_y > g_max_y) g_max_y = f.max_y;
        }

        double width = static_cast<double>(g_max_x - g_min_x);
        double height = static_cast<double>(g_max_y - g_min_y);
        
        if (width <= 0) width = 1.0;
        if (height <= 0) height = 1.0;

        int grid_dim = static_cast<int>(std::sqrt(N));
        if (grid_dim < 1) grid_dim = 1;
        int grid_cols = grid_dim;
        int grid_rows = grid_dim;
        
        if (width > height) grid_cols = std::max(1, (int)(grid_dim * (width/height)));
        else                grid_rows = std::max(1, (int)(grid_dim * (height/width)));
        
        if (grid_cols > 2000) grid_cols = 2000;
        if (grid_rows > 2000) grid_rows = 2000;

        double cell_w = width / grid_cols;
        double cell_h = height / grid_rows;

        std::vector<std::vector<size_t>> grid(grid_rows * grid_cols);
        std::vector<std::mutex> grid_locks(grid_rows * grid_cols);

        #pragma omp parallel for
        for (size_t i = 0; i < N; ++i) {
            const auto& f = fragments[i].info;
            
            const int64_t seam_pad = seam_grid.enabled ? 1 : 0;
            int c1 = static_cast<int>((f.min_x - seam_pad - g_min_x) / cell_w);
            int c2 = static_cast<int>((f.max_x + seam_pad - g_min_x) / cell_w);
            int r1 = static_cast<int>((f.min_y - seam_pad - g_min_y) / cell_h);
            int r2 = static_cast<int>((f.max_y + seam_pad - g_min_y) / cell_h);

            c1 = std::max(0, std::min(grid_cols - 1, c1));
            c2 = std::max(0, std::min(grid_cols - 1, c2));
            r1 = std::max(0, std::min(grid_rows - 1, r1));
            r2 = std::max(0, std::min(grid_rows - 1, r2));

            for (int r = r1; r <= r2; ++r) {
                for (int c = c1; c <= c2; ++c) {
                    int idx = r * grid_cols + c;
                    std::lock_guard<std::mutex> lock(grid_locks[idx]);
                    grid[idx].push_back(i);
                }
            }
        }

        int num_threads = omp_get_max_threads();
        std::vector<std::vector<OverlapEdge>> thread_edges(num_threads);

        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)grid.size(); ++i) {
            const auto& cell = grid[i];
            if (cell.size() < 2) continue;

            int tid = omp_get_thread_num();
            auto& edges = thread_edges[tid];
            for (size_t a = 0; a < cell.size(); ++a) {
                size_t idx_a = cell[a];
                for (size_t b = a + 1; b < cell.size(); ++b) {
                    size_t idx_b = cell[b];

                    if (idx_a < idx_b) {
                        if (check_overlap(fragments[idx_a].info, fragments[idx_b].info, seam_grid)) {
                            edges.push_back({idx_a, idx_b});
                        }
                    }
                }
            }
        }

        size_t total_edges = 0;
        for (const auto& v : thread_edges) total_edges += v.size();
        out_edges.reserve(total_edges);
        for (const auto& v : thread_edges) {
            out_edges.insert(out_edges.end(), v.begin(), v.end());
        }
    }


    // One fragment buffer per thread, each an in-memory cache
    // (io/memory_cache.hpp): written through its FILE*, read back by mmap of
    // its path. Nothing reaches a file system. Throws std::ios_base::failure
    // past the cache budget, closing the buffers already made.
    PolygonHealer::PolygonHealer(int num_threads) {
        m_thread_indices.resize(num_threads);
        m_thread_source_paths_by_layer.resize(num_threads);
        m_thread_source_properties_by_layer.resize(num_threads);
        m_thread_files.resize(num_threads, nullptr);
        m_file_paths.resize(num_threads);
        m_file_mutexes.resize(num_threads);

        try {
            for (int i = 0; i < num_threads; ++i) {
                m_thread_files[i] = io::open_memory_cache_stream("dv_heal_fragments", m_file_paths[i]);
                m_file_mutexes[i] = std::make_unique<std::mutex>();
            }
        } catch (...) {
            for (FILE*& f : m_thread_files) io::close_memory_cache_stream(f);
            throw;
        }
    }

    PolygonHealer::~PolygonHealer() {
        for (FILE*& f : m_thread_files) io::close_memory_cache_stream(f);
    }

}  // namespace davinci::geometry
