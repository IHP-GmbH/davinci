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

#include "geometry/boolean_engine_detail.hpp"

namespace davinci::geometry {

    Paths64 BooleanEngine::compute_xor(const Paths64& subject, const Paths64& clip) {
        return execute_boolean(subject, clip, BooleanOp::XOR);
    }

    std::pair<Paths64, Paths64> BooleanEngine::compute_andnot(
        const Paths64& subject,
        const Paths64& clip
    ) {
        return execute_andnot(subject, clip);
    }

namespace boolean_engine_detail {

namespace {

        struct BBox64 {
            int64_t min_x = 0;
            int64_t min_y = 0;
            int64_t max_x = 0;
            int64_t max_y = 0;
            bool valid = false;
        };

        struct GroupPointGrid {
            int64_t min_x = 0;
            int64_t min_y = 0;
            int64_t max_x = 0;
            int64_t max_y = 0;
            int64_t cell_size = 1;
            int nx = 1;
            int ny = 1;
            std::vector<std::vector<size_t>> cells;
            const std::vector<size_t>* path_indices = nullptr;

            void build(
                const std::vector<size_t>& indices,
                const std::vector<BBox64>& bboxes) {
                path_indices = &indices;
                bool has_any = false;
                int64_t gmin_x = std::numeric_limits<int64_t>::max();
                int64_t gmin_y = std::numeric_limits<int64_t>::max();
                int64_t gmax_x = std::numeric_limits<int64_t>::min();
                int64_t gmax_y = std::numeric_limits<int64_t>::min();

                for (size_t i = 0; i < indices.size(); ++i) {
                    const size_t path_idx = indices[i];
                    if (path_idx >= bboxes.size()) continue;
                    const auto& bb = bboxes[path_idx];
                    if (!bb.valid) continue;
                    if (!has_any) {
                        has_any = true;
                        gmin_x = bb.min_x;
                        gmin_y = bb.min_y;
                        gmax_x = bb.max_x;
                        gmax_y = bb.max_y;
                    } else {
                        gmin_x = std::min(gmin_x, bb.min_x);
                        gmin_y = std::min(gmin_y, bb.min_y);
                        gmax_x = std::max(gmax_x, bb.max_x);
                        gmax_y = std::max(gmax_y, bb.max_y);
                    }
                }

                if (!has_any) {
                    min_x = min_y = max_x = max_y = 0;
                    cell_size = 1;
                    nx = ny = 1;
                    cells.assign(1, {});
                    return;
                }

                min_x = gmin_x;
                min_y = gmin_y;
                max_x = gmax_x;
                max_y = gmax_y;

                const int64_t span_x = std::max<int64_t>(1, max_x - min_x + 1);
                const int64_t span_y = std::max<int64_t>(1, max_y - min_y + 1);
                const int64_t n = static_cast<int64_t>(indices.size());
                const int64_t target_cells = std::max<int64_t>(
                    64, std::min<int64_t>(16384, n * 2)
                );
                const double area = static_cast<double>(span_x) * static_cast<double>(span_y);
                double cell = std::sqrt(area / static_cast<double>(target_cells));
                if (!std::isfinite(cell) || cell < 1.0) cell = 1.0;
                cell_size = static_cast<int64_t>(std::ceil(cell));
                if (cell_size < 1) cell_size = 1;

                nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
                constexpr int64_t kMaxCells = 262144;
                while (static_cast<int64_t>(nx) * static_cast<int64_t>(ny) > kMaxCells) {
                    cell_size *= 2;
                    nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                    ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
                }

                cells.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), {});
                for (size_t local_pos = 0; local_pos < indices.size(); ++local_pos) {
                    const size_t path_idx = indices[local_pos];
                    if (path_idx >= bboxes.size()) continue;
                    const auto& bb = bboxes[path_idx];
                    if (!bb.valid) continue;
                    int ix0 = static_cast<int>((bb.min_x - min_x) / cell_size);
                    int ix1 = static_cast<int>((bb.max_x - min_x) / cell_size);
                    int iy0 = static_cast<int>((bb.min_y - min_y) / cell_size);
                    int iy1 = static_cast<int>((bb.max_y - min_y) / cell_size);
                    ix0 = std::max(0, std::min(ix0, nx - 1));
                    ix1 = std::max(0, std::min(ix1, nx - 1));
                    iy0 = std::max(0, std::min(iy0, ny - 1));
                    iy1 = std::max(0, std::min(iy1, ny - 1));
                    for (int gy = iy0; gy <= iy1; ++gy) {
                        const int row_base = gy * nx;
                        for (int gx = ix0; gx <= ix1; ++gx) {
                            cells[static_cast<size_t>(row_base + gx)].push_back(local_pos);
                        }
                    }
                }
            }

            void query_point(int64_t x, int64_t y, std::vector<size_t>& out_local_pos) const {
                out_local_pos.clear();
                if (cells.empty()) return;
                if (x < min_x || y < min_y || x > max_x || y > max_y) return;
                int gx = static_cast<int>((x - min_x) / cell_size);
                int gy = static_cast<int>((y - min_y) / cell_size);
                gx = std::max(0, std::min(gx, nx - 1));
                gy = std::max(0, std::min(gy, ny - 1));
                out_local_pos = cells[static_cast<size_t>(gy * nx + gx)];
            }
        };

        std::vector<BBox64> build_bboxes(const Paths64& paths) {
            std::vector<BBox64> out(paths.size(), BBox64{});
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto& p = paths[i];
                if (p.size() < 3) continue;
                const auto r = GetBounds(p);
                out[i] = BBox64{r.left, r.top, r.right, r.bottom, true};
            }
            return out;
        }

        int32_t map_point_to_group_from_grid(
            const Point64& probe,
            const Paths64& paths,
            const std::vector<size_t>& path_indices,
            const std::vector<int32_t>& ring_to_group,
            const GroupPointGrid& grid,
            std::vector<size_t>& candidate_local,
            std::vector<int32_t>& groups,
            std::vector<int32_t>& winding,
            std::vector<uint8_t>& on_edge) {
            grid.query_point(probe.x, probe.y, candidate_local);
            if (candidate_local.empty()) return -1;
            groups.clear();
            winding.clear();
            on_edge.clear();
            for (size_t local_pos : candidate_local) {
                if (local_pos >= path_indices.size()) continue;
                const size_t path_idx = path_indices[local_pos];
                if (path_idx >= paths.size() || path_idx >= ring_to_group.size()) continue;
                const int32_t gid = ring_to_group[path_idx];
                if (gid < 0) continue;
                const auto pip = PointInPolygon(probe, paths[path_idx]);
                if (pip == PointInPolygonResult::IsOutside) continue;

                size_t slot = 0;
                for (; slot < groups.size(); ++slot) {
                    if (groups[slot] == gid) break;
                }
                if (slot == groups.size()) {
                    groups.push_back(gid);
                    winding.push_back(0);
                    on_edge.push_back(0);
                }
                if (pip == PointInPolygonResult::IsOn) {
                    on_edge[slot] = 1;
                }
                winding[slot] += IsPositive(paths[path_idx]) ? 1 : -1;
            }

            for (size_t i = 0; i < groups.size(); ++i) {
                if (winding[i] != 0 || on_edge[i] != 0) return groups[i];
            }
            return -1;
        }

        int32_t map_fragment_to_group_from_grid(
            const Path64& fragment,
            const Paths64& paths,
            const std::vector<size_t>& path_indices,
            const std::vector<int32_t>& ring_to_group,
            const GroupPointGrid& grid,
            std::vector<size_t>& candidate_local,
            std::vector<int32_t>& groups,
            std::vector<int32_t>& winding,
            std::vector<uint8_t>& on_edge) {
            if (fragment.empty()) return -1;

            int32_t gid = map_point_to_group_from_grid(
                fragment[0], paths, path_indices, ring_to_group, grid,
                candidate_local, groups, winding, on_edge
            );
            if (gid >= 0) return gid;

            const size_t probe_count = std::min<size_t>(fragment.size(), 4u);
            for (size_t i = 1; i < probe_count; ++i) {
                gid = map_point_to_group_from_grid(
                    fragment[i], paths, path_indices, ring_to_group, grid,
                    candidate_local, groups, winding, on_edge
                );
                if (gid >= 0) return gid;
            }

            if (fragment.size() >= 2) {
                const auto& p0 = fragment[0];
                const auto& p1 = fragment[1];
                Point64 mid((p0.x + p1.x) / 2, (p0.y + p1.y) / 2);
                gid = map_point_to_group_from_grid(
                    mid, paths, path_indices, ring_to_group, grid,
                    candidate_local, groups, winding, on_edge
                );
            }
            return gid;
        }

}  // namespace

}  // namespace boolean_engine_detail

    std::vector<uint64_t> BooleanEngine::compute_intersection_group_pairs(
        const Paths64& subject,
        const Paths64& clip,
        const std::vector<int32_t>& subject_ring_to_group,
        const std::vector<int32_t>& clip_ring_to_group) {
        if (subject.empty() || clip.empty()) return {};

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
#pragma omp parallel reduction(min : min_x, min_y) reduction(max : max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
#pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    const auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);
        if (min_x > max_x || min_y > max_y) return {};

        const size_t total_items = subject.size() + clip.size();
        double target_num_tiles = static_cast<double>(total_items) / 2000.0;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;
        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
#pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[static_cast<size_t>(r * cols + c)].init(
                    min_x + c * tile_dim,
                    min_y + r * tile_dim,
                    tile_dim,
                    tile_dim
                );
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        const auto subject_bboxes = build_bboxes(subject);
        const auto clip_bboxes = build_bboxes(clip);

        const int num_threads = std::max(1, omp_get_max_threads());
        std::vector<std::vector<uint64_t>> tls_pairs(static_cast<size_t>(num_threads));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& local_pairs = tls_pairs[static_cast<size_t>(tid)];
            std::vector<size_t> subj_candidates;
            std::vector<size_t> clip_candidates;
            std::vector<int32_t> group_buf;
            std::vector<int32_t> winding_buf;
            std::vector<uint8_t> on_edge_buf;

#pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < static_cast<int64_t>(tiles.size()); ++i) {
                const auto& tile = tiles[static_cast<size_t>(i)];
                if (tile.subj_indices.empty() || tile.clip_indices.empty()) continue;

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) {
                        if (idx < src.size()) dst.push_back(src[idx]);
                    }
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));
                if (s_local.empty() || c_local.empty()) continue;

                Clipper64 c;
                c.PreserveCollinear(false);
                c.AddSubject(s_local);
                c.AddClip(c_local);
                Paths64 intersection_paths;
                c.Execute(ClipType::Intersection, FillRule::NonZero, intersection_paths);
                if (intersection_paths.empty()) continue;

                GroupPointGrid subj_grid;
                GroupPointGrid clip_grid;
                subj_grid.build(tile.subj_indices, subject_bboxes);
                clip_grid.build(tile.clip_indices, clip_bboxes);

                for (const auto& frag : intersection_paths) {
                    if (frag.size() < 3) continue;
                    const int32_t sg = map_fragment_to_group_from_grid(
                        frag,
                        subject,
                        tile.subj_indices,
                        subject_ring_to_group,
                        subj_grid,
                        subj_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    const int32_t cg = map_fragment_to_group_from_grid(
                        frag,
                        clip,
                        tile.clip_indices,
                        clip_ring_to_group,
                        clip_grid,
                        clip_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    if (sg < 0 || cg < 0) continue;
                    const uint64_t key =
                        (static_cast<uint64_t>(static_cast<uint32_t>(sg)) << 32) |
                        static_cast<uint32_t>(cg);
                    local_pairs.push_back(key);
                }
            }
        }

        std::vector<uint64_t> pairs;
        size_t total = 0;
        for (auto& lp : tls_pairs) {
            if (!lp.empty()) {
                std::sort(lp.begin(), lp.end());
                lp.erase(std::unique(lp.begin(), lp.end()), lp.end());
                total += lp.size();
            }
        }
        pairs.reserve(total);
        for (auto& lp : tls_pairs) {
            pairs.insert(pairs.end(), lp.begin(), lp.end());
        }
        if (!pairs.empty()) {
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        }
        return pairs;
    }

    std::vector<int32_t> BooleanEngine::compute_difference_subject_groups(
        const Paths64& subject,
        const Paths64& clip,
        const std::vector<int32_t>& subject_ring_to_group) {
        if (subject.empty()) return {};

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
#pragma omp parallel reduction(min : min_x, min_y) reduction(max : max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
#pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    const auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);
        if (min_x > max_x || min_y > max_y) return {};

        const size_t total_items = subject.size() + clip.size();
        double target_num_tiles = static_cast<double>(total_items) / 2000.0;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;
        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
#pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[static_cast<size_t>(r * cols + c)].init(
                    min_x + c * tile_dim,
                    min_y + r * tile_dim,
                    tile_dim,
                    tile_dim
                );
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        const auto subject_bboxes = build_bboxes(subject);

        const int num_threads = std::max(1, omp_get_max_threads());
        std::vector<std::vector<int32_t>> tls_groups(static_cast<size_t>(num_threads));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& local_groups = tls_groups[static_cast<size_t>(tid)];
            std::vector<size_t> subj_candidates;
            std::vector<int32_t> group_buf;
            std::vector<int32_t> winding_buf;
            std::vector<uint8_t> on_edge_buf;

#pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < static_cast<int64_t>(tiles.size()); ++i) {
                const auto& tile = tiles[static_cast<size_t>(i)];
                if (tile.subj_indices.empty()) continue;

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) {
                        if (idx < src.size()) dst.push_back(src[idx]);
                    }
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                if (s_local.empty()) continue;
                Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));

                Clipper64 c;
                c.PreserveCollinear(false);
                c.AddSubject(s_local);
                c.AddClip(c_local);
                Paths64 diff_paths;
                c.Execute(ClipType::Difference, FillRule::NonZero, diff_paths);
                if (diff_paths.empty()) continue;

                GroupPointGrid subj_grid;
                subj_grid.build(tile.subj_indices, subject_bboxes);

                for (const auto& frag : diff_paths) {
                    if (frag.size() < 3) continue;
                    const int32_t sg = map_fragment_to_group_from_grid(
                        frag,
                        subject,
                        tile.subj_indices,
                        subject_ring_to_group,
                        subj_grid,
                        subj_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    if (sg >= 0) local_groups.push_back(sg);
                }
            }
        }

        std::vector<int32_t> groups;
        size_t total = 0;
        for (auto& lg : tls_groups) {
            if (!lg.empty()) {
                std::sort(lg.begin(), lg.end());
                lg.erase(std::unique(lg.begin(), lg.end()), lg.end());
                total += lg.size();
            }
        }
        groups.reserve(total);
        for (auto& lg : tls_groups) {
            groups.insert(groups.end(), lg.begin(), lg.end());
        }
        if (!groups.empty()) {
            std::sort(groups.begin(), groups.end());
            groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
        }
        return groups;
    }

    void BooleanEngine::bin_paths(
        const Paths64& paths,
        std::vector<BooleanTile>& tiles,
        int cols, int rows,
        int64_t grid_min_x, int64_t grid_min_y,
        int64_t tile_w, int64_t tile_h,
        bool is_clip_set
    ) {
        const int thread_capacity = omp_get_max_threads();
        int num_threads = 1;
        size_t num_tiles = tiles.size();
        std::vector<std::vector<std::vector<size_t>>> tls_bins(thread_capacity);
        
        #pragma omp parallel
        {
            // A runtime thread limit may admit fewer workers than requested.
            #pragma omp single
            num_threads = omp_get_num_threads();
            int tid = omp_get_thread_num();
            tls_bins[tid].resize(num_tiles);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto& path = paths[i];
                auto r = GetBounds(path);

                // Clamped to the grid before anything is narrowed to int.
                using davinci::common::clamped_cell_index;
                const auto ncols = static_cast<uint64_t>(cols);
                const auto nrows = static_cast<uint64_t>(rows);
                const auto edge_x = static_cast<uint64_t>(tile_w);
                const auto edge_y = static_cast<uint64_t>(tile_h);
                const int c1 = static_cast<int>(clamped_cell_index(r.left, grid_min_x, edge_x, ncols));
                const int c2 = static_cast<int>(clamped_cell_index(r.right, grid_min_x, edge_x, ncols));
                const int r1 = static_cast<int>(clamped_cell_index(r.top, grid_min_y, edge_y, nrows));
                const int r2 = static_cast<int>(clamped_cell_index(r.bottom, grid_min_y, edge_y, nrows));

                for (int row = r1; row <= r2; ++row) {
                    for (int col = c1; col <= c2; ++col) {
                        tls_bins[tid][row * cols + col].push_back(i);
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (size_t t = 0; t < num_tiles; ++t) {
            auto& tile = tiles[t];
            auto& target_vec = is_clip_set ? tile.clip_indices : tile.subj_indices;
            for (int tid = 0; tid < num_threads; ++tid) {
                const auto& local = tls_bins[tid][t];
                if (!local.empty()) target_vec.insert(target_vec.end(), local.begin(), local.end());
            }
        }
    }

    std::pair<Paths64, Paths64> BooleanEngine::execute_andnot(
        const Paths64& subject,
        const Paths64& clip
    ) {
        if (subject.empty()) {
            return {};
        }
        if (clip.empty()) {
            return execute_andnot_direct(subject, clip);
        }

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
            #pragma omp parallel reduction(min: min_x, min_y) reduction(max: max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
                #pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);

        if (min_x > max_x) {
            return {};
        }

        size_t total_items = subject.size() + clip.size();

        if (total_items <= kDirectBooleanMaxItems) {
            return execute_andnot_direct(subject, clip);
        }

        double density_target = 2000.0;
        double target_num_tiles = static_cast<double>(total_items) / density_target;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;

        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
        #pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[r * cols + c].init(min_x + c * tile_dim, min_y + r * tile_dim, tile_dim, tile_dim);
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        int num_threads = omp_get_max_threads();

        std::pair<Paths64, Paths64> final_results;
        {
            PolygonHealer and_healer(num_threads);
            PolygonHealer not_healer(num_threads);
            std::vector<Paths64> and_stable_results(num_threads);
            std::vector<Paths64> not_stable_results(num_threads);

            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < tiles.size(); ++i) {
                auto& tile = tiles[i];
                if (tile.subj_indices.empty()) continue;

                int tid = omp_get_thread_num();

                Path64 tile_path_exact;
                tile_path_exact.reserve(4);
                tile_path_exact.emplace_back(tile.min_x, tile.min_y);
                tile_path_exact.emplace_back(tile.max_x, tile.min_y);
                tile_path_exact.emplace_back(tile.max_x, tile.max_y);
                tile_path_exact.emplace_back(tile.min_x, tile.max_y);

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) dst.push_back(src[idx]);
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                if (s_local.empty()) continue;

                Paths64 c_local;
                if (!tile.clip_indices.empty()) {
                    c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));
                }

                auto clip_paths_to_tile = [&](Paths64&& intermediate, LayerPolygons& out_layer) {
                    if (intermediate.empty()) return;
                    Clipper64 tile_clipper;
                    tile_clipper.PreserveCollinear(false);
                    tile_clipper.AddSubject(intermediate);
                    tile_clipper.AddClip({tile_path_exact});
                    // consume_output reads out_layer.paths only.
                    tile_clipper.Execute(
                        ClipType::Intersection,
                        FillRule::NonZero,
                        out_layer.paths
                    );
                };

                auto consume_output = [&](LayerPolygons& final_layer,
                                          Paths64& stable_paths,
                                          PolygonHealer& healer) {
                    if (final_layer.paths.empty()) return;

                    PolygonProcessResult tile_result;
                    LayerPolygons frac_layer;
                    frac_layer.layer_key = 0;

                    for (auto& poly : final_layer.paths) {
                        bool is_fractured = false;
                        for (const auto& pt : poly) {
                            if (pt.x <= tile.min_x || pt.x >= tile.max_x ||
                                pt.y <= tile.min_y || pt.y >= tile.max_y) {
                                is_fractured = true;
                                break;
                            }
                        }

                        if (is_fractured) {
                            frac_layer.paths.push_back(std::move(poly));
                        } else {
                            StripDuplicates(poly, true);
                            Path64 clean_poly = TrimCollinear(poly, false);
                            if (!clean_poly.empty()) {
                                stable_paths.push_back(std::move(clean_poly));
                            }
                        }
                    }

                    if (!frac_layer.paths.empty()) {
                        tile_result.fractured_layers.push_back(std::move(frac_layer));
                        healer.add_tile_result(tile_result, tid);
                    }
                };

                LayerPolygons and_final_layer;
                and_final_layer.layer_key = 0;
                LayerPolygons not_final_layer;
                not_final_layer.layer_key = 0;

                if (c_local.empty()) {
                    clip_paths_to_tile(std::move(s_local), not_final_layer);
                } else {
                    auto execute_local_boolean = [&](BooleanOp op, LayerPolygons& out_layer) {
                        Clipper64 c1;
                        c1.PreserveCollinear(false);
                        c1.AddSubject(s_local);
                        c1.AddClip(c_local);
                        Paths64 intermediate;
                        c1.Execute(clip_type_for(op), FillRule::NonZero, intermediate);
                        clip_paths_to_tile(std::move(intermediate), out_layer);
                    };

                    execute_local_boolean(BooleanOp::INTERSECTION, and_final_layer);
                    execute_local_boolean(BooleanOp::DIFFERENCE, not_final_layer);
                }

                consume_output(and_final_layer, and_stable_results[tid], and_healer);
                consume_output(not_final_layer, not_stable_results[tid], not_healer);

                tile.subj_indices.clear();
                tile.clip_indices.clear();
            }

            auto finalize_output = [](std::vector<Paths64>& stable_results, PolygonHealer& healer) {
                Paths64 final_result;
                auto healed_layers = healer.heal();

                for (auto& l : healed_layers) {
                    if (l.paths.empty()) continue;
                    l.paths = SimplifyPaths(l.paths, 2.0, true);
                    for (auto& p : l.paths) {
                        StripDuplicates(p, true);
                        p = TrimCollinear(p, false);
                    }
                }

                size_t count = 0;
                for (const auto& s : stable_results) count += s.size();
                for (const auto& l : healed_layers) count += l.paths.size();
                final_result.reserve(count);

                for (auto& s : stable_results) {
                    final_result.insert(final_result.end(), s.begin(), s.end());
                }
                for (auto& l : healed_layers) {
                    final_result.insert(final_result.end(), l.paths.begin(), l.paths.end());
                }

                remove_collinear_vertices(final_result);
                return final_result;
            };

            final_results.first = finalize_output(and_stable_results, and_healer);
            final_results.second = finalize_output(not_stable_results, not_healer);
        }

        return final_results;
    }

    Paths64 BooleanEngine::execute_boolean(const Paths64& subject, const Paths64& clip, BooleanOp op) {
        // THE MERGE SNAPS LIKE THE REFERENCE (merge_snap.hpp): a union's rings
        // are cut where a vertex or a crossing lies within half a dbu of a
        // sloped edge before any union runs, whichever path answers it.
        if (op == BooleanOp::UNION &&
            (paths_have_sloped_edges(subject) || paths_have_sloped_edges(clip))) {
            Paths64 all;
            all.reserve(subject.size() + clip.size());
            all.insert(all.end(), subject.begin(), subject.end());
            all.insert(all.end(), clip.begin(), clip.end());
            if (snap_rings_for_merge(all)) {
                return execute_boolean_body(all, Paths64{}, op);
            }
        }
        return execute_boolean_body(subject, clip, op);
    }

    Paths64 BooleanEngine::execute_boolean_body(const Paths64& subject, const Paths64& clip, BooleanOp op) {
        if (op == BooleanOp::XOR && !subject.empty() && !clip.empty()) {
            const auto a = GetBounds(subject), b = GetBounds(clip);
            if (a.right < b.left || b.right < a.left || a.bottom < b.top || b.bottom < a.top) {
                // Disjoint operands have no common material. Use the union's
                // crossing rounding for each operand's own overlapping rings.
                return execute_boolean(subject, clip, BooleanOp::UNION);
            }
        }
        if (op == BooleanOp::DIFFERENCE) {
            if (subject.empty()) {
                return {};
            }
            if (clip.empty()) {
                return execute_boolean_direct(subject, clip, op);
            }
        }

        if (subject.empty() && clip.empty()) return {};
        if (subject.empty() || clip.empty()) {
            // the sloped-union precise gate below must also cover the
            // one-operand merge case (e.g. self-merge of marker layers)
            if (op != BooleanOp::UNION ||
                subject.size() + clip.size() > kDirectBooleanMaxItems ||
                !(paths_have_sloped_edges(subject) || paths_have_sloped_edges(clip))) {
                return execute_boolean_direct(subject, clip, op);
            }
        }

        if (op == BooleanOp::UNION &&
            subject.size() + clip.size() <= kDirectBooleanMaxItems &&
            (paths_have_sloped_edges(subject) || paths_have_sloped_edges(clip))) {
            Paths64 all;
            all.reserve(subject.size() + clip.size());
            all.insert(all.end(), subject.begin(), subject.end());
            all.insert(all.end(), clip.begin(), clip.end());
            Paths64 result = precise_union_paths(all);
            // The reference's merged answer has no sub-DBU overhang at a
            // sloped crossing (union_snap_rounding.hpp); without this pass
            // they survive rounding as half-DBU^2 spikes (gf180 SB.14a).
            collapse_subpixel_union_overhangs(all, result);
            remove_collinear_vertices(result);
            return result;
        }

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
            #pragma omp parallel reduction(min: min_x, min_y) reduction(max: max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
                #pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    auto r = GetBounds(p[i]);
                    if (r.left < l_min_x)
                        l_min_x = r.left;
                    if (r.top < l_min_y)
                        l_min_y = r.top;
                    if (r.right > l_max_x)
                        l_max_x = r.right;
                    if (r.bottom > l_max_y)
                        l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x); min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x); max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);

        if (min_x > max_x) return {}; 

        size_t total_items = subject.size() + clip.size();

        if (op != BooleanOp::XOR && total_items <= kDirectBooleanMaxItems) {
            return execute_boolean_direct(subject, clip, op);
        }

        const double density_target = boolean_tile_density();
        double target_num_tiles = (double)total_items / density_target;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;

        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
        #pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[r * cols + c].init(min_x + c * tile_dim, min_y + r * tile_dim, tile_dim, tile_dim);
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        int num_threads = omp_get_max_threads();

        PolygonHealer healer(num_threads);
        std::vector<Paths64> stable_results(num_threads);

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < tiles.size(); ++i) {
            auto& tile = tiles[i];

            if (tile.subj_indices.empty() && tile.clip_indices.empty()) continue;

            if (op == BooleanOp::INTERSECTION) {
                if (tile.subj_indices.empty() || tile.clip_indices.empty()) continue;
            }

            if (op == BooleanOp::DIFFERENCE) {
                if (tile.subj_indices.empty()) continue;
            }

            int tid = omp_get_thread_num();

            Path64 tile_path_exact;
            tile_path_exact.reserve(4);
            tile_path_exact.emplace_back(tile.min_x, tile.min_y);
            tile_path_exact.emplace_back(tile.max_x, tile.min_y);
            tile_path_exact.emplace_back(tile.max_x, tile.max_y);
            tile_path_exact.emplace_back(tile.min_x, tile.max_y);

            const int64_t kSafetyMargin = 4096;
            Rect64 tile_rect_buffered(
                tile.min_x - kSafetyMargin,
                tile.min_y - kSafetyMargin,
                tile.max_x + kSafetyMargin,
                tile.max_y + kSafetyMargin
            );

            auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                Paths64 dst;
                dst.reserve(indices.size());
                for (size_t idx : indices) dst.push_back(src[idx]);
                return dst;
            };

            Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
            Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));

            if (s_local.empty() && c_local.empty()) continue;
            if (op == BooleanOp::INTERSECTION && (s_local.empty() || c_local.empty())) continue;
            if (op == BooleanOp::DIFFERENCE && s_local.empty()) continue;

            LayerPolygons final_layer;
            final_layer.layer_key = 0;

            auto clip_paths_to_tile = [&](Paths64&& intermediate) {
                if (intermediate.empty()) return;
                Clipper64 c2;
                c2.PreserveCollinear(false);
                c2.AddSubject(intermediate);
                c2.AddClip({tile_path_exact});
                // Only final_layer.paths is read below.
                c2.Execute(ClipType::Intersection, FillRule::NonZero, final_layer.paths);
            };

            if (op == BooleanOp::UNION &&
                (paths_have_sloped_edges(s_local) || paths_have_sloped_edges(c_local))) {
                // At 10^-4 dbu (precise_clipper_union.hpp): the engine's scan
                // line adds no snap to the reference's (merge_snap.hpp).
                Paths64 all_local = std::move(s_local);
                all_local.insert(all_local.end(), c_local.begin(), c_local.end());
                final_layer.paths = precise_boolean_paths(all_local, {tile_path_exact}, ClipType::Intersection);
            } else if (op == BooleanOp::UNION) {
                Clipper64 merger;
                merger.PreserveCollinear(false);
                merger.AddSubject(s_local);
                merger.AddSubject(c_local);
                merger.AddClip({tile_path_exact});
                merger.Execute(ClipType::Intersection, FillRule::NonZero, final_layer.paths);
            } else {
                Paths64 intermediate;
                Clipper64 c1;
                c1.PreserveCollinear(false);
                c1.AddSubject(s_local);
                c1.AddClip(c_local);
                c1.Execute(clip_type_for(op), FillRule::NonZero, intermediate);
                clip_paths_to_tile(std::move(intermediate));
            }

            PolygonProcessResult tile_result;
            LayerPolygons frac_layer;
            frac_layer.layer_key = 0;

            for (auto& poly : final_layer.paths) {
                bool is_fractured = false;
                for (const auto& pt : poly) {
                    if (pt.x <= tile.min_x || pt.x >= tile.max_x ||
                        pt.y <= tile.min_y || pt.y >= tile.max_y) {
                        is_fractured = true;
                        break;
                    }
                }

                if (is_fractured) {
                    frac_layer.paths.push_back(std::move(poly));
                } else {
                    StripDuplicates(poly, true);
                    Path64 clean_poly = TrimCollinear(poly, false);
                    if (!clean_poly.empty()) {
                        stable_results[tid].push_back(std::move(clean_poly));
                    }
                }
            }

            if (!frac_layer.paths.empty()) {
                tile_result.fractured_layers.push_back(std::move(frac_layer));
                healer.add_tile_result(tile_result, tid);
            }

            tile.subj_indices.clear();
            tile.clip_indices.clear();
        }

        Paths64 final_result;
        {
            auto healed_layers = healer.heal();

            for(auto& l : healed_layers) {
                if (l.paths.empty()) continue;
                l.paths = SimplifyPaths(l.paths, 2.0, true);
                for(auto& p : l.paths) {
                    StripDuplicates(p, true);
                    p = TrimCollinear(p, false);
                }
            }

            size_t count = 0;
            for(const auto& s : stable_results) count += s.size();
            for(const auto& l : healed_layers) count += l.paths.size();
            final_result.reserve(count);

            for (auto& s : stable_results) final_result.insert(final_result.end(), s.begin(), s.end());
            for (auto& l : healed_layers) final_result.insert(final_result.end(), l.paths.begin(), l.paths.end());

            remove_collinear_vertices(final_result);
        }

        return final_result;
    }

}  // namespace davinci::geometry
