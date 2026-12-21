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

#include "filtering/polygon_relation.hpp"
#include "checks/lane/lane.hpp"
#include "connectivity/net_components.hpp"
#include "geometry/boolean_engine.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/topology.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <clipper2/clipper.h>

namespace {
    using davinci::geometry::topology::normalize_owner_index;
    constexpr int64_t kUnlimitedRelationCount = std::numeric_limits<int64_t>::max();

    struct PathInfo {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        double area_abs = 0.0;
        bool is_positive = true;
        Clipper2Lib::Point64 probe = Clipper2Lib::Point64(0, 0);
        bool valid = false;
    };

    using PathBBox = davinci::filtering::RelationPathBBox;

    struct CandidateSegmentRef {
        Clipper2Lib::Point64 a;
        Clipper2Lib::Point64 b;
        PathBBox bbox;
        int32_t local_group = -1;
    };

    struct SegmentSpatialGrid {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        int64_t cell_size = 1;
        int nx = 1;
        int ny = 1;
        const std::vector<CandidateSegmentRef>* segments = nullptr;
        std::vector<std::vector<int32_t>> cells;

        void clear() {
            min_x = min_y = max_x = max_y = 0;
            cell_size = 1;
            nx = ny = 1;
            segments = nullptr;
            cells.clear();
        }

        size_t segment_count() const {
            return segments != nullptr ? segments->size() : 0u;
        }

        const CandidateSegmentRef& segment(size_t index) const {
            return (*segments)[index];
        }

        void build(const std::vector<CandidateSegmentRef>& source_segments) {
            clear();
            if (source_segments.empty()) {
                return;
            }

            segments = &source_segments;

            bool has_any = false;
            int64_t gmin_x = std::numeric_limits<int64_t>::max();
            int64_t gmin_y = std::numeric_limits<int64_t>::max();
            int64_t gmax_x = std::numeric_limits<int64_t>::min();
            int64_t gmax_y = std::numeric_limits<int64_t>::min();

            for (const auto& seg : source_segments) {
                if (!seg.bbox.valid) continue;
                if (!has_any) {
                    has_any = true;
                    gmin_x = seg.bbox.min_x;
                    gmin_y = seg.bbox.min_y;
                    gmax_x = seg.bbox.max_x;
                    gmax_y = seg.bbox.max_y;
                } else {
                    gmin_x = std::min(gmin_x, seg.bbox.min_x);
                    gmin_y = std::min(gmin_y, seg.bbox.min_y);
                    gmax_x = std::max(gmax_x, seg.bbox.max_x);
                    gmax_y = std::max(gmax_y, seg.bbox.max_y);
                }
            }

            if (!has_any) {
                clear();
                return;
            }

            min_x = gmin_x;
            min_y = gmin_y;
            max_x = gmax_x;
            max_y = gmax_y;

            const int64_t span_x = std::max<int64_t>(1, max_x - min_x + 1);
            const int64_t span_y = std::max<int64_t>(1, max_y - min_y + 1);
            const int64_t seg_count = static_cast<int64_t>(source_segments.size());
            const int64_t target_cells = std::max<int64_t>(
                64,
                std::min<int64_t>(262144, seg_count * 4)
            );

            const double area = static_cast<double>(span_x) * static_cast<double>(span_y);
            double cell = std::sqrt(area / static_cast<double>(target_cells));
            if (!std::isfinite(cell) || cell < 1.0) {
                cell = 1.0;
            }
            cell_size = static_cast<int64_t>(std::ceil(cell));
            if (cell_size < 1) cell_size = 1;

            nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
            ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));

            constexpr int64_t kMaxCells = 1'048'576;
            while (static_cast<int64_t>(nx) * static_cast<int64_t>(ny) > kMaxCells) {
                cell_size *= 2;
                nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
            }

            cells.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), {});

            for (size_t i = 0; i < source_segments.size(); ++i) {
                const auto& bb = source_segments[i].bbox;
                if (!bb.valid) continue;

                int ix0 = static_cast<int>((bb.min_x - min_x) / cell_size);
                int ix1 = static_cast<int>((bb.max_x - min_x) / cell_size);
                int iy0 = static_cast<int>((bb.min_y - min_y) / cell_size);
                int iy1 = static_cast<int>((bb.max_y - min_y) / cell_size);

                ix0 = std::max(0, std::min(ix0, nx - 1));
                ix1 = std::max(0, std::min(ix1, nx - 1));
                iy0 = std::max(0, std::min(iy0, ny - 1));
                iy1 = std::max(0, std::min(iy1, ny - 1));

                const int32_t seg_idx = static_cast<int32_t>(i);
                for (int gy = iy0; gy <= iy1; ++gy) {
                    const int row_base = gy * nx;
                    for (int gx = ix0; gx <= ix1; ++gx) {
                        cells[static_cast<size_t>(row_base + gx)].push_back(seg_idx);
                    }
                }
            }
        }

        void query(
            const PathBBox& query_bbox,
            std::vector<int32_t>& out_indices,
            std::vector<uint32_t>& seen_segment,
            uint32_t& seen_epoch) const {
            out_indices.clear();
            if (!query_bbox.valid || cells.empty()) return;
            if (query_bbox.max_x < min_x || query_bbox.max_y < min_y ||
                query_bbox.min_x > max_x || query_bbox.min_y > max_y) {
                return;
            }

            const size_t seg_count = segment_count();
            if (seen_segment.size() != seg_count) {
                seen_segment.assign(seg_count, 0);
                seen_epoch = 1;
            } else {
                ++seen_epoch;
                if (seen_epoch == 0) {
                    std::fill(seen_segment.begin(), seen_segment.end(), 0);
                    seen_epoch = 1;
                }
            }

            auto mark_segment = [&](int32_t seg_idx) {
                if (seg_idx < 0) return;
                const size_t idx = static_cast<size_t>(seg_idx);
                if (idx >= seg_count) return;
                if (seen_segment[idx] == seen_epoch) return;
                seen_segment[idx] = seen_epoch;
                out_indices.push_back(seg_idx);
            };

            int ix0 = static_cast<int>((query_bbox.min_x - min_x) / cell_size);
            int ix1 = static_cast<int>((query_bbox.max_x - min_x) / cell_size);
            int iy0 = static_cast<int>((query_bbox.min_y - min_y) / cell_size);
            int iy1 = static_cast<int>((query_bbox.max_y - min_y) / cell_size);

            ix0 = std::max(0, std::min(ix0, nx - 1));
            ix1 = std::max(0, std::min(ix1, nx - 1));
            iy0 = std::max(0, std::min(iy0, ny - 1));
            iy1 = std::max(0, std::min(iy1, ny - 1));

            for (int gy = iy0; gy <= iy1; ++gy) {
                const int row_base = gy * nx;
                for (int gx = ix0; gx <= ix1; ++gx) {
                    const auto& cell = cells[static_cast<size_t>(row_base + gx)];
                    for (int32_t seg_idx : cell) {
                        mark_segment(seg_idx);
                    }
                }
            }
        }
    };

    struct InteractingTouchScratch {
        std::vector<int32_t> candidate_rings;
        std::vector<int32_t> candidate_ring_groups;
        std::vector<int32_t> candidate_segment_indices;
        std::vector<uint32_t> segment_seen;
        uint32_t segment_seen_epoch = 0;
        std::vector<CandidateSegmentRef> candidate_segments;
        SegmentSpatialGrid segment_grid;
        std::unordered_map<int32_t, int32_t> group_to_local;
        std::vector<int32_t> candidate_group_ids;
        std::vector<uint8_t> touched_group_flags;
        std::vector<int32_t> touch_groups;

        void reset_candidates() {
            candidate_rings.clear();
            candidate_ring_groups.clear();
            candidate_segment_indices.clear();
            candidate_segments.clear();
            segment_grid.clear();
            group_to_local.clear();
            candidate_group_ids.clear();
            touched_group_flags.clear();
            touch_groups.clear();
        }
    };

    struct RingSpatialGrid {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        int64_t cell_size = 1;
        int nx = 1;
        int ny = 1;
        std::vector<std::vector<int32_t>> cells;
        std::vector<PathBBox> bboxes;
        bool has_topology = false;
        bool expand_owner_closure = true;
        std::vector<int32_t> owners;
        std::unordered_map<int32_t, std::vector<int32_t>> owner_to_ring_indices;

        void build(const davinci::geometry::LayerPolygons& layer, bool expand_owner = true) {
            const auto& paths = layer.paths;
            const size_t n_paths = paths.size();
            if (n_paths > 0 && !layer.has_valid_topology()) {
                throw std::runtime_error(
                    "RingSpatialGrid::build requires topology metadata for non-empty input"
                );
            }
            bboxes.assign(n_paths, PathBBox{});
            expand_owner_closure = expand_owner;

            bool has_any = false;
            int64_t gmin_x = std::numeric_limits<int64_t>::max();
            int64_t gmin_y = std::numeric_limits<int64_t>::max();
            int64_t gmax_x = std::numeric_limits<int64_t>::min();
            int64_t gmax_y = std::numeric_limits<int64_t>::min();

            for (size_t i = 0; i < n_paths; ++i) {
                const auto& path = paths[i];
                if (path.size() < 3) continue;
                auto r = Clipper2Lib::GetBounds(path);
                bboxes[i] = PathBBox{r.left, r.top, r.right, r.bottom, true};
                if (!has_any) {
                    has_any = true;
                    gmin_x = r.left;
                    gmin_y = r.top;
                    gmax_x = r.right;
                    gmax_y = r.bottom;
                } else {
                    if (r.left < gmin_x) gmin_x = r.left;
                    if (r.top < gmin_y) gmin_y = r.top;
                    if (r.right > gmax_x) gmax_x = r.right;
                    if (r.bottom > gmax_y) gmax_y = r.bottom;
                }
            }

            if (!has_any) {
                min_x = min_y = max_x = max_y = 0;
                nx = ny = 1;
                cell_size = 1;
                cells.assign(1, {});
                has_topology = false;
                owners.clear();
                owner_to_ring_indices.clear();
                return;
            }

            min_x = gmin_x;
            min_y = gmin_y;
            max_x = gmax_x;
            max_y = gmax_y;

            const int64_t span_x = std::max<int64_t>(1, max_x - min_x + 1);
            const int64_t span_y = std::max<int64_t>(1, max_y - min_y + 1);

            const int64_t ring_count = static_cast<int64_t>(n_paths);
            const int64_t target_cells = std::max<int64_t>(
                64,
                std::min<int64_t>(262144, ring_count * 4)
            );

            const double area = static_cast<double>(span_x) * static_cast<double>(span_y);
            double cell = std::sqrt(area / static_cast<double>(target_cells));
            if (!std::isfinite(cell) || cell < 1.0) {
                cell = 1.0;
            }
            cell_size = static_cast<int64_t>(std::ceil(cell));
            if (cell_size < 1) cell_size = 1;

            nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
            ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));

            constexpr int64_t kMaxCells = 1'048'576;
            while (static_cast<int64_t>(nx) * static_cast<int64_t>(ny) > kMaxCells) {
                cell_size *= 2;
                nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
            }

            cells.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), {});

            for (size_t i = 0; i < n_paths; ++i) {
                const auto& bb = bboxes[i];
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
                        cells[static_cast<size_t>(row_base + gx)].push_back(static_cast<int32_t>(i));
                    }
                }
            }

            has_topology = (n_paths > 0);
            owners.clear();
            owner_to_ring_indices.clear();
            if (has_topology) {
                owners = layer.owner_idx;
                owner_to_ring_indices.reserve(n_paths);
                for (size_t i = 0; i < n_paths; ++i) {
                    if (!bboxes[i].valid) continue;
                    int32_t owner = owners[i];
                    if (owner < 0 || static_cast<size_t>(owner) >= n_paths) {
                        owner = static_cast<int32_t>(i);
                    }
                    owner_to_ring_indices[owner].push_back(static_cast<int32_t>(i));
                }
            }
        }

        void query(int64_t qmin_x, int64_t qmin_y, int64_t qmax_x, int64_t qmax_y,
                   std::vector<int32_t>& out_indices) const {
            out_indices.clear();
            if (cells.empty()) return;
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
                    const auto& cell = cells[static_cast<size_t>(row_base + gx)];
                    out_indices.insert(out_indices.end(), cell.begin(), cell.end());
                }
            }

            if (out_indices.empty()) return;

            std::sort(out_indices.begin(), out_indices.end());
            out_indices.erase(std::unique(out_indices.begin(), out_indices.end()), out_indices.end());

            if (!has_topology || !expand_owner_closure) return;

            const size_t base_count = out_indices.size();
            for (size_t i = 0; i < base_count; ++i) {
                const int32_t ring_idx = out_indices[i];
                int32_t owner = owners[static_cast<size_t>(ring_idx)];
                if (owner < 0 || static_cast<size_t>(owner) >= owners.size()) {
                    owner = ring_idx;
                }
                auto it = owner_to_ring_indices.find(owner);
                if (it != owner_to_ring_indices.end()) {
                    out_indices.insert(out_indices.end(), it->second.begin(), it->second.end());
                }
            }

            std::sort(out_indices.begin(), out_indices.end());
            out_indices.erase(std::unique(out_indices.begin(), out_indices.end()), out_indices.end());
        }

        template <typename Callback>
        void for_each_candidate(
            int64_t qmin_x,
            int64_t qmin_y,
            int64_t qmax_x,
            int64_t qmax_y,
            Callback&& callback) const {
            if (cells.empty()) return;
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
                    const auto& cell = cells[static_cast<size_t>(row_base + gx)];
                    for (int32_t ridx : cell) {
                        callback(ridx);
                    }
                }
            }
        }
    };

    std::vector<std::vector<int32_t>> build_primary_groups(
        const davinci::geometry::LayerPolygons& layer) {
        const size_t n_paths = layer.paths.size();
        if (n_paths > 0 && !layer.has_valid_topology()) {
            throw std::runtime_error(
                "build_primary_groups requires topology metadata for non-empty input"
            );
        }

        std::vector<int32_t> owner_to_group(n_paths, -1);
        std::vector<std::vector<int32_t>> groups;
        groups.reserve(n_paths);

        for (size_t i = 0; i < n_paths; ++i) {
            if (layer.paths[i].size() < 3) continue;
            int32_t owner = layer.owner_idx[i];
            if (owner < 0 || static_cast<size_t>(owner) >= n_paths) {
                owner = static_cast<int32_t>(i);
            }

            int32_t group_idx = owner_to_group[static_cast<size_t>(owner)];
            if (group_idx < 0) {
                group_idx = static_cast<int32_t>(groups.size());
                owner_to_group[static_cast<size_t>(owner)] = group_idx;
                groups.emplace_back();
            }
            groups[static_cast<size_t>(group_idx)].push_back(static_cast<int32_t>(i));
        }

        for (auto& g : groups) {
            std::sort(g.begin(), g.end());
        }
        std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) {
            return !a.empty() && !b.empty() && a.front() < b.front();
        });
        return groups;
    }

    std::vector<int32_t> build_ring_to_group(
        const Clipper2Lib::Paths64& paths,
        const std::vector<std::vector<int32_t>>& groups) {
        std::vector<int32_t> ring_to_group(paths.size(), -1);
        for (size_t g = 0; g < groups.size(); ++g) {
            for (int32_t ridx : groups[g]) {
                if (ridx < 0) continue;
                const size_t r = static_cast<size_t>(ridx);
                if (r < ring_to_group.size() && ring_to_group[r] < 0) {
                    ring_to_group[r] = static_cast<int32_t>(g);
                }
            }
        }
        return ring_to_group;
    }

    void build_group_index(
        const davinci::geometry::LayerPolygons& layer,
        std::vector<std::vector<int32_t>>& groups,
        std::vector<int32_t>& ring_to_group) {
        groups = build_primary_groups(layer);
        ring_to_group = build_ring_to_group(layer.paths, groups);
    }

    void validate_relation_count_bounds(
        const char* method_name,
        int64_t min_count,
        int64_t max_count) {
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error(std::string(method_name) + " expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error(std::string(method_name) + " expects min_count <= max_count");
        }
    }

    inline bool relation_count_in_range(
        int64_t count,
        int64_t min_count,
        int64_t max_count) {
        return count >= min_count && count <= max_count;
    }

    std::vector<int64_t> compute_overlap_counts(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        const std::vector<std::vector<int32_t>>& groups) {
        std::vector<int64_t> counts(groups.size(), 0);
        if (groups.empty() || secondary.paths.empty()) {
            return counts;
        }

        std::vector<int32_t> primary_ring_to_group = build_ring_to_group(primary.paths, groups);
        std::vector<std::vector<int32_t>> secondary_groups;
        std::vector<int32_t> secondary_ring_to_group;
        build_group_index(secondary, secondary_groups, secondary_ring_to_group);

        std::vector<uint64_t> relation_pairs =
            davinci::geometry::BooleanEngine::compute_intersection_group_pairs(
                primary.paths,
                secondary.paths,
                primary_ring_to_group,
                secondary_ring_to_group
            );

        for (uint64_t key : relation_pairs) {
            const int32_t pg = static_cast<int32_t>(key >> 32);
            if (pg >= 0 && static_cast<size_t>(pg) < counts.size()) {
                counts[static_cast<size_t>(pg)] += 1;
            }
        }

        return counts;
    }

    davinci::geometry::LayerPolygons materialize_selected_groups(
        const davinci::geometry::LayerPolygons& primary,
        const std::vector<std::vector<int32_t>>& groups,
        const std::vector<uint8_t>& keep_group) {
        davinci::geometry::LayerPolygons out;
        out.layer_key = primary.layer_key;

        const auto& primary_paths = primary.paths;
        if (groups.empty() || keep_group.empty()) {
            return out;
        }

        std::vector<uint8_t> selected_path(primary_paths.size(), 0);
        for (size_t g = 0; g < groups.size() && g < keep_group.size(); ++g) {
            if (!keep_group[g]) continue;
            for (int32_t idx : groups[g]) {
                if (idx >= 0 && static_cast<size_t>(idx) < selected_path.size()) {
                    selected_path[static_cast<size_t>(idx)] = 1;
                }
            }
        }

        size_t selected_count = 0;
        for (size_t i = 0; i < selected_path.size(); ++i) {
            if (selected_path[i] && primary_paths[i].size() >= 3) {
                ++selected_count;
            }
        }
        if (selected_count == 0) {
            return out;
        }

        out.paths.reserve(selected_count);
        out.parent_idx.assign(selected_count, -1);
        out.owner_idx.assign(selected_count, -1);

        std::vector<int32_t> old_to_new(primary_paths.size(), -1);
        int32_t next_new = 0;
        for (size_t i = 0; i < primary_paths.size(); ++i) {
            if (!selected_path[i] || primary_paths[i].size() < 3) continue;
            old_to_new[i] = next_new++;
            out.paths.push_back(primary_paths[i]);
        }

        for (size_t old_idx = 0; old_idx < primary_paths.size(); ++old_idx) {
            const int32_t new_idx = old_to_new[old_idx];
            if (new_idx < 0) continue;

            int32_t parent = primary.parent_idx[old_idx];
            if (parent >= 0 && static_cast<size_t>(parent) < old_to_new.size()) {
                parent = old_to_new[static_cast<size_t>(parent)];
            } else {
                parent = -1;
            }

            int32_t owner = primary.owner_idx[old_idx];
            if (owner >= 0 && static_cast<size_t>(owner) < old_to_new.size()) {
                owner = old_to_new[static_cast<size_t>(owner)];
            } else {
                owner = new_idx;
            }
            if (owner < 0) owner = new_idx;

            out.parent_idx[static_cast<size_t>(new_idx)] = parent;
            out.owner_idx[static_cast<size_t>(new_idx)] = owner;
        }

        out.topology_valid = true;
        davinci::geometry::properties::copy_selected_path_properties(
            out,
            primary,
            old_to_new,
            "polygon relation materialize_selected_groups"
        );
        return out;
    }


    // SplitMix64-style finalizer used to combine hashes of integer coordinates.
    inline uint64_t hash_mix(uint64_t h, uint64_t k) {
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        h ^= k;
        h = (h << 13) | (h >> 51);
        return h * 0x9e3779b97f4a7c15ULL;
    }

    // Returns the effective ring length, treating a closing-duplicate vertex as unused
    inline size_t effective_ring_len(const Clipper2Lib::Path64& path) {
        size_t n = path.size();
        if (n > 1u && path.front() == path.back()) --n;
        return n;
    }

    // True iff rotation (start_a, reverse_a) of `path` over the first `n` vertices
    // is lex-less than (start_b, reverse_b).
    bool rotation_less(
        const Clipper2Lib::Path64& path, size_t n,
        size_t start_a, bool reverse_a,
        size_t start_b, bool reverse_b
    ) {
        for (size_t i = 0; i < n; ++i) {
            const size_t ia = reverse_a ? (start_a + n - i) % n : (start_a + i) % n;
            const size_t ib = reverse_b ? (start_b + n - i) % n : (start_b + i) % n;
            const auto& pa = path[ia];
            const auto& pb = path[ib];
            if (pa.x != pb.x) return pa.x < pb.x;
            if (pa.y != pb.y) return pa.y < pb.y;
        }
        return false;
    }

    // Find the lex-min (start, reverse) rotation across the first `n` vertices of `path`.
    void find_canonical_rotation(
        const Clipper2Lib::Path64& path, size_t n,
        size_t& best_start, bool& best_reverse
    ) {
        best_start = 0;
        best_reverse = false;
        for (size_t i = 0; i < n; ++i) {
            if (rotation_less(path, n, i, false, best_start, best_reverse)) {
                best_start = i; best_reverse = false;
            }
            if (rotation_less(path, n, i, true, best_start, best_reverse)) {
                best_start = i; best_reverse = true;
            }
        }
    }

    bool bbox_rectangle_corners(
        const Clipper2Lib::Path64& path,
        size_t n,
        int64_t& min_x,
        int64_t& min_y,
        int64_t& max_x,
        int64_t& max_y
    ) {
        if (n != 4u) return false;

        min_x = max_x = path[0].x;
        min_y = max_y = path[0].y;
        for (size_t i = 1; i < n; ++i) {
            min_x = std::min<int64_t>(min_x, path[i].x);
            min_y = std::min<int64_t>(min_y, path[i].y);
            max_x = std::max<int64_t>(max_x, path[i].x);
            max_y = std::max<int64_t>(max_y, path[i].y);
        }
        if (min_x == max_x || min_y == max_y) return false;

        uint8_t mask = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto& p = path[i];
            uint8_t bit = 0;
            if (p.x == min_x && p.y == min_y) {
                bit = 1u << 0;
            } else if (p.x == min_x && p.y == max_y) {
                bit = 1u << 1;
            } else if (p.x == max_x && p.y == max_y) {
                bit = 1u << 2;
            } else if (p.x == max_x && p.y == min_y) {
                bit = 1u << 3;
            } else {
                return false;
            }
            if ((mask & bit) != 0u) return false;
            mask = static_cast<uint8_t>(mask | bit);
        }
        return mask == 0x0fu;
    }

    uint64_t canonical_bbox_rectangle_hash(
        int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y
    ) {
        uint64_t h = 4u * 0x9e3779b97f4a7c15ULL;
        h = hash_mix(h, static_cast<uint64_t>(min_x));
        h = hash_mix(h, static_cast<uint64_t>(min_y));
        h = hash_mix(h, static_cast<uint64_t>(min_x));
        h = hash_mix(h, static_cast<uint64_t>(max_y));
        h = hash_mix(h, static_cast<uint64_t>(max_x));
        h = hash_mix(h, static_cast<uint64_t>(max_y));
        h = hash_mix(h, static_cast<uint64_t>(max_x));
        h = hash_mix(h, static_cast<uint64_t>(min_y));
        return h;
    }

    // 64-bit canonical ring hash. Assumes the input ring is already canonical
    uint64_t canonical_ring_hash(const Clipper2Lib::Path64& path) {
        const size_t n = effective_ring_len(path);
        if (n == 0u) return 0u;

        int64_t min_x = 0, min_y = 0, max_x = 0, max_y = 0;
        if (bbox_rectangle_corners(path, n, min_x, min_y, max_x, max_y)) {
            return canonical_bbox_rectangle_hash(min_x, min_y, max_x, max_y);
        }

        size_t best_start = 0;
        bool best_reverse = false;
        find_canonical_rotation(path, n, best_start, best_reverse);

        uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < n; ++i) {
            const size_t idx = best_reverse
                ? (best_start + n - i) % n
                : (best_start + i) % n;
            const auto& p = path[idx];
            h = hash_mix(h, static_cast<uint64_t>(p.x));
            h = hash_mix(h, static_cast<uint64_t>(p.y));
        }
        return h;
    }

    // Combines the canonical ring hashes of a polygon group into a single 64-bit
    uint64_t canonical_group_hash(
        const davinci::geometry::LayerPolygons& layer,
        const std::vector<int32_t>& group
    ) {
        // Reuse a thread-local scratch buffer to avoid per-call allocation for the
        // sort buffer. Cleared inline below.
        thread_local std::vector<uint64_t> scratch;
        scratch.clear();
        scratch.reserve(group.size());
        for (int32_t idx : group) {
            if (idx < 0 || static_cast<size_t>(idx) >= layer.paths.size()) continue;
            const auto& path = layer.paths[static_cast<size_t>(idx)];
            if (path.size() < 3u) continue;
            scratch.push_back(canonical_ring_hash(path));
        }
        std::sort(scratch.begin(), scratch.end());
        uint64_t h = scratch.size() * 0xbf58476d1ce4e5b9ULL;
        for (uint64_t rh : scratch) {
            h = hash_mix(h, rh);
        }
        return h;
    }

    std::vector<PathBBox> build_path_bboxes(const Clipper2Lib::Paths64& paths) {
        std::vector<PathBBox> out(paths.size(), PathBBox{});
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            if (path.size() < 2) continue;
            const auto r = Clipper2Lib::GetBounds(path);
            out[i] = PathBBox{r.left, r.top, r.right, r.bottom, true};
        }
        return out;
    }

    inline bool bboxes_overlap(const PathBBox& a, const PathBBox& b) {
        if (!a.valid || !b.valid) return false;
        return !(a.max_x < b.min_x || b.max_x < a.min_x ||
                 a.max_y < b.min_y || b.max_y < a.min_y);
    }

    inline Clipper2Lib::Point64 bbox_center(const PathBBox& bb) {
        return Clipper2Lib::Point64(
            bb.min_x + (bb.max_x - bb.min_x) / 2,
            bb.min_y + (bb.max_y - bb.min_y) / 2
        );
    }

    enum class PointFillRelation : uint8_t {
        Outside,
        Inside,
        OnBoundary,
    };

    PointFillRelation classify_point_against_rings(
        const Clipper2Lib::Point64& probe,
        const Clipper2Lib::Paths64& paths,
        const std::vector<int32_t>& rings,
        const std::vector<uint8_t>& ring_is_positive) {
        int32_t winding = 0;
        bool on_boundary = false;

        for (int32_t ridx : rings) {
            if (ridx < 0) continue;
            const size_t path_idx = static_cast<size_t>(ridx);
            if (path_idx >= paths.size() || path_idx >= ring_is_positive.size()) continue;
            const auto pip = Clipper2Lib::PointInPolygon(probe, paths[path_idx]);
            if (pip == Clipper2Lib::PointInPolygonResult::IsOutside) continue;
            if (pip == Clipper2Lib::PointInPolygonResult::IsOn) {
                on_boundary = true;
            }
            winding += ring_is_positive[path_idx] ? 1 : -1;
        }

        if (on_boundary) return PointFillRelation::OnBoundary;
        return (winding != 0) ? PointFillRelation::Inside : PointFillRelation::Outside;
    }

    void collect_secondary_candidate_rings(
        const RingSpatialGrid& grid,
        const PathBBox& query_bbox,
        std::vector<int32_t>& out_indices,
        std::vector<uint32_t>& seen_ring,
        uint32_t& seen_epoch) {
        out_indices.clear();
        if (!query_bbox.valid || grid.cells.empty()) return;

        const size_t ring_count = grid.bboxes.size();
        if (seen_ring.size() != ring_count) {
            seen_ring.assign(ring_count, 0);
            seen_epoch = 1;
        } else {
            ++seen_epoch;
            if (seen_epoch == 0) {
                std::fill(seen_ring.begin(), seen_ring.end(), 0);
                seen_epoch = 1;
            }
        }

        auto mark_ring = [&](int32_t ring_idx) {
            if (ring_idx < 0) return;
            const size_t idx = static_cast<size_t>(ring_idx);
            if (idx >= ring_count) return;
            if (seen_ring[idx] == seen_epoch) return;
            seen_ring[idx] = seen_epoch;
            out_indices.push_back(ring_idx);
        };

        grid.for_each_candidate(
            query_bbox.min_x,
            query_bbox.min_y,
            query_bbox.max_x,
            query_bbox.max_y,
            [&](int32_t ring_idx) {
                mark_ring(ring_idx);
            }
        );

        if (out_indices.empty() || !grid.has_topology || !grid.expand_owner_closure) {
            return;
        }

        const size_t base_count = out_indices.size();
        for (size_t i = 0; i < base_count; ++i) {
            const int32_t ring_idx = out_indices[i];
            const int32_t owner = normalize_owner_index(
                grid.owners[static_cast<size_t>(ring_idx)],
                grid.owners.size(),
                static_cast<size_t>(ring_idx)
            );
            auto it = grid.owner_to_ring_indices.find(owner);
            if (it == grid.owner_to_ring_indices.end()) continue;
            for (int32_t owned_ring : it->second) {
                mark_ring(owned_ring);
            }
        }
    }

    bool group_has_area_overlap_with_candidates(
        const std::vector<int32_t>& group,
        const Clipper2Lib::Paths64& primary_paths,
        const std::vector<int32_t>& candidate_rings,
        const Clipper2Lib::Paths64& secondary_paths,
        Clipper2Lib::Paths64& subject_local,
        Clipper2Lib::Paths64& clip_local) {
        subject_local.clear();
        clip_local.clear();
        subject_local.reserve(group.size());
        clip_local.reserve(candidate_rings.size());

        for (int32_t ridx : group) {
            if (ridx < 0) continue;
            const size_t path_idx = static_cast<size_t>(ridx);
            if (path_idx < primary_paths.size() && primary_paths[path_idx].size() >= 3) {
                subject_local.push_back(primary_paths[path_idx]);
            }
        }
        if (subject_local.empty()) return false;

        for (int32_t ridx : candidate_rings) {
            if (ridx < 0) continue;
            const size_t path_idx = static_cast<size_t>(ridx);
            if (path_idx < secondary_paths.size() && secondary_paths[path_idx].size() >= 3) {
                clip_local.push_back(secondary_paths[path_idx]);
            }
        }
        if (clip_local.empty()) return false;

        Clipper2Lib::Clipper64 clipper;
        clipper.PreserveCollinear(false);
        clipper.AddSubject(subject_local);
        clipper.AddClip(clip_local);

        Clipper2Lib::Paths64 overlap;
        clipper.Execute(
            Clipper2Lib::ClipType::Intersection,
            Clipper2Lib::FillRule::NonZero,
            overlap
        );
        return !overlap.empty();
    }

    std::vector<uint8_t> compute_groups_with_area_overlap_fast(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        const std::vector<std::vector<int32_t>>& groups,
        const std::vector<PathBBox>& primary_bboxes) {
        const auto& primary_paths = primary.paths;
        const auto& secondary_paths = secondary.paths;

        RingSpatialGrid secondary_grid;
        secondary_grid.build(secondary, true);

        std::vector<uint8_t> primary_ring_positive(primary_paths.size(), 0);
        for (size_t i = 0; i < primary_paths.size(); ++i) {
            if (primary_paths[i].size() >= 3) {
                primary_ring_positive[i] =
                    static_cast<uint8_t>(Clipper2Lib::IsPositive(primary_paths[i]));
            }
        }

        std::vector<uint8_t> secondary_ring_positive(secondary_paths.size(), 0);
        for (size_t i = 0; i < secondary_paths.size(); ++i) {
            if (secondary_paths[i].size() >= 3) {
                secondary_ring_positive[i] =
                    static_cast<uint8_t>(Clipper2Lib::IsPositive(secondary_paths[i]));
            }
        }

        std::vector<PathBBox> group_bboxes(groups.size(), PathBBox{});
        std::vector<Clipper2Lib::Point64> group_probes(groups.size(), Clipper2Lib::Point64(0, 0));
        std::vector<uint8_t> group_probe_valid(groups.size(), 0);

        for (size_t g = 0; g < groups.size(); ++g) {
            const auto& group = groups[g];
            bool has_bbox = false;
            PathBBox group_bb{};
            for (int32_t ridx : group) {
                if (ridx < 0) continue;
                const size_t path_idx = static_cast<size_t>(ridx);
                if (path_idx >= primary_bboxes.size()) continue;
                const auto& bb = primary_bboxes[path_idx];
                if (!bb.valid) continue;
                if (!has_bbox) {
                    group_bb = bb;
                    has_bbox = true;
                } else {
                    group_bb.min_x = std::min(group_bb.min_x, bb.min_x);
                    group_bb.min_y = std::min(group_bb.min_y, bb.min_y);
                    group_bb.max_x = std::max(group_bb.max_x, bb.max_x);
                    group_bb.max_y = std::max(group_bb.max_y, bb.max_y);
                }
            }
            if (!has_bbox) continue;
            group_bb.valid = true;
            group_bboxes[g] = group_bb;

            const auto probe = bbox_center(group_bb);
            if (classify_point_against_rings(probe, primary_paths, group, primary_ring_positive) ==
                PointFillRelation::Inside) {
                group_probes[g] = probe;
                group_probe_valid[g] = 1;
            }
        }

        std::vector<uint8_t> has_overlap(groups.size(), 0);

#pragma omp parallel
        {
            std::vector<int32_t> candidate_rings;
            std::vector<uint32_t> seen_rings;
            uint32_t seen_epoch = 0;
            Clipper2Lib::Paths64 subject_local;
            Clipper2Lib::Paths64 clip_local;

#pragma omp for schedule(dynamic)
            for (int64_t gi = 0; gi < static_cast<int64_t>(groups.size()); ++gi) {
                const size_t g = static_cast<size_t>(gi);
                const auto& group_bb = group_bboxes[g];
                if (!group_bb.valid) continue;

                collect_secondary_candidate_rings(
                    secondary_grid,
                    group_bb,
                    candidate_rings,
                    seen_rings,
                    seen_epoch
                );
                if (candidate_rings.empty()) continue;

                bool resolved = false;
                if (group_probe_valid[g]) {
                    const auto relation = classify_point_against_rings(
                        group_probes[g],
                        secondary_paths,
                        candidate_rings,
                        secondary_ring_positive
                    );
                    if (relation == PointFillRelation::Inside) {
                        has_overlap[g] = 1;
                        resolved = true;
                    }
                }

                if (resolved) continue;

                if (group_has_area_overlap_with_candidates(
                    groups[g],
                    primary_paths,
                    candidate_rings,
                    secondary_paths,
                    subject_local,
                    clip_local
                )) {
                    has_overlap[g] = 1;
                }
            }
        }

        return has_overlap;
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

    inline bool segments_touch_or_intersect_i64(
        const Clipper2Lib::Point64& a,
        const Clipper2Lib::Point64& b,
        const Clipper2Lib::Point64& c,
        const Clipper2Lib::Point64& d) {
        if (!segment_bbox_overlap_i64(a, b, c, d)) return false;

        const bool ab_horizontal = (a.y == b.y);
        const bool ab_vertical = (a.x == b.x);
        const bool cd_horizontal = (c.y == d.y);
        const bool cd_vertical = (c.x == d.x);
        if ((ab_horizontal || ab_vertical) && (cd_horizontal || cd_vertical)) {
            if (ab_horizontal && cd_horizontal) {
                if (a.y != c.y) return false;
                const int64_t ab_min = std::min(a.x, b.x);
                const int64_t ab_max = std::max(a.x, b.x);
                const int64_t cd_min = std::min(c.x, d.x);
                const int64_t cd_max = std::max(c.x, d.x);
                return std::max(ab_min, cd_min) <= std::min(ab_max, cd_max);
            }
            if (ab_vertical && cd_vertical) {
                if (a.x != c.x) return false;
                const int64_t ab_min = std::min(a.y, b.y);
                const int64_t ab_max = std::max(a.y, b.y);
                const int64_t cd_min = std::min(c.y, d.y);
                const int64_t cd_max = std::max(c.y, d.y);
                return std::max(ab_min, cd_min) <= std::min(ab_max, cd_max);
            }
            if (ab_horizontal && cd_vertical) {
                const int64_t ab_min_x = std::min(a.x, b.x);
                const int64_t ab_max_x = std::max(a.x, b.x);
                const int64_t cd_min_y = std::min(c.y, d.y);
                const int64_t cd_max_y = std::max(c.y, d.y);
                return c.x >= ab_min_x && c.x <= ab_max_x &&
                       a.y >= cd_min_y && a.y <= cd_max_y;
            }
            if (ab_vertical && cd_horizontal) {
                const int64_t cd_min_x = std::min(c.x, d.x);
                const int64_t cd_max_x = std::max(c.x, d.x);
                const int64_t ab_min_y = std::min(a.y, b.y);
                const int64_t ab_max_y = std::max(a.y, b.y);
                return a.x >= cd_min_x && a.x <= cd_max_x &&
                       c.y >= ab_min_y && c.y <= ab_max_y;
            }
        }

        const int o1 = orient_sign_i128(a, b, c);
        const int o2 = orient_sign_i128(a, b, d);
        const int o3 = orient_sign_i128(c, d, a);
        const int o4 = orient_sign_i128(c, d, b);

        if (o1 == 0 && on_segment_i64(a, b, c)) return true;
        if (o2 == 0 && on_segment_i64(a, b, d)) return true;
        if (o3 == 0 && on_segment_i64(c, d, a)) return true;
        if (o4 == 0 && on_segment_i64(c, d, b)) return true;

        return ((o1 > 0) != (o2 > 0)) && ((o3 > 0) != (o4 > 0));
    }

    void collect_touching_secondary_groups(
        const std::vector<int32_t>& group,
        const Clipper2Lib::Paths64& primary_paths,
        const std::vector<PathBBox>& primary_bboxes,
        const RingSpatialGrid& secondary_grid,
        const Clipper2Lib::Paths64& secondary_paths,
        const std::vector<int32_t>& secondary_ring_to_group,
        const std::vector<int32_t>& overlap_groups,
        InteractingTouchScratch& scratch,
        std::vector<int32_t>& out_groups) {
        out_groups.clear();
        if (group.empty()) return;

        int64_t cmin_x = std::numeric_limits<int64_t>::max();
        int64_t cmin_y = std::numeric_limits<int64_t>::max();
        int64_t cmax_x = std::numeric_limits<int64_t>::min();
        int64_t cmax_y = std::numeric_limits<int64_t>::min();
        bool has_bbox = false;

        for (int32_t idx : group) {
            if (idx < 0) continue;
            const size_t pidx = static_cast<size_t>(idx);
            if (pidx >= primary_bboxes.size()) continue;
            const auto& bb = primary_bboxes[pidx];
            if (!bb.valid) continue;
            if (!has_bbox) {
                cmin_x = bb.min_x;
                cmin_y = bb.min_y;
                cmax_x = bb.max_x;
                cmax_y = bb.max_y;
                has_bbox = true;
            } else {
                if (bb.min_x < cmin_x) cmin_x = bb.min_x;
                if (bb.min_y < cmin_y) cmin_y = bb.min_y;
                if (bb.max_x > cmax_x) cmax_x = bb.max_x;
                if (bb.max_y > cmax_y) cmax_y = bb.max_y;
            }
        }
        if (!has_bbox) return;

        scratch.reset_candidates();
        secondary_grid.query(cmin_x, cmin_y, cmax_x, cmax_y, scratch.candidate_rings);
        if (scratch.candidate_rings.empty()) return;

        scratch.group_to_local.reserve(scratch.candidate_rings.size());
        scratch.candidate_segments.reserve(scratch.candidate_rings.size() * 4u);

        for (int32_t secondary_idx : scratch.candidate_rings) {
            if (secondary_idx < 0) continue;
            const size_t si = static_cast<size_t>(secondary_idx);
            if (si >= secondary_paths.size() ||
                si >= secondary_grid.bboxes.size() ||
                si >= secondary_ring_to_group.size()) {
                continue;
            }

            const int32_t sg = secondary_ring_to_group[si];
            if (sg < 0) continue;
            if (!overlap_groups.empty() &&
                std::binary_search(overlap_groups.begin(), overlap_groups.end(), sg)) {
                continue;
            }

            const auto& spath = secondary_paths[si];
            if (spath.size() < 2) continue;

            auto [it, inserted] = scratch.group_to_local.emplace(
                sg,
                static_cast<int32_t>(scratch.candidate_group_ids.size())
            );
            if (inserted) {
                scratch.candidate_group_ids.push_back(sg);
                scratch.touched_group_flags.push_back(0);
            }
            const int32_t local_group = it->second;
            scratch.candidate_ring_groups.push_back(local_group);

            const size_t sn = spath.size();
            for (size_t j = 0; j < sn; ++j) {
                const auto& b0 = spath[j];
                const auto& b1 = spath[(j + 1) % sn];
                if (b0.x == b1.x && b0.y == b1.y) continue;
                const PathBBox bb{
                    std::min<int64_t>(b0.x, b1.x),
                    std::min<int64_t>(b0.y, b1.y),
                    std::max<int64_t>(b0.x, b1.x),
                    std::max<int64_t>(b0.y, b1.y),
                    true
                };
                scratch.candidate_segments.push_back(CandidateSegmentRef{b0, b1, bb, local_group});
            }
        }

        if (scratch.candidate_segments.empty() || scratch.candidate_group_ids.empty()) return;

        scratch.segment_grid.build(scratch.candidate_segments);
        if (scratch.segment_grid.segment_count() == 0) return;

        size_t remaining_groups = scratch.candidate_group_ids.size();
        for (int32_t primary_idx : group) {
            if (primary_idx < 0) continue;
            const size_t pi = static_cast<size_t>(primary_idx);
            if (pi >= primary_paths.size() || pi >= primary_bboxes.size()) continue;
            const auto& ppath = primary_paths[pi];
            const auto& pbb = primary_bboxes[pi];
            if (ppath.size() < 2 || !pbb.valid) continue;

            const size_t pn = ppath.size();
            for (size_t j = 0; j < pn; ++j) {
                const auto& a0 = ppath[j];
                const auto& a1 = ppath[(j + 1) % pn];
                if (a0.x == a1.x && a0.y == a1.y) continue;
                const PathBBox pseg_bbox{
                    std::min<int64_t>(a0.x, a1.x),
                    std::min<int64_t>(a0.y, a1.y),
                    std::max<int64_t>(a0.x, a1.x),
                    std::max<int64_t>(a0.y, a1.y),
                    true
                };
                scratch.segment_grid.query(
                    pseg_bbox,
                    scratch.candidate_segment_indices,
                    scratch.segment_seen,
                    scratch.segment_seen_epoch
                );
                if (scratch.candidate_segment_indices.empty()) continue;

                for (int32_t seg_idx : scratch.candidate_segment_indices) {
                    if (seg_idx < 0) continue;
                    const size_t si = static_cast<size_t>(seg_idx);
                    if (si >= scratch.segment_grid.segment_count()) continue;
                    const auto& seg = scratch.segment_grid.segment(si);
                    if (seg.local_group < 0 ||
                        static_cast<size_t>(seg.local_group) >= scratch.touched_group_flags.size()) {
                        continue;
                    }
                    if (scratch.touched_group_flags[static_cast<size_t>(seg.local_group)]) {
                        continue;
                    }
                    if (!segments_touch_or_intersect_i64(a0, a1, seg.a, seg.b)) {
                        continue;
                    }

                    scratch.touched_group_flags[static_cast<size_t>(seg.local_group)] = 1;
                    out_groups.push_back(
                        scratch.candidate_group_ids[static_cast<size_t>(seg.local_group)]
                    );
                    if (remaining_groups > 0) {
                        --remaining_groups;
                    }
                    if (remaining_groups == 0) {
                        break;
                    }
                }
                if (remaining_groups == 0) {
                    break;
                }
            }
            if (remaining_groups == 0) {
                break;
            }
        }

        if (out_groups.empty()) return;
    }

    std::vector<int64_t> compute_interacting_counts(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        const std::vector<std::vector<int32_t>>& groups,
        const std::vector<PathBBox>& primary_bboxes) {
        std::vector<int64_t> counts(groups.size(), 0);
        if (groups.empty() || secondary.paths.empty()) {
            return counts;
        }

        const auto& primary_paths = primary.paths;
        const auto& secondary_paths = secondary.paths;
        std::vector<int32_t> primary_ring_to_group = build_ring_to_group(primary_paths, groups);
        std::vector<std::vector<int32_t>> secondary_groups;
        std::vector<int32_t> secondary_ring_to_group;
        build_group_index(secondary, secondary_groups, secondary_ring_to_group);

        std::vector<uint64_t> relation_pairs =
            davinci::geometry::BooleanEngine::compute_intersection_group_pairs(
                primary_paths,
                secondary_paths,
                primary_ring_to_group,
                secondary_ring_to_group
            );

        std::vector<std::vector<int32_t>> primary_to_secondary(groups.size());
        for (uint64_t key : relation_pairs) {
            const int32_t pg = static_cast<int32_t>(key >> 32);
            const int32_t sg = static_cast<int32_t>(key & 0xffffffffu);
            if (pg < 0 || sg < 0) continue;
            if (static_cast<size_t>(pg) >= primary_to_secondary.size()) continue;
            primary_to_secondary[static_cast<size_t>(pg)].push_back(sg);
        }
        for (auto& rel : primary_to_secondary) {
            if (rel.empty()) continue;
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
        }

        RingSpatialGrid secondary_touch_grid;
        secondary_touch_grid.build(secondary, false);

        std::vector<InteractingTouchScratch> thread_touch_scratch(
            static_cast<size_t>(std::max(1, omp_get_max_threads()))
        );

#pragma omp parallel for schedule(dynamic)
        for (int64_t i = 0; i < static_cast<int64_t>(groups.size()); ++i) {
            const size_t pg = static_cast<size_t>(i);
            const auto& overlap_groups = primary_to_secondary[pg];
            auto& scratch = thread_touch_scratch[static_cast<size_t>(omp_get_thread_num())];

            collect_touching_secondary_groups(
                groups[pg],
                primary_paths,
                primary_bboxes,
                secondary_touch_grid,
                secondary_paths,
                secondary_ring_to_group,
                overlap_groups,
                scratch,
                scratch.touch_groups
            );

            counts[pg] = static_cast<int64_t>(
                overlap_groups.size() + scratch.touch_groups.size()
            );
        }

        return counts;
    }

    std::vector<int64_t> compute_covering_counts(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        const std::vector<std::vector<int32_t>>& groups) {
        std::vector<int64_t> counts(groups.size(), 0);
        if (groups.empty() || secondary.paths.empty()) {
            return counts;
        }

        const auto& primary_paths = primary.paths;
        const auto& secondary_paths = secondary.paths;
        std::vector<int32_t> primary_ring_to_group = build_ring_to_group(primary_paths, groups);
        std::vector<std::vector<int32_t>> secondary_groups;
        std::vector<int32_t> secondary_ring_to_group;
        build_group_index(secondary, secondary_groups, secondary_ring_to_group);

        std::vector<uint64_t> relation_pairs =
            davinci::geometry::BooleanEngine::compute_intersection_group_pairs(
                primary_paths,
                secondary_paths,
                primary_ring_to_group,
                secondary_ring_to_group
            );

        std::vector<int32_t> protrusion_groups =
            davinci::geometry::BooleanEngine::compute_difference_subject_groups(
                secondary_paths,
                primary_paths,
                secondary_ring_to_group
            );

        std::vector<std::vector<int32_t>> primary_to_secondary(groups.size());
        std::vector<std::vector<int32_t>> secondary_to_primary(secondary_groups.size());
        std::vector<uint8_t> secondary_has_protrusion(secondary_groups.size(), 0);

        for (int32_t sg : protrusion_groups) {
            if (sg >= 0 && static_cast<size_t>(sg) < secondary_has_protrusion.size()) {
                secondary_has_protrusion[static_cast<size_t>(sg)] = 1;
            }
        }

        for (uint64_t key : relation_pairs) {
            const int32_t pg = static_cast<int32_t>(key >> 32);
            const int32_t sg = static_cast<int32_t>(key & 0xffffffffu);
            if (pg < 0 || sg < 0) continue;
            if (static_cast<size_t>(pg) >= primary_to_secondary.size()) continue;
            if (static_cast<size_t>(sg) >= secondary_to_primary.size()) continue;
            primary_to_secondary[static_cast<size_t>(pg)].push_back(sg);
            secondary_to_primary[static_cast<size_t>(sg)].push_back(pg);
        }

        for (auto& rel : primary_to_secondary) {
            if (rel.empty()) continue;
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
        }
        for (auto& rel : secondary_to_primary) {
            if (rel.empty()) continue;
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
        }

        for (size_t pg = 0; pg < groups.size(); ++pg) {
            const auto& sec_hits = primary_to_secondary[pg];
            if (sec_hits.empty()) continue;

            bool fail = false;
            int64_t covered_count = 0;
            for (int32_t sg : sec_hits) {
                if (sg < 0 || static_cast<size_t>(sg) >= secondary_groups.size()) continue;
                const size_t sgs = static_cast<size_t>(sg);
                if (secondary_has_protrusion[sgs]) {
                    fail = true;
                    break;
                }
                const auto& prim_hits = secondary_to_primary[sgs];
                if (prim_hits.size() != 1u || prim_hits[0] != static_cast<int32_t>(pg)) {
                    fail = true;
                    break;
                }
                covered_count += 1;
            }

            if (!fail && covered_count > 0) {
                counts[pg] = covered_count;
            }
        }

        return counts;
    }

    davinci::filtering::PreparedPolygonRelation prepare_polygon_relation_impl(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary) {
        davinci::filtering::PreparedPolygonRelation relation;
        relation.primary = &primary;
        relation.secondary = &secondary;
        relation.primary_groups = build_primary_groups(primary);
        relation.primary_bboxes = build_path_bboxes(primary.paths);
        relation.primary_ring_to_group = build_ring_to_group(primary.paths, relation.primary_groups);
        build_group_index(
            secondary,
            relation.secondary_groups,
            relation.secondary_ring_to_group
        );
        if (!relation.primary_groups.empty() && !secondary.paths.empty()) {
            relation.relation_pairs =
                davinci::geometry::BooleanEngine::compute_intersection_group_pairs(
                    primary.paths,
                    secondary.paths,
                    relation.primary_ring_to_group,
                    relation.secondary_ring_to_group
                );
        }
        return relation;
    }

    void ensure_primary_to_secondary(
        const davinci::filtering::PreparedPolygonRelation& relation) {
        if (relation.primary_to_secondary_ready) return;
        relation.primary_to_secondary.assign(relation.primary_groups.size(), {});
        for (uint64_t key : relation.relation_pairs) {
            const int32_t pg = static_cast<int32_t>(key >> 32);
            const int32_t sg = static_cast<int32_t>(key & 0xffffffffu);
            if (pg < 0 || sg < 0) continue;
            if (static_cast<size_t>(pg) >= relation.primary_to_secondary.size()) continue;
            relation.primary_to_secondary[static_cast<size_t>(pg)].push_back(sg);
        }
        for (auto& rel : relation.primary_to_secondary) {
            if (rel.empty()) continue;
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
        }
        relation.primary_to_secondary_ready = true;
    }

    void ensure_secondary_to_primary(
        const davinci::filtering::PreparedPolygonRelation& relation) {
        if (relation.secondary_to_primary_ready) return;
        relation.secondary_to_primary.assign(relation.secondary_groups.size(), {});
        for (uint64_t key : relation.relation_pairs) {
            const int32_t pg = static_cast<int32_t>(key >> 32);
            const int32_t sg = static_cast<int32_t>(key & 0xffffffffu);
            if (pg < 0 || sg < 0) continue;
            if (static_cast<size_t>(sg) >= relation.secondary_to_primary.size()) continue;
            relation.secondary_to_primary[static_cast<size_t>(sg)].push_back(pg);
        }
        for (auto& rel : relation.secondary_to_primary) {
            if (rel.empty()) continue;
            std::sort(rel.begin(), rel.end());
            rel.erase(std::unique(rel.begin(), rel.end()), rel.end());
        }
        relation.secondary_to_primary_ready = true;
    }

    std::vector<int64_t> compute_overlap_counts(
        const davinci::filtering::PreparedPolygonRelation& relation) {
        ensure_primary_to_secondary(relation);
        std::vector<int64_t> counts(relation.primary_groups.size(), 0);
        for (size_t pg = 0; pg < counts.size(); ++pg) {
            counts[pg] = static_cast<int64_t>(relation.primary_to_secondary[pg].size());
        }
        return counts;
    }

    std::vector<uint8_t> compute_interacting_keep_groups(
        const davinci::filtering::PreparedPolygonRelation& relation,
        bool positive_mode,
        int64_t min_count,
        int64_t max_count) {
        std::vector<uint8_t> keep_group(relation.primary_groups.size(), 0);
        if (relation.primary == nullptr || relation.secondary == nullptr ||
            relation.primary_groups.empty()) {
            return keep_group;
        }

        ensure_primary_to_secondary(relation);

        if (relation.secondary->paths.empty()) {
            const bool selected = relation_count_in_range(0, min_count, max_count);
            const uint8_t keep = static_cast<uint8_t>(positive_mode ? selected : !selected);
            std::fill(keep_group.begin(), keep_group.end(), keep);
            return keep_group;
        }

        std::vector<uint8_t> needs_touch_scan(relation.primary_groups.size(), 0);
        bool any_touch_scan = false;
        for (size_t pg = 0; pg < relation.primary_groups.size(); ++pg) {
            const int64_t overlap_count =
                static_cast<int64_t>(relation.primary_to_secondary[pg].size());
            if (overlap_count > max_count) {
                keep_group[pg] = static_cast<uint8_t>(!positive_mode);
                continue;
            }
            if (max_count == kUnlimitedRelationCount && overlap_count >= min_count) {
                keep_group[pg] = static_cast<uint8_t>(positive_mode);
                continue;
            }
            needs_touch_scan[pg] = 1;
            any_touch_scan = true;
        }

        if (!any_touch_scan) {
            return keep_group;
        }

        RingSpatialGrid secondary_touch_grid;
        secondary_touch_grid.build(*relation.secondary, false);

        std::vector<InteractingTouchScratch> thread_touch_scratch(
            static_cast<size_t>(std::max(1, omp_get_max_threads()))
        );

#pragma omp parallel for schedule(dynamic)
        for (int64_t i = 0; i < static_cast<int64_t>(relation.primary_groups.size()); ++i) {
            const size_t pg = static_cast<size_t>(i);
            if (!needs_touch_scan[pg]) continue;

            const auto& overlap_groups = relation.primary_to_secondary[pg];
            auto& scratch = thread_touch_scratch[static_cast<size_t>(omp_get_thread_num())];

            collect_touching_secondary_groups(
                relation.primary_groups[pg],
                relation.primary->paths,
                relation.primary_bboxes,
                secondary_touch_grid,
                relation.secondary->paths,
                relation.secondary_ring_to_group,
                overlap_groups,
                scratch,
                scratch.touch_groups
            );

            const int64_t final_count = static_cast<int64_t>(
                overlap_groups.size() + scratch.touch_groups.size()
            );
            const bool selected = relation_count_in_range(final_count, min_count, max_count);
            keep_group[pg] = static_cast<uint8_t>(positive_mode ? selected : !selected);
        }

        return keep_group;
    }

    std::vector<int64_t> compute_covering_counts(
        const davinci::filtering::PreparedPolygonRelation& relation) {
        std::vector<int64_t> counts(relation.primary_groups.size(), 0);
        if (relation.primary == nullptr || relation.secondary == nullptr ||
            relation.primary_groups.empty() || relation.secondary->paths.empty()) {
            return counts;
        }

        std::vector<int32_t> protrusion_groups =
            davinci::geometry::BooleanEngine::compute_difference_subject_groups(
                relation.secondary->paths,
                relation.primary->paths,
                relation.secondary_ring_to_group
            );

        std::vector<uint8_t> secondary_has_protrusion(relation.secondary_groups.size(), 0);
        ensure_primary_to_secondary(relation);
        ensure_secondary_to_primary(relation);
        for (int32_t sg : protrusion_groups) {
            if (sg >= 0 && static_cast<size_t>(sg) < secondary_has_protrusion.size()) {
                secondary_has_protrusion[static_cast<size_t>(sg)] = 1;
            }
        }

        for (size_t pg = 0; pg < relation.primary_groups.size(); ++pg) {
            const auto& sec_hits = relation.primary_to_secondary[pg];
            if (sec_hits.empty()) continue;

            bool fail = false;
            int64_t covered_count = 0;
            for (int32_t sg : sec_hits) {
                if (sg < 0 || static_cast<size_t>(sg) >= relation.secondary_groups.size()) continue;
                const size_t sgs = static_cast<size_t>(sg);
                if (secondary_has_protrusion[sgs]) {
                    fail = true;
                    break;
                }
                const auto& prim_hits = relation.secondary_to_primary[sgs];
                if (prim_hits.size() != 1u || prim_hits[0] != static_cast<int32_t>(pg)) {
                    fail = true;
                    break;
                }
                covered_count += 1;
            }

            if (!fail && covered_count > 0) {
                counts[pg] = covered_count;
            }
        }

        return counts;
    }

    enum class RelationMode : uint8_t {
        Outside,
        NotOutside,
        Inside,
        NotInside,
        Overlapping,
        NotOverlapping,
        Interacting,
        NotInteracting,
        Covering,
        NotCovering,
    };

    std::vector<int32_t> compute_raw_difference_subject_groups(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        const std::vector<std::vector<int32_t>>& groups,
        const std::vector<PathBBox>& primary_bboxes) {
        std::vector<uint8_t> has_difference(groups.size(), 0);
        if (groups.empty()) {
            return {};
        }
        if (secondary.paths.empty()) {
            std::fill(has_difference.begin(), has_difference.end(), static_cast<uint8_t>(1));
        } else {
            // A raw layer may contain overlapping independent polygons. Running
            // one unioned difference for the whole subject loses ownership of
            // shared difference fragments and can therefore classify all but
            // one overlapping polygon as inside. Test each raw owner group
            // independently, using a spatial index to keep the clip set local.
            RingSpatialGrid secondary_grid;
            secondary_grid.build(secondary, true);

#pragma omp parallel
            {
                Clipper2Lib::Paths64 subject_local;
                Clipper2Lib::Paths64 clip_local;
                Clipper2Lib::Paths64 difference;
                std::vector<int32_t> clip_indices;

#pragma omp for schedule(dynamic)
                for (int64_t gi = 0; gi < static_cast<int64_t>(groups.size()); ++gi) {
                    const size_t group_index = static_cast<size_t>(gi);
                    const auto& group = groups[group_index];
                    subject_local.clear();

                    PathBBox group_bbox;
                    for (int32_t ring_index : group) {
                        if (ring_index < 0) continue;
                        const size_t path_index = static_cast<size_t>(ring_index);
                        if (path_index >= primary.paths.size() ||
                            path_index >= primary_bboxes.size() ||
                            primary.paths[path_index].size() < 3) {
                            continue;
                        }
                        subject_local.push_back(primary.paths[path_index]);
                        const auto& bbox = primary_bboxes[path_index];
                        if (!bbox.valid) continue;
                        if (!group_bbox.valid) {
                            group_bbox = bbox;
                        } else {
                            group_bbox.min_x = std::min(group_bbox.min_x, bbox.min_x);
                            group_bbox.min_y = std::min(group_bbox.min_y, bbox.min_y);
                            group_bbox.max_x = std::max(group_bbox.max_x, bbox.max_x);
                            group_bbox.max_y = std::max(group_bbox.max_y, bbox.max_y);
                        }
                    }
                    if (subject_local.empty() || !group_bbox.valid) {
                        continue;
                    }

                    secondary_grid.query(
                        group_bbox.min_x,
                        group_bbox.min_y,
                        group_bbox.max_x,
                        group_bbox.max_y,
                        clip_indices
                    );
                    if (clip_indices.empty()) {
                        has_difference[group_index] = 1;
                        continue;
                    }

                    clip_local.clear();
                    clip_local.reserve(clip_indices.size());
                    for (int32_t ring_index : clip_indices) {
                        if (ring_index < 0) continue;
                        const size_t path_index = static_cast<size_t>(ring_index);
                        if (path_index < secondary.paths.size() &&
                            secondary.paths[path_index].size() >= 3) {
                            clip_local.push_back(secondary.paths[path_index]);
                        }
                    }
                    if (clip_local.empty()) {
                        has_difference[group_index] = 1;
                        continue;
                    }

                    Clipper2Lib::Clipper64 clipper;
                    clipper.PreserveCollinear(false);
                    clipper.AddSubject(subject_local);
                    clipper.AddClip(clip_local);
                    difference.clear();
                    clipper.Execute(
                        Clipper2Lib::ClipType::Difference,
                        Clipper2Lib::FillRule::NonZero,
                        difference
                    );
                    if (!difference.empty()) {
                        has_difference[group_index] = 1;
                    }
                }
            }
        }

        std::vector<int32_t> difference_groups;
        difference_groups.reserve(groups.size());
        for (size_t group_index = 0; group_index < has_difference.size(); ++group_index) {
            if (has_difference[group_index]) {
                difference_groups.push_back(static_cast<int32_t>(group_index));
            }
        }
        return difference_groups;
    }

    davinci::geometry::LayerPolygons select_by_polygon_relation_mode(
        const davinci::geometry::LayerPolygons& primary,
        const davinci::geometry::LayerPolygons& secondary,
        RelationMode mode,
        int64_t min_count = 1,
        int64_t max_count = kUnlimitedRelationCount) {
        davinci::geometry::LayerPolygons out;
        out.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return out;
        }

        const auto& primary_paths = primary.paths;
        const auto& secondary_paths = secondary.paths;
        const auto primary_bboxes = build_path_bboxes(primary_paths);
        uint8_t keep_default = 0;
        switch (mode) {
            case RelationMode::Outside:
            case RelationMode::NotOverlapping:
            case RelationMode::Inside:
                keep_default = 1;
                break;
            case RelationMode::NotOutside:
            case RelationMode::NotInside:
            case RelationMode::Overlapping:
            case RelationMode::Interacting:
            case RelationMode::NotInteracting:
            case RelationMode::Covering:
            case RelationMode::NotCovering:
                keep_default = 0;
                break;
        }
        std::vector<uint8_t> keep_group(groups.size(), keep_default);

        if (mode == RelationMode::Overlapping ||
            mode == RelationMode::NotOverlapping ||
            mode == RelationMode::Interacting ||
            mode == RelationMode::NotInteracting ||
            mode == RelationMode::Covering ||
            mode == RelationMode::NotCovering) {
            validate_relation_count_bounds("polygon relation filter", min_count, max_count);
        }

        if (secondary_paths.empty()) {
            if (mode == RelationMode::Overlapping ||
                mode == RelationMode::Interacting ||
                mode == RelationMode::Covering) {
                const uint8_t keep = static_cast<uint8_t>(
                    relation_count_in_range(0, min_count, max_count)
                );
                std::fill(keep_group.begin(), keep_group.end(), keep);
            } else if (mode == RelationMode::NotOverlapping ||
                       mode == RelationMode::NotInteracting ||
                       mode == RelationMode::NotCovering) {
                const uint8_t keep = static_cast<uint8_t>(
                    !relation_count_in_range(0, min_count, max_count)
                );
                std::fill(keep_group.begin(), keep_group.end(), keep);
            } else if (mode == RelationMode::Outside ||
                       mode == RelationMode::NotInside) {
                std::fill(keep_group.begin(), keep_group.end(), static_cast<uint8_t>(1));
            } else {
                return out;
            }
        } else {
            if (mode == RelationMode::Outside ||
                mode == RelationMode::NotOutside) {
                const auto has_overlap = compute_groups_with_area_overlap_fast(
                    primary,
                    secondary,
                    groups,
                    primary_bboxes
                );

                for (size_t pg = 0; pg < keep_group.size(); ++pg) {
                    const bool overlap = (pg < has_overlap.size()) && (has_overlap[pg] != 0);
                    keep_group[pg] = static_cast<uint8_t>(
                        mode == RelationMode::Outside ? !overlap : overlap
                    );
                }
            } else if (mode == RelationMode::Overlapping ||
                       mode == RelationMode::NotOverlapping) {
                const auto counts = compute_overlap_counts(primary, secondary, groups);
                for (size_t pg = 0; pg < keep_group.size(); ++pg) {
                    const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
                    keep_group[pg] = static_cast<uint8_t>(
                        mode == RelationMode::Overlapping ? selected : !selected
                    );
                }
            } else if (mode == RelationMode::Inside ||
                       mode == RelationMode::NotInside) {
                std::vector<int32_t> diff_groups;
                if (primary.merge_sticky_raw) {
                    diff_groups = compute_raw_difference_subject_groups(
                        primary,
                        secondary,
                        groups,
                        primary_bboxes
                    );
                } else {
                    std::vector<int32_t> ring_to_group = build_ring_to_group(primary_paths, groups);
                    diff_groups = davinci::geometry::BooleanEngine::compute_difference_subject_groups(
                        primary_paths,
                        secondary_paths,
                        ring_to_group
                    );
                }
                for (int32_t pg : diff_groups) {
                    if (pg < 0 || static_cast<size_t>(pg) >= keep_group.size()) {
                        continue;
                    }
                    if (mode == RelationMode::Inside) {
                        keep_group[static_cast<size_t>(pg)] = 0;
                    } else {
                        keep_group[static_cast<size_t>(pg)] = 1;
                    }
                }
            } else if (mode == RelationMode::Interacting ||
                       mode == RelationMode::NotInteracting) {
                const auto counts = compute_interacting_counts(
                    primary,
                    secondary,
                    groups,
                    primary_bboxes
                );
                for (size_t pg = 0; pg < keep_group.size(); ++pg) {
                    const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
                    keep_group[pg] = static_cast<uint8_t>(
                        mode == RelationMode::Interacting ? selected : !selected
                    );
                }
            } else if (mode == RelationMode::Covering ||
                       mode == RelationMode::NotCovering) {
                const auto counts = compute_covering_counts(primary, secondary, groups);
                for (size_t pg = 0; pg < keep_group.size(); ++pg) {
                    const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
                    keep_group[pg] = static_cast<uint8_t>(
                        mode == RelationMode::Covering ? selected : !selected
                    );
                }
            }
        }

        size_t selected_count = 0;
        for (size_t g = 0; g < groups.size() && g < keep_group.size(); ++g) {
            if (!keep_group[g]) continue;
            ++selected_count;
        }

        if (selected_count == 0) {
            return out;
        }
        out = materialize_selected_groups(primary, groups, keep_group);

        return out;
    }

    davinci::geometry::LayerPolygons select_by_prepared_polygon_relation_mode(
        const davinci::filtering::PreparedPolygonRelation& relation,
        RelationMode mode,
        int64_t min_count,
        int64_t max_count) {
        if (mode != RelationMode::Overlapping &&
            mode != RelationMode::NotOverlapping &&
            mode != RelationMode::Interacting &&
            mode != RelationMode::NotInteracting &&
            mode != RelationMode::Covering &&
            mode != RelationMode::NotCovering) {
            throw std::runtime_error("prepared polygon relation supports count relation modes only");
        }
        validate_relation_count_bounds("prepared polygon relation filter", min_count, max_count);

        davinci::geometry::LayerPolygons out;
        if (relation.primary == nullptr) {
            return out;
        }
        out.layer_key = relation.primary->layer_key;
        if (relation.primary_groups.empty()) {
            return out;
        }

        if (mode == RelationMode::Interacting || mode == RelationMode::NotInteracting) {
            const bool positive_mode = mode == RelationMode::Interacting;
            std::vector<uint8_t> keep_group = compute_interacting_keep_groups(
                relation,
                positive_mode,
                min_count,
                max_count
            );
            size_t selected_count = 0;
            for (uint8_t keep : keep_group) {
                if (keep) ++selected_count;
            }
            if (selected_count == 0) {
                return out;
            }
            return materialize_selected_groups(
                *relation.primary,
                relation.primary_groups,
                keep_group
            );
        }

        std::vector<int64_t> counts;
        if (mode == RelationMode::Overlapping || mode == RelationMode::NotOverlapping) {
            counts = compute_overlap_counts(relation);
        } else {
            counts = compute_covering_counts(relation);
        }

        std::vector<uint8_t> keep_group(relation.primary_groups.size(), 0);
        const bool positive_mode =
            mode == RelationMode::Overlapping ||
            mode == RelationMode::Interacting ||
            mode == RelationMode::Covering;
        size_t selected_count = 0;
        for (size_t pg = 0; pg < relation.primary_groups.size(); ++pg) {
            const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
            const bool keep = positive_mode ? selected : !selected;
            keep_group[pg] = static_cast<uint8_t>(keep);
            if (keep) {
                ++selected_count;
            }
        }
        if (selected_count == 0) {
            return out;
        }
        return materialize_selected_groups(
            *relation.primary,
            relation.primary_groups,
            keep_group
        );
    }

}

// ---------------------------------------------------------------------------
// COUNTED INTERACTION AGAINST A MUCH LARGER ARGUMENT, STREAMED.
//
// The question: per receiver polygon (a group: hull and holes), how many
// argument polygons share at least one point with it (closed sets, touching
// counts). The prepared relation above answers it by building group lists,
// an intersection sweep and a touch grid over BOTH layers and caching them:
// on a GF180 caravel's 4x4-via-array rule (28 K candidate arrays against
// 9.2 M merged vias) that was 86 s and +2 GB, then +1.4 GB kept with the
// receiver. Here only the receiver is indexed -- its edges and its groups'
// boxes on one uniform grid -- and every argument polygon is visited once,
// in parallel, against the few receiver polygons whose box its box meets.
//
// THE TEST, exact on integer coordinates, for receiver group P and argument
// group G (each connected: a hull with the holes it owns):
//   1. an edge of P and an edge of G meet (closed segments, 128-bit signs):
//      they share a point;
//   2. otherwise the boundaries are apart, so each ring of G lies wholly
//      inside or wholly outside P: a vertex of some ring of G inside P
//      means they share a point;
//   3. otherwise every ring of G lies outside P, and P, connected and apart
//      from G's boundary, lies wholly inside or outside G: a vertex of any
//      ring of P decides.
// "Inside" is the even-odd crossing count over all of a group's rings (a
// merged polygon's holes lie apart inside its hull), with the half-open rule
// on each edge's y span; the tested point is on no edge of that group (step 1
// said so), so no tie arises. Step 2 counts only P's edges in the grid row of
// the point, between the point and P's right side.
//
// Memory: per receiver edge 40 B (both ends and the group), per grid bin
// 8 B plus 4 B per (edge, bin) and (group, bin) entry, per receiver group
// 8 B (the count) and 32 B (its box); per thread, small scratch vectors of the
// edges near one argument polygon. Nothing per argument polygon beyond a
// list of hole rings (8 B each) when the argument has holes.
// ---------------------------------------------------------------------------
namespace {

    // Bridge row numbers include every hull, including empty and short raw
    // rings. Keep those slots when querying a port column; the geometric
    // filters below still apply their original area/vertex predicates.
    std::vector<std::vector<int32_t>> relation_row_groups(
        const davinci::geometry::LayerPolygons& layer) {
        const size_t n = layer.paths.size();
        if (n && !layer.has_valid_topology())
            throw std::runtime_error("relation row grouping requires topology metadata");
        std::vector<int32_t> slots(n, -1);
        std::vector<std::vector<int32_t>> groups;
        for (size_t r = 0; r < n; ++r) {
            const int32_t owner = normalize_owner_index(layer.owner_idx[r], n, r);
            if (owner == static_cast<int32_t>(r)) {
                slots[r] = static_cast<int32_t>(groups.size());
                groups.push_back({static_cast<int32_t>(r)});
            }
        }
        for (size_t r = 0; r < n; ++r) {
            const int32_t owner = normalize_owner_index(layer.owner_idx[r], n, r);
            if (owner != static_cast<int32_t>(r) && slots[owner] >= 0)
                groups[slots[owner]].push_back(static_cast<int32_t>(r));
        }
        for (auto& group : groups) std::sort(group.begin(), group.end());
        return groups;
    }

    // A receiver edge and the receiver group it belongs to.
    struct ReceiverEdge {
        Clipper2Lib::Point64 a;
        Clipper2Lib::Point64 b;
        int32_t group = -1;
    };

    // A closed integer box.
    struct ClosedBox {
        int64_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;

        bool valid() const { return x0 <= x1 && y0 <= y1; }
        bool meets(const ClosedBox& o) const {
            return x0 <= o.x1 && o.x0 <= x1 && y0 <= o.y1 && o.y0 <= y1;
        }
        bool holds(const Clipper2Lib::Point64& p) const {
            return p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1;
        }
    };

    // A balanced box hierarchy stores every item exactly once. Unlike the
    // uniform grid it cannot replicate long edges or large polygon boxes.
    class BoxTree {
        struct Node { ClosedBox box; int32_t left = -1, right = -1, item = -1; };
        std::vector<Node> nodes_;
        std::vector<int32_t> order_;
        template <typename BoxOf>
        int32_t split(size_t begin, size_t end, const BoxOf& box_of) {
            const int32_t node = static_cast<int32_t>(nodes_.size());
            nodes_.push_back({});
            ClosedBox box = box_of(order_[begin]);
            for (size_t k = begin + 1; k < end; ++k) {
                const auto b = box_of(order_[k]);
                box = {std::min(box.x0, b.x0), std::min(box.y0, b.y0),
                       std::max(box.x1, b.x1), std::max(box.y1, b.y1)};
            }
            nodes_[node].box = box;
            if (end - begin == 1) {
                nodes_[node].item = order_[begin];
                return node;
            }
            __int128 xmin = __int128(box.x0) + box.x1, xmax = xmin;
            __int128 ymin = __int128(box.y0) + box.y1, ymax = ymin;
            for (size_t k = begin; k < end; ++k) {
                const auto b = box_of(order_[k]);
                const __int128 cx = __int128(b.x0) + b.x1, cy = __int128(b.y0) + b.y1;
                xmin = std::min(xmin, cx); xmax = std::max(xmax, cx);
                ymin = std::min(ymin, cy); ymax = std::max(ymax, cy);
            }
            const bool x = xmax - xmin >= ymax - ymin;
            const size_t middle = begin + (end - begin) / 2;
            std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
                [&](int32_t a, int32_t b) {
                    const auto aa = box_of(a), bb = box_of(b);
                    const __int128 ac = x ? __int128(aa.x0) + aa.x1 : __int128(aa.y0) + aa.y1;
                    const __int128 bc = x ? __int128(bb.x0) + bb.x1 : __int128(bb.y0) + bb.y1;
                    return ac != bc ? ac < bc : a < b;
                });
            const int32_t left = split(begin, middle, box_of), right = split(middle, end, box_of);
            nodes_[node].left = left;
            nodes_[node].right = right;
            return node;
        }
        void query(int32_t n, const ClosedBox& box, std::vector<int32_t>& out, int64_t& work) const {
            ++work;
            const auto& node = nodes_[n];
            if (!node.box.meets(box)) return;
            if (node.item >= 0) out.push_back(node.item);
            else { query(node.left, box, out, work); query(node.right, box, out, work); }
        }
    public:
        template <typename BoxOf>
        void build(size_t size, const BoxOf& box_of) {
            nodes_.clear();
            order_.clear();
            for (size_t i = 0; i < size; ++i)
                if (box_of(i).valid()) order_.push_back(static_cast<int32_t>(i));
            if (!order_.empty()) {
                nodes_.reserve(2 * order_.size() - 1);
                split(0, order_.size(), box_of);
            }
            order_.clear();
        }
        void query(const ClosedBox& box, std::vector<int32_t>& out, int64_t& work) const {
            out.clear();
            if (!nodes_.empty()) query(0, box, out, work);
            std::sort(out.begin(), out.end());
        }
    };

    // The closed box of one ring.
    ClosedBox ring_box(const Clipper2Lib::Path64& ring) {
        ClosedBox box{ring[0].x, ring[0].y, ring[0].x, ring[0].y};
        for (const auto& p : ring) {
            box.x0 = std::min(box.x0, p.x);
            box.y0 = std::min(box.y0, p.y);
            box.x1 = std::max(box.x1, p.x);
            box.y1 = std::max(box.y1, p.y);
        }
        return box;
    }

    // Whether the edge a -> b crosses the ray from `p` towards +x, under the
    // half-open rule on its y span (an edge whose upper end lies on the ray
    // does not count, its lower end does). Precondition: `p` is on no edge.
    bool crosses_ray_right(const Clipper2Lib::Point64& a, const Clipper2Lib::Point64& b,
                           const Clipper2Lib::Point64& p) {
        const bool a_below = a.y <= p.y;
        const bool b_below = b.y <= p.y;
        if (a_below == b_below) return false;  // both ends on one side of the ray's line
        // The crossing's x lies right of p.x when (b - a) x (p - a) has the
        // sign that puts p left of an upward edge (right of a downward one).
        const int side = orient_sign_i128(a, b, p);
        return b.y > a.y ? side > 0 : side < 0;
    }

    // Even-odd containment of `p` in the rings `rings` (a group's), ring by
    // ring, no index. Precondition: `p` is on none of their edges.
    bool inside_rings(const Clipper2Lib::Paths64& paths, const int32_t* rings, size_t ring_count,
                      const Clipper2Lib::Point64& p) {
        bool inside = false;
        for (size_t r = 0; r < ring_count; ++r) {
            const auto& ring = paths[static_cast<size_t>(rings[r])];
            const size_t n = ring.size();
            for (size_t i = 0; i < n; ++i) {
                if (crosses_ray_right(ring[i], ring[(i + 1) % n], p)) inside = !inside;
            }
        }
        return inside;
    }

    // THE RECEIVER'S INDEX: its groups (as the prepared relation numbers
    // them, so a selection materialises the same rows), their boxes, and
    // their edges binned on one uniform grid over the receiver's extent.
    // Every edge is listed in every bin its box covers, every group in
    // every bin its box covers.
    class ReceiverIndex {
    public:
        explicit ReceiverIndex(const davinci::geometry::LayerPolygons& receiver)
            : ReceiverIndex(receiver, build_primary_groups(receiver)) {}
        ReceiverIndex(const davinci::geometry::LayerPolygons& receiver,
                      std::vector<std::vector<int32_t>> groups)
            : paths_(receiver.paths), groups_(std::move(groups)) {
            group_boxes_.resize(groups_.size());
            size_t edge_total = 0;
            bool any = false;
            for (size_t g = 0; g < groups_.size(); ++g) {
                ClosedBox box;
                bool first = true;
                for (int32_t r : groups_[g]) {
                    const auto& ring = paths_[static_cast<size_t>(r)];
                    if (ring.empty()) continue;
                    const ClosedBox rb = ring_box(ring);
                    if (first) {
                        box = rb;
                        first = false;
                    } else {
                        box = ClosedBox{std::min(box.x0, rb.x0), std::min(box.y0, rb.y0),
                                        std::max(box.x1, rb.x1), std::max(box.y1, rb.y1)};
                    }
                    edge_total += ring.size();
                }
                if (first) continue;
                group_boxes_[g] = box;
                if (!any) {
                    extent_ = box;
                    any = true;
                } else {
                    extent_ = ClosedBox{std::min(extent_.x0, box.x0), std::min(extent_.y0, box.y0),
                                        std::max(extent_.x1, box.x1), std::max(extent_.y1, box.y1)};
                }
            }
            if (!any) return;
            edges_.reserve(edge_total);
            for (size_t g = 0; g < groups_.size(); ++g) {
                for (int32_t r : groups_[g]) {
                    const auto& ring = paths_[static_cast<size_t>(r)];
                    const size_t n = ring.size();
                    for (size_t i = 0; i < n; ++i) {
                        edges_.push_back(ReceiverEdge{ring[i], ring[(i + 1) % n], static_cast<int32_t>(g)});
                    }
                }
            }
            choose_bins(edges_.size());
            // A DENSE INDEX -- long sloped edges or large polygon boxes listed
            // in many bins each (a power mesh, a bus of diagonal wires, nested
            // corners) -- is refused before any bin list is built: each argument
            // polygon would then scan long bin lists, and the prepared relation
            // answers such a receiver faster. Counted from the spans alone.
            if (entries_exceed(edges_.size(), [&](size_t i) { return edge_box(edges_[i]); },
                               kEdgeEntriesPerEdge * edges_.size() + kEntriesSlack) ||
                entries_exceed(groups_.size(), [&](size_t i) { return group_boxes_[i]; },
                               kGroupEntriesPerGroup * groups_.size() + kEntriesSlack)) {
                dense_ = true;
                group_tree_.build(groups_.size(), [&](size_t i) { return group_boxes_[i]; });
                edge_tree_.build(edges_.size(), [&](size_t i) { return edge_box(edges_[i]); });
                return;
            }
            bin_edges();
            bin_groups();
        }

        // Whether the index was refused as dense (nothing is binned then).
        bool dense() const { return dense_; }
        size_t edge_count() const { return edges_.size(); }
        size_t group_count() const { return groups_.size(); }
        const std::vector<std::vector<int32_t>>& groups() const { return groups_; }
        const ClosedBox& group_box(size_t g) const { return group_boxes_[g]; }
        const std::vector<int32_t>& group_rings(size_t g) const { return groups_[g]; }
        bool empty() const { return edges_.empty(); }

        // The groups whose box meets `box`, each once, into `out` (sorted).
        // `work` grows by the bin entries read (here and in the two queries below).
        void groups_meeting(const ClosedBox& box, std::vector<int32_t>& out, int64_t& work) const {
            out.clear();
            if (empty() || !box.meets(extent_)) return;
            if (dense_) {
                davinci::filtering::polygon_relation_dense_queries.fetch_add(1, std::memory_order_relaxed);
                group_tree_.query(box, out, work);
                return;
            }
            const ClosedBox bins = bin_span(box);
            for (int64_t by = bins.y0; by <= bins.y1; ++by) {
                for (int64_t bx = bins.x0; bx <= bins.x1; ++bx) {
                    const size_t bin = static_cast<size_t>(by * nx_ + bx);
                    work += 1 + group_off_[bin + 1] - group_off_[bin];
                    for (int32_t k = group_off_[bin]; k < group_off_[bin + 1]; ++k) {
                        const int32_t g = group_items_[static_cast<size_t>(k)];
                        if (group_boxes_[static_cast<size_t>(g)].meets(box)) out.push_back(g);
                    }
                }
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }

        // The edges whose box meets `box`, each once, into `out` (sorted ids).
        void edges_meeting(const ClosedBox& box, std::vector<int32_t>& out, int64_t& work) const {
            out.clear();
            if (empty() || !box.meets(extent_)) return;
            if (dense_) {
                edge_tree_.query(box, out, work);
                return;
            }
            const ClosedBox bins = bin_span(box);
            for (int64_t by = bins.y0; by <= bins.y1; ++by) {
                for (int64_t bx = bins.x0; bx <= bins.x1; ++bx) {
                    const size_t bin = static_cast<size_t>(by * nx_ + bx);
                    work += 1 + edge_off_[bin + 1] - edge_off_[bin];
                    for (int32_t k = edge_off_[bin]; k < edge_off_[bin + 1]; ++k) {
                        const int32_t e = edge_items_[static_cast<size_t>(k)];
                        if (edge_box(edges_[static_cast<size_t>(e)]).meets(box)) out.push_back(e);
                    }
                }
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }

        const ReceiverEdge& edge(int32_t e) const { return edges_[static_cast<size_t>(e)]; }

        // Even-odd containment of `p` in receiver group `g`, counting only
        // the group's edges binned in p's grid row between p and the group's
        // right side (every edge crossing the ray there is listed in the bin
        // of its crossing). `scratch` is the caller's. Precondition: `p` is
        // on no edge of `g`, and lies in the group's box.
        bool inside_group(int32_t g, const Clipper2Lib::Point64& p, std::vector<int32_t>& scratch,
                          int64_t& work) const {
            if (dense_) {
                const auto& box = group_boxes_[static_cast<size_t>(g)];
                edge_tree_.query({p.x, p.y, box.x1, p.y}, scratch, work);
                bool inside = false;
                for (int32_t e : scratch) {
                    const auto& ed = edges_[e];
                    if (ed.group == g && crosses_ray_right(ed.a, ed.b, p)) inside = !inside;
                }
                return inside;
            }
            const ClosedBox& gb = group_boxes_[static_cast<size_t>(g)];
            const ClosedBox bins = bin_span(ClosedBox{p.x, p.y, gb.x1, p.y});
            scratch.clear();
            const int64_t by = bins.y0;
            for (int64_t bx = bins.x0; bx <= bins.x1; ++bx) {
                const size_t bin = static_cast<size_t>(by * nx_ + bx);
                work += 1 + edge_off_[bin + 1] - edge_off_[bin];
                for (int32_t k = edge_off_[bin]; k < edge_off_[bin + 1]; ++k) {
                    const int32_t e = edge_items_[static_cast<size_t>(k)];
                    if (edges_[static_cast<size_t>(e)].group == g) scratch.push_back(e);
                }
            }
            std::sort(scratch.begin(), scratch.end());
            scratch.erase(std::unique(scratch.begin(), scratch.end()), scratch.end());
            bool inside = false;
            for (int32_t e : scratch) {
                const ReceiverEdge& ed = edges_[static_cast<size_t>(e)];
                if (crosses_ray_right(ed.a, ed.b, p)) inside = !inside;
            }
            return inside;
        }

    private:
        const Clipper2Lib::Paths64& paths_;
        std::vector<std::vector<int32_t>> groups_;
        std::vector<ClosedBox> group_boxes_;
        std::vector<ReceiverEdge> edges_;
        ClosedBox extent_;
        int64_t bin_ = 1;
        int64_t nx_ = 1, ny_ = 1;
        bool dense_ = false;
        BoxTree group_tree_, edge_tree_;
        std::vector<int32_t> edge_off_, edge_items_;
        std::vector<int32_t> group_off_, group_items_;

        // The densest index served: bin entries per edge and per polygon (a
        // via-array candidate set lists about 1-2 of each), plus a slack for
        // small receivers.
        static constexpr size_t kEdgeEntriesPerEdge = 8;
        static constexpr size_t kGroupEntriesPerGroup = 4;
        static constexpr size_t kEntriesSlack = size_t{1} << 16;

        // Whether the bin entries of `n` items (`box_of(i)`'s spans) pass
        // `limit`; stops counting as soon as they do. O(n), no allocation.
        template <typename BoxOf>
        bool entries_exceed(size_t n, BoxOf box_of, size_t limit) const {
            size_t total = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto box = box_of(i);
                if (!box.valid()) continue;
                const ClosedBox s = bin_span(box);
                total += static_cast<size_t>((s.x1 - s.x0 + 1) * (s.y1 - s.y0 + 1));
                if (total > limit) return true;
            }
            return false;
        }

        static ClosedBox edge_box(const ReceiverEdge& e) {
            return ClosedBox{std::min(e.a.x, e.b.x), std::min(e.a.y, e.b.y),
                             std::max(e.a.x, e.b.x), std::max(e.a.y, e.b.y)};
        }

        // About one bin per edge, square bins, at most 2^20 bins.
        void choose_bins(size_t edge_count) {
            const double w = static_cast<double>(extent_.x1 - extent_.x0) + 1.0;
            const double h = static_cast<double>(extent_.y1 - extent_.y0) + 1.0;
            const double target = static_cast<double>(std::min<size_t>(std::max<size_t>(edge_count, 1), 1u << 20));
            bin_ = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(std::sqrt(w * h / target))));
            for (;;) {
                nx_ = (extent_.x1 - extent_.x0) / bin_ + 1;
                ny_ = (extent_.y1 - extent_.y0) / bin_ + 1;
                if (nx_ * ny_ <= (int64_t{1} << 20)) break;
                bin_ *= 2;
            }
        }

        // The bin columns and rows a box covers, clamped to the grid.
        ClosedBox bin_span(const ClosedBox& box) const {
            auto clamp_x = [&](int64_t x) {
                return std::clamp<int64_t>((x - extent_.x0) / bin_, 0, nx_ - 1);
            };
            auto clamp_y = [&](int64_t y) {
                return std::clamp<int64_t>((y - extent_.y0) / bin_, 0, ny_ - 1);
            };
            return ClosedBox{clamp_x(std::max(box.x0, extent_.x0)), clamp_y(std::max(box.y0, extent_.y0)),
                             clamp_x(std::min(box.x1, extent_.x1)), clamp_y(std::min(box.y1, extent_.y1))};
        }

        // Fills a CSR of item ids per bin: `box_of(i)` for i in [0, n).
        template <typename BoxOf>
        void bin_items(size_t n, BoxOf box_of, std::vector<int32_t>& off, std::vector<int32_t>& items) const {
            const size_t bins = static_cast<size_t>(nx_ * ny_);
            std::vector<int64_t> count(bins + 1, 0);
            for (size_t i = 0; i < n; ++i) {
                const auto box = box_of(i);
                if (!box.valid()) continue;
                const ClosedBox s = bin_span(box);
                for (int64_t by = s.y0; by <= s.y1; ++by)
                    for (int64_t bx = s.x0; bx <= s.x1; ++bx) ++count[static_cast<size_t>(by * nx_ + bx) + 1];
            }
            for (size_t b = 0; b < bins; ++b) count[b + 1] += count[b];
            if (count[bins] > std::numeric_limits<int32_t>::max())
                throw std::length_error("streamed interaction index: too many bin entries");
            off.assign(count.begin(), count.end());
            items.resize(static_cast<size_t>(count[bins]));
            std::vector<int64_t> fill(count.begin(), count.end() - 1);
            for (size_t i = 0; i < n; ++i) {
                const auto box = box_of(i);
                if (!box.valid()) continue;
                const ClosedBox s = bin_span(box);
                for (int64_t by = s.y0; by <= s.y1; ++by)
                    for (int64_t bx = s.x0; bx <= s.x1; ++bx)
                        items[static_cast<size_t>(fill[static_cast<size_t>(by * nx_ + bx)]++)] = static_cast<int32_t>(i);
            }
        }

        void bin_edges() {
            bin_items(edges_.size(), [&](size_t i) { return edge_box(edges_[i]); }, edge_off_, edge_items_);
        }
        void bin_groups() {
            bin_items(groups_.size(), [&](size_t i) { return group_boxes_[i]; }, group_off_, group_items_);
        }
    };

    // The argument's polygons as groups without a list per polygon: a ring
    // whose owner is itself (or unknown) starts a group, and the hole rings
    // are listed once, sorted by owner, only when there are any.
    class ArgumentGroups {
    public:
        explicit ArgumentGroups(const davinci::geometry::LayerPolygons& argument) : paths_(argument.paths) {
            const size_t n = paths_.size();
            const auto& owner = argument.owner_idx;
            for (size_t i = 0; i < n; ++i) {
                if (paths_[i].size() < 3) continue;
                const int32_t o = owner_of(owner, i);
                if (static_cast<size_t>(o) != i) holes_.emplace_back(o, static_cast<int32_t>(i));
            }
            std::sort(holes_.begin(), holes_.end());
            // A group whose owner ring is degenerate still has its other rings:
            // such owners are listed as heads too.
            heads_present_.assign(n, 0);
            for (size_t i = 0; i < n; ++i) {
                if (paths_[i].size() >= 3 && static_cast<size_t>(owner_of(owner, i)) == i) heads_present_[i] = 1;
            }
            for (const auto& h : holes_) {
                if (!heads_present_[static_cast<size_t>(h.first)]) orphan_heads_.push_back(h.first);
            }
            orphan_heads_.erase(std::unique(orphan_heads_.begin(), orphan_heads_.end()), orphan_heads_.end());
        }

        // The group heads: ring ids that own themselves, then owners present
        // only through their holes.
        size_t head_count() const { return paths_.size() + orphan_heads_.size(); }
        // Whether head slot `k` is a group, and its owner ring id.
        bool head(size_t k, int32_t& owner) const {
            if (k < paths_.size()) {
                owner = static_cast<int32_t>(k);
                return heads_present_[k] != 0;
            }
            owner = orphan_heads_[k - paths_.size()];
            return true;
        }
        // The rings of the group owned by `owner` into `out`.
        void rings(int32_t owner, std::vector<int32_t>& out) const {
            out.clear();
            if (static_cast<size_t>(owner) < paths_.size() && heads_present_[static_cast<size_t>(owner)]) out.push_back(owner);
            if (holes_.empty()) return;
            auto it = std::lower_bound(holes_.begin(), holes_.end(), std::make_pair(owner, std::numeric_limits<int32_t>::min()));
            for (; it != holes_.end() && it->first == owner; ++it) out.push_back(it->second);
        }

    private:
        const Clipper2Lib::Paths64& paths_;
        std::vector<std::pair<int32_t, int32_t>> holes_;  // (owner, ring), sorted
        std::vector<uint8_t> heads_present_;
        std::vector<int32_t> orphan_heads_;

        static int32_t owner_of(const std::vector<int32_t>& owner, size_t i) {
            const int32_t o = i < owner.size() ? owner[i] : -1;
            return (o < 0 || static_cast<size_t>(o) >= owner.size()) ? static_cast<int32_t>(i) : o;
        }
    };

    // Whether receiver group `g` and the argument group whose rings are
    // `arg_rings` (box `arg_box`) share a point; `near_edges` holds the
    // receiver edges meeting `arg_box` (from `ReceiverIndex::edges_meeting`).
    bool group_meets_argument(const ReceiverIndex& index, int32_t g,
                              const Clipper2Lib::Paths64& receiver_paths,
                              const Clipper2Lib::Paths64& arg_paths,
                              const std::vector<int32_t>& arg_rings, const ClosedBox& arg_box,
                              std::span<const int32_t>& remaining_edges, std::vector<int32_t>& scratch,
                              int64_t& work) {
        // Both queries return sorted IDs and receiver edges are numbered in group order.
        // Consume this group's slice before a boundary hit can return early.
        const auto end = std::find_if(remaining_edges.begin(), remaining_edges.end(),
                                      [&](int32_t e) { return index.edge(e).group != g; });
        const auto edges = remaining_edges.first(end - remaining_edges.begin());
        remaining_edges = remaining_edges.subspan(edges.size());
        work += static_cast<int64_t>(edges.size());
        for (int32_t e : edges) {
            const ReceiverEdge& ed = index.edge(e);
            for (int32_t r : arg_rings) {
                const auto& ring = arg_paths[static_cast<size_t>(r)];
                const size_t n = ring.size();
                work += static_cast<int64_t>(n);
                for (size_t i = 0; i < n; ++i) {
                    if (segments_touch_or_intersect_i64(ed.a, ed.b, ring[i], ring[(i + 1) % n])) return true;
                }
            }
        }
        // 2. a ring of the argument lies inside the receiver polygon
        const ClosedBox& gb = index.group_box(static_cast<size_t>(g));
        for (int32_t r : arg_rings) {
            const auto& p = arg_paths[static_cast<size_t>(r)][0];
            if (gb.holds(p) && index.inside_group(g, p, scratch, work)) return true;
        }
        // 3. the receiver polygon lies inside the argument polygon
        const auto& rings = index.group_rings(static_cast<size_t>(g));
        for (int32_t r : rings) {
            const auto& p = receiver_paths[static_cast<size_t>(r)][0];
            if (!arg_box.holds(p)) continue;
            for (int32_t a : arg_rings) work += static_cast<int64_t>(arg_paths[static_cast<size_t>(a)].size());
            if (inside_rings(arg_paths, arg_rings.data(), arg_rings.size(), p)) return true;
        }
        return false;
    }

}

namespace davinci::filtering {

    bool streamed_interacting_applies(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        // Only a COUNTED window (the plain `interacting` is answered by
        // other routes); only an argument much larger than the receiver,
        // where indexing the argument is what costs.
        // Only a MERGED argument: the prepared relation counts overlapping
        // or duplicate argument polygons once, the stream would count each.
        const bool counted = !(min_count == 1 && max_count == kUnlimitedRelationCount);
        const size_t big = secondary.paths.size();
        return streamed_interacting_in_force.load(std::memory_order_relaxed) &&
               secondary.merge_normalized && !secondary.merge_sticky_raw &&
               counted && big >= kStreamedInteractingMinArgument &&
               big >= kStreamedInteractingRatio * primary.paths.size() &&
               (primary.paths.empty() || primary.has_valid_topology()) &&
               secondary.has_valid_topology();
    }

    bool select_interacting_streamed(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        bool positive_mode,
        int64_t min_count,
        int64_t max_count,
        geometry::LayerPolygons& out) {
        validate_relation_count_bounds("streamed polygon interacting", min_count, max_count);
        out = geometry::LayerPolygons{};
        out.layer_key = primary.layer_key;
        const ReceiverIndex index(primary);
        if (index.dense()) return false;
        if (index.group_count() == 0) {
            streamed_interacting_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        // THE WORK BUDGET: bin entries and vertex tests the stream may spend,
        // a multiple of what the prepared relation reads once (every argument
        // vertex, every receiver edge). A receiver the dense test passes but
        // whose rows still hold long scans (a large polygon box over many
        // argument polygons) stops here, and the caller answers it the
        // prepared way -- at most the budget's time is lost.
        int64_t argument_vertices = 0;
        for (const auto& ring : secondary.paths) argument_vertices += static_cast<int64_t>(ring.size());
        const int64_t budget = kWorkPerArgumentVertex * argument_vertices +
                               kWorkPerReceiverEdge * static_cast<int64_t>(index.edge_count()) + kWorkSlack;
        std::atomic<int64_t> spent{0};
        std::atomic<bool> over{false};

        std::vector<int64_t> counts(index.group_count(), 0);
        if (!index.empty()) {
            const ArgumentGroups arguments(secondary);
            const int64_t heads = static_cast<int64_t>(arguments.head_count());
#pragma omp parallel
            {
                std::vector<int32_t> rings, candidates, near_edges, scratch;
                int64_t work = 0;
#pragma omp for schedule(dynamic, 4096)
                for (int64_t k = 0; k < heads; ++k) {
                    if (work >= kWorkFlush) {
                        if (spent.fetch_add(work, std::memory_order_relaxed) + work > budget)
                            over.store(true, std::memory_order_relaxed);
                        work = 0;
                    }
                    if (over.load(std::memory_order_relaxed)) continue;
                    int32_t owner = -1;
                    if (!arguments.head(static_cast<size_t>(k), owner)) continue;
                    arguments.rings(owner, rings);
                    if (rings.empty()) continue;
                    ClosedBox box = ring_box(secondary.paths[static_cast<size_t>(rings[0])]);
                    for (size_t r = 1; r < rings.size(); ++r) {
                        const ClosedBox rb = ring_box(secondary.paths[static_cast<size_t>(rings[r])]);
                        box = ClosedBox{std::min(box.x0, rb.x0), std::min(box.y0, rb.y0),
                                        std::max(box.x1, rb.x1), std::max(box.y1, rb.y1)};
                    }
                    index.groups_meeting(box, candidates, work);
                    if (candidates.empty()) continue;
                    index.edges_meeting(box, near_edges, work);
                    std::span<const int32_t> remaining(near_edges);
                    for (int32_t g : candidates) {
                        if (group_meets_argument(index, g, primary.paths, secondary.paths, rings, box,
                                                 remaining, scratch, work)) {
#pragma omp atomic
                            ++counts[static_cast<size_t>(g)];
                        }
                    }
                }
            }
        }
        if (over.load(std::memory_order_relaxed)) {
            streamed_interacting_abandoned.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        streamed_interacting_calls.fetch_add(1, std::memory_order_relaxed);

        std::vector<uint8_t> keep_group(index.group_count(), 0);
        size_t kept = 0;
        for (size_t g = 0; g < keep_group.size(); ++g) {
            const bool in_window = relation_count_in_range(counts[g], min_count, max_count);
            keep_group[g] = static_cast<uint8_t>(positive_mode ? in_window : !in_window);
            kept += keep_group[g];
        }
        if (kept == 0) return true;
        out = materialize_selected_groups(primary, index.groups(), keep_group);
        return true;
    }

    namespace {
    // THE POLYGON PAIRS SHARING A POINT, from the device's ring pairs and their classes
    // (connectivity::device_meeting_pairs). Merged both sides, a polygon is an outer ring and its
    // holes, so two polygons share a point iff an outline of one meets an outline of the other,
    // or -- outlines apart -- a ring of one has its first vertex INSIDE the other polygon: inside
    // an odd number of its rings (its outer, and not one of its holes; a polygon lying in a hole
    // has its vertices inside two). The device's pairs are every ring pair whose outlines meet or
    // where one ring holds the other's first vertex, so each parity below counts every holder.
    // `keys` = (receiver polygon << 32 | argument polygon), each once, ascending. False when a
    // pair names a ring in no polygon (one the join cannot produce: the caller answers on the
    // CPU). O(pairs log pairs).
    bool meeting_polygon_pairs(const std::vector<std::pair<uint32_t, uint32_t>>& ring_pairs,
                               const std::vector<uint8_t>& classes,
                               const std::vector<int32_t>& primary_ring_to_group,
                               const std::vector<int32_t>& secondary_ring_to_group,
                               std::vector<uint64_t>& keys) {
        // every pair names a ring of a polygon on each side (checked whole before anything is kept)
        bool named = classes.size() == ring_pairs.size();
#pragma omp parallel for schedule(static) reduction(&& : named) if (ring_pairs.size() > 65536)
        for (int64_t k = 0; k < static_cast<int64_t>(ring_pairs.size()); ++k) {
            const auto [pr, sr] = ring_pairs[static_cast<size_t>(k)];
            named = named && pr < primary_ring_to_group.size() && sr < secondary_ring_to_group.size() &&
                    primary_ring_to_group[pr] >= 0 && secondary_ring_to_group[sr] >= 0;
        }
        if (!named) return false;
        // outline meetings decide at once; a held first vertex is counted per (polygon pair, ring); the
        // polygon pair's key is formed as each pair is read, no array of keys beside the pairs
        struct Held { uint64_t key; uint32_t ring; };
        std::vector<Held> of_primary, of_secondary;  // the ring held is the receiver's / the argument's
        keys.clear();
        for (size_t k = 0; k < ring_pairs.size(); ++k) {
            const auto [pr, sr] = ring_pairs[k];
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(primary_ring_to_group[pr])) << 32) |
                                 static_cast<uint32_t>(secondary_ring_to_group[sr]);
            const uint8_t kind = classes[k];
            if (kind & connectivity::kOutlinesMeet) keys.push_back(key);
            if (kind & connectivity::kSecondHoldsFirst) of_primary.push_back({key, pr});
            if (kind & connectivity::kFirstHoldsSecond) of_secondary.push_back({key, sr});
        }
        const auto odd_runs = [&](std::vector<Held>& held) {
            std::sort(held.begin(), held.end(), [](const Held& x, const Held& y) {
                return x.key != y.key ? x.key < y.key : x.ring < y.ring;
            });
            for (size_t i = 0; i < held.size();) {
                size_t j = i + 1;
                while (j < held.size() && held[j].key == held[i].key && held[j].ring == held[i].ring) ++j;
                if ((j - i) % 2 == 1) keys.push_back(held[i].key);
                i = j;
            }
        };
        odd_runs(of_primary);
        odd_runs(of_secondary);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        return true;
    }
    }  // namespace

    bool device_polygon_pairs(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int threads,
        const connectivity::NetLaneOptions& lane,
        std::vector<std::vector<int32_t>>& groups_out,
        std::vector<uint64_t>& keys,
        double* device_startup_seconds) {
        if (lane.min_rings <= 0) return false;
        // MERGED BOTH SIDES: no polygon of a layer overlaps another of it, so the prepared
        // relation's count -- argument polygons sharing area with the receiver polygon, then
        // those whose outline touches or crosses its outline -- is the number of argument
        // polygons whose closed region shares a point with the receiver polygon's
        const auto merged = [](const geometry::LayerPolygons& layer) {
            return layer.merge_normalized && !layer.merge_sticky_raw && layer.has_valid_topology();
        };
        if (primary.paths.empty() || secondary.paths.empty() || !merged(primary) || !merged(secondary)) return false;
        const uint64_t rings = static_cast<uint64_t>(primary.paths.size()) + secondary.paths.size();
        if (rings < static_cast<uint64_t>(std::max<int64_t>(lane.min_rings, lane.min_join_rings))) return false;
        if (!checks::lane::relations_taken()) return false;
        // a lane that refuses every call now (another table worker holds the card, or a measured
        // loss stopped the nets): none of the O(vertices) work below, which only the device uses
        std::string refused;
        if (checks::lane::nets_lane_refuses_now(refused)) return false;
        auto groups = build_primary_groups(primary);
        std::vector<std::vector<int32_t>> secondary_groups;
        std::vector<int32_t> secondary_ring_to_group;
        build_group_index(secondary, secondary_groups, secondary_ring_to_group);
        // A POLYGON IS AN OUTER RING AND ITS HOLES (merged: no deeper nesting; an island in a hole
        // is a polygon of its own), so the ring pairs the device finds decide the polygon pairs
        // exactly (meeting_polygon_pairs); a layer with holes runs here where the lane takes
        // such relations (checks::lane::relations_with_holes_taken: by default, where named, or
        // in an explicit device configuration)
        if (groups.empty() || secondary_groups.empty()) {
            return false;
        }
        const auto one_ring_each = [](const std::vector<std::vector<int32_t>>& g) {
            return std::all_of(g.begin(), g.end(), [](const std::vector<int32_t>& rings) { return rings.size() == 1; });
        };
        if ((!one_ring_each(groups) || !one_ring_each(secondary_groups)) && !checks::lane::relations_with_holes_taken()) {
            return false;
        }
        const std::vector<int32_t> primary_ring_to_group = build_ring_to_group(primary.paths, groups);
        // THE COLUMNS the device stack reads: int32 x, y and per ring its size (0 for a ring in no
        // polygon, fewer than 3 vertices: it meets nothing, as here); 8 B a vertex and a ring,
        // within the lane's host budget; a coordinate outside the device's +-2^29 window keeps the
        // call here
        struct Columns {
            std::vector<int32_t> x, y;
            std::vector<int64_t> sizes;
        };
        constexpr int64_t kWindow = int64_t{1} << 29;
        const auto vertex_count = [](const geometry::LayerPolygons& layer, const std::vector<int32_t>& ring_to_group) {
            uint64_t n = 0;
            for (size_t i = 0; i < layer.paths.size(); ++i) {
                if (ring_to_group[i] >= 0) n += layer.paths[i].size();
            }
            return n;
        };
        const uint64_t primary_vertices = vertex_count(primary, primary_ring_to_group);
        const uint64_t secondary_vertices = vertex_count(secondary, secondary_ring_to_group);
        const uint64_t column_bytes =
            8 * (primary_vertices + secondary_vertices + primary.paths.size() + secondary.paths.size());
        if (column_bytes > static_cast<uint64_t>(std::max<int64_t>(lane.budget_bytes, 0))) return false;
        const auto fill = [&](const geometry::LayerPolygons& layer, const std::vector<int32_t>& ring_to_group,
                              uint64_t vertices, Columns& c) {
            const size_t n = layer.paths.size();
            c.sizes.assign(n, 0);
            std::vector<uint64_t> start(n + 1, 0);
            for (size_t i = 0; i < n; ++i) {
                c.sizes[i] = ring_to_group[i] >= 0 ? static_cast<int64_t>(layer.paths[i].size()) : 0;
                start[i + 1] = start[i] + static_cast<uint64_t>(c.sizes[i]);
            }
            c.x.resize(vertices);
            c.y.resize(vertices);
            bool inside = true;
#pragma omp parallel for schedule(static) reduction(&& : inside) if (n > 65536)
            for (int64_t i = 0; i < static_cast<int64_t>(n); ++i) {
                if (c.sizes[static_cast<size_t>(i)] == 0) continue;
                uint64_t at = start[static_cast<size_t>(i)];
                for (const auto& p : layer.paths[static_cast<size_t>(i)]) {
                    inside = inside && p.x > -kWindow && p.x < kWindow && p.y > -kWindow && p.y < kWindow;
                    c.x[at] = static_cast<int32_t>(p.x);
                    c.y[at] = static_cast<int32_t>(p.y);
                    ++at;
                }
            }
            return inside;
        };
        Columns a, b;
        if (!fill(primary, primary_ring_to_group, primary_vertices, a) ||
            !fill(secondary, secondary_ring_to_group, secondary_vertices, b)) {
            return false;
        }
        const connectivity::RingSpan first{a.x.data(), a.y.data(), false, a.sizes.data(), a.sizes.size(), primary_vertices};
        const connectivity::RingSpan second{b.x.data(), b.y.data(), false, b.sizes.data(), b.sizes.size(),
                                            secondary_vertices};
        // THE MEMORY COMPARISON an automatic run's admission makes (the optimization curve: at
        // the same speed no more memory). Both paths build the polygon groups above; beyond them
        // the CPU relation holds, per ring of both layers, its box (40 B) and at least one tile
        // list entry (8 B), and copies every vertex once into the tiles it clips (16 B); the
        // device path holds the columns here (8 B a vertex and a ring) beside the stack. A caller
        // with another CPU path (the area test) gives that path's bytes in lane.host_path_bytes.
        connectivity::NetLaneOptions options = lane;
        if (options.host_path_bytes < 0) {
            options.host_path_bytes =
                static_cast<int64_t>(48 * (primary.paths.size() + secondary.paths.size()) +
                                     16 * (primary_vertices + secondary_vertices));
        }
        options.caller_device_bytes =
            std::max<int64_t>(lane.caller_device_bytes, 0) + static_cast<int64_t>(column_bytes);
        std::vector<std::pair<uint32_t, uint32_t>> ring_pairs;
        std::vector<uint8_t> classes;
        connectivity::NetComponentStats stats;
        if (!connectivity::device_meeting_pairs(first, second, threads, options, ring_pairs, stats, &classes)) {
            return false;
        }
        a = Columns{};
        b = Columns{};
        if (!meeting_polygon_pairs(ring_pairs, classes, primary_ring_to_group, secondary_ring_to_group, keys)) {
            return false;
        }
        checks::lane::count_relation_call(static_cast<int64_t>(keys.size()));
        if (device_startup_seconds != nullptr) *device_startup_seconds = stats.device_startup_seconds;
        groups_out = std::move(groups);
        return true;
    }

    bool select_interacting_on_device(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        bool positive_mode,
        int64_t min_count,
        int64_t max_count,
        int threads,
        const connectivity::NetLaneOptions& lane,
        geometry::LayerPolygons& out) {
        if (min_count < 0 || max_count < min_count || lane.min_rings <= 0) return false;
        // the relation's own memory estimate (device_polygon_pairs: host_path_bytes -1)
        connectivity::NetLaneOptions options = lane;
        options.host_path_bytes = -1;
        std::vector<std::vector<int32_t>> groups;
        std::vector<uint64_t> keys;
        // THE CALL'S TIME for the run feedback (checks::lane::finish_relation_call), from here to
        // the answer, the lane's start-up excluded; a declined call teaches nothing
        const auto began = std::chrono::steady_clock::now();
        double startup_seconds = 0.0;
        if (!device_polygon_pairs(primary, secondary, threads, options, groups, keys, &startup_seconds)) return false;
        const auto answered = [&](double edges) {
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            checks::lane::finish_relation_call(edges, seconds, true, startup_seconds);
            return true;
        };
        std::vector<int64_t> counts(groups.size(), 0);
        for (const uint64_t key : keys) ++counts[static_cast<size_t>(key >> 32)];
        keys = {};

        // the selection, as the prepared relation's (select_by_prepared_polygon_relation_mode)
        out = geometry::LayerPolygons{};
        out.layer_key = primary.layer_key;
        std::vector<uint8_t> keep_group(groups.size(), 0);
        size_t kept = 0;
        double edges = 0;  // both layers' vertices: the columns the device read
        for (const auto* layer : {&primary, &secondary}) {
            for (const auto& path : layer->paths) edges += static_cast<double>(path.size());
        }
        for (size_t g = 0; g < groups.size(); ++g) {
            const bool in_window = relation_count_in_range(counts[g], min_count, max_count);
            keep_group[g] = static_cast<uint8_t>(positive_mode ? in_window : !in_window);
            kept += keep_group[g];
        }
        if (kept == 0) return answered(edges);
        out = materialize_selected_groups(primary, groups, keep_group);
        return answered(edges);
    }

    void note_host_relation(const geometry::LayerPolygons& primary, const geometry::LayerPolygons& secondary,
                            std::chrono::steady_clock::time_point began) noexcept {
        try {
            if (!checks::lane::run_learning_active()) return;
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            double edges = 0;
            for (const auto* layer : {&primary, &secondary}) {
                for (const auto& path : layer->paths) edges += static_cast<double>(path.size());
            }
            checks::lane::finish_relation_call(edges, seconds, false);
        } catch (...) {
            // the feedback is advice for admission; losing one observation changes no answer
        }
    }

    PreparedPolygonRelation prepare_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        return prepare_polygon_relation_impl(primary, secondary);
    }

    PolygonRelationCandidates polygon_relation_candidates(
        const geometry::LayerPolygons& primary, const geometry::LayerPolygons& secondary) {
        const ReceiverIndex index(secondary, relation_row_groups(secondary));
        PolygonRelationCandidates out;
        out.primary_groups = relation_row_groups(primary);
        out.secondary_groups = index.groups();
        out.rows.resize(out.primary_groups.size());
#pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < static_cast<int64_t>(out.primary_groups.size()); ++r) {
            const auto& group = out.primary_groups[r];
            ClosedBox box;
            for (int32_t r : group) {
                if (primary.paths[r].empty()) continue;
                const auto b = ring_box(primary.paths[r]);
                box = !box.valid() ? b : ClosedBox{std::min(box.x0, b.x0), std::min(box.y0, b.y0),
                                                   std::max(box.x1, b.x1), std::max(box.y1, b.y1)};
            }
            if (!box.valid()) continue;
            int64_t work = 0;
            index.groups_meeting(box, out.rows[r], work);
            polygon_relation_work.fetch_add(work, std::memory_order_relaxed);
        }
        return out;
    }

    geometry::LayerPolygons polygon_relation_subset(const geometry::LayerPolygons& layer,
        const std::vector<std::vector<int32_t>>& groups, const std::vector<int32_t>& rows) {
        geometry::LayerPolygons out;
        out.layer_key = layer.layer_key;
        out.topology_valid = true;
        out.merge_normalized = layer.merge_normalized;
        out.merge_sticky_raw = layer.merge_sticky_raw;
        std::vector<int32_t> rings;
        for (int32_t row : rows) rings.insert(rings.end(), groups.at(row).begin(), groups.at(row).end());
        std::sort(rings.begin(), rings.end());
        // Only candidate rings are mapped; never allocate a whole-layer mask.
        std::unordered_map<int32_t, int32_t> mapped;
        for (int32_t r : rings) {
            mapped.emplace(r, static_cast<int32_t>(out.paths.size()));
            out.paths.push_back(layer.paths[r]);
        }
        auto remap = [&](int32_t r, int32_t fallback) {
            const auto it = mapped.find(r);
            return it == mapped.end() ? fallback : it->second;
        };
        int64_t work = 0;
        for (int32_t r : rings) {
            out.parent_idx.push_back(remap(layer.parent_idx[r], -1));
            out.owner_idx.push_back(remap(layer.owner_idx[r], mapped.at(r)));
            work += layer.paths[r].size();
        }
        polygon_relation_work.fetch_add(work, std::memory_order_relaxed);
        return out;
    }

    // THE SET'S OWN ROW (its hull order) OF EACH GROUP build_primary_groups
    // made, and in `rows` how many rows the set has -- or an empty list when
    // the two numberings are one: they part only where a path of fewer than
    // three vertices was skipped, which leaves its row without a group and
    // moves every later group down by one. Work: one pass over the paths,
    // and only when such a path exists. Memory: 4 B per path, transient.
    std::vector<int32_t> group_rows(const geometry::LayerPolygons& set,
                                    const std::vector<std::vector<int32_t>>& groups, size_t& rows) {
        rows = groups.size();
        const size_t n = set.paths.size();
        if (std::none_of(set.paths.begin(), set.paths.end(), [](const auto& p) { return p.size() < 3; })) {
            return {};
        }
        // the owner as build_primary_groups reads it
        const auto owner_of = [&](size_t k) {
            const int32_t owner = set.owner_idx[k];
            return owner < 0 || static_cast<size_t>(owner) >= n ? k : static_cast<size_t>(owner);
        };
        std::vector<int32_t> rank(n, -1);
        int32_t next = 0;
        for (size_t k = 0; k < n; ++k) {
            if (owner_of(k) == k) rank[k] = next++;
        }
        rows = static_cast<size_t>(next);
        std::vector<int32_t> out(groups.size(), -1);
        for (size_t g = 0; g < groups.size(); ++g) {
            out[g] = rank[owner_of(static_cast<size_t>(groups[g].front()))];
            if (out[g] < 0) throw std::runtime_error("polygon relation: a group's owner is not a hull");
        }
        return out;
    }

    std::vector<std::vector<int32_t>> interacting_polygon_groups(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        // Reuse the streamed interaction predicate, including containment and
        // holes. A merged intersection fragment has only one mapped owner;
        // it cannot enumerate every contributor of overlapping raw polygons.
        const ReceiverIndex index(primary);
        const auto arguments = build_primary_groups(secondary);
        // THE ANSWER NAMES THE SETS' OWN ROWS on both sides, also where a row
        // of fewer than three vertices has no group (it meets nothing): the
        // callers read property and net columns by row.
        size_t primary_rows = 0, secondary_rows = 0;
        const auto primary_row = group_rows(primary, index.groups(), primary_rows);
        const auto secondary_row = group_rows(secondary, arguments, secondary_rows);
        std::vector<std::vector<int32_t>> reverse(arguments.size());
#pragma omp parallel
        {
            std::vector<int32_t> candidates, near_edges, scratch;
            int64_t work = 0;
#pragma omp for schedule(static)
            for (int64_t row = 0; row < static_cast<int64_t>(arguments.size()); ++row) {
                const auto& rings = arguments[row];
                ClosedBox box = ring_box(secondary.paths[rings.front()]);
                for (size_t r = 1; r < rings.size(); ++r) {
                    const auto rb = ring_box(secondary.paths[rings[r]]);
                    box = ClosedBox{std::min(box.x0, rb.x0), std::min(box.y0, rb.y0),
                                    std::max(box.x1, rb.x1), std::max(box.y1, rb.y1)};
                }
                work = 0;
                index.groups_meeting(box, candidates, work);
                if (candidates.empty()) {
                    polygon_relation_work.fetch_add(work, std::memory_order_relaxed);
                    continue;
                }
                index.edges_meeting(box, near_edges, work);
                std::span<const int32_t> remaining(near_edges);
                for (int32_t g : candidates)
                    if (group_meets_argument(index, g, primary.paths, secondary.paths,
                                             rings, box, remaining, scratch, work))
                        reverse[row].push_back(g);
                polygon_relation_work.fetch_add(work, std::memory_order_relaxed);
                work = 0;
            }
        }
        std::vector<std::vector<int32_t>> out(primary_rows);
        for (size_t row = 0; row < reverse.size(); ++row) {
            const int32_t named = secondary_row.empty() ? static_cast<int32_t>(row) : secondary_row[row];
            for (int32_t g : reverse[row]) out[primary_row.empty() ? static_cast<size_t>(g) : static_cast<size_t>(primary_row[g])].push_back(named);
        }
        return out;
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_in_and_out_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        geometry::LayerPolygons in_layer;
        geometry::LayerPolygons not_in_layer;
        in_layer.layer_key = primary.layer_key;
        not_in_layer.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return {std::move(in_layer), std::move(not_in_layer)};
        }

        std::vector<uint8_t> keep_in(groups.size(), 1);
        std::vector<uint8_t> keep_not_in(groups.size(), 0);

        if (secondary.paths.empty()) {
            std::fill(keep_in.begin(), keep_in.end(), static_cast<uint8_t>(0));
            std::fill(keep_not_in.begin(), keep_not_in.end(), static_cast<uint8_t>(1));
        } else {
            const auto ring_to_group = build_ring_to_group(primary.paths, groups);
            auto diff_groups = davinci::geometry::BooleanEngine::compute_difference_subject_groups(
                primary.paths,
                secondary.paths,
                ring_to_group
            );
            for (int32_t pg : diff_groups) {
                if (pg < 0 || static_cast<size_t>(pg) >= groups.size()) continue;
                keep_in[static_cast<size_t>(pg)] = 0;
                keep_not_in[static_cast<size_t>(pg)] = 1;
            }
        }

        in_layer = materialize_selected_groups(primary, groups, keep_in);
        not_in_layer = materialize_selected_groups(primary, groups, keep_not_in);
        return {std::move(in_layer), std::move(not_in_layer)};
    }

    void ensure_membership_hash_set(const PreparedPolygonMembership& prepared) {
        if (prepared.hash_set_ready) {
            return;
        }
        prepared.hash_set.clear();
        prepared.hash_set.reserve(prepared.group_hashes.size() * 2u + 1u);
        for (uint64_t h : prepared.group_hashes) {
            prepared.hash_set.insert(h);
        }
        prepared.hash_set_ready = true;
    }

    std::vector<uint8_t> compute_membership_mask(
        const PreparedPolygonMembership& primary,
        const PreparedPolygonMembership& secondary) {
        std::vector<uint8_t> keep(primary.groups.size(), 0);
        if (primary.groups.empty() || secondary.group_hashes.empty()) {
            return keep;
        }
        ensure_membership_hash_set(secondary);
        for (size_t i = 0; i < primary.group_hashes.size(); ++i) {
            keep[i] = static_cast<uint8_t>(
                secondary.hash_set.find(primary.group_hashes[i]) != secondary.hash_set.end()
            );
        }
        return keep;
    }

    void invert_mask(std::vector<uint8_t>& keep) {
        for (uint8_t& value : keep) {
            value = static_cast<uint8_t>(!value);
        }
    }

    PreparedPolygonMembership prepare_polygon_membership(
        const geometry::LayerPolygons& layer) {
        PreparedPolygonMembership prepared;
        prepared.layer = &layer;

        prepared.groups = build_primary_groups(layer);

        prepared.group_hashes.reserve(prepared.groups.size());
        for (const auto& group : prepared.groups) {
            prepared.group_hashes.push_back(canonical_group_hash(layer, group));
        }
        return prepared;
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_members_and_nonmembers_by_polygon_relation(
        const PreparedPolygonMembership& primary,
        const PreparedPolygonMembership& secondary) {
        if (primary.layer == nullptr) {
            throw std::runtime_error("select_members_and_nonmembers_by_polygon_relation requires prepared primary layer");
        }
        geometry::LayerPolygons in_layer;
        geometry::LayerPolygons not_in_layer;
        in_layer.layer_key = primary.layer->layer_key;
        not_in_layer.layer_key = primary.layer->layer_key;

        auto keep_in = compute_membership_mask(primary, secondary);
        auto keep_not_in = keep_in;
        invert_mask(keep_not_in);

        in_layer = materialize_selected_groups(*primary.layer, primary.groups, keep_in);
        not_in_layer = materialize_selected_groups(*primary.layer, primary.groups, keep_not_in);
        return {std::move(in_layer), std::move(not_in_layer)};
    }

    geometry::LayerPolygons select_members_by_polygon_relation(
        const PreparedPolygonMembership& primary,
        const PreparedPolygonMembership& secondary) {
        if (primary.layer == nullptr) {
            throw std::runtime_error("select_members_by_polygon_relation requires prepared primary layer");
        }
        geometry::LayerPolygons in_layer;
        in_layer.layer_key = primary.layer->layer_key;

        const auto keep = compute_membership_mask(primary, secondary);
        in_layer = materialize_selected_groups(*primary.layer, primary.groups, keep);
        return in_layer;
    }

    geometry::LayerPolygons select_nonmembers_by_polygon_relation(
        const PreparedPolygonMembership& primary,
        const PreparedPolygonMembership& secondary) {
        if (primary.layer == nullptr) {
            throw std::runtime_error("select_nonmembers_by_polygon_relation requires prepared primary layer");
        }
        geometry::LayerPolygons not_in_layer;
        not_in_layer.layer_key = primary.layer->layer_key;

        auto keep = compute_membership_mask(primary, secondary);
        invert_mask(keep);
        not_in_layer = materialize_selected_groups(*primary.layer, primary.groups, keep);
        return not_in_layer;
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_members_and_nonmembers_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        auto primary_prepared = prepare_polygon_membership(primary);
        auto secondary_prepared = prepare_polygon_membership(secondary);
        return select_members_and_nonmembers_by_polygon_relation(primary_prepared, secondary_prepared);
    }

    geometry::LayerPolygons select_members_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        auto primary_prepared = prepare_polygon_membership(primary);
        auto secondary_prepared = prepare_polygon_membership(secondary);
        return select_members_by_polygon_relation(primary_prepared, secondary_prepared);
    }

    geometry::LayerPolygons select_nonmembers_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        auto primary_prepared = prepare_polygon_membership(primary);
        auto secondary_prepared = prepare_polygon_membership(secondary);
        return select_nonmembers_by_polygon_relation(primary_prepared, secondary_prepared);
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_outside_and_not_outside_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        geometry::LayerPolygons outside_layer;
        geometry::LayerPolygons not_outside_layer;
        outside_layer.layer_key = primary.layer_key;
        not_outside_layer.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return {std::move(outside_layer), std::move(not_outside_layer)};
        }

        std::vector<uint8_t> keep_outside(groups.size(), 1);
        std::vector<uint8_t> keep_not_outside(groups.size(), 0);

        if (!secondary.paths.empty()) {
            const auto primary_bboxes = build_path_bboxes(primary.paths);
            const auto has_overlap = compute_groups_with_area_overlap_fast(
                primary,
                secondary,
                groups,
                primary_bboxes
            );

            for (size_t pg = 0; pg < groups.size(); ++pg) {
                const bool overlap = (pg < has_overlap.size()) && (has_overlap[pg] != 0);
                keep_outside[pg] = static_cast<uint8_t>(!overlap);
                keep_not_outside[pg] = static_cast<uint8_t>(overlap);
            }
        }

        outside_layer = materialize_selected_groups(primary, groups, keep_outside);
        not_outside_layer = materialize_selected_groups(primary, groups, keep_not_outside);
        return {std::move(outside_layer), std::move(not_outside_layer)};
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_interacting_and_not_interacting_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        validate_relation_count_bounds("split_interacting", min_count, max_count);
        geometry::LayerPolygons interacting_layer;
        geometry::LayerPolygons not_interacting_layer;
        interacting_layer.layer_key = primary.layer_key;
        not_interacting_layer.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return {std::move(interacting_layer), std::move(not_interacting_layer)};
        }

        std::vector<uint8_t> keep_interacting(groups.size(), 0);
        std::vector<uint8_t> keep_not_interacting(groups.size(), 1);

        const auto primary_bboxes = build_path_bboxes(primary.paths);
        const auto counts = compute_interacting_counts(primary, secondary, groups, primary_bboxes);
        for (size_t pg = 0; pg < groups.size(); ++pg) {
            const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
            keep_interacting[pg] = static_cast<uint8_t>(selected);
            keep_not_interacting[pg] = static_cast<uint8_t>(!selected);
        }

        interacting_layer = materialize_selected_groups(primary, groups, keep_interacting);
        not_interacting_layer = materialize_selected_groups(primary, groups, keep_not_interacting);
        return {std::move(interacting_layer), std::move(not_interacting_layer)};
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_overlapping_and_not_overlapping_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        validate_relation_count_bounds("split_overlapping", min_count, max_count);
        geometry::LayerPolygons overlapping_layer;
        geometry::LayerPolygons not_overlapping_layer;
        overlapping_layer.layer_key = primary.layer_key;
        not_overlapping_layer.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return {std::move(overlapping_layer), std::move(not_overlapping_layer)};
        }

        std::vector<uint8_t> keep_overlapping(groups.size(), 0);
        std::vector<uint8_t> keep_not_overlapping(groups.size(), 1);

        const auto counts = compute_overlap_counts(primary, secondary, groups);
        for (size_t pg = 0; pg < groups.size(); ++pg) {
            const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
            keep_overlapping[pg] = static_cast<uint8_t>(selected);
            keep_not_overlapping[pg] = static_cast<uint8_t>(!selected);
        }

        overlapping_layer = materialize_selected_groups(primary, groups, keep_overlapping);
        not_overlapping_layer = materialize_selected_groups(primary, groups, keep_not_overlapping);
        return {std::move(overlapping_layer), std::move(not_overlapping_layer)};
    }

    std::pair<geometry::LayerPolygons, geometry::LayerPolygons> select_covering_and_not_covering_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        validate_relation_count_bounds("split_covering", min_count, max_count);
        geometry::LayerPolygons covering_layer;
        geometry::LayerPolygons not_covering_layer;
        covering_layer.layer_key = primary.layer_key;
        not_covering_layer.layer_key = primary.layer_key;

        const auto groups = build_primary_groups(primary);
        if (groups.empty()) {
            return {std::move(covering_layer), std::move(not_covering_layer)};
        }

        std::vector<uint8_t> keep_covering(groups.size(), 0);
        std::vector<uint8_t> keep_not_covering(groups.size(), 1);

        const auto counts = compute_covering_counts(primary, secondary, groups);
        for (size_t pg = 0; pg < groups.size(); ++pg) {
            const bool selected = relation_count_in_range(counts[pg], min_count, max_count);
            keep_covering[pg] = static_cast<uint8_t>(selected);
            keep_not_covering[pg] = static_cast<uint8_t>(!selected);
        }

        covering_layer = materialize_selected_groups(primary, groups, keep_covering);
        not_covering_layer = materialize_selected_groups(primary, groups, keep_not_covering);
        return {std::move(covering_layer), std::move(not_covering_layer)};
    }

    geometry::LayerPolygons select_outside_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        return select_by_polygon_relation_mode(primary, secondary, RelationMode::Outside);
    }

    geometry::LayerPolygons select_not_outside_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        return select_by_polygon_relation_mode(primary, secondary, RelationMode::NotOutside);
    }

    geometry::LayerPolygons select_inside_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        return select_by_polygon_relation_mode(primary, secondary, RelationMode::Inside);
    }

    geometry::LayerPolygons select_not_inside_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary) {
        return select_by_polygon_relation_mode(primary, secondary, RelationMode::NotInside);
    }

    geometry::LayerPolygons select_overlapping_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::Overlapping,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_overlapping_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::Overlapping,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_not_overlapping_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::NotOverlapping,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_not_overlapping_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::NotOverlapping,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_interacting_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::Interacting,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_interacting_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::Interacting,
            min_count,
            max_count
        );
    }

    std::vector<uint8_t> compute_interacting_path_mask_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        validate_relation_count_bounds("polygon interacting path mask", min_count, max_count);
        std::vector<uint8_t> keep_path(primary.paths.size(), 0u);
        if (primary.paths.empty()) {
            return keep_path;
        }

        auto relation = prepare_polygon_relation_impl(primary, secondary);
        if (relation.primary_groups.empty()) {
            return keep_path;
        }

        std::vector<uint8_t> keep_group = compute_interacting_keep_groups(
            relation,
            true,
            min_count,
            max_count
        );
        for (size_t group_idx = 0; group_idx < relation.primary_groups.size(); ++group_idx) {
            if (group_idx >= keep_group.size() || keep_group[group_idx] == 0u) {
                continue;
            }
            for (int32_t path_idx : relation.primary_groups[group_idx]) {
                if (path_idx < 0) {
                    continue;
                }
                const size_t pidx = static_cast<size_t>(path_idx);
                if (pidx < keep_path.size()) {
                    keep_path[pidx] = 1u;
                }
            }
        }
        return keep_path;
    }

    geometry::LayerPolygons select_not_interacting_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::NotInteracting,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_not_interacting_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::NotInteracting,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_covering_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::Covering,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_covering_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::Covering,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_not_covering_by_polygon_relation(
        const geometry::LayerPolygons& primary,
        const geometry::LayerPolygons& secondary,
        int64_t min_count,
        int64_t max_count) {
        return select_by_polygon_relation_mode(
            primary,
            secondary,
            RelationMode::NotCovering,
            min_count,
            max_count
        );
    }

    geometry::LayerPolygons select_not_covering_by_polygon_relation(
        const PreparedPolygonRelation& relation,
        int64_t min_count,
        int64_t max_count) {
        return select_by_prepared_polygon_relation_mode(
            relation,
            RelationMode::NotCovering,
            min_count,
            max_count
        );
    }

}
