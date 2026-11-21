/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "api/polygon/component_grouping.hpp"
#include "common/grid_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace davinci::api::detail {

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

    namespace {

        // Positives spanning more cells than this are kept in a linear list
        // instead of being written into every cell they touch. A handful of
        // chip-spanning nets would otherwise dominate the grid storage.
        constexpr size_t kMaxCellsPerPositive = 32;
        constexpr size_t kMaxGridCells = 1u << 22;

        using davinci::common::clamped_cell_index;
        using davinci::common::coordinate_offset;
        using davinci::common::fit_grid_cell_edge;
        using davinci::common::kMaxGridCellEdge;

        // Point-in-bbox accelerator over the positive paths: a uniform grid
        // sized to the mean positive extent, so a typical path occupies about
        // one cell, plus the oversized list. Lookups are by a single point, so
        // only the cell containing that point has to be visited.
        struct PositivePointIndex {
            int64_t min_x = 0;
            int64_t min_y = 0;
            int64_t cell_size = 1;
            int64_t nx = 0;
            int64_t ny = 0;
            std::vector<uint32_t> offsets;
            std::vector<int32_t> entries;
            std::vector<int32_t> oversized;

            // Calls fn(path index) for every positive whose bbox may hold
            // the probe: the oversized list, then the one cell the probe
            // lands in. A probe outside the grid visits the list only.
            // The offsets from min_x / min_y are taken in unsigned
            // arithmetic AFTER the lower-bound test, so an arbitrary int64
            // probe cannot overflow; cx < nx and cy < ny then bound the
            // cell index by nx * ny, which the build kept <= kMaxGridCells.
            template <typename Fn>
            void for_each_candidate(const Clipper2Lib::Point64& probe, Fn&& fn) const {
                for (int32_t idx : oversized) {
                    fn(static_cast<size_t>(idx));
                }
                if (nx <= 0 || ny <= 0) return;
                // A probe outside the positives' extent cannot be inside any
                // binned path; clamping would answer with the wrong cell.
                if (probe.x < min_x || probe.y < min_y) return;
                const uint64_t cx = coordinate_offset(probe.x, min_x) /
                                    static_cast<uint64_t>(cell_size);
                const uint64_t cy = coordinate_offset(probe.y, min_y) /
                                    static_cast<uint64_t>(cell_size);
                if (cx >= static_cast<uint64_t>(nx) || cy >= static_cast<uint64_t>(ny)) return;
                const size_t cell = static_cast<size_t>(cy * static_cast<uint64_t>(nx) + cx);
                for (uint32_t k = offsets[cell]; k < offsets[cell + 1u]; ++k) {
                    fn(static_cast<size_t>(entries[k]));
                }
            }
        };

        // Bins the valid positive paths (indices into infos) by bbox into a
        // grid of at most kMaxGridCells cells; a path covering more than
        // kMaxCellsPerPositive cells goes to the oversized list instead.
        // Any int64 coordinates are accepted: spans and offsets are unsigned
        // and every size is checked before it is multiplied. O(paths +
        // cells) time and memory.
        PositivePointIndex build_positive_point_index(
            const std::vector<PathInfo>& infos,
            const std::vector<size_t>& positive_paths) {
            PositivePointIndex index;
            if (positive_paths.empty()) return index;

            int64_t min_x = std::numeric_limits<int64_t>::max();
            int64_t min_y = std::numeric_limits<int64_t>::max();
            int64_t max_x = std::numeric_limits<int64_t>::min();
            int64_t max_y = std::numeric_limits<int64_t>::min();
            long double sum_w = 0.0L;
            long double sum_h = 0.0L;
            size_t valid_count = 0;
            for (size_t idx : positive_paths) {
                const auto& info = infos[idx];
                if (!info.valid) continue;
                min_x = std::min(min_x, info.min_x);
                min_y = std::min(min_y, info.min_y);
                max_x = std::max(max_x, info.max_x);
                max_y = std::max(max_y, info.max_y);
                sum_w += static_cast<long double>(coordinate_offset(info.max_x, info.min_x));
                sum_h += static_cast<long double>(coordinate_offset(info.max_y, info.min_y));
                ++valid_count;
            }
            if (valid_count == 0) return index;

            // The cell edge starts at the mean positive extent, clamped to
            // [1, kMaxGridCellEdge] BEFORE the conversion: a long double
            // beyond the integer's range does not convert, it is undefined.
            const long double mean_extent = std::max(
                sum_w / static_cast<long double>(valid_count),
                sum_h / static_cast<long double>(valid_count));
            const uint64_t initial_edge =
                mean_extent + 1.0L >= static_cast<long double>(kMaxGridCellEdge)
                    ? kMaxGridCellEdge
                    : static_cast<uint64_t>(mean_extent) + 1;

            // Keep the cell table bounded no matter how thin the geometry is:
            // spans of up to 2^64 - 1 (int32 extremes give ~2^32) double the
            // cell until the grid fits, which it always does at the largest
            // edge, so there is always a grid.
            uint64_t nx = 0;
            uint64_t ny = 0;
            const uint64_t cell_size = fit_grid_cell_edge(
                coordinate_offset(max_x, min_x), coordinate_offset(max_y, min_y),
                initial_edge, kMaxGridCells, nx, ny);

            index.min_x = min_x;
            index.min_y = min_y;
            index.cell_size = static_cast<int64_t>(cell_size);
            index.nx = static_cast<int64_t>(nx);
            index.ny = static_cast<int64_t>(ny);

            const size_t cell_count = static_cast<size_t>(nx * ny);
            std::vector<uint32_t> counts(cell_count + 1u, 0u);

            // The cells a path's bbox covers, clamped to the grid; the index
            // is computed unsigned and clamped before it becomes int64.
            auto cell_of = [&](int64_t value, int64_t origin, uint64_t cells) {
                return static_cast<int64_t>(clamped_cell_index(value, origin, cell_size, cells));
            };
            auto cell_range = [&](const PathInfo& info,
                                  int64_t& cx0, int64_t& cy0,
                                  int64_t& cx1, int64_t& cy1) {
                cx0 = cell_of(info.min_x, min_x, nx);
                cy0 = cell_of(info.min_y, min_y, ny);
                cx1 = cell_of(info.max_x, min_x, nx);
                cy1 = cell_of(info.max_y, min_y, ny);
            };

            for (size_t idx : positive_paths) {
                const auto& info = infos[idx];
                if (!info.valid) continue;
                int64_t cx0, cy0, cx1, cy1;
                cell_range(info, cx0, cy0, cx1, cy1);
                const size_t spanned =
                    static_cast<size_t>(cx1 - cx0 + 1) *
                    static_cast<size_t>(cy1 - cy0 + 1);
                if (spanned > kMaxCellsPerPositive) {
                    index.oversized.push_back(static_cast<int32_t>(idx));
                    continue;
                }
                for (int64_t cy = cy0; cy <= cy1; ++cy) {
                    const size_t row = static_cast<size_t>(cy * index.nx);
                    for (int64_t cx = cx0; cx <= cx1; ++cx) {
                        ++counts[row + static_cast<size_t>(cx) + 1u];
                    }
                }
            }

            index.offsets.assign(cell_count + 1u, 0u);
            uint64_t running = 0;
            for (size_t cell = 0; cell < cell_count; ++cell) {
                running += counts[cell + 1u];
                if (running > std::numeric_limits<uint32_t>::max()) {
                    // Degenerate binning: fall back to scanning every positive
                    // rather than risk a truncated index.
                    index.offsets.clear();
                    index.entries.clear();
                    index.nx = 0;
                    index.ny = 0;
                    index.oversized.clear();
                    index.oversized.reserve(positive_paths.size());
                    for (size_t path_idx : positive_paths) {
                        index.oversized.push_back(static_cast<int32_t>(path_idx));
                    }
                    return index;
                }
                index.offsets[cell + 1u] = static_cast<uint32_t>(running);
            }

            index.entries.assign(static_cast<size_t>(running), 0);
            std::vector<uint32_t> cursor(index.offsets.begin(), index.offsets.end());
            for (size_t idx : positive_paths) {
                const auto& info = infos[idx];
                if (!info.valid) continue;
                int64_t cx0, cy0, cx1, cy1;
                cell_range(info, cx0, cy0, cx1, cy1);
                const size_t spanned =
                    static_cast<size_t>(cx1 - cx0 + 1) *
                    static_cast<size_t>(cy1 - cy0 + 1);
                if (spanned > kMaxCellsPerPositive) continue;
                for (int64_t cy = cy0; cy <= cy1; ++cy) {
                    const size_t row = static_cast<size_t>(cy * index.nx);
                    for (int64_t cx = cx0; cx <= cx1; ++cx) {
                        const size_t cell = row + static_cast<size_t>(cx);
                        index.entries[cursor[cell]++] = static_cast<int32_t>(idx);
                    }
                }
            }

            return index;
        }

    } // namespace


    std::vector<int32_t> compute_component_roots(const Clipper2Lib::Paths64& paths) {
        const size_t n_paths = paths.size();
        // Roots and the index's entries are int32 path indices.
        if (n_paths > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
            throw std::length_error("compute_component_roots: more paths than an int32 index holds");
        }
        std::vector<PathInfo> infos(n_paths);
        std::vector<int32_t> component_roots(n_paths, -1);
        std::vector<size_t> positive_paths;
        positive_paths.reserve(n_paths);

        for (size_t i = 0; i < n_paths; ++i) {
            const auto& path = paths[i];
            if (path.size() < 2) {
                component_roots[i] = static_cast<int32_t>(i);
                continue;
            }

            PathInfo info;
            info.valid = true;
            info.probe = path[0];
            info.is_positive = Clipper2Lib::IsPositive(path);
            info.area_abs = std::abs(Clipper2Lib::Area(path));

            auto r = Clipper2Lib::GetBounds(path);
            info.min_x = r.left;
            info.min_y = r.top;
            info.max_x = r.right;
            info.max_y = r.bottom;

            infos[i] = info;
            if (info.is_positive) {
                component_roots[i] = static_cast<int32_t>(i);
                positive_paths.push_back(i);
            }
        }

        // A hole can only sit inside a positive whose bbox contains the hole's
        // probe point, so the candidate scan is a point query. Without an index
        // it is holes x positives, which is what makes an opening
        // (sized(-w).sized(w)) on a large layer quadratic. Bin the positives
        // once and each hole only looks at the cell its probe lands in.
        const PositivePointIndex index = build_positive_point_index(infos, positive_paths);

        const int64_t hole_count = static_cast<int64_t>(n_paths);
#pragma omp parallel for schedule(dynamic, 256)
        for (int64_t hole_i = 0; hole_i < hole_count; ++hole_i) {
            const size_t i = static_cast<size_t>(hole_i);
            if (!infos[i].valid || infos[i].is_positive) {
                if (component_roots[i] < 0) component_roots[i] = static_cast<int32_t>(i);
                continue;
            }

            const auto& hole_info = infos[i];
            int32_t best_root = static_cast<int32_t>(i);
            double best_area = std::numeric_limits<double>::max();

            // Smallest containing positive wins; ties keep the lowest path
            // index, which is what the ordered linear scan used to produce.
            auto consider = [&](size_t cand_idx) {
                const auto& cand = infos[cand_idx];
                if (!cand.valid) return;
                if (cand.area_abs <= hole_info.area_abs) return;
                if (hole_info.probe.x < cand.min_x || hole_info.probe.x > cand.max_x) return;
                if (hole_info.probe.y < cand.min_y || hole_info.probe.y > cand.max_y) return;

                auto pip = Clipper2Lib::PointInPolygon(hole_info.probe, paths[cand_idx]);
                if (pip == Clipper2Lib::PointInPolygonResult::IsOutside) return;

                const int32_t cand_root = static_cast<int32_t>(cand_idx);
                if (cand.area_abs < best_area ||
                    (cand.area_abs == best_area && cand_root < best_root)) {
                    best_area = cand.area_abs;
                    best_root = cand_root;
                }
            };

            index.for_each_candidate(hole_info.probe, consider);

            component_roots[i] = best_root;
        }

        return component_roots;
    }

    std::vector<Clipper2Lib::Paths64> group_paths_by_component(const Clipper2Lib::Paths64& paths) {
        const size_t n_paths = paths.size();
        const std::vector<int32_t> component_roots = compute_component_roots(paths);

        std::vector<Clipper2Lib::Paths64> components;
        components.reserve(n_paths);
        std::unordered_map<int32_t, size_t> root_to_component;
        root_to_component.reserve(n_paths);

        for (size_t i = 0; i < n_paths; ++i) {
            if (paths[i].size() < 3) continue;

            int32_t root = component_roots[i];
            if (root < 0) root = static_cast<int32_t>(i);

            auto it = root_to_component.find(root);
            if (it == root_to_component.end()) {
                const size_t idx = components.size();
                root_to_component.emplace(root, idx);
                components.emplace_back();
                it = root_to_component.find(root);
            }

            components[it->second].push_back(paths[i]);
        }

        return components;
    }

    std::vector<Clipper2Lib::Paths64> group_paths_by_owner(
        const Clipper2Lib::Paths64& paths,
        const std::vector<int32_t>& owner_idx) {
        const size_t n_paths = paths.size();
        if (owner_idx.size() != n_paths) return {};

        std::vector<Clipper2Lib::Paths64> components;
        components.reserve(n_paths);
        std::unordered_map<int32_t, size_t> root_to_component;
        root_to_component.reserve(n_paths);

        for (size_t i = 0; i < n_paths; ++i) {
            if (paths[i].size() < 3) continue;

            int32_t root = owner_idx[i];
            if (root < 0 || static_cast<size_t>(root) >= n_paths) {
                root = static_cast<int32_t>(i);
            }

            auto it = root_to_component.find(root);
            if (it == root_to_component.end()) {
                const size_t idx = components.size();
                root_to_component.emplace(root, idx);
                components.emplace_back();
                it = root_to_component.find(root);
            }
            components[it->second].push_back(paths[i]);
        }

        return components;
    }


} // namespace davinci::api::detail
