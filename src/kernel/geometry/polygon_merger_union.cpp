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

#include "geometry/polygon_merger_detail.hpp"

namespace davinci::geometry {

namespace polygon_merger_detail {
        FlaggedPaths64 hierarchical_union_with_flags(Clipper2Lib::Paths64& paths,
                                                     const std::vector<uint8_t>* precise_union_flags,
                                                     size_t chunk_size) {
            if (paths.empty()) {
                return {};
            }

            if (paths.size() == 1) {
                FlaggedPaths64 out;
                out.paths.reserve(1);
                out.paths.push_back(std::move(paths[0]));
                if (precise_union_flags != nullptr && !precise_union_flags->empty()) {
                    out.precise_union_flags.push_back((*precise_union_flags)[0]);
                } else {
                    out.precise_union_flags.push_back(0U);
                }
                return out;
            }

            if (paths.size() == 2) {
                const auto r0 = Clipper2Lib::GetBounds(paths[0]);
                const auto r1 = Clipper2Lib::GetBounds(paths[1]);
                const bool disjoint =
                    (r0.right < r1.left) || (r1.right < r0.left) ||
                    (r0.bottom < r1.top) || (r1.bottom < r0.top);
                if (disjoint) {
                    FlaggedPaths64 out;
                    out.paths.reserve(2);
                    out.paths.push_back(std::move(paths[0]));
                    out.paths.push_back(std::move(paths[1]));
                    if (precise_union_flags != nullptr && precise_union_flags->size() >= 2U) {
                        out.precise_union_flags = *precise_union_flags;
                    } else {
                        out.precise_union_flags.assign(2U, 0U);
                    }
                    return out;
                }
            }

            if (paths.size() <= chunk_size) {
                return union_and_stitch_paths(paths, precise_union_flags);
            }

            std::vector<FlaggedPaths64> intermediate;
            intermediate.reserve((paths.size() / chunk_size) + 1);

            for (size_t i = 0; i < paths.size(); i += chunk_size) {
                size_t end = std::min(i + chunk_size, paths.size());
                Clipper2Lib::Paths64 chunk_paths(std::make_move_iterator(paths.begin() + i),
                                                 std::make_move_iterator(paths.begin() + end));
                std::vector<uint8_t> chunk_flags;
                const std::vector<uint8_t>* chunk_flags_ptr = nullptr;
                if (precise_union_flags != nullptr) {
                    chunk_flags.assign(precise_union_flags->begin() + static_cast<std::ptrdiff_t>(i),
                                       precise_union_flags->begin() + static_cast<std::ptrdiff_t>(end));
                    chunk_flags_ptr = &chunk_flags;
                }

                FlaggedPaths64 chunk_result =
                    hierarchical_union_with_flags(chunk_paths, chunk_flags_ptr, chunk_size);
                if (!chunk_result.paths.empty()) {
                    intermediate.push_back(std::move(chunk_result));
                }
            }

            while (intermediate.size() > 1) {
                std::vector<FlaggedPaths64> next_level;
                next_level.reserve((intermediate.size() / 2) + 1);
                for (size_t i = 0; i < intermediate.size(); i += 2) {
                    Clipper2Lib::Paths64 merge_inputs = std::move(intermediate[i].paths);
                    std::vector<uint8_t> merge_flags = std::move(intermediate[i].precise_union_flags);
                    if (i + 1 < intermediate.size()) {
                        auto& rhs = intermediate[i + 1];
                        merge_inputs.insert(
                            merge_inputs.end(),
                            std::make_move_iterator(rhs.paths.begin()),
                            std::make_move_iterator(rhs.paths.end())
                        );
                        merge_flags.insert(
                            merge_flags.end(),
                            std::make_move_iterator(rhs.precise_union_flags.begin()),
                            std::make_move_iterator(rhs.precise_union_flags.end())
                        );
                    }
                    FlaggedPaths64 merged_result = union_and_stitch_paths(merge_inputs, &merge_flags);
                    if (!merged_result.paths.empty()) {
                        next_level.push_back(std::move(merged_result));
                    }
                }
                intermediate = std::move(next_level);
            }

            return intermediate.empty() ? FlaggedPaths64{} : std::move(intermediate[0]);
        }

}  // namespace polygon_merger_detail

    Clipper2Lib::Paths64 PolygonMerger::hierarchical_union(Clipper2Lib::Paths64& paths, size_t chunk_size) {
        return hierarchical_union_with_flags(paths, nullptr, chunk_size).paths;
    }

    Clipper2Lib::Paths64 PolygonMerger::hierarchical_union(Clipper2Lib::Paths64& paths,
                                                           const std::vector<uint8_t>& precise_union_flags,
                                                           size_t chunk_size) {
        return hierarchical_union_with_flags(paths, &precise_union_flags, chunk_size).paths;
    }

    SpatialUnionResult PolygonMerger::spatial_union_with_provenance(Clipper2Lib::Paths64& paths) {
        return spatial_union_with_provenance(paths, std::vector<uint8_t>(paths.size(), 0U));
    }

    SpatialUnionResult PolygonMerger::spatial_union_with_provenance(
        Clipper2Lib::Paths64& paths,
        const std::vector<uint8_t>& precise_union_flags
    ) {
        if (paths.empty()) {
            return {};
        }
        // The reference's off-grid-45deg staircase corners
        // (staircase45_canonicalizer.hpp) are a property of the RAW drawn
        // rings, measured on the merge's input. Canonicalize before the union
        // so bbox-clustered groups union the canonical geometry instead of
        // re-snapping the raw staircase their own way. No-op for Manhattan
        // rings (early-out).
        canonicalize_offgrid_45_paths(paths);
        SpatialUnionResult result;

        std::vector<SpatialBin> bins(paths.size());
        int64_t g_min_x = std::numeric_limits<int64_t>::max();
        int64_t g_min_y = std::numeric_limits<int64_t>::max();
        int64_t g_max_x = std::numeric_limits<int64_t>::min();
        int64_t g_max_y = std::numeric_limits<int64_t>::min();

        for (size_t i = 0; i < paths.size(); ++i) {
            auto& path = paths[i];
            
            bins[i].add_path(path);
            
            g_min_x = std::min(g_min_x, bins[i].min_x);
            g_min_y = std::min(g_min_y, bins[i].min_y);
            g_max_x = std::max(g_max_x, bins[i].max_x);
            g_max_y = std::max(g_max_y, bins[i].max_y);
        }

        const uint64_t tile_w = davinci::common::coordinate_offset(g_max_x, g_min_x);
        const uint64_t tile_h = davinci::common::coordinate_offset(g_max_y, g_min_y);

        // A fixed 32x32 grid leaves ~paths/1024 entries per cell, and the
        // clustering scan below is quadratic inside each cell, so a layer with
        // millions of paths spends its time re-testing one bucket. Size the
        // cell to the mean path extent instead, which keeps occupancy roughly
        // constant as the layer grows. The clustering itself is unchanged: a
        // path is inserted into every cell its bbox touches, so two
        // overlapping bboxes still meet in at least one cell at any cell size.
        long double sum_extent_w = 0.0L;
        long double sum_extent_h = 0.0L;
        for (const auto& bin : bins) {
            sum_extent_w += static_cast<long double>(davinci::common::coordinate_offset(bin.max_x, bin.min_x));
            sum_extent_h += static_cast<long double>(davinci::common::coordinate_offset(bin.max_y, bin.min_y));
        }
        const long double mean_extent = std::max(
            sum_extent_w / static_cast<long double>(bins.size()),
            sum_extent_h / static_cast<long double>(bins.size()));
        // Clamped BEFORE the conversion: a long double beyond the integer's
        // range does not convert, it is undefined.
        const uint64_t initial_edge =
            mean_extent + 1.0L >= static_cast<long double>(davinci::common::kMaxGridCellEdge)
                ? davinci::common::kMaxGridCellEdge
                : static_cast<uint64_t>(mean_extent) + 1;

        // Keep the cell table bounded for very thin or very wide extents
        // (checked arithmetic: at the int32 extremes with point-sized paths
        // the old int64 product wrapped to 0 and sized a one-cell table).
        constexpr uint64_t kMaxSpatialUnionCells = 4000000;
        uint64_t cells_x = 0;
        uint64_t cells_y = 0;
        const uint64_t cell_size = davinci::common::fit_grid_cell_edge(
            tile_w, tile_h, initial_edge, kMaxSpatialUnionCells, cells_x, cells_y);

        SpatialGrid grid;
        grid.init(g_min_x, g_min_y, g_max_x, g_max_y, static_cast<int64_t>(cell_size));
        grid.build([&](auto&& emit) {
            for (size_t i = 0; i < bins.size(); ++i) {
                emit(i, bins[i].min_x, bins[i].min_y, bins[i].max_x, bins[i].max_y);
            }
        });

        UnionFind uf;
        uf.init(bins.size());

        for (size_t cell_idx = 0; cell_idx < grid.cell_count(); ++cell_idx) {
            const uint32_t cell_first = grid.cell_begin(cell_idx);
            const uint32_t cell_last = grid.cell_end(cell_idx);
            if (cell_last - cell_first < 2U) continue;
            for (uint32_t i = cell_first; i < cell_last; ++i) {
                for (uint32_t j = i + 1U; j < cell_last; ++j) {
                    size_t a = grid.entry(i), b = grid.entry(j);
                    if (uf.find(a) != uf.find(b) && bins[a].overlaps(bins[b])) {
                        uf.unite(a, b);
                    }
                }
            }
        }
        
        std::unordered_map<size_t, Clipper2Lib::Paths64> groups;
        std::unordered_map<size_t, std::vector<uint8_t>> group_flags;
        std::unordered_map<size_t, std::vector<int32_t>> group_src;
        for (size_t i = 0; i < bins.size(); ++i) {
            const size_t root = uf.find(i);
            groups[root].push_back(std::move(bins[i].paths[0]));
            group_flags[root].push_back(i < precise_union_flags.size() ? precise_union_flags[i] : 0U);
            group_src[root].push_back(static_cast<int32_t>(i));
        }
        
        result.paths.reserve(paths.size());
        result.source_path_idx.reserve(paths.size());
        
        for (auto& [root, group_paths] : groups) {
            const std::vector<int32_t>& src_indices = group_src[root];
            const int32_t representative_src = src_indices.empty() ? -1 : src_indices[0];
            if (group_paths.size() == 1) {
                if (path_encodes_keyhole(group_paths[0])) {
                    // keyholed ring: normalize into hull + hole rings
                    auto flags_it = group_flags.find(root);
                    FlaggedPaths64 normalized = union_and_stitch_paths(
                        group_paths,
                        flags_it != group_flags.end() ? &flags_it->second : nullptr
                    );
                    for (auto& p : normalized.paths) {
                        result.paths.push_back(std::move(p));
                        result.source_path_idx.push_back(-1);
                    }
                } else {
                    result.paths.push_back(std::move(group_paths[0]));
                    result.source_path_idx.push_back(representative_src);
                }
            } else {
                bool all_identical = true;
                for (size_t gi = 1; gi < group_paths.size(); ++gi) {
                    if (group_paths[gi] != group_paths[0]) {
                        all_identical = false;
                        break;
                    }
                }
                if (all_identical && !path_encodes_keyhole(group_paths[0])) {
                    result.paths.push_back(std::move(group_paths[0]));
                    result.source_path_idx.push_back(representative_src);
                    continue;
                }
                auto flags_it = group_flags.find(root);
                // Index-chunking a group is only sound while every ring is
                // positive. union_group_paths runs Clipper under NonZero, so a
                // chunk boundary that separates a hole from the hull enclosing
                // it leaves the hole as the chunk's only geometry: winding -1 is
                // non-zero, and the hole comes back out of the chunk union as a
                // *filled* polygon. Merging that up the tree fills the hole in
                // for good. Keep hole-bearing groups in a single Clipper run,
                // where the hull and its holes are resolved together.
                size_t chunk = kSpatialUnionChunk;
                for (const auto& p : group_paths) {
                    if (!Clipper2Lib::IsPositive(p)) {
                        chunk = std::numeric_limits<size_t>::max();
                        break;
                    }
                }
                Clipper2Lib::Paths64 group_result =
                    (flags_it != group_flags.end())
                        ? hierarchical_union(group_paths, flags_it->second, chunk)
                        : hierarchical_union(group_paths, chunk);
                for (auto& p : group_result) {
                    result.paths.push_back(std::move(p));
                    result.source_path_idx.push_back(-1);
                }
            }
        }
        return result;
    }

    Clipper2Lib::Paths64 PolygonMerger::spatial_union(Clipper2Lib::Paths64& paths) {
        return spatial_union_with_provenance(paths).paths;
    }

    Clipper2Lib::Paths64 PolygonMerger::spatial_union(Clipper2Lib::Paths64& paths,
                                                      const std::vector<uint8_t>& precise_union_flags) {
        return spatial_union_with_provenance(paths, precise_union_flags).paths;
    }

    LayerUnionContributorResult PolygonMerger::spatial_union_layer_with_contributors(
        const LayerPolygons& layer
    ) {
        LayerUnionContributorResult result;
        result.layer.layer_key = layer.layer_key;
        if (layer.paths.empty()) {
            topology::assign_self_topology(result.layer);
            result.layer.merge_normalized = true;
            return result;
        }

        {
            // A normalised layer carries its holes as rings whose depth is odd
            // in the topology, not by orientation; the union reads winding, so
            // every ring is oriented by its parity first or a hole is filled.
            Clipper2Lib::Paths64 subject = layer.paths;
            if (layer.has_valid_topology()) {
                const std::vector<uint8_t> parity =
                    topology::compute_depth_parity(layer.parent_idx);
                for (size_t i = 0; i < subject.size() && i < parity.size(); ++i) {
                    if (subject[i].size() < 3) {
                        continue;
                    }
                    const bool positive = Clipper2Lib::IsPositive(subject[i]);
                    if ((parity[i] == 0) != positive) {
                        std::reverse(subject[i].begin(), subject[i].end());
                    }
                }
            }
            // No clip: a clip of the last ring alone would fill it when that
            // ring is a hole (a lone clockwise ring is a polygon under the
            // non-zero rule), which is how a read donut lost its hole here.
            result.layer.paths = BooleanEngine::compute_union(subject, Clipper2Lib::Paths64{});
        }

        if (result.layer.paths.empty()) {
            topology::assign_self_topology(result.layer);
            result.layer.merge_normalized = true;
            return result;
        }

        topology::attach_or_throw(result.layer, "spatial_union_layer_with_contributors");
        result.layer.merge_normalized = true;
        result.contributor_owner_idx.assign(result.layer.paths.size(), {});

        const std::vector<LayerBody> output_bodies = collect_layer_bodies(result.layer);
        if (output_bodies.empty()) {
            return result;
        }

        // Classify each output body (outer contour + holes) and index them by
        // bounding box so a probe point only tests the bodies it can fall in.
        std::vector<int32_t> output_outer(output_bodies.size(), -1);
        std::vector<double> output_outer_area(output_bodies.size(), 0.0);
        int64_t g_min_x = std::numeric_limits<int64_t>::max();
        int64_t g_min_y = std::numeric_limits<int64_t>::max();
        int64_t g_max_x = std::numeric_limits<int64_t>::min();
        int64_t g_max_y = std::numeric_limits<int64_t>::min();
        for (size_t k = 0; k < output_bodies.size(); ++k) {
            output_outer[k] = body_outer_path(result.layer, output_bodies[k]);
            if (output_outer[k] >= 0) {
                output_outer_area[k] = std::abs(
                    Clipper2Lib::Area(result.layer.paths[static_cast<size_t>(output_outer[k])])
                );
            }
            const auto& b = output_bodies[k];
            if (b.bounds_valid && !rect_is_empty(b.bounds)) {
                g_min_x = std::min(g_min_x, b.bounds.left);
                g_min_y = std::min(g_min_y, b.bounds.top);
                g_max_x = std::max(g_max_x, b.bounds.right);
                g_max_y = std::max(g_max_y, b.bounds.bottom);
            }
        }

        const bool grid_usable = g_min_x <= g_max_x && g_min_y <= g_max_y;
        SpatialGrid grid;
        if (grid_usable) {
            // Size cells so there is roughly one output body per cell; a fixed
            // coarse grid would put hundreds of bodies in each cell on large
            // layers and make every probe test hundreds of candidates.
            // Unsigned span, capped at the largest grid edge so the cell
            // size stays an int64 (init doubles it further if it must).
            const uint64_t span = std::min<uint64_t>(
                davinci::common::kMaxGridCellEdge,
                std::max<uint64_t>(1, std::max(davinci::common::coordinate_offset(g_max_x, g_min_x),
                                               davinci::common::coordinate_offset(g_max_y, g_min_y))));
            const uint64_t grid_dim =
                std::max<uint64_t>(1, static_cast<uint64_t>(std::sqrt(
                    static_cast<double>(output_bodies.size()))));
            const int64_t cell_size = static_cast<int64_t>(std::max<uint64_t>(1, span / grid_dim));
            grid.init(g_min_x, g_min_y, g_max_x, g_max_y, cell_size);
            grid.build([&](auto&& emit) {
                for (size_t k = 0; k < output_bodies.size(); ++k) {
                    const auto& b = output_bodies[k];
                    if (b.bounds_valid && !rect_is_empty(b.bounds)) {
                        emit(k, b.bounds.left, b.bounds.top, b.bounds.right, b.bounds.bottom);
                    }
                }
            });
        }

        std::vector<int32_t> in_owner(layer.paths.size());
        const bool in_topology = layer.has_valid_topology();
        for (size_t i = 0; i < layer.paths.size(); ++i) {
            in_owner[i] = (in_topology && i < layer.owner_idx.size())
                              ? layer.owner_idx[i]
                              : static_cast<int32_t>(i);
        }

        const int num_threads = std::max(1, omp_get_max_threads());
        std::vector<std::vector<std::pair<size_t, int32_t>>> tls_hits(
            static_cast<size_t>(num_threads));

#pragma omp parallel
        {
            auto& hits = tls_hits[static_cast<size_t>(omp_get_thread_num())];
            std::vector<size_t> candidates;
#pragma omp for schedule(dynamic, 1024)
            for (int64_t i = 0; i < static_cast<int64_t>(layer.paths.size()); ++i) {
                const auto& path = layer.paths[static_cast<size_t>(i)];
                if (path.empty()) {
                    continue;
                }
                const Clipper2Lib::Point64 probe = path.front();

                candidates.clear();
                if (grid_usable) {
                    grid.for_each_candidate(probe.x, probe.y, probe.x, probe.y,
                                            [&](size_t k) { candidates.push_back(k); });
                } else {
                    candidates.resize(output_bodies.size());
                    std::iota(candidates.begin(), candidates.end(), size_t{0});
                }
                // Test smaller bodies first so a probe inside a small body
                // short-circuits before a point-in-polygon test against a large blob.
                std::sort(candidates.begin(), candidates.end(), [&](size_t a, size_t b) {
                    return output_outer_area[a] < output_outer_area[b];
                });
                for (const size_t k : candidates) {
                    if (point_in_output_body(probe, result.layer, output_bodies[k],
                                             output_outer[k])) {
                        hits.emplace_back(k, in_owner[static_cast<size_t>(i)]);
                        break;
                    }
                }
            }
        }

        std::vector<std::vector<int32_t>> body_contributors(output_bodies.size());
        for (const auto& hits : tls_hits) {
            for (const auto& [k, owner] : hits) {
                body_contributors[k].push_back(owner);
            }
        }

        std::vector<int32_t> property_set_value_id(layer.property_sets.size(), -1);
        {
            std::unordered_map<std::string, int32_t> signature_to_value_id;
            signature_to_value_id.reserve(layer.property_sets.size());
            for (size_t p = 0; p < layer.property_sets.size(); ++p) {
                std::string signature =
                    properties::canonical_property_signature(layer.property_sets[p]);
                const auto [it, inserted] = signature_to_value_id.emplace(
                    std::move(signature), static_cast<int32_t>(signature_to_value_id.size()));
                property_set_value_id[p] = it->second;
            }
        }
        const auto owner_value_id = [&](int32_t owner) -> int32_t {
            if (owner < 0 || static_cast<size_t>(owner) >= layer.path_property_set_idx.size()) {
                return -1;
            }
            const int32_t prop_idx = layer.path_property_set_idx[static_cast<size_t>(owner)];
            if (prop_idx < 0 || static_cast<size_t>(prop_idx) >= property_set_value_id.size()) {
                return -1;
            }
            return property_set_value_id[static_cast<size_t>(prop_idx)];
        };
        std::unordered_set<int32_t> seen_values;
        for (size_t k = 0; k < output_bodies.size(); ++k) {
            auto& raw = body_contributors[k];
            seen_values.clear();
            std::vector<int32_t> contrib;
            for (const int32_t owner : raw) {
                if (seen_values.insert(owner_value_id(owner)).second) {
                    contrib.push_back(owner);
                }
            }
            std::sort(contrib.begin(), contrib.end());
            for (const int32_t path_idx : output_bodies[k].path_indices) {
                if (path_idx >= 0 &&
                    static_cast<size_t>(path_idx) < result.contributor_owner_idx.size()) {
                    result.contributor_owner_idx[static_cast<size_t>(path_idx)] = contrib;
                }
            }
        }
        return result;
    }

    Clipper2Lib::Paths64 PolygonMerger::boolean_op(
        const Clipper2Lib::Paths64& subject, 
        const Clipper2Lib::Paths64& clip, 
        Clipper2Lib::ClipType type) 
    {
        Clipper2Lib::Clipper64 c;
        c.PreserveCollinear(false);
        c.AddSubject(subject);        
        c.AddClip(clip);
        
        LayerPolygons result_layer;
        execute_clipper64_with_topology(c, type, Clipper2Lib::FillRule::NonZero, result_layer);
        return std::move(result_layer.paths);
    }

}  // namespace davinci::geometry
