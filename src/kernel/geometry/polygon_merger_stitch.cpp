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

namespace {
        StitchTotals g_stitch_totals;

        bool stitch_debug_enabled() {
            static const bool enabled = [] {
                const char* raw = std::getenv("DAVINCI_MEM_DEBUG");
                return raw && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
            }();
            return enabled;
        }

        void append_normalized_stitched_path(Clipper2Lib::Path64&& path,
                                             bool needs_hole_normalization,
                                             Clipper2Lib::Paths64& out) {
            if (needs_hole_normalization && path_may_encode_hole(path) &&
                (split_self_touch_hole_path(path, out) ||
                 split_two_anchor_hole_path(path, out))) {
                return;
            }
            out.push_back(std::move(path));
        }

        Clipper2Lib::Paths64 stitch_touch_components(
            Clipper2Lib::Paths64 paths,
            size_t& shared_link_count,
            size_t& axis_link_count,
            size_t& vertex_count,
            size_t& component_count
        ) {
            shared_link_count = 0U;
            axis_link_count = 0U;
            vertex_count = 0U;
            component_count = paths.size();
            if (paths.empty()) {
                return {};
            }

            if (paths.size() <= 1024U) {
                const bool may_have_repeated_point =
                    paths_may_have_repeated_point(paths, vertex_count);
                if (!may_have_repeated_point &&
                    (paths.size() == 1U || !path_bounds_may_overlap(paths))) {
                    return paths;
                }
            }

            TouchUnionFind components(paths);
            std::vector<TouchLink> links;
            if (paths.size() > 1U) {
                links.reserve(paths.size() - 1U);
                // Reader-sized inputs fit 32-bit local indices. Keeping the
                // coordinates 64-bit while compacting only path/vertex indices
                // cuts the two dominant sort records by 25% and 20%. Preserve
                // the original size_t representation as an exact fallback.
                const bool compact_indices =
                    paths.size() <= std::numeric_limits<uint32_t>::max() &&
                    std::all_of(paths.begin(), paths.end(), [](const auto& path) {
                        return path.size() <= std::numeric_limits<uint32_t>::max();
                    });

                auto collect_links = [&](auto index_value) {
                    using Index = decltype(index_value);
                    std::vector<VertexRef<Index>> vertices;
                    collect_vertex_refs(paths, vertices);
                    vertex_count = vertices.size();
                    VertexOrder vertex_order = VertexOrder::Unsorted;
                    shared_link_count = collect_shared_vertex_links(
                        vertices, vertex_order, components, links);
                    if (components.component_count() > 1U) {
                        axis_link_count += collect_axis_vertex_edge_links(
                            paths, vertices, vertex_order, true, components, links);
                    }
                    if (components.component_count() > 1U) {
                        axis_link_count += collect_axis_vertex_edge_links(
                            paths, vertices, vertex_order, false, components, links);
                    }
                    if (components.component_count() > 1U) {
                        axis_link_count += collect_sloped_vertex_edge_links(
                            paths, vertices, vertex_order, components, links);
                    }
                };

                if (compact_indices) {
                    collect_links(uint32_t{0});
                } else {
                    collect_links(size_t{0});
                }
            } else {
                vertex_count = paths[0].size();
            }
            component_count = components.component_count();

            if (links.empty()) {
                Clipper2Lib::Paths64 out;
                out.reserve(paths.size());
                for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                    append_normalized_stitched_path(
                        std::move(paths[path_idx]),
                        components.needs_hole_normalization(path_idx),
                        out
                    );
                }
                return out;
            }

            prepare_touch_vertices(paths, links);

            const size_t path_count = paths.size();
            const size_t no_index = std::numeric_limits<size_t>::max();
            std::vector<std::vector<size_t>> incident_links(path_count);
            for (size_t link_idx = 0; link_idx < links.size(); ++link_idx) {
                incident_links[links[link_idx].first.path_idx].push_back(link_idx);
                incident_links[links[link_idx].second.path_idx].push_back(link_idx);
            }

            std::vector<size_t> component_roots(path_count, no_index);
            std::vector<size_t> component_vertex_counts(path_count, 0U);
            std::vector<double> root_areas(path_count, -1.0);
            for (size_t path_idx = 0; path_idx < path_count; ++path_idx) {
                const size_t component = components.find(path_idx);
                component_vertex_counts[component] += paths[path_idx].size();
                const double area = abs_area(paths[path_idx]);
                if (component_roots[component] == no_index || area > root_areas[component]) {
                    component_roots[component] = path_idx;
                    root_areas[component] = area;
                }
            }

            std::vector<size_t> parent(path_count, no_index);
            std::vector<std::vector<ChildAttachment>> children(path_count);
            std::vector<size_t> orient_stack;
            for (size_t component = 0; component < path_count; ++component) {
                const size_t root = component_roots[component];
                if (root == no_index) continue;
                parent[root] = root;
                orient_stack.clear();
                orient_stack.push_back(root);
                while (!orient_stack.empty()) {
                    const size_t current = orient_stack.back();
                    orient_stack.pop_back();
                    for (const size_t link_idx : incident_links[current]) {
                        const auto& link = links[link_idx];
                        const bool current_is_first = link.first.path_idx == current;
                        const auto& current_endpoint = current_is_first ? link.first : link.second;
                        const auto& other_endpoint = current_is_first ? link.second : link.first;
                        const size_t other = other_endpoint.path_idx;
                        if (parent[other] != no_index) continue;
                        parent[other] = current;
                        children[current].push_back(ChildAttachment{
                            other,
                            current_endpoint.stitched_idx,
                            other_endpoint.stitched_idx,
                        });
                        orient_stack.push_back(other);
                    }
                }
            }
            std::vector<std::vector<size_t>>().swap(incident_links);

            for (auto& path_children : children) {
                std::sort(path_children.begin(), path_children.end(),
                          [](const ChildAttachment& first, const ChildAttachment& second) {
                    if (first.parent_touch_idx != second.parent_touch_idx) {
                        return first.parent_touch_idx < second.parent_touch_idx;
                    }
                    return first.child_path_idx < second.child_path_idx;
                });
            }

            Clipper2Lib::Paths64 out;
            out.reserve(component_count);
            std::vector<TraversalFrame> traversal_stack;
            for (size_t component = 0; component < path_count; ++component) {
                const size_t root = component_roots[component];
                if (root == no_index) continue;
                const bool normalize_holes = components.needs_hole_normalization(component);
                if (components.component_size(component) == 1U) {
                    append_normalized_stitched_path(
                        std::move(paths[root]), normalize_holes, out);
                    continue;
                }

                const size_t start_idx = children[root].empty()
                    ? 0U
                    : children[root][0].parent_touch_idx;
                Clipper2Lib::Path64 stitched;
                stitched.reserve(component_vertex_counts[component]);
                stitched.push_back(paths[root][start_idx]);

                traversal_stack.clear();
                traversal_stack.reserve(components.component_size(component));
                traversal_stack.push_back(
                    make_traversal_frame(root, start_idx, children));

                while (!traversal_stack.empty()) {
                    auto& frame = traversal_stack.back();
                    const auto& path = paths[frame.path_idx];
                    const size_t current_idx = (frame.start_idx + frame.step) % path.size();

                    if (frame.append_touch_on_resume) {
                        stitched.push_back(path[current_idx]);
                        frame.append_touch_on_resume = false;
                        continue;
                    }

                    const auto& path_children = children[frame.path_idx];
                    if (frame.children_done < path_children.size()) {
                        const size_t child_pos =
                            (frame.first_child + frame.children_done) % path_children.size();
                        const auto& child = path_children[child_pos];
                        if (child.parent_touch_idx == current_idx) {
                            ++frame.children_done;
                            frame.append_touch_on_resume = true;
                            traversal_stack.push_back(make_traversal_frame(
                                child.child_path_idx, child.child_touch_idx, children));
                            continue;
                        }
                    }

                    ++frame.step;
                    if (frame.step < path.size()) {
                        const size_t next_idx = (frame.start_idx + frame.step) % path.size();
                        stitched.push_back(path[next_idx]);
                        continue;
                    }

                    const size_t finished_path = frame.path_idx;
                    traversal_stack.pop_back();
                    Clipper2Lib::Path64().swap(paths[finished_path]);
                }

                append_normalized_stitched_path(
                    std::move(stitched), normalize_holes, out);
            }
            return out;
        }

}  // namespace

}  // namespace polygon_merger_detail

    Clipper2Lib::Paths64 PolygonMerger::stitch_point_touching_paths(Clipper2Lib::Paths64 paths) {
        const bool stitch_debug = stitch_debug_enabled();
        std::chrono::steady_clock::time_point stitch_t0;
        if (stitch_debug) {
            stitch_t0 = std::chrono::steady_clock::now();
        }
        const size_t stitch_input = paths.size();
        size_t shared_links = 0U;
        size_t axis_links = 0U;
        size_t vertex_count = 0U;
        size_t component_count = stitch_input;
        Clipper2Lib::Paths64 out = stitch_touch_components(
            std::move(paths),
            shared_links,
            axis_links,
            vertex_count,
            component_count
        );
        double elapsed = 0.0;
        if (stitch_debug) {
            elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - stitch_t0).count();
            double expected = g_stitch_totals.ms.load();
            while (!g_stitch_totals.ms.compare_exchange_weak(expected, expected + elapsed)) {}
            g_stitch_totals.calls.fetch_add(1);
            g_stitch_totals.paths.fetch_add(stitch_input);
            g_stitch_totals.hits_shared.fetch_add(shared_links);
            g_stitch_totals.hits_edge.fetch_add(axis_links);
            if (shared_links == 0U && axis_links == 0U) {
                g_stitch_totals.misses.fetch_add(1);
            }
            const int b = StitchTotals::bucket_of(stitch_input);
            g_stitch_totals.bucket_calls[b].fetch_add(1);
            g_stitch_totals.bucket_us[b].fetch_add(
                static_cast<long long>(elapsed * 1000.0));
        }

        if (stitch_debug && stitch_input > 10000U) {
            std::cout << "[MEM-DEBUG][touch] paths=" << stitch_input
                      << " vertices=" << vertex_count
                      << " shared_links=" << shared_links
                      << " axis_links=" << axis_links
                      << " components=" << component_count
                      << " total=" << std::fixed << std::setprecision(1)
                      << elapsed << " ms" << std::endl;
        }
        return out;
    }

}  // namespace davinci::geometry
