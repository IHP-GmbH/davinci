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

        // SPLITS A PATH THAT WALKS AROUND ONE HOLE AND TOUCHES ITSELF AT TWO
        // ANCHORS into its outer loop and its hole loop, appended to `out` (outer
        // counter-clockwise, hole clockwise); false, with `out` untouched, when no
        // cut qualifies.
        //
        // Input: `path`, a positive path (a closing repeat of the first vertex is
        // allowed). A CUT starts at an edge A -> B whose two ends each occur exactly
        // twice on the path; with B's other visit at `to_other`, the outer loop is
        // the walk from B to its other visit and the hole loop the walk from there
        // back to A. A cut QUALIFIES when both loops have at least 3 vertices, the
        // outer loop runs counter-clockwise and the hole loop clockwise, their
        // areas add up to the path's, and every vertex of the hole loop lies
        // inside the outer loop or on it. Of the qualifying cuts the
        // one kept has the most outer vertices, then the largest outer area, then
        // the most hole vertices, then the lowest starting edge.
        //
        // WHY RANKED FIRST. Copying both loops out and testing the hole's vertices
        // against the outer costs O(n) per cut at least, and a path stitched from
        // many point-touching pieces has O(n) cuts: on a fill lattice's spacing
        // markers (90,652 trapezoids touching at corners, merged into polygons of
        // thousands of holes) the merge spent minutes here. Every ranking key is
        // known from indices and prefix sums of the cross products, so the cuts
        // are ranked in O(n log n) and only tested in rank order until the first
        // qualifies -- the same cut a test of every cut keeps. Areas are exact
        // (128-bit twice-areas of the integer vertices).
        //
        // Memory: 16 B per vertex for the prefix sums, 48 B per cut, the
        // occurrence map, and the two loops of the cuts actually tested.
        bool split_two_anchor_hole_path(const Clipper2Lib::Path64& path, Clipper2Lib::Paths64& out) {
            const size_t n = simple_vertex_count(path);
            if (n < 6U) {
                return false;
            }

            std::unordered_map<PointKey, std::vector<size_t>, PointKeyHash> occurrences;
            occurrences.reserve(n * 2U);
            for (size_t i = 0; i < n; ++i) {
                occurrences[make_key(path[i])].push_back(i);
            }

            std::vector<__int128> prefix(n + 1U, 0);
            for (size_t t = 0; t < n; ++t) {
                const auto& a = path[t];
                const auto& b = path[(t + 1U) % n];
                prefix[t + 1U] = prefix[t] + static_cast<__int128>(a.x) * b.y - static_cast<__int128>(b.x) * a.y;
            }
            const __int128 input_twice = prefix[n];
            if (input_twice < 0) {
                return false;
            }

            std::vector<TwoAnchorCut> cuts;
            for (size_t i = 0; i < n; ++i) {
                const size_t j = (i + 1U) % n;
                if (point_eq(path[i], path[j])) {
                    continue;
                }

                const auto from_it = occurrences.find(make_key(path[i]));
                const auto to_it = occurrences.find(make_key(path[j]));
                if (from_it == occurrences.end() ||
                    to_it == occurrences.end() ||
                    from_it->second.size() != 2U ||
                    to_it->second.size() != 2U) {
                    continue;
                }

                const auto& from_occ = from_it->second;
                const auto& to_occ = to_it->second;
                const size_t from_other = from_occ[0] == i ? from_occ[1] : from_occ[0];
                const size_t to_other = to_occ[0] == j ? to_occ[1] : to_occ[0];
                if (from_other == j || to_other == i) {
                    continue;
                }

                // The outer loop is B ... (the vertex before B's other visit),
                // closed back onto B; the hole loop is B's other visit ... A,
                // closed by the edge A -> B. So the outer's edges are j ..
                // to_other - 1 and the hole's are to_other .. i.
                TwoAnchorCut cut;
                cut.edge = i;
                cut.to_other = to_other;
                cut.outer_points = (to_other + n - j) % n;
                cut.hole_points = (i + n - to_other) % n + 1U;
                if (cut.hole_points < 3U || cut.outer_points < 3U) {
                    continue;
                }
                const __int128 outer_twice = span_twice_area(prefix, j, to_other, n);
                const __int128 hole_twice = span_twice_area(prefix, to_other, j, n);
                // A COUNTER-CLOCKWISE "HOLE" LOOP IS MATERIAL: an island
                // inside a hole of the outer, touching it at the anchors
                // (`a ^ b` of a box and a frame slotted across it). Taken as
                // a hole and reversed, the island was cut out of the outer.
                if (outer_twice <= 0 || hole_twice >= 0) {
                    continue;
                }
                const __int128 off = outer_twice + hole_twice - input_twice;
                if (off > 1 || off < -1) {
                    continue;
                }
                cut.outer_twice_abs = outer_twice;  // positive: checked above
                cuts.push_back(cut);
            }
            std::sort(cuts.begin(), cuts.end(), [](const TwoAnchorCut& a, const TwoAnchorCut& b) {
                if (a.outer_points != b.outer_points) return a.outer_points > b.outer_points;
                if (a.outer_twice_abs != b.outer_twice_abs) return a.outer_twice_abs > b.outer_twice_abs;
                if (a.hole_points != b.hole_points) return a.hole_points > b.hole_points;
                return a.edge < b.edge;
            });

            for (const TwoAnchorCut& cut : cuts) {
                const size_t j = (cut.edge + 1U) % n;
                Clipper2Lib::Path64 hole = collect_cyclic_span(path, cut.to_other, cut.edge, n);
                Clipper2Lib::Path64 outer = collect_cyclic_span(path, j, cut.to_other, n);
                bool hole_is_contained = true;
                for (const auto& pt : hole) {
                    if (Clipper2Lib::PointInPolygon(pt, outer) ==
                        Clipper2Lib::PointInPolygonResult::IsOutside) {
                        hole_is_contained = false;
                        break;
                    }
                }
                if (!hole_is_contained) {
                    continue;
                }
                // the loops keep the path's own direction: the outer
                // counter-clockwise and the hole clockwise (checked above)
                out.push_back(std::move(outer));
                out.push_back(std::move(hole));
                return true;
            }
            return false;
        }

        // SPLITS A PATH WHOSE REPEATED VERTICES ARE JOINED INTO HOLE LOOPS by
        // its own edges into its outer loop and those holes, appended to `out`
        // (outer counter-clockwise, holes clockwise); false, with `out`
        // untouched, when the path is not of that form.
        //
        // Input: `path`, a positive path (a closing repeat of the first vertex
        // is allowed). The form: every vertex the path visits twice or more
        // (at least three of them) leaves by exactly one edge that ends at
        // another such vertex and is entered by exactly one; those edges then
        // form loops, each a hole, and the path's other edges form one closed
        // outer loop. Four bars kissing at their corners, stitched into one
        // path, are of this form: the bars' inner edges are the hole.
        //
        // EVERY HOLE LOOP MUST RUN CLOCKWISE. A loop of those edges that runs
        // counter-clockwise has material on its inside: an island in a hole
        // of the outer, touching it at each of its corners. That is `a ^ b`
        // of a box and a frame around it slotted across it -- the box's part
        // in the slot is such an island. Reversed into a hole, it was cut out
        // of the outer: the XOR's area fell short by twice the island and a
        // "hole" crossed the outer's slot. Such a path is refused here. In a
        // boolean's merged view (join_at_points) the boundary walk after the
        // stitch then answers it; for the other callers of the stitch (the
        // flat booleans' topology, the flat merge, the healer) a refused path
        // stays one ring touching itself at those corners -- the right area.
        //
        // Work O(n) with hash maps of the vertices; memory O(n).
        bool split_self_touch_hole_path(const Clipper2Lib::Path64& path, Clipper2Lib::Paths64& out) {
            const size_t n = simple_vertex_count(path);
            if (n < 6U) {
                return false;
            }

            if (Clipper2Lib::Area(path) < 0.0) {
                return false;
            }
            std::unordered_map<PointKey, uint32_t, PointKeyHash> counts;
            counts.reserve(n * 2U);
            for (size_t i = 0; i < n; ++i) {
                ++counts[make_key(path[i])];
            }

            std::unordered_map<PointKey, size_t, PointKeyHash> dup_ids;
            std::vector<Clipper2Lib::Point64> dup_points;
            dup_ids.reserve(counts.size());
            dup_points.reserve(counts.size());
            for (size_t i = 0; i < n; ++i) {
                const PointKey key = make_key(path[i]);
                const auto count_it = counts.find(key);
                if (count_it == counts.end() || count_it->second < 2U) {
                    continue;
                }
                if (dup_ids.find(key) == dup_ids.end()) {
                    const size_t id = dup_points.size();
                    dup_ids.emplace(key, id);
                    dup_points.push_back(path[i]);
                }
            }
            if (dup_points.size() < 3U) {
                return false;
            }

            std::vector<std::vector<DirectedDupEdge>> outgoing(dup_points.size());
            std::vector<uint32_t> indegree(dup_points.size(), 0U);
            std::vector<uint8_t> hole_edge(n, 0U);
            size_t dup_edge_count = 0;

            for (size_t i = 0; i < n; ++i) {
                const size_t j = (i + 1U) % n;
                if (point_eq(path[i], path[j])) {
                    continue;
                }
                const auto from_it = dup_ids.find(make_key(path[i]));
                const auto to_it = dup_ids.find(make_key(path[j]));
                if (from_it == dup_ids.end() || to_it == dup_ids.end()) {
                    continue;
                }

                outgoing[from_it->second].push_back(DirectedDupEdge{to_it->second, i});
                ++indegree[to_it->second];
                ++dup_edge_count;
            }

            if (dup_edge_count < dup_points.size()) {
                return false;
            }
            for (size_t i = 0; i < dup_points.size(); ++i) {
                if (outgoing[i].size() != 1U || indegree[i] != 1U) {
                    return false;
                }
            }

            Clipper2Lib::Paths64 holes;
            holes.reserve(1);
            std::vector<uint8_t> visited(dup_points.size(), 0U);
            for (size_t start = 0; start < dup_points.size(); ++start) {
                if (visited[start]) {
                    continue;
                }

                Clipper2Lib::Path64 hole;
                size_t current = start;
                for (size_t guard = 0; guard <= dup_points.size(); ++guard) {
                    if (visited[current]) {
                        return false;
                    }
                    visited[current] = 1U;
                    hole.push_back(dup_points[current]);

                    const auto& edge = outgoing[current][0];
                    hole_edge[edge.edge_idx] = 1U;
                    current = edge.to;
                    if (current == start) {
                        break;
                    }
                    if (guard == dup_points.size()) {
                        return false;
                    }
                }

                // a hole runs clockwise; a counter-clockwise loop is an island
                if (hole.size() < 3U || Clipper2Lib::Area(hole) >= 0.0) {
                    return false;
                }
                holes.push_back(std::move(hole));
            }

            size_t start_edge = n;
            for (size_t i = 0; i < n; ++i) {
                const size_t j = (i + 1U) % n;
                if (!hole_edge[i] && !point_eq(path[i], path[j])) {
                    start_edge = i;
                    break;
                }
            }
            if (start_edge == n) {
                return false;
            }

            Clipper2Lib::Path64 outer;
            outer.reserve(n);
            for (size_t step = 0; step < n; ++step) {
                const size_t i = (start_edge + step) % n;
                const size_t j = (i + 1U) % n;
                if (hole_edge[i] || point_eq(path[i], path[j])) {
                    continue;
                }
                if (outer.empty()) {
                    outer.push_back(path[i]);
                } else if (!point_eq(outer.back(), path[i])) {
                    return false;
                }
                outer.push_back(path[j]);
            }
            if (outer.size() < 4U || !point_eq(outer.front(), outer.back())) {
                return false;
            }
            outer.pop_back();
            if (outer.size() < 3U || Clipper2Lib::Area(outer) == 0.0) {
                return false;
            }

            Clipper2Lib::Path64 normalized_input(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(n));
            double combined_area = Clipper2Lib::Area(outer);
            for (const auto& hole : holes) {
                combined_area += Clipper2Lib::Area(hole);
            }
            if (std::abs(combined_area - Clipper2Lib::Area(normalized_input)) > 0.5) {
                return false;
            }

            // every hole runs clockwise (checked above) and the areas add up
            // to the positive path's, so the outer runs counter-clockwise:
            // each loop keeps the path's own direction
            out.push_back(std::move(outer));
            for (auto& hole : holes) {
                out.push_back(std::move(hole));
            }
            return true;
        }

namespace {

        struct EndpointBuildRef {
            size_t link_idx = 0;
            bool first = false;
        };

        TouchEndpoint& link_endpoint(TouchLink& link, bool first) {
            return first ? link.first : link.second;
        }

        const Clipper2Lib::Point64& link_point(const std::vector<TouchLink>& links,
                                              const EndpointBuildRef& ref) {
            return links[ref.link_idx].point;
        }

}  // namespace

        void prepare_touch_vertices(Clipper2Lib::Paths64& paths,
                                    std::vector<TouchLink>& links) {
            std::vector<std::vector<EndpointBuildRef>> refs_by_path(paths.size());
            for (size_t link_idx = 0; link_idx < links.size(); ++link_idx) {
                refs_by_path[links[link_idx].first.path_idx].push_back({link_idx, true});
                refs_by_path[links[link_idx].second.path_idx].push_back({link_idx, false});
            }

            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                auto& refs = refs_by_path[path_idx];
                if (refs.empty()) continue;
                std::sort(refs.begin(), refs.end(), [&](const EndpointBuildRef& first,
                                                        const EndpointBuildRef& second) {
                    const auto& first_endpoint = link_endpoint(links[first.link_idx], first.first);
                    const auto& second_endpoint = link_endpoint(links[second.link_idx], second.first);
                    if (first_endpoint.source_idx != second_endpoint.source_idx) {
                        return first_endpoint.source_idx < second_endpoint.source_idx;
                    }
                    if (first_endpoint.needs_insert != second_endpoint.needs_insert) {
                        return !first_endpoint.needs_insert;
                    }
                    return first.link_idx < second.link_idx;
                });

                bool has_insertions = false;
                for (const auto& ref : refs) {
                    has_insertions = has_insertions ||
                        link_endpoint(links[ref.link_idx], ref.first).needs_insert;
                }
                if (!has_insertions) {
                    for (const auto& ref : refs) {
                        auto& endpoint = link_endpoint(links[ref.link_idx], ref.first);
                        endpoint.stitched_idx = endpoint.source_idx;
                    }
                    continue;
                }

                auto& path = paths[path_idx];
                Clipper2Lib::Path64 rebuilt;
                rebuilt.reserve(path.size() + refs.size());
                size_t ref_cursor = 0;
                for (size_t source_idx = 0; source_idx < path.size(); ++source_idx) {
                    const size_t vertex_out_idx = rebuilt.size();
                    rebuilt.push_back(path[source_idx]);

                    while (ref_cursor < refs.size()) {
                        auto& endpoint = link_endpoint(
                            links[refs[ref_cursor].link_idx], refs[ref_cursor].first);
                        if (endpoint.source_idx != source_idx || endpoint.needs_insert) break;
                        endpoint.stitched_idx = vertex_out_idx;
                        ++ref_cursor;
                    }

                    const size_t insert_begin = ref_cursor;
                    while (ref_cursor < refs.size()) {
                        const auto& endpoint = link_endpoint(
                            links[refs[ref_cursor].link_idx], refs[ref_cursor].first);
                        if (endpoint.source_idx != source_idx || !endpoint.needs_insert) break;
                        ++ref_cursor;
                    }
                    const size_t insert_end = ref_cursor;
                    if (insert_begin == insert_end) continue;

                    const auto& edge_start = path[source_idx];
                    const auto& edge_end = path[(source_idx + 1U) % path.size()];
                    const bool use_x = edge_start.x != edge_end.x;
                    const bool ascending = use_x
                        ? edge_start.x < edge_end.x
                        : edge_start.y < edge_end.y;
                    std::sort(refs.begin() + static_cast<std::ptrdiff_t>(insert_begin),
                              refs.begin() + static_cast<std::ptrdiff_t>(insert_end),
                              [&](const EndpointBuildRef& first,
                                  const EndpointBuildRef& second) {
                        const auto& first_point = link_point(links, first);
                        const auto& second_point = link_point(links, second);
                        const int64_t first_value = use_x ? first_point.x : first_point.y;
                        const int64_t second_value = use_x ? second_point.x : second_point.y;
                        return ascending ? first_value < second_value
                                         : first_value > second_value;
                    });

                    size_t insert_cursor = insert_begin;
                    while (insert_cursor < insert_end) {
                        const auto point = link_point(links, refs[insert_cursor]);
                        const size_t inserted_idx = rebuilt.size();
                        rebuilt.push_back(point);
                        size_t same_end = insert_cursor + 1U;
                        while (same_end < insert_end &&
                               point_eq(link_point(links, refs[same_end]), point)) {
                            ++same_end;
                        }
                        for (size_t i = insert_cursor; i < same_end; ++i) {
                            link_endpoint(links[refs[i].link_idx], refs[i].first).stitched_idx =
                                inserted_idx;
                        }
                        insert_cursor = same_end;
                    }
                }
                path = std::move(rebuilt);
            }
        }

}  // namespace polygon_merger_detail

}  // namespace davinci::geometry
