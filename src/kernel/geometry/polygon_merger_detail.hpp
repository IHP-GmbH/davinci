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

// What the parts of polygon_merger.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: polygon_merger.cpp, polygon_merger_holes.cpp, polygon_merger_stitch.cpp,
// polygon_merger_union.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "geometry/polygon_merger.hpp"
#include "common/grid_math.hpp"
#include "geometry/staircase45_canonicalizer.hpp"
#include "geometry/clipper_topology.hpp"
#include "geometry/exact_predicates.hpp"
#include "geometry/topology.hpp"
#include "geometry/precise_clipper_union.hpp"
#include "geometry/boolean_engine.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/vertex_index.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <atomic>
#include <iomanip>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <numeric>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <omp.h>

namespace davinci::geometry {

namespace polygon_merger_detail {}
using namespace polygon_merger_detail;

namespace polygon_merger_detail {
        struct FlaggedPaths64 {
            Clipper2Lib::Paths64 paths;
            std::vector<uint8_t> precise_union_flags;
        };

        inline bool any_precise_union_flag(const std::vector<uint8_t>* flags) {
            if (flags == nullptr) {
                return false;
            }
            return std::any_of(flags->begin(), flags->end(), [](uint8_t value) { return value != 0U; });
        }

        bool paths_may_have_repeated_point(const Clipper2Lib::Paths64& paths,
                                           size_t& vertex_count);

        bool path_bounds_may_overlap(const Clipper2Lib::Paths64& paths);

        FlaggedPaths64 union_group_paths(Clipper2Lib::Paths64& paths,
                                         const std::vector<uint8_t>* precise_union_flags);

        inline FlaggedPaths64 union_and_stitch_paths(Clipper2Lib::Paths64& paths,
                                              const std::vector<uint8_t>* precise_union_flags) {
            FlaggedPaths64 merged = union_group_paths(paths, precise_union_flags);
            merged.paths = PolygonMerger::stitch_point_touching_paths(std::move(merged.paths));
            merged.precise_union_flags.assign(
                merged.paths.size(),
                any_precise_union_flag(precise_union_flags) ? 1U : 0U
            );
            return merged;
        }

        FlaggedPaths64 hierarchical_union_with_flags(Clipper2Lib::Paths64& paths,
                                                     const std::vector<uint8_t>* precise_union_flags,
                                                     size_t chunk_size);

        // Mirrors the hierarchical_union default in polygon_merger.hpp.
        constexpr size_t kSpatialUnionChunk = 500U;

        bool path_has_repeated_vertex(const Clipper2Lib::Path64& path);

        bool path_has_collinear_self_overlap(const Clipper2Lib::Path64& path);

        inline bool path_encodes_keyhole(const Clipper2Lib::Path64& path) {
            return path_has_repeated_vertex(path) ||
                   path_has_collinear_self_overlap(path);
        }

        struct SpatialBin {
            int64_t min_x, min_y, max_x, max_y;
            Clipper2Lib::Paths64 paths;

            void add_path(Clipper2Lib::Path64& p) {
                auto r = Clipper2Lib::GetBounds(p);
                if (paths.empty()) {
                    min_x = r.left; min_y = r.top; max_x = r.right; max_y = r.bottom;
                } else {
                    min_x = std::min(min_x, r.left);
                    min_y = std::min(min_y, r.top);
                    max_x = std::max(max_x, r.right);
                    max_y = std::max(max_y, r.bottom);
                }
                paths.push_back(std::move(p));
            }

            bool overlaps(const SpatialBin& other) const {
                return !(max_x < other.min_x || min_x > other.max_x || 
                         max_y < other.min_y || min_y > other.max_y);
            }
        };

        struct UnionFind {
            std::vector<size_t> parent;
            void init(size_t n) {
                parent.resize(n);
                std::iota(parent.begin(), parent.end(), 0);
            }
            size_t find(size_t i) {
                if (parent[i] == i) return i;
                return parent[i] = find(parent[i]);
            }
            void unite(size_t i, size_t j) {
                size_t root_i = find(i);
                size_t root_j = find(j);
                if (root_i != root_j) parent[root_i] = root_j;
            }
        };

        inline size_t simple_vertex_count(const Clipper2Lib::Path64& path) noexcept {
            if (path.size() > 1 && point_eq(path.front(), path.back())) {
                return path.size() - 1;
            }
            return path.size();
        }

        inline bool rect_is_empty(const Clipper2Lib::Rect64& rect) noexcept {
            return rect.left > rect.right || rect.top > rect.bottom;
        }

        struct LayerBody {
            int32_t owner_idx = -1;
            std::vector<int32_t> path_indices;
            Clipper2Lib::Rect64 bounds;
            bool bounds_valid = false;
        };

        std::vector<LayerBody> collect_layer_bodies(const LayerPolygons& layer);

        // Cell occupancy is stored as a CSR pair - one 4-byte offset per cell
        // and one 4-byte entry per (item, cell) incidence - rather than a
        // std::vector per cell. The grid is sized to the mean item extent, so
        // the cell count tracks the bounding box rather than the item count:
        // small shapes scattered over a chip-sized span (filler and contact
        // layers, or any tile that also holds one plane-sized ring) leave
        // nearly every cell empty, and an empty std::vector still costs 24
        // resident bytes plus its share of the resize. The reader builds one
        // of these per tile per thread, so that table, not the geometry, was
        // its peak RSS.
        struct SpatialGrid {
            int64_t grid_min_x, grid_min_y;
            int64_t cell_size;
            int cols, rows;
            // CSR: cell c owns entries[offsets[c] .. offsets[c + 1]).
            std::vector<uint32_t> offsets;
            std::vector<uint32_t> entries;

            // A grid over [min_x, max_x] x [min_y, max_y] (min <= max, any
            // int64) with cells of edge c_size: doubled once when that is
            // more than kTargetCells, and then again until the table holds
            // at most kMaxCells -- which only spans at the coordinate
            // extremes need. Spans are unsigned and the product is checked
            // before it is formed (common/grid_math.hpp), so cols and rows
            // are always >= 1 and cols * rows <= kMaxCells.
            void init(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y, int64_t c_size) {
                constexpr uint64_t kTargetCells = 1000000;
                constexpr uint64_t kMaxCells = 4000000;
                grid_min_x = min_x;
                grid_min_y = min_y;

                const uint64_t width = davinci::common::coordinate_offset(max_x, min_x);
                const uint64_t height = davinci::common::coordinate_offset(max_y, min_y);
                uint64_t edge = std::clamp<uint64_t>(
                    static_cast<uint64_t>(std::max<int64_t>(1, c_size)), 1,
                    davinci::common::kMaxGridCellEdge);
                uint64_t cells_x = 0;
                uint64_t cells_y = 0;
                if (!davinci::common::grid_dimensions(width, height, edge, kTargetCells, cells_x, cells_y) &&
                    edge < davinci::common::kMaxGridCellEdge) {
                    edge *= 2;
                }
                edge = davinci::common::fit_grid_cell_edge(width, height, edge, kMaxCells, cells_x, cells_y);

                cell_size = static_cast<int64_t>(edge);
                cols = static_cast<int>(cells_x);
                rows = static_cast<int>(cells_y);
                offsets.assign(static_cast<size_t>(cells_x * cells_y) + 1U, 0U);
                entries.clear();
            }

            size_t cell_count() const { return offsets.empty() ? 0U : offsets.size() - 1U; }
            uint32_t cell_begin(size_t cell) const { return offsets[cell]; }
            uint32_t cell_end(size_t cell) const { return offsets[cell + 1U]; }
            size_t entry(uint32_t slot) const { return static_cast<size_t>(entries[slot]); }

            // Two passes over the items: count the cells each one touches, then
            // write it into them. `emit_items` is called once per pass with a
            // sink taking (index, bbox), and must visit the same items in the
            // same order both times. Items land inside a cell in ascending
            // index order, exactly as one push_back per cell would leave them.
            template <typename EmitItems>
            void build(EmitItems&& emit_items) {
                emit_items([this](size_t, int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                    for_each_cell_in_range(min_x, min_y, max_x, max_y, [this](size_t cell) {
                        ++offsets[cell + 1U];
                    });
                });

                uint64_t running = 0;
                for (size_t cell = 1; cell < offsets.size(); ++cell) {
                    running += offsets[cell];
                    if (running > std::numeric_limits<uint32_t>::max()) {
                        // Unreachable while the entries themselves fit in RAM
                        // (that many incidences is already 17 GB), but a
                        // wrapped offset would silently mis-cluster.
                        throw std::runtime_error(
                            "spatial union grid exceeded 2^32 cell incidences");
                    }
                    offsets[cell] = static_cast<uint32_t>(running);
                }
                entries.resize(offsets.back());

                emit_items([&](size_t index, int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                    if (index > std::numeric_limits<uint32_t>::max()) {
                        throw std::runtime_error(
                            "spatial union grid exceeded 2^32 indexed items");
                    }
                    for_each_cell_in_range(min_x, min_y, max_x, max_y, [&](size_t cell) {
                        // Reuse each cell's start offset as its write cursor.
                        // After the fill it points at that cell's end.
                        entries[offsets[cell]++] = static_cast<uint32_t>(index);
                    });
                });

                // Convert the end cursors back to CSR boundaries. Iterating
                // backward keeps the source boundary intact until it is copied.
                for (size_t cell = cell_count(); cell > 0U; --cell) {
                    offsets[cell] = offsets[cell - 1U];
                }
                offsets[0] = 0U;
            }

            template <typename Fn>
            void for_each_candidate(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y,
                                    Fn&& visit) const {
                for_each_cell_in_range(min_x, min_y, max_x, max_y, [&](size_t cell) {
                    for (uint32_t slot = offsets[cell]; slot < offsets[cell + 1U]; ++slot) {
                        visit(static_cast<size_t>(entries[slot]));
                    }
                });
            }

        private:
            // Calls fn(cell) for every cell the bbox covers, clamped to the
            // grid; any int64 bbox is accepted (clamped before subtracting).
            template <typename Fn>
            void for_each_cell_in_range(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y,
                                        Fn&& fn) const {
                using davinci::common::clamped_cell_index;
                const uint64_t edge = static_cast<uint64_t>(cell_size);
                const uint64_t ncols = static_cast<uint64_t>(cols);
                const uint64_t nrows = static_cast<uint64_t>(rows);
                const int c1 = static_cast<int>(clamped_cell_index(min_x, grid_min_x, edge, ncols));
                const int c2 = static_cast<int>(clamped_cell_index(max_x, grid_min_x, edge, ncols));
                const int r1 = static_cast<int>(clamped_cell_index(min_y, grid_min_y, edge, nrows));
                const int r2 = static_cast<int>(clamped_cell_index(max_y, grid_min_y, edge, nrows));

                for (int r = r1; r <= r2; ++r) {
                    const size_t row_base = static_cast<size_t>(r) * static_cast<size_t>(cols);
                    for (int c = c1; c <= c2; ++c) {
                        fn(row_base + static_cast<size_t>(c));
                    }
                }
            }
        };

        // Largest-|area| path of a body is its outer boundary; the rest are holes.
        inline int32_t body_outer_path(const LayerPolygons& layer, const LayerBody& body) {
            int32_t outer = -1;
            double best = -1.0;
            for (const int32_t idx : body.path_indices) {
                if (idx < 0 || static_cast<size_t>(idx) >= layer.paths.size()) {
                    continue;
                }
                const double area = std::abs(Clipper2Lib::Area(layer.paths[static_cast<size_t>(idx)]));
                if (area > best) {
                    best = area;
                    outer = idx;
                }
            }
            return outer;
        }

        bool point_in_output_body(const Clipper2Lib::Point64& point,
                                  const LayerPolygons& layer,
                                  const LayerBody& body,
                                  int32_t outer_path);

        struct PointKey {
            int64_t x = 0;
            int64_t y = 0;

            bool operator==(const PointKey& other) const {
                return x == other.x && y == other.y;
            }
        };

        struct PointKeyHash {
            size_t operator()(const PointKey& key) const {
                const uint64_t x = static_cast<uint64_t>(key.x);
                const uint64_t y = static_cast<uint64_t>(key.y);
                return static_cast<size_t>(x ^ (y + 0x9e3779b97f4a7c15ULL + (x << 6U) + (x >> 2U)));
            }
        };

        template <typename Index>
        struct AxisEdgeRef {
            int64_t fixed_coord = 0;
            int64_t min_coord = 0;
            int64_t max_coord = 0;
            Index path_idx = 0;
            Index start_idx = 0;
        };

        struct DirectedDupEdge {
            size_t to = 0;
            size_t edge_idx = 0;
        };

        template <typename Index>
        struct VertexRef {
            using index_type = Index;
            PointKey point;
            Index path_idx = 0;
            Index vertex_idx = 0;
        };

        enum class VertexOrder : uint8_t {
            Unsorted,
            XY,
            YX,
        };

        struct TouchEndpoint {
            size_t path_idx = 0;
            size_t source_idx = 0;
            size_t stitched_idx = 0;
            bool needs_insert = false;
        };

        struct TouchLink {
            Clipper2Lib::Point64 point;
            TouchEndpoint first;
            TouchEndpoint second;
        };

        inline PointKey make_key(const Clipper2Lib::Point64& p) {
            return {p.x, p.y};
        }

        inline double abs_area(const Clipper2Lib::Path64& path) {
            return std::abs(Clipper2Lib::Area(path));
        }

        inline Clipper2Lib::Path64 collect_cyclic_span(
            const Clipper2Lib::Path64& path,
            size_t start,
            size_t end,
            size_t n
        ) {
            Clipper2Lib::Path64 out;
            out.reserve(n);
            size_t current = start;
            for (size_t guard = 0; guard < n; ++guard) {
                out.push_back(path[current]);
                if (current == end) {
                    break;
                }
                current = (current + 1U) % n;
            }
            if (out.size() > 1U && point_eq(out.front(), out.back())) {
                out.pop_back();
            }
            return out;
        }

        // One way to cut a two-anchor path into an outer loop and a hole loop
        // (see split_two_anchor_hole_path), described by numbers alone so that
        // every cut can be ranked before any loop is copied out.
        struct TwoAnchorCut {
            size_t edge = 0;            // i: the path edge i -> i + 1 the cut starts at
            size_t to_other = 0;        // the other visit of vertex i + 1
            size_t outer_points = 0;    // vertices of the outer loop
            size_t hole_points = 0;     // vertices of the hole loop
            __int128 outer_twice_abs = 0;  // |twice the outer loop's area|
        };

        // Twice the signed area of the edges `from`, ..., `to` - 1 of a closed
        // path of n vertices (cyclic: `to` may be below `from`), read from
        // `prefix`, where prefix[k] is the sum of cross(p_t, p_t+1) over the
        // edges t < k. O(1).
        inline __int128 span_twice_area(const std::vector<__int128>& prefix, size_t from, size_t to, size_t n) {
            if (from <= to) return prefix[to] - prefix[from];
            return prefix[n] - prefix[from] + prefix[to];
        }

        bool split_two_anchor_hole_path(const Clipper2Lib::Path64& path, Clipper2Lib::Paths64& out);

        bool split_self_touch_hole_path(const Clipper2Lib::Path64& path, Clipper2Lib::Paths64& out);

        inline bool path_may_encode_hole(const Clipper2Lib::Path64& path) {
            const size_t n = simple_vertex_count(path);
            if (n < 6U) {
                return false;
            }
            if (n >= 8U) {
                return path_encodes_keyhole(path);
            }
            for (size_t i = 0; i < n; ++i) {
                for (size_t j = i + 1U; j < n; ++j) {
                    const bool adjacent = j == i + 1U || (i == 0U && j + 1U == n);
                    if (!adjacent && point_eq(path[i], path[j])) {
                        return true;
                    }
                }
            }
            return false;
        }

        class TouchUnionFind {
        public:
            explicit TouchUnionFind(const Clipper2Lib::Paths64& paths)
                : parent_(paths.size()), size_(paths.size(), 1U),
                  needs_hole_normalization_(paths.size(), 0U),
                  component_count_(paths.size()) {
                std::iota(parent_.begin(), parent_.end(), 0U);
                for (size_t i = 0; i < paths.size(); ++i) {
                    needs_hole_normalization_[i] = path_may_encode_hole(paths[i]) ? 1U : 0U;
                }
            }

            size_t find(size_t value) {
                size_t root = value;
                while (parent_[root] != root) {
                    root = parent_[root];
                }
                while (parent_[value] != value) {
                    const size_t next = parent_[value];
                    parent_[value] = root;
                    value = next;
                }
                return root;
            }

            bool unite(size_t first, size_t second) {
                first = find(first);
                second = find(second);
                if (first == second) {
                    return false;
                }
                if (size_[first] < size_[second]) {
                    std::swap(first, second);
                }
                parent_[second] = first;
                size_[first] += size_[second];
                needs_hole_normalization_[first] = static_cast<uint8_t>(
                    needs_hole_normalization_[first] || needs_hole_normalization_[second]
                );
                --component_count_;
                return true;
            }

            void mark_hole_normalization(size_t value) {
                needs_hole_normalization_[find(value)] = 1U;
            }

            bool needs_hole_normalization(size_t value) {
                return needs_hole_normalization_[find(value)] != 0U;
            }

            size_t component_size(size_t value) {
                return size_[find(value)];
            }

            size_t component_count() const {
                return component_count_;
            }

        private:
            std::vector<size_t> parent_;
            std::vector<size_t> size_;
            std::vector<uint8_t> needs_hole_normalization_;
            size_t component_count_ = 0;
        };

        template <typename Index>
        void collect_vertex_refs(const Clipper2Lib::Paths64& paths,
                                 std::vector<VertexRef<Index>>& vertices) {
            size_t vertex_count = 0;
            for (const auto& path : paths) {
                vertex_count += path.size();
            }
            vertices.clear();
            vertices.reserve(vertex_count);
            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                const auto& path = paths[path_idx];
                for (size_t vertex_idx = 0; vertex_idx < path.size(); ++vertex_idx) {
                    vertices.push_back(VertexRef<Index>{
                        make_key(path[vertex_idx]),
                        static_cast<Index>(path_idx),
                        static_cast<Index>(vertex_idx),
                    });
                }
            }
        }

        template <typename Index>
        bool vertex_ref_xy_less(const VertexRef<Index>& first,
                                const VertexRef<Index>& second) {
            if (first.point.x != second.point.x) return first.point.x < second.point.x;
            if (first.point.y != second.point.y) return first.point.y < second.point.y;
            if (first.path_idx != second.path_idx) return first.path_idx < second.path_idx;
            return first.vertex_idx < second.vertex_idx;
        }

        template <typename Index>
        bool vertex_ref_yx_less(const VertexRef<Index>& first,
                                const VertexRef<Index>& second) {
            if (first.point.y != second.point.y) return first.point.y < second.point.y;
            if (first.point.x != second.point.x) return first.point.x < second.point.x;
            if (first.path_idx != second.path_idx) return first.path_idx < second.path_idx;
            return first.vertex_idx < second.vertex_idx;
        }

        template <typename Index>
        size_t collect_shared_vertex_links(std::vector<VertexRef<Index>>& vertices,
                                           VertexOrder& vertex_order,
                                           TouchUnionFind& components,
                                           std::vector<TouchLink>& links) {
            if (vertex_order != VertexOrder::XY) {
                std::sort(
                    vertices.begin(), vertices.end(), vertex_ref_xy_less<Index>);
                vertex_order = VertexOrder::XY;
            }
            const size_t before = links.size();

            size_t group_begin = 0;
            while (group_begin < vertices.size()) {
                size_t group_end = group_begin + 1U;
                while (group_end < vertices.size() &&
                       vertices[group_end].point == vertices[group_begin].point) {
                    ++group_end;
                }

                const VertexRef<Index>* representative = nullptr;
                Index previous_path = std::numeric_limits<Index>::max();
                for (size_t i = group_begin; i < group_end; ++i) {
                    const auto& current = vertices[i];
                    if (current.path_idx == previous_path) {
                        continue;
                    }
                    previous_path = current.path_idx;
                    if (representative == nullptr) {
                        representative = &current;
                        continue;
                    }

                    if (components.unite(representative->path_idx, current.path_idx)) {
                        links.push_back(TouchLink{
                            Clipper2Lib::Point64(current.point.x, current.point.y),
                            TouchEndpoint{representative->path_idx,
                                          representative->vertex_idx, 0U, false},
                            TouchEndpoint{current.path_idx, current.vertex_idx, 0U, false},
                        });
                    } else {
                        // A second shared point inside an already connected component can
                        // describe a keyholed outer/hole cycle. Preserve the legacy split.
                        components.mark_hole_normalization(current.path_idx);
                    }
                }
                group_begin = group_end;
            }
            return links.size() - before;
        }

        template <typename Index>
        size_t collect_axis_vertex_edge_links(const Clipper2Lib::Paths64& paths,
                                              std::vector<VertexRef<Index>>& vertices,
                                              VertexOrder& vertex_order,
                                              bool vertical,
                                              TouchUnionFind& components,
                                              std::vector<TouchLink>& links) {
            std::vector<AxisEdgeRef<Index>> edges;
            size_t edge_capacity = 0;
            for (const auto& path : paths) edge_capacity += path.size();
            edges.reserve(edge_capacity / 2U + 1U);

            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                const auto& path = paths[path_idx];
                const size_t n = path.size();
                if (n < 2U) continue;
                for (size_t i = 0; i < n; ++i) {
                    const auto& first = path[i];
                    const auto& second = path[(i + 1U) % n];
                    if (point_eq(first, second)) continue;
                    if (vertical && first.x == second.x) {
                        edges.push_back(AxisEdgeRef<Index>{
                            first.x, std::min(first.y, second.y),
                            std::max(first.y, second.y),
                            static_cast<Index>(path_idx), static_cast<Index>(i),
                        });
                    } else if (!vertical && first.y == second.y) {
                        edges.push_back(AxisEdgeRef<Index>{
                            first.y, std::min(first.x, second.x),
                            std::max(first.x, second.x),
                            static_cast<Index>(path_idx), static_cast<Index>(i),
                        });
                    }
                }
            }
            if (edges.empty()) {
                return 0U;
            }

            std::sort(edges.begin(), edges.end(), [](const AxisEdgeRef<Index>& first,
                                                     const AxisEdgeRef<Index>& second) {
                if (first.fixed_coord != second.fixed_coord) {
                    return first.fixed_coord < second.fixed_coord;
                }
                if (first.min_coord != second.min_coord) {
                    return first.min_coord < second.min_coord;
                }
                if (first.max_coord != second.max_coord) {
                    return first.max_coord < second.max_coord;
                }
                if (first.path_idx != second.path_idx) {
                    return first.path_idx < second.path_idx;
                }
                return first.start_idx < second.start_idx;
            });
            if (vertical && vertex_order != VertexOrder::XY) {
                std::sort(
                    vertices.begin(), vertices.end(), vertex_ref_xy_less<Index>);
                vertex_order = VertexOrder::XY;
            } else if (!vertical && vertex_order != VertexOrder::YX) {
                std::sort(
                    vertices.begin(), vertices.end(), vertex_ref_yx_less<Index>);
                vertex_order = VertexOrder::YX;
            }

            const size_t before = links.size();
            size_t vertex_begin = 0;
            size_t edge_begin = 0;
            std::vector<size_t> active_edges;

            while (vertex_begin < vertices.size() && edge_begin < edges.size()) {
                const int64_t vertex_fixed = vertical
                    ? vertices[vertex_begin].point.x
                    : vertices[vertex_begin].point.y;
                const int64_t edge_fixed = edges[edge_begin].fixed_coord;

                if (vertex_fixed < edge_fixed) {
                    do {
                        ++vertex_begin;
                    } while (vertex_begin < vertices.size() &&
                             (vertical ? vertices[vertex_begin].point.x
                                       : vertices[vertex_begin].point.y) == vertex_fixed);
                    continue;
                }
                if (edge_fixed < vertex_fixed) {
                    do {
                        ++edge_begin;
                    } while (edge_begin < edges.size() &&
                             edges[edge_begin].fixed_coord == edge_fixed);
                    continue;
                }

                size_t vertex_end = vertex_begin + 1U;
                while (vertex_end < vertices.size() &&
                       (vertical ? vertices[vertex_end].point.x
                                 : vertices[vertex_end].point.y) == vertex_fixed) {
                    ++vertex_end;
                }
                size_t edge_end = edge_begin + 1U;
                while (edge_end < edges.size() &&
                       edges[edge_end].fixed_coord == edge_fixed) {
                    ++edge_end;
                }

                active_edges.clear();
                active_edges.reserve(edge_end - edge_begin);
                size_t edge_cursor = edge_begin;
                size_t value_begin = vertex_begin;
                while (value_begin < vertex_end) {
                    const int64_t value = vertical
                        ? vertices[value_begin].point.y
                        : vertices[value_begin].point.x;
                    size_t value_end = value_begin + 1U;
                    while (value_end < vertex_end &&
                           (vertical ? vertices[value_end].point.y
                                     : vertices[value_end].point.x) == value) {
                        ++value_end;
                    }

                    while (edge_cursor < edge_end && edges[edge_cursor].min_coord < value) {
                        active_edges.push_back(edge_cursor++);
                    }
                    size_t kept = 0;
                    for (const size_t edge_idx : active_edges) {
                        if (edges[edge_idx].max_coord > value) {
                            active_edges[kept++] = edge_idx;
                        }
                    }
                    active_edges.resize(kept);

                    for (size_t vertex_idx = value_begin; vertex_idx < value_end; ++vertex_idx) {
                        const auto& vertex = vertices[vertex_idx];
                        for (const size_t active_idx : active_edges) {
                            const auto& edge = edges[active_idx];
                            if (edge.path_idx == vertex.path_idx) continue;
                            if (!components.unite(edge.path_idx, vertex.path_idx)) continue;
                            links.push_back(TouchLink{
                                Clipper2Lib::Point64(vertex.point.x, vertex.point.y),
                                TouchEndpoint{edge.path_idx, edge.start_idx, 0U, true},
                                TouchEndpoint{vertex.path_idx, vertex.vertex_idx, 0U, false},
                            });
                        }
                    }
                    value_begin = value_end;
                }

                vertex_begin = vertex_end;
                edge_begin = edge_end;
            }
            return links.size() - before;
        }

        // Vertex refs the sloped vertex-on-edge search tested against an edge
        // they lie inside, summed over every stitch of the process. A debug
        // figure only (printed with the stitch totals under DAVINCI_MEM_DEBUG):
        // it is the search's work past the index, so a test can tell a bounded
        // search from one that degrades.
        inline std::atomic<size_t> g_sloped_candidate_tests{0};

        // Length scales of sloped edges: scale k holds the edges whose
        // major-axis length is in (2^(k-1), 2^k]. The top scale, 2^61, covers
        // every length the merge accepts (|c| <= 2^62).
        constexpr int kSlopedGridLevels = 62;

        // The length scale of a sloped edge of major-axis length `length`
        // (>= 1): the smallest k with 2^k >= length. The sloped search links
        // a vertex's candidate edges short scales first (see
        // collect_sloped_vertex_edge_links).
        inline int sloped_grid_level(int64_t length) {
            int level = 0;
            while (level + 1 < kSlopedGridLevels && (int64_t{1} << level) < length) {
                ++level;
            }
            return level;
        }

        // Links every vertex lying strictly inside a SLOPED edge of another
        // path -- the touch the axis-parallel searches above cannot see, e.g.
        // a box corner on a 45-degree side once the union has dropped that
        // side's collinear vertices. Each link joins the two paths' components
        // and asks for the vertex to be inserted into the edge, exactly as an
        // axis-parallel vertex-on-edge link does.
        //
        // ONE INDEX OF THE VERTICES, ASKED BY EACH SLOPED EDGE. The distinct
        // vertices are indexed once (geometry::VertexIndex, the index the
        // merge's split pass uses: about one vertex a grid cell, crowded cells
        // refined), and each sloped edge asks it for the vertices strictly
        // inside it -- exact, read from the few lattice points of a short edge
        // or the cells a longer one crosses. Every vertex ref at such a point
        // on another path is a candidate pair. Which pairs link (join two
        // components) depends on the order they are tried, so they are tried
        // in one fixed order: by the vertex ref's place in `vertices`, then by
        // the edge's length scale (sloped_grid_level, short edges first), its
        // path and its start vertex -- the order of a scan of `vertices` that
        // asks, per length scale, the edges of that scale through the vertex.
        // The pairs found are exactly the vertex-inside-a-sloped-edge pairs, so
        // the links and the stitched rings follow from the geometry and that
        // order alone. Replaces a grid of edge cells per length scale, searched
        // by every vertex at every scale (a binary search each), which took
        // most of the stitch's time on curve-heavy layouts.
        //
        // `vertices` must be sorted by point (XY or YX, as the shared and axis
        // searches leave it; sorted XY here if not), to find the refs at a
        // point. Work: the index's O(V) build, O(cells crossed or lattice
        // points) per sloped edge, a binary search of `vertices` per vertex
        // found inside an edge, and the sort of the candidate pairs (a
        // handful: touches). Memory: the index (about 16 B a distinct vertex)
        // and 24 B a candidate pair, transient.
        template <typename Index>
        size_t collect_sloped_vertex_edge_links(const Clipper2Lib::Paths64& paths,
                                                std::vector<VertexRef<Index>>& vertices,
                                                VertexOrder& vertex_order,
                                                TouchUnionFind& components,
                                                std::vector<TouchLink>& links) {
            const auto is_sloped = [](const Clipper2Lib::Point64& first, const Clipper2Lib::Point64& second) {
                return first.x != second.x && first.y != second.y;
            };
            bool any_sloped = false;
            for (const auto& path : paths) {
                const size_t n = path.size();
                for (size_t i = 0; n >= 2U && i < n && !any_sloped; ++i) {
                    any_sloped = is_sloped(path[i], path[(i + 1U) % n]);
                }
                if (any_sloped) break;
            }
            if (!any_sloped) {
                return 0U;
            }
            if (vertex_order == VertexOrder::Unsorted) {
                std::sort(vertices.begin(), vertices.end(), vertex_ref_xy_less<Index>);
                vertex_order = VertexOrder::XY;
            }
            const bool by_x = vertex_order == VertexOrder::XY;
            // The refs at point `p`: the run of `vertices` holding it.
            const auto refs_at = [&](const Clipper2Lib::Point64& p) {
                const PointKey key = make_key(p);
                const auto first = std::lower_bound(
                    vertices.begin(), vertices.end(), key,
                    [by_x](const VertexRef<Index>& ref, const PointKey& q) {
                        if (by_x) return ref.point.x != q.x ? ref.point.x < q.x : ref.point.y < q.y;
                        return ref.point.y != q.y ? ref.point.y < q.y : ref.point.x < q.x;
                    });
                auto last = first;
                while (last != vertices.end() && last->point == key) ++last;
                return std::make_pair(first, last);
            };
            // One vertex ref lying strictly inside a sloped edge of another path.
            struct Candidate {
                size_t vertex_pos = 0;  // its place in `vertices`
                int scale = 0;          // the edge's sloped_grid_level
                Index path_idx = 0;     // the edge: its path and start vertex
                Index start_idx = 0;
            };
            std::vector<Candidate> candidates;
            std::vector<Clipper2Lib::Point64> shared;  // not needed here
            std::vector<Clipper2Lib::Point64> inside;
            geometry::with_vertex_index(paths, shared, [&](const auto& index) {
                for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                    const auto& path = paths[path_idx];
                    const size_t n = path.size();
                    if (n < 2U) continue;
                    for (size_t i = 0; i < n; ++i) {
                        const auto& first = path[i];
                        const auto& second = path[(i + 1U) % n];
                        if (!is_sloped(first, second)) continue;
                        inside.clear();
                        index.inside(first, second, inside);
                        if (inside.empty()) continue;
                        const int scale = sloped_grid_level(
                            std::max(std::llabs(second.x - first.x), std::llabs(second.y - first.y)));
                        for (const auto& p : inside) {
                            const auto [ref, end] = refs_at(p);
                            for (auto r = ref; r != end; ++r) {
                                if (static_cast<size_t>(r->path_idx) == path_idx) continue;
                                candidates.push_back(Candidate{static_cast<size_t>(r - vertices.begin()), scale,
                                                               static_cast<Index>(path_idx), static_cast<Index>(i)});
                            }
                        }
                    }
                }
            });
            std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
                return std::tie(a.vertex_pos, a.scale, a.path_idx, a.start_idx) <
                       std::tie(b.vertex_pos, b.scale, b.path_idx, b.start_idx);
            });
            const size_t before = links.size();
            for (const Candidate& c : candidates) {
                const auto& vertex = vertices[c.vertex_pos];
                if (!components.unite(c.path_idx, vertex.path_idx)) continue;
                links.push_back(TouchLink{
                    Clipper2Lib::Point64(vertex.point.x, vertex.point.y),
                    TouchEndpoint{c.path_idx, c.start_idx, 0U, true},
                    TouchEndpoint{vertex.path_idx, vertex.vertex_idx, 0U, false},
                });
            }
            g_sloped_candidate_tests.fetch_add(candidates.size(), std::memory_order_relaxed);
            return links.size() - before;
        }

        void prepare_touch_vertices(Clipper2Lib::Paths64& paths,
                                    std::vector<TouchLink>& links);

        struct ChildAttachment {
            size_t child_path_idx = 0;
            size_t parent_touch_idx = 0;
            size_t child_touch_idx = 0;
        };

        struct TraversalFrame {
            size_t path_idx = 0;
            size_t start_idx = 0;
            size_t step = 0;
            size_t first_child = 0;
            size_t children_done = 0;
            bool append_touch_on_resume = false;
        };

        inline TraversalFrame make_traversal_frame(
            size_t path_idx,
            size_t start_idx,
            const std::vector<std::vector<ChildAttachment>>& children
        ) {
            const auto& path_children = children[path_idx];
            const auto first = std::lower_bound(
                path_children.begin(), path_children.end(), start_idx,
                [](const ChildAttachment& child, size_t vertex_idx) {
                    return child.parent_touch_idx < vertex_idx;
                }
            );
            size_t first_child = static_cast<size_t>(first - path_children.begin());
            if (first_child == path_children.size()) first_child = 0U;
            return TraversalFrame{path_idx, start_idx, 0U, first_child, 0U, false};
        }

        // Aggregate cost of point-touch stitching across the whole read.
        struct StitchTotals {
            std::atomic<double> ms{0.0};
            std::atomic<size_t> calls{0};
            std::atomic<size_t> paths{0};
            std::atomic<size_t> hits_shared{0};
            std::atomic<size_t> hits_edge{0};
            std::atomic<size_t> misses{0};
            std::atomic<size_t> bucket_calls[5]{};
            std::atomic<long long> bucket_us[5]{};
            static int bucket_of(size_t n) {
                if (n <= 1U) return 0;
                if (n <= 8U) return 1;
                if (n <= 64U) return 2;
                if (n <= 1024U) return 3;
                return 4;
            }
            ~StitchTotals() {
                const char* raw = std::getenv("DAVINCI_MEM_DEBUG");
                if (!raw || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return;
                std::cout << "[MEM-DEBUG][stitch-total] calls=" << calls.load()
                          << " paths=" << paths.load()
                          << " total=" << std::fixed << std::setprecision(1)
                          << ms.load() << " ms" << std::endl;
                std::cout << "[MEM-DEBUG][stitch-hits] shared_vertex=" << hits_shared.load()
                          << " vertex_on_edge=" << hits_edge.load()
                          << " misses=" << misses.load() << std::endl;
                std::cout << "[MEM-DEBUG][stitch-sloped] candidate_tests="
                          << g_sloped_candidate_tests.load() << std::endl;
                static const char* names[5] = {"n<=1","n<=8","n<=64","n<=1024","n>1024"};
                for (int i = 0; i < 5; ++i) {
                    std::cout << "[MEM-DEBUG][stitch-hist] " << names[i]
                              << " calls=" << bucket_calls[i].load()
                              << " ms=" << (bucket_us[i].load() / 1000.0) << std::endl;
                }
            }
        };

}  // namespace polygon_merger_detail

}  // namespace davinci::geometry
