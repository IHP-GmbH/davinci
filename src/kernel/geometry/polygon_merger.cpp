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
    namespace {
        struct FlaggedPaths64 {
            Clipper2Lib::Paths64 paths;
            std::vector<uint8_t> precise_union_flags;
        };

        bool any_precise_union_flag(const std::vector<uint8_t>* flags) {
            if (flags == nullptr) {
                return false;
            }
            return std::any_of(flags->begin(), flags->end(), [](uint8_t value) { return value != 0U; });
        }

        uint64_t mix_stitch_point_hash(uint64_t value) noexcept {
            value ^= value >> 30U;
            value *= 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 27U;
            value *= 0x94d049bb133111ebULL;
            return value ^ (value >> 31U);
        }

        // A negative result is exact: equal points always set the same three
        // bits. Hash collisions only cause a harmless full stitch scan.
        bool paths_may_have_repeated_point(const Clipper2Lib::Paths64& paths,
                                           size_t& vertex_count) {
            constexpr size_t bit_count = 1U << 20U;
            constexpr size_t word_count = bit_count / 64U;
            constexpr size_t bit_mask = bit_count - 1U;
            constexpr size_t vertex_limit = 1U << 14U;
            static thread_local std::array<uint64_t, word_count> bits{};
            static thread_local std::vector<uint32_t> touched_words;

            vertex_count = 0U;
            for (const auto& path : paths) {
                vertex_count += path.size();
            }
            if (vertex_count > vertex_limit) {
                return true;
            }

            touched_words.clear();
            auto clear_touched_words = [&]() {
                for (const uint32_t word_idx : touched_words) {
                    bits[word_idx] = 0U;
                }
            };

            for (const auto& path : paths) {
                for (const auto& point : path) {
                    const uint64_t x = mix_stitch_point_hash(
                        static_cast<uint64_t>(point.x));
                    const uint64_t y = mix_stitch_point_hash(
                        static_cast<uint64_t>(point.y) + 0x9e3779b97f4a7c15ULL);
                    const uint64_t hash = mix_stitch_point_hash(
                        x ^ (y + 0x9e3779b97f4a7c15ULL + (x << 6U) + (x >> 2U)));
                    const size_t bit_indices[3] = {
                        static_cast<size_t>(hash) & bit_mask,
                        static_cast<size_t>(hash >> 21U) & bit_mask,
                        static_cast<size_t>(hash >> 42U) & bit_mask,
                    };

                    bool possibly_seen = true;
                    for (const size_t bit_idx : bit_indices) {
                        const size_t word_idx = bit_idx >> 6U;
                        const uint64_t bit = uint64_t{1} << (bit_idx & 63U);
                        possibly_seen = possibly_seen && ((bits[word_idx] & bit) != 0U);
                    }
                    if (possibly_seen) {
                        clear_touched_words();
                        return true;
                    }

                    for (const size_t bit_idx : bit_indices) {
                        const size_t word_idx = bit_idx >> 6U;
                        const uint64_t bit = uint64_t{1} << (bit_idx & 63U);
                        if (bits[word_idx] == 0U) {
                            touched_words.push_back(static_cast<uint32_t>(word_idx));
                        }
                        bits[word_idx] |= bit;
                    }
                }
            }

            clear_touched_words();
            return false;
        }

        struct StitchPathBounds {
            int64_t left = 0;
            int64_t top = 0;
            int64_t right = 0;
            int64_t bottom = 0;
        };

        // Returns false only after proving that every pair of path bounds is
        // disjoint. The work guard turns dense/worst-case sweeps into a
        // conservative full stitch scan instead of allowing quadratic work.
        bool path_bounds_may_overlap(const Clipper2Lib::Paths64& paths) {
            std::vector<StitchPathBounds> bounds;
            bounds.reserve(paths.size());
            for (const auto& path : paths) {
                if (path.empty()) continue;
                const auto rect = Clipper2Lib::GetBounds(path);
                bounds.push_back({rect.left, rect.top, rect.right, rect.bottom});
            }
            if (bounds.size() < 2U) {
                return false;
            }

            std::sort(bounds.begin(), bounds.end(), [](const StitchPathBounds& first,
                                                       const StitchPathBounds& second) {
                if (first.left != second.left) return first.left < second.left;
                if (first.right != second.right) return first.right < second.right;
                if (first.top != second.top) return first.top < second.top;
                return first.bottom < second.bottom;
            });

            std::vector<StitchPathBounds> active;
            active.reserve(std::min<size_t>(bounds.size(), 64U));
            const size_t check_limit = std::max<size_t>(1024U, bounds.size() * 16U);
            size_t checks = 0U;
            for (const auto& current : bounds) {
                size_t kept = 0U;
                for (const auto& candidate : active) {
                    if (++checks > check_limit) {
                        return true;
                    }
                    if (candidate.right < current.left) {
                        continue;
                    }
                    active[kept++] = candidate;
                    const bool y_disjoint =
                        candidate.bottom < current.top || current.bottom < candidate.top;
                    if (!y_disjoint) {
                        return true;
                    }
                }
                active.resize(kept);
                active.push_back(current);
            }
            return false;
        }

        bool flagged_paths_have_sloped_edges(const Clipper2Lib::Paths64& paths,
                                             const std::vector<uint8_t>* flags) {
            if (flags == nullptr) {
                return false;
            }
            const size_t count = std::min(paths.size(), flags->size());
            for (size_t i = 0; i < count; ++i) {
                if ((*flags)[i] != 0U && path_has_sloped_edges(paths[i])) {
                    return true;
                }
            }
            return false;
        }

        FlaggedPaths64 union_group_paths(Clipper2Lib::Paths64& paths,
                                         const std::vector<uint8_t>* precise_union_flags) {
            const bool prefer_precise_union =
                flagged_paths_have_sloped_edges(paths, precise_union_flags);
            FlaggedPaths64 result;

            if (prefer_precise_union) {
                result.paths = precise_union_paths(paths);
                result.precise_union_flags.assign(result.paths.size(), 1U);
                return result;
            }

            Clipper2Lib::Clipper64 c;
            c.PreserveCollinear(false);
            c.AddSubject(paths);
            LayerPolygons result_layer;
            execute_clipper64_with_topology(
                c,
                Clipper2Lib::ClipType::Union,
                Clipper2Lib::FillRule::NonZero,
                result_layer
            );
            result.paths = std::move(result_layer.paths);
            result.precise_union_flags.assign(result.paths.size(), 0U);
            return result;
        }

        FlaggedPaths64 union_and_stitch_paths(Clipper2Lib::Paths64& paths,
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

        // GDS/OASIS holes may arrive as keyholed single paths, so we normalize them into separate hull/hole rings before storing.
        // Only non-adjacent repeated vertices indicate a keyhole; keep adjacent duplicates intact for vertex-based checks (e.g., ongrid/angle).
        bool path_has_repeated_vertex(const Clipper2Lib::Path64& path) {
            const size_t n = path.size();
            if (n < 8) {
                // a keyholed ring needs at least hull(4) + hole(3) + revisit
                return false;
            }
            static thread_local std::vector<std::pair<int64_t, int64_t>> scratch;
            scratch.clear();
            scratch.reserve(n);
            size_t kept = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto& p = path[i];
                const auto& q = path[(i + 1U) % n];
                if (p.x == q.x && p.y == q.y) {
                    continue;  // adjacent duplicate (incl. closing vertex)
                }
                scratch.emplace_back(p.x, p.y);
                ++kept;
            }
            if (kept < 8) {
                return false;
            }
            std::sort(scratch.begin(), scratch.end());
            for (size_t i = 1; i < kept; ++i) {
                if (scratch[i] == scratch[i - 1]) {
                    return true;
                }
            }
            return false;
        }

        // A ring touches itself in one of two ways. Either the slit pinches to a
        // single point, which shows up as a repeated vertex, or the two sides of a
        // zero-width slit run alongside each other, which shares no vertex at all.
        // Only the first was detected, so a frame whose slit ran between four
        // distinct collinear points was passed through as an ordinary hull and its
        // slit survived into the layer, where a width or space check measured
        // across it and reported a violation KLayout does not have.
        // Do two segments share a span rather than just a point? That is what a
        // slit looks like: the boundary runs out along a line and back down it.
        bool segments_share_a_span(const Clipper2Lib::Point64& a0,
                                   const Clipper2Lib::Point64& a1,
                                   const Clipper2Lib::Point64& b0,
                                   const Clipper2Lib::Point64& b1) {
            const __int128 dx = static_cast<__int128>(a1.x) - a0.x;
            const __int128 dy = static_cast<__int128>(a1.y) - a0.y;
            // Both of b's endpoints have to sit on a's supporting line.
            if (dx * (static_cast<__int128>(b0.y) - a0.y) !=
                dy * (static_cast<__int128>(b0.x) - a0.x)) {
                return false;
            }
            if (dx * (static_cast<__int128>(b1.y) - a0.y) !=
                dy * (static_cast<__int128>(b1.x) - a0.x)) {
                return false;
            }
            // Collinear, so compare them along whichever axis the line favours.
            const bool along_x = (dx < 0 ? -dx : dx) >= (dy < 0 ? -dy : dy);
            int64_t a_lo = along_x ? a0.x : a0.y;
            int64_t a_hi = along_x ? a1.x : a1.y;
            int64_t b_lo = along_x ? b0.x : b0.y;
            int64_t b_hi = along_x ? b1.x : b1.y;
            if (a_lo > a_hi) std::swap(a_lo, a_hi);
            if (b_lo > b_hi) std::swap(b_lo, b_hi);
            // Meeting end to end is an ordinary vertex; only a shared length counts.
            return std::min(a_hi, b_hi) > std::max(a_lo, b_lo);
        }

        bool path_has_collinear_self_overlap(const Clipper2Lib::Path64& path) {
            const size_t n = path.size();
            if (n < 8) {
                return false;
            }
            constexpr size_t kDirectScanVertices = 64;
            if (n <= kDirectScanVertices) {
                for (size_t i = 0; i < n; ++i) {
                    const auto& a0 = path[i];
                    const auto& a1 = path[(i + 1U) % n];
                    if (a0.x == a1.x && a0.y == a1.y) {
                        continue;
                    }
                    for (size_t j = i + 1U; j < n; ++j) {
                        const auto& b0 = path[j];
                        const auto& b1 = path[(j + 1U) % n];
                        if (b0.x == b1.x && b0.y == b1.y) {
                            continue;
                        }
                        if (segments_share_a_span(a0, a1, b0, b1)) {
                            return true;
                        }
                    }
                }
                return false;
            }

            struct LineEdge {
                __int128 a, b, c;   // supporting line a*x + b*y == c, sign-canonical
                __int128 lo, hi;    // span along that line's canonical direction
            };
            static thread_local std::vector<LineEdge> edges;
            edges.clear();
            edges.reserve(n);

            for (size_t i = 0; i < n; ++i) {
                const auto& p = path[i];
                const auto& q = path[(i + 1U) % n];
                int64_t dx = q.x - p.x;
                int64_t dy = q.y - p.y;
                if (dx == 0 && dy == 0) {
                    continue;
                }
                const int64_t g = std::gcd(dx < 0 ? -dx : dx, dy < 0 ? -dy : dy);
                dx /= g;
                dy /= g;
                // Give both sides of a slit the same direction, so opposing
                // traversals land on one key.
                if (dx < 0 || (dx == 0 && dy < 0)) {
                    dx = -dx;
                    dy = -dy;
                }
                LineEdge edge;
                edge.a = dy;
                edge.b = -static_cast<__int128>(dx);
                edge.c = edge.a * p.x + edge.b * p.y;
                edge.lo = static_cast<__int128>(dx) * p.x +
                          static_cast<__int128>(dy) * p.y;
                edge.hi = static_cast<__int128>(dx) * q.x +
                          static_cast<__int128>(dy) * q.y;
                if (edge.lo > edge.hi) {
                    std::swap(edge.lo, edge.hi);
                }
                edges.push_back(edge);
            }
            if (edges.size() < 2U) {
                return false;
            }

            std::sort(
                edges.begin(), edges.end(),
                [](const LineEdge& lhs, const LineEdge& rhs) {
                    if (lhs.a != rhs.a) return lhs.a < rhs.a;
                    if (lhs.b != rhs.b) return lhs.b < rhs.b;
                    if (lhs.c != rhs.c) return lhs.c < rhs.c;
                    return lhs.lo < rhs.lo;
                }
            );

            bool in_run = false;
            __int128 run_a = 0, run_b = 0, run_c = 0, run_hi = 0;
            for (const LineEdge& edge : edges) {
                if (in_run && edge.a == run_a && edge.b == run_b &&
                    edge.c == run_c) {
                    // Meeting end to end is an ordinary straight-through vertex.
                    // Sharing a span of non-zero length means the boundary
                    // retraces itself, which only a slit does.
                    if (edge.lo < run_hi) {
                        return true;
                    }
                    if (edge.hi > run_hi) {
                        run_hi = edge.hi;
                    }
                    continue;
                }
                in_run = true;
                run_a = edge.a;
                run_b = edge.b;
                run_c = edge.c;
                run_hi = edge.hi;
            }
            return false;
        }

        bool path_encodes_keyhole(const Clipper2Lib::Path64& path) {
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

        size_t simple_vertex_count(const Clipper2Lib::Path64& path) noexcept {
            if (path.size() > 1 && point_eq(path.front(), path.back())) {
                return path.size() - 1;
            }
            return path.size();
        }

        bool rect_is_empty(const Clipper2Lib::Rect64& rect) noexcept {
            return rect.left > rect.right || rect.top > rect.bottom;
        }

        void merge_rect(Clipper2Lib::Rect64& dst,
                        const Clipper2Lib::Rect64& src,
                        bool& valid) noexcept {
            if (!valid) {
                dst = src;
                valid = true;
                return;
            }
            dst.left = std::min(dst.left, src.left);
            dst.top = std::min(dst.top, src.top);
            dst.right = std::max(dst.right, src.right);
            dst.bottom = std::max(dst.bottom, src.bottom);
        }

        struct LayerBody {
            int32_t owner_idx = -1;
            std::vector<int32_t> path_indices;
            Clipper2Lib::Rect64 bounds;
            bool bounds_valid = false;
        };

        std::vector<LayerBody> collect_layer_bodies(const LayerPolygons& layer) {
            std::vector<LayerBody> bodies;
            if (layer.paths.empty()) {
                return bodies;
            }

            std::unordered_map<int32_t, size_t> owner_to_body;
            owner_to_body.reserve(layer.paths.size());
            bodies.reserve(layer.paths.size());

            for (size_t i = 0; i < layer.paths.size(); ++i) {
                int32_t owner = static_cast<int32_t>(i);
                if (layer.has_valid_topology() && i < layer.owner_idx.size()) {
                    owner = layer.owner_idx[i];
                    if (owner < 0 || static_cast<size_t>(owner) >= layer.paths.size()) {
                        owner = static_cast<int32_t>(i);
                    }
                }

                auto it = owner_to_body.find(owner);
                if (it == owner_to_body.end()) {
                    const size_t body_idx = bodies.size();
                    owner_to_body.emplace(owner, body_idx);
                    LayerBody body;
                    body.owner_idx = owner;
                    bodies.push_back(std::move(body));
                    it = owner_to_body.find(owner);
                }

                auto& body = bodies[it->second];
                body.path_indices.push_back(static_cast<int32_t>(i));
                merge_rect(body.bounds, Clipper2Lib::GetBounds(layer.paths[i]), body.bounds_valid);
            }

            std::sort(bodies.begin(), bodies.end(), [](const LayerBody& lhs, const LayerBody& rhs) {
                return lhs.owner_idx < rhs.owner_idx;
            });
            for (auto& body : bodies) {
                std::sort(body.path_indices.begin(), body.path_indices.end());
            }
            return bodies;
        }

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
        int32_t body_outer_path(const LayerPolygons& layer, const LayerBody& body) {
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

        // True when the point lies within the body's filled area: inside (or on)
        // the outer contour and not strictly inside any hole.
        bool point_in_output_body(const Clipper2Lib::Point64& point,
                                  const LayerPolygons& layer,
                                  const LayerBody& body,
                                  int32_t outer_path) {
            if (outer_path < 0) {
                return false;
            }
            if (Clipper2Lib::PointInPolygon(point, layer.paths[static_cast<size_t>(outer_path)]) ==
                Clipper2Lib::PointInPolygonResult::IsOutside) {
                return false;
            }
            for (const int32_t idx : body.path_indices) {
                if (idx == outer_path || idx < 0 ||
                    static_cast<size_t>(idx) >= layer.paths.size()) {
                    continue;
                }
                if (Clipper2Lib::PointInPolygon(point, layer.paths[static_cast<size_t>(idx)]) ==
                    Clipper2Lib::PointInPolygonResult::IsInside) {
                    return false;
                }
            }
            return true;
        }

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

        static_assert(sizeof(VertexRef<uint32_t>) == 24U);
        static_assert(sizeof(AxisEdgeRef<uint32_t>) == 32U);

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

        Clipper2Lib::Path64 collect_cyclic_span(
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

        bool path_may_encode_hole(const Clipper2Lib::Path64& path) {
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
        std::atomic<size_t> g_sloped_candidate_tests{0};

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

        TraversalFrame make_traversal_frame(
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

    }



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

    namespace {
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
    }  // namespace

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
}
