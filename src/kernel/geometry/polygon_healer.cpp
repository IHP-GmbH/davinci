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
    namespace {
        static_assert(
            sizeof(Clipper2Lib::Point64) == sizeof(int64_t) * 2u,
            "Clipper2Lib::Point64 must be two int64 coordinates"
        );

        static constexpr double kSeamVertexTolSq = 4.0;
        // Bounding-box pad matching sqrt(kSeamVertexTolSq). Source restoration
        // accepts a point at most this far from an original source edge.
        static constexpr int64_t kSeamVertexBBoxPad = 2;
        static constexpr int64_t kSeamCapCoordTol = 1;
        static constexpr int64_t kSlopedSeamCapCoordTol = 4;
        static constexpr double kSlopedSeamCapLineTolSq = 25.0;
        static constexpr long double kSlopedSeamParallelSinSq = 4.0e-6L;

        inline bool is_orthogonal_edge(const Clipper2Lib::Point64& a,
                                       const Clipper2Lib::Point64& b) {
            return a.x == b.x || a.y == b.y;
        }

        inline bool continues_same_direction(const Clipper2Lib::Point64& prev,
                                             const Clipper2Lib::Point64& curr,
                                             const Clipper2Lib::Point64& next) {
            const long double dx1 = static_cast<long double>(curr.x) - static_cast<long double>(prev.x);
            const long double dy1 = static_cast<long double>(curr.y) - static_cast<long double>(prev.y);
            const long double dx2 = static_cast<long double>(next.x) - static_cast<long double>(curr.x);
            const long double dy2 = static_cast<long double>(next.y) - static_cast<long double>(curr.y);
            return (dx1 * dx2 + dy1 * dy2) > 0.0L;
        }

        inline bool sloped_sides_are_nearly_parallel(
            const Clipper2Lib::Point64& prev,
            const Clipper2Lib::Point64& curr,
            const Clipper2Lib::Point64& next,
            const Clipper2Lib::Point64& after) {
            const long double dx1 = static_cast<long double>(curr.x) - prev.x;
            const long double dy1 = static_cast<long double>(curr.y) - prev.y;
            const long double dx2 = static_cast<long double>(after.x) - next.x;
            const long double dy2 = static_cast<long double>(after.y) - next.y;
            const long double dot = dx1 * dx2 + dy1 * dy2;
            if (dot <= 0.0L) return false;

            const long double cross = dx1 * dy2 - dy1 * dx2;
            const long double norm_product =
                (dx1 * dx1 + dy1 * dy1) * (dx2 * dx2 + dy2 * dy2);
            return norm_product > 0.0L &&
                   cross * cross <= kSlopedSeamParallelSinSq * norm_product;
        }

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

        inline bool crosses_vertical_seam(const Clipper2Lib::Point64& a,
                                          const Clipper2Lib::Point64& b,
                                          int64_t seam_x) {
            return (a.x < seam_x && b.x > seam_x) || (a.x > seam_x && b.x < seam_x);
        }

        inline bool crosses_horizontal_seam(const Clipper2Lib::Point64& a,
                                            const Clipper2Lib::Point64& b,
                                            int64_t seam_y) {
            return (a.y < seam_y && b.y > seam_y) || (a.y > seam_y && b.y < seam_y);
        }

        inline bool within_seam_cap_tolerance(int64_t a, int64_t b) {
            return a >= b ? (a - b) <= kSeamCapCoordTol : (b - a) <= kSeamCapCoordTol;
        }

        inline bool is_unit_seam_cap(const Clipper2Lib::Point64& prev,
                                     const Clipper2Lib::Point64& curr,
                                     const Clipper2Lib::Point64& next,
                                     const Clipper2Lib::Point64& after,
                                     const SeamGridInfo& grid) {
            // A short segment between two Manhattan edges can be a real
            // one-DBU source step. Seam caps caused by rounded oblique clips
            // have at least one sloped side.
            if (is_orthogonal_edge(prev, curr) &&
                is_orthogonal_edge(next, after)) {
                return false;
            }
            if (curr.x == next.x &&
                within_seam_cap_tolerance(curr.y, next.y) &&
                is_internal_vertical_seam(curr.x, grid) &&
                crosses_vertical_seam(prev, after, curr.x)) {
                return true;
            }
            if (curr.y == next.y &&
                within_seam_cap_tolerance(curr.x, next.x) &&
                is_internal_horizontal_seam(curr.y, grid) &&
                crosses_horizontal_seam(prev, after, curr.y)) {
                return true;
            }
            return false;
        }

        inline bool is_sloped_seam_rounding_cap(
            const Clipper2Lib::Point64& prev,
            const Clipper2Lib::Point64& curr,
            const Clipper2Lib::Point64& next,
            const Clipper2Lib::Point64& after,
            const SeamGridInfo& grid) {
            if (curr == next ||
                is_orthogonal_edge(prev, curr) ||
                is_orthogonal_edge(next, after)) {
                return false;
            }

            const bool vertical_cap =
                curr.x == next.x &&
                std::abs(static_cast<long double>(curr.y) -
                         static_cast<long double>(next.y)) <= kSlopedSeamCapCoordTol &&
                is_internal_vertical_seam(curr.x, grid) &&
                crosses_vertical_seam(prev, after, curr.x);
            const bool horizontal_cap =
                curr.y == next.y &&
                std::abs(static_cast<long double>(curr.x) -
                         static_cast<long double>(next.x)) <= kSlopedSeamCapCoordTol &&
                is_internal_horizontal_seam(curr.y, grid) &&
                crosses_horizontal_seam(prev, after, curr.y);
            if (!vertical_cap && !horizontal_cap) {
                return false;
            }
            if (!continues_same_direction(prev, curr, after) ||
                !continues_same_direction(prev, next, after) ||
                !sloped_sides_are_nearly_parallel(prev, curr, next, after)) {
                return false;
            }

            // Both independently rounded seam endpoints must still lie
            // within five DBU of their common, unsplit contour. Combined
            // with the near-parallel side test, this excludes real corners
            // and other intentional seam-local geometry.
            return Clipper2Lib::PerpendicDistFromLineSqrd(curr, prev, after) <=
                       kSlopedSeamCapLineTolSq &&
                   Clipper2Lib::PerpendicDistFromLineSqrd(next, prev, after) <=
                       kSlopedSeamCapLineTolSq;
        }

        std::optional<int64_t> horizontal_seam_for_cap_coord(int64_t y, const SeamGridInfo& grid) {
            if (is_internal_horizontal_seam(y, grid)) {
                return y;
            }
            if (y < std::numeric_limits<int64_t>::max() &&
                is_internal_horizontal_seam(y + 1, grid)) {
                return y + 1;
            }
            return std::nullopt;
        }

        std::optional<int64_t> vertical_seam_for_cap_coord(int64_t x, const SeamGridInfo& grid) {
            if (is_internal_vertical_seam(x, grid)) {
                return x;
            }
            if (x < std::numeric_limits<int64_t>::max() &&
                is_internal_vertical_seam(x + 1, grid)) {
                return x + 1;
            }
            return std::nullopt;
        }

        std::optional<int64_t> horizontal_seam_for_adjacent_coord(
            int64_t y,
            const SeamGridInfo& grid) {
            if (is_internal_horizontal_seam(y, grid)) {
                return y;
            }
            if (y > std::numeric_limits<int64_t>::min() &&
                is_internal_horizontal_seam(y - 1, grid)) {
                return y - 1;
            }
            if (y < std::numeric_limits<int64_t>::max() &&
                is_internal_horizontal_seam(y + 1, grid)) {
                return y + 1;
            }
            return std::nullopt;
        }

        std::optional<int64_t> vertical_seam_for_adjacent_coord(
            int64_t x,
            const SeamGridInfo& grid) {
            if (is_internal_vertical_seam(x, grid)) {
                return x;
            }
            if (x > std::numeric_limits<int64_t>::min() &&
                is_internal_vertical_seam(x - 1, grid)) {
                return x - 1;
            }
            if (x < std::numeric_limits<int64_t>::max() &&
                is_internal_vertical_seam(x + 1, grid)) {
                return x + 1;
            }
            return std::nullopt;
        }

        struct SeamCapKey {
            bool horizontal = true;
            int64_t seam = 0;
            int64_t start = 0;
            int64_t end = 0;

            bool operator==(const SeamCapKey& other) const {
                return horizontal == other.horizontal &&
                       seam == other.seam &&
                       start == other.start &&
                       end == other.end;
            }
        };

        struct SeamCapKeyHasher {
            std::size_t operator()(const SeamCapKey& key) const {
                auto mix = [](std::size_t seed, uint64_t value) {
                    seed ^= static_cast<std::size_t>(value) + 0x9e3779b97f4a7c15ull +
                            (seed << 6) + (seed >> 2);
                    return seed;
                };
                std::size_t h = key.horizontal ? 0x9e3779b9u : 0x85ebca6bu;
                h = mix(h, static_cast<uint64_t>(key.seam));
                h = mix(h, static_cast<uint64_t>(key.start));
                h = mix(h, static_cast<uint64_t>(key.end));
                return h;
            }
        };

        struct SeamCapCandidate {
            SeamCapKey key;
            size_t path_idx = 0;
            size_t edge_idx = 0;
            int dir = 0;
            int side = 0;
        };

        int cap_side_horizontal(
            const Clipper2Lib::Path64& path,
            size_t edge_idx) {
            const size_t n = path.size();
            if (n < 3) return 0;

            const auto& prev = path[(edge_idx + n - 1) % n];
            const auto& curr = path[edge_idx];
            const auto& next = path[(edge_idx + 1) % n];
            const auto& after = path[(edge_idx + 2) % n];
            if (curr.y != next.y) return 0;

            const int prev_side = (prev.y < curr.y) ? -1 : ((prev.y > curr.y) ? 1 : 0);
            const int after_side = (after.y < curr.y) ? -1 : ((after.y > curr.y) ? 1 : 0);
            return (prev_side != 0 && prev_side == after_side) ? prev_side : 0;
        }

        int cap_side_vertical(
            const Clipper2Lib::Path64& path,
            size_t edge_idx) {
            const size_t n = path.size();
            if (n < 3) return 0;

            const auto& prev = path[(edge_idx + n - 1) % n];
            const auto& curr = path[edge_idx];
            const auto& next = path[(edge_idx + 1) % n];
            const auto& after = path[(edge_idx + 2) % n];
            if (curr.x != next.x) return 0;

            const int prev_side = (prev.x < curr.x) ? -1 : ((prev.x > curr.x) ? 1 : 0);
            const int after_side = (after.x < curr.x) ? -1 : ((after.x > curr.x) ? 1 : 0);
            return (prev_side != 0 && prev_side == after_side) ? prev_side : 0;
        }

        // Tile-fracture cuts land exactly on seam coordinates (RectClip and
        // the boolean engine keep rect-edge intersections exact — see
        // external/clipper2/patches/0001), so fragments meeting at a seam
        // already share their cap edges and stitch without help. A cap is
        // moved onto the seam only when
        //   (a) caps from BOTH sides of the seam share the same (seam, span)
        //       key — evidence of a fracture pair, and
        //   (b) the cap is off-seam with the polygon body on the far side of
        //       the snap direction, so the move closes a gap instead of
        //       eating real geometry.
        // Without (b), a real edge 1 DBU off a seam — a contact ending at
        // seam-1, or the outer wall of a genuine 1-DBU sliver fragment —
        // would be dragged onto the seam and corrupt the layer (IHP FMD
        // CntB.a1 / V1.c false positives).
        void normalize_paired_seam_caps(Clipper2Lib::Paths64& paths, const SeamGridInfo& grid) {
            if (!grid.enabled || paths.empty()) return;

            std::vector<SeamCapCandidate> candidates;
            std::unordered_map<SeamCapKey, std::vector<size_t>, SeamCapKeyHasher> by_key;

            for (size_t path_idx = 0; path_idx < paths.size(); ++path_idx) {
                const auto& path = paths[path_idx];
                const size_t n = path.size();
                if (n < 3) continue;

                for (size_t edge_idx = 0; edge_idx < n; ++edge_idx) {
                    const auto& a = path[edge_idx];
                    const auto& b = path[(edge_idx + 1) % n];
                    if (a == b) continue;

                    if (a.y == b.y) {
                        const auto seam = horizontal_seam_for_cap_coord(a.y, grid);
                        if (!seam) continue;
                        const int side = cap_side_horizontal(path, edge_idx);
                        if (side == 0) continue;

                        SeamCapCandidate candidate;
                        candidate.key.horizontal = true;
                        candidate.key.seam = *seam;
                        candidate.key.start = std::min(a.x, b.x);
                        candidate.key.end = std::max(a.x, b.x);
                        candidate.path_idx = path_idx;
                        candidate.edge_idx = edge_idx;
                        candidate.dir = (b.x > a.x) ? 1 : -1;
                        candidate.side = side;
                        const size_t candidate_idx = candidates.size();
                        candidates.push_back(candidate);
                        by_key[candidate.key].push_back(candidate_idx);
                    } else if (a.x == b.x) {
                        const auto seam = vertical_seam_for_cap_coord(a.x, grid);
                        if (!seam) continue;
                        const int side = cap_side_vertical(path, edge_idx);
                        if (side == 0) continue;

                        SeamCapCandidate candidate;
                        candidate.key.horizontal = false;
                        candidate.key.seam = *seam;
                        candidate.key.start = std::min(a.y, b.y);
                        candidate.key.end = std::max(a.y, b.y);
                        candidate.path_idx = path_idx;
                        candidate.edge_idx = edge_idx;
                        candidate.dir = (b.y > a.y) ? 1 : -1;
                        candidate.side = side;
                        const size_t candidate_idx = candidates.size();
                        candidates.push_back(candidate);
                        by_key[candidate.key].push_back(candidate_idx);
                    }
                }
            }

            if (candidates.empty()) return;

            std::vector<uint8_t> normalize_candidate(candidates.size(), 0);
            for (const auto& kv : by_key) {
                const auto& group = kv.second;
                bool has_neg_side = false;
                bool has_pos_side = false;

                for (size_t idx : group) {
                    const auto& candidate = candidates[idx];
                    if (candidate.side < 0) has_neg_side = true;
                    if (candidate.side > 0) has_pos_side = true;
                }

                if (!has_neg_side || !has_pos_side) continue;

                for (size_t idx : group) {
                    const auto& candidate = candidates[idx];
                    const auto& path = paths[candidate.path_idx];
                    if (path.empty()) continue;
                    const auto& a = path[candidate.edge_idx % path.size()];
                    const int64_t coord =
                        candidate.key.horizontal ? a.y : a.x;
                    // On-seam caps need no move. Off-seam caps sit at seam-1
                    // (the *_seam_for_cap_coord lookup only maps coord+1);
                    // snapping +1 onto the seam is only a gap-fill when the
                    // polygon body lies below/left of the cap (side < 0).
                    if (coord == candidate.key.seam) continue;
                    if (candidate.side < 0) {
                        normalize_candidate[idx] = 1;
                    }
                }
            }

            std::vector<uint8_t> touched(paths.size(), 0);
            for (size_t idx = 0; idx < candidates.size(); ++idx) {
                if (!normalize_candidate[idx]) continue;

                const auto& candidate = candidates[idx];
                auto& path = paths[candidate.path_idx];
                if (path.empty()) continue;

                auto& a = path[candidate.edge_idx % path.size()];
                auto& b = path[(candidate.edge_idx + 1) % path.size()];
                if (candidate.key.horizontal) {
                    a.y = candidate.key.seam;
                    b.y = candidate.key.seam;
                } else {
                    a.x = candidate.key.seam;
                    b.x = candidate.key.seam;
                }
                touched[candidate.path_idx] = 1;
            }

            for (size_t i = 0; i < paths.size(); ++i) {
                if (touched[i]) {
                    Clipper2Lib::StripDuplicates(paths[i], true);
                }
            }
        }

        void normalize_seam_adjacent_orthogonal_endpoints(
            Clipper2Lib::Path64& path,
            const SeamGridInfo& grid) {
            if (!grid.enabled || path.size() < 3) return;

            bool touched = false;
            const size_t n = path.size();
            for (size_t edge_idx = 0; edge_idx < n; ++edge_idx) {
                const size_t prev_idx = (edge_idx + n - 1) % n;
                const size_t next_idx = (edge_idx + 1) % n;
                const size_t after_idx = (edge_idx + 2) % n;

                auto& a = path[edge_idx];
                auto& b = path[next_idx];
                const auto prev = path[prev_idx];
                const auto after = path[after_idx];

                if (a.x == b.x) {
                    const auto snap_a_to = [&]() -> std::optional<int64_t> {
                        if (is_orthogonal_edge(prev, a) ||
                            !within_seam_cap_tolerance(prev.y, a.y)) {
                            return std::nullopt;
                        }
                        const auto seam = horizontal_seam_for_adjacent_coord(a.y, grid);
                        if (!seam || prev.y != *seam || a.y == *seam) {
                            return std::nullopt;
                        }
                        return seam;
                    }();

                    const auto snap_b_to = [&]() -> std::optional<int64_t> {
                        if (is_orthogonal_edge(b, after) ||
                            !within_seam_cap_tolerance(b.y, after.y)) {
                            return std::nullopt;
                        }
                        const auto seam = horizontal_seam_for_adjacent_coord(b.y, grid);
                        if (!seam || after.y != *seam || b.y == *seam) {
                            return std::nullopt;
                        }
                        return seam;
                    }();

                    if (snap_a_to && snap_b_to) {
                        a.y = *snap_a_to;
                        b.y = *snap_b_to;
                        touched = true;
                    }
                } else if (a.y == b.y) {
                    const auto snap_a_to = [&]() -> std::optional<int64_t> {
                        if (is_orthogonal_edge(prev, a) ||
                            !within_seam_cap_tolerance(prev.x, a.x)) {
                            return std::nullopt;
                        }
                        const auto seam = vertical_seam_for_adjacent_coord(a.x, grid);
                        if (!seam || prev.x != *seam || a.x == *seam) {
                            return std::nullopt;
                        }
                        return seam;
                    }();

                    const auto snap_b_to = [&]() -> std::optional<int64_t> {
                        if (is_orthogonal_edge(b, after) ||
                            !within_seam_cap_tolerance(b.x, after.x)) {
                            return std::nullopt;
                        }
                        const auto seam = vertical_seam_for_adjacent_coord(b.x, grid);
                        if (!seam || after.x != *seam || b.x == *seam) {
                            return std::nullopt;
                        }
                        return seam;
                    }();

                    if (snap_a_to && snap_b_to) {
                        a.x = *snap_a_to;
                        b.x = *snap_b_to;
                        touched = true;
                    }
                }
            }

            if (touched) {
                Clipper2Lib::StripDuplicates(path, true);
            }
        }

        void normalize_seam_adjacent_orthogonal_endpoints(
            Clipper2Lib::Paths64& paths,
            const SeamGridInfo& grid) {
            for (auto& path : paths) {
                normalize_seam_adjacent_orthogonal_endpoints(path, grid);
            }
        }

        uint64_t hash_path64(const Clipper2Lib::Path64& path) {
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

        bool is_exact_source_vertex(
            const Clipper2Lib::Point64& pt,
            const Clipper2Lib::Path64& source_path) {
            return std::find(source_path.begin(), source_path.end(), pt) != source_path.end();
        }

        bool project_point_onto_segment(
            const Clipper2Lib::Point64& pt,
            const Clipper2Lib::Point64& a,
            const Clipper2Lib::Point64& b,
            double* t_out) {
            const int64_t dx = b.x - a.x;
            const int64_t dy = b.y - a.y;
            const double len_sq = static_cast<double>(dx) * static_cast<double>(dx) +
                                  static_cast<double>(dy) * static_cast<double>(dy);
            if (len_sq <= 0.0) {
                return false;
            }
            const double tx = static_cast<double>(pt.x - a.x);
            const double ty = static_cast<double>(pt.y - a.y);
            const double t = (tx * static_cast<double>(dx) + ty * static_cast<double>(dy)) / len_sq;
            if (t_out) *t_out = t;
            return true;
        }

        bool point_matches_source_edge(
            const Clipper2Lib::Point64& pt,
            const Clipper2Lib::Point64& a,
            const Clipper2Lib::Point64& b,
            double* t_out) {
            double t = 0.0;
            if (!project_point_onto_segment(pt, a, b, &t)) {
                return false;
            }
            constexpr double kEdgeParamTol = 1e-9;
            if (t < -kEdgeParamTol || t > 1.0 + kEdgeParamTol) {
                return false;
            }
            if (Clipper2Lib::PerpendicDistFromLineSqrd(pt, a, b) > kSeamVertexTolSq) {
                return false;
            }
            if (t_out) *t_out = std::clamp(t, 0.0, 1.0);
            return true;
        }

        bool try_restore_source_endpoint_at_seam(
            const Clipper2Lib::Point64& prev,
            const Clipper2Lib::Point64& curr,
            const Clipper2Lib::Point64& next,
            const Clipper2Lib::Path64& source_path,
            const SeamGridInfo& grid,
            Clipper2Lib::Point64* restored) {
            const bool on_seam =
                is_internal_vertical_seam(curr.x, grid) ||
                is_internal_horizontal_seam(curr.y, grid);
            if (source_path.size() < 2 || on_seam == false ||
                is_exact_source_vertex(curr, source_path)) {
                return false;
            }

            constexpr double kParamEpsilon = 1e-12;
            const size_t n = source_path.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = source_path[i];
                const auto& b = source_path[(i + 1) % n];
                double t_prev = 0.0;
                double t_curr = 0.0;
                double t_next = 0.0;
                const bool curr_matches =
                    point_matches_source_edge(curr, a, b, &t_curr);
                if (curr_matches == false) continue;

                if (point_matches_source_edge(prev, a, b, &t_prev)) {
                    const Clipper2Lib::Point64* endpoint = nullptr;
                    if (t_prev + kParamEpsilon < t_curr &&
                        t_curr < 1.0 - kParamEpsilon) {
                        endpoint = &b;
                    } else if (t_prev > t_curr + kParamEpsilon &&
                               t_curr > kParamEpsilon) {
                        endpoint = &a;
                    }
                    if (endpoint && *endpoint != curr && *endpoint != next &&
                        point_on_segment(curr, next, *endpoint)) {
                        *restored = *endpoint;
                        return true;
                    }
                }

                if (point_matches_source_edge(next, a, b, &t_next)) {
                    const Clipper2Lib::Point64* endpoint = nullptr;
                    if (t_next + kParamEpsilon < t_curr &&
                        t_curr < 1.0 - kParamEpsilon) {
                        endpoint = &b;
                    } else if (t_next > t_curr + kParamEpsilon &&
                               t_curr > kParamEpsilon) {
                        endpoint = &a;
                    }
                    if (endpoint && *endpoint != prev && *endpoint != curr &&
                        point_on_segment(prev, curr, *endpoint)) {
                        *restored = *endpoint;
                        return true;
                    }
                }
            }
            return false;
        }

        void restore_source_endpoints_at_seams(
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
            const SeamGridInfo& grid) {
            const bool on_seam =
                is_internal_vertical_seam(curr.x, grid) ||
                is_internal_horizontal_seam(curr.y, grid);
            if (source_path.size() < 2 || !on_seam ||
                is_exact_source_vertex(curr, source_path)) {
                return false;
            }

            const size_t n = source_path.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = source_path[i];
                const auto& b = source_path[(i + 1) % n];
                double t_prev = 0.0;
                double t_curr = 0.0;
                double t_next = 0.0;
                if (!point_matches_source_edge(prev, a, b, &t_prev) ||
                    !point_matches_source_edge(curr, a, b, &t_curr) ||
                    !point_matches_source_edge(next, a, b, &t_next)) {
                    continue;
                }
                const bool monotonic_forward = t_prev <= t_curr && t_curr <= t_next;
                const bool monotonic_reverse = t_next <= t_curr && t_curr <= t_prev;
                if (monotonic_forward || monotonic_reverse) {
                    return true;
                }
            }
            return false;
        }

        void collapse_seam_vertices_against_source(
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
            bool allow_sloped_cleanup = false) {
            if (!grid.enabled || path.size() < 3) return;

            bool changed = true;
            while (changed && path.size() >= 3) {
                changed = false;
                size_t n = path.size();

                for (size_t i = 0; i < n; ++i) {
                    const size_t ip = (i + n - 1) % n;
                    const size_t in = (i + 1) % n;
                    const auto& prev = path[ip];
                    const auto& curr = path[i];
                    const auto& next = path[in];
                    const auto& after = path[(i + 2) % n];

                    if (is_sloped_seam_rounding_cap(prev, curr, next, after, grid)) {
                        // Drop both tile-generated endpoints and reconnect the
                        // original sloped contour. Handle the wraparound pair
                        // without retaining an invalidated reference.
                        if (in == 0) {
                            path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                            path.erase(path.begin());
                        } else {
                            path.erase(
                                path.begin() + static_cast<std::ptrdiff_t>(i),
                                path.begin() + static_cast<std::ptrdiff_t>(i + 2));
                        }
                        changed = true;
                        break;
                    }

                    if (is_unit_seam_cap(prev, curr, next, after, grid)) {
                        path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                        changed = true;
                        break;
                    }

                    if (prev == curr || curr == next || Clipper2Lib::IsCollinear(prev, curr, next)) {
                        path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                        changed = true;
                        break;
                    }

                    const bool on_vertical_seam =
                        is_internal_vertical_seam(curr.x, grid) &&
                        crosses_vertical_seam(prev, next, curr.x);
                    const bool on_horizontal_seam =
                        is_internal_horizontal_seam(curr.y, grid) &&
                        crosses_horizontal_seam(prev, next, curr.y);

                    const bool orth_turn =
                        is_orthogonal_edge(prev, curr) &&
                        is_orthogonal_edge(curr, next);
                    const double dist_sq = Clipper2Lib::PerpendicDistFromLineSqrd(curr, prev, next);
                    const bool sloped_straight_split =
                        allow_sloped_cleanup &&
                        !is_orthogonal_edge(prev, curr) &&
                        !is_orthogonal_edge(curr, next) &&
                        continues_same_direction(prev, curr, next) &&
                        dist_sq <= kSeamVertexTolSq;

                    if ((!on_vertical_seam && !on_horizontal_seam) ||
                        (!orth_turn && !sloped_straight_split)) {
                        continue;
                    }

                    if (dist_sq <= kSeamVertexTolSq) {
                        path.erase(path.begin() + static_cast<std::ptrdiff_t>(i));
                        changed = true;
                        break;
                    }
                }
            }
        }

        bool is_seam_spike_apex(const Clipper2Lib::Point64& prev,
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

        void remove_seam_spikes(Clipper2Lib::Path64& path, const SeamGridInfo& grid) {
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

        void remove_seam_spikes(Clipper2Lib::Paths64& paths, const SeamGridInfo& grid) {
            for (auto& path : paths) {
                remove_seam_spikes(path, grid);
            }
        }

        void remove_seam_only_vertices(
            Clipper2Lib::Paths64& paths,
            const SeamGridInfo& grid,
            bool allow_sloped_cleanup = false) {
            for (auto& path : paths) {
                remove_seam_only_vertices(path, grid, allow_sloped_cleanup);
            }
        }
    } // namespace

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

    static Clipper2Lib::Path64 read_path_from_memory(const uint8_t* base_ptr, const FragmentIndex& info) {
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

    static LayerPolygons build_topology_for_paths(uint32_t layer_key, Clipper2Lib::Paths64&& stitched_paths) {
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

    static void append_layer_with_shift(LayerPolygons& dst, LayerPolygons&& src) {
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

    static std::optional<Clipper2Lib::Path64> canonical_preserved_source_path(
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

    static void restore_canonical_source_paths_or_collapse_seams(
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

    static std::vector<uint64_t> fragment_source_hashes(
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

    static void collapse_seam_vertices_against_source_sequence(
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

    static void collapse_seam_vertices_against_fragment_sources(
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

    void PolygonHealer::add_tile_result(PolygonProcessResult& result, int thread_id) {
        FILE* fp = m_thread_files[thread_id];
        auto& index_map = m_thread_indices[thread_id];
        auto& source_map_by_layer = m_thread_source_paths_by_layer[thread_id];
        
        auto& source_props_map_by_layer = m_thread_source_properties_by_layer[thread_id];

        for (const auto& layer : result.fractured_layers) {
            auto& dst_sources = source_map_by_layer[layer.layer_key];
            auto& dst_source_props = source_props_map_by_layer[layer.layer_key];
            std::vector<uint64_t> source_hashes(layer.source_paths.size(), 0);
            std::vector<uint8_t> source_hash_valid(layer.source_paths.size(), 0);
            auto& indices = index_map[layer.layer_key];
            for (size_t path_idx = 0; path_idx < layer.paths.size(); ++path_idx) {
                const auto& path = layer.paths[path_idx];
                if (path.empty()) continue;
                FragmentIndex idx;
                idx.file_offset = ftell(fp);
                idx.point_count = static_cast<uint32_t>(path.size());
                idx.min_x = std::numeric_limits<int64_t>::max();
                idx.min_y = std::numeric_limits<int64_t>::max();
                idx.max_x = std::numeric_limits<int64_t>::min();
                idx.max_y = std::numeric_limits<int64_t>::min();
                if (!layer.source_path_idx.empty() &&
                    path_idx < layer.source_path_idx.size() &&
                    layer.source_path_idx[path_idx] >= 0) {
                    const size_t local_source_idx = static_cast<size_t>(layer.source_path_idx[path_idx]);
                    if (local_source_idx < source_hashes.size()) {
                        // A fractured layer can carry the source table for every
                        // polygon processed by its tile even though only a small
                        // seam-crossing subset emitted fragments. Preserve and
                        // hash a source contour only when a fragment references
                        // it; retaining the whole table dominated contact/via
                        // extraction memory on large box arrays.
                        if (source_hash_valid[local_source_idx] == 0) {
                            const uint64_t h = hash_path64(layer.source_paths[local_source_idx]);
                            source_hashes[local_source_idx] = h;
                            source_hash_valid[local_source_idx] = 1;
                            dst_sources.try_emplace(h, layer.source_paths[local_source_idx]);
                        }
                        idx.source_path_hash = source_hashes[local_source_idx];
                        idx.has_source_path = true;

                        // Associate optional properties with the referenced
                        // source. Multiple fragments can share it; retain the
                        // first property set just as before.
                        if (path_idx < layer.path_property_set_idx.size()) {
                            const int32_t prop_idx = layer.path_property_set_idx[path_idx];
                            if (prop_idx >= 0 &&
                                static_cast<size_t>(prop_idx) < layer.property_sets.size()) {
                                dst_source_props.try_emplace(
                                    idx.source_path_hash,
                                    layer.property_sets[static_cast<size_t>(prop_idx)]
                                );
                            }
                        }
                    }
                }

                for (const auto& pt : path) {
                    int64_t px = pt.x;
                    int64_t py = pt.y;
                    if (px < idx.min_x) idx.min_x = px;
                    if (py < idx.min_y) idx.min_y = py;
                    if (px > idx.max_x) idx.max_x = px;
                    if (py > idx.max_y) idx.max_y = py;
                }
                const size_t wrote = fwrite(
                    path.data(),
                    sizeof(Clipper2Lib::Point64),
                    path.size(),
                    fp
                );
                if (wrote != path.size()) {
                    throw std::runtime_error("PolygonHealer: failed writing fractured path buffer");
                }
                indices.push_back(idx);
            }
        }
        result.fractured_layers.clear();
    }

    std::vector<LayerPolygons> PolygonHealer::heal() {
        const char* mem_debug_raw = std::getenv("DAVINCI_MEM_DEBUG");
        const bool mem_debug = mem_debug_raw && mem_debug_raw[0] != '\0' &&
                               std::strcmp(mem_debug_raw, "0") != 0;
        if (mem_debug) {
            size_t fragment_count = 0;
            size_t fragment_capacity = 0;
            size_t source_count = 0;
            size_t source_points = 0;
            size_t source_point_capacity = 0;
            size_t source_bucket_count = 0;
            for (const auto& thread_map : m_thread_indices) {
                for (const auto& [layer_key, indices] : thread_map) {
                    (void)layer_key;
                    fragment_count += indices.size();
                    fragment_capacity += indices.capacity();
                }
            }
            for (const auto& thread_map : m_thread_source_paths_by_layer) {
                for (const auto& [layer_key, paths] : thread_map) {
                    (void)layer_key;
                    source_count += paths.size();
                    source_bucket_count += paths.bucket_count();
                    for (const auto& [hash, path] : paths) {
                        (void)hash;
                        source_points += path.size();
                        source_point_capacity += path.capacity();
                    }
                }
            }
            std::cout << "[MEM-DEBUG][healer] fragments=" << fragment_count
                      << " fragment_cap=" << fragment_capacity
                      << " fragment_bytes="
                      << fragment_capacity * sizeof(FragmentIndex)
                      << " fragment_index_size=" << sizeof(FragmentIndex)
                      << " wrapper_size=" << sizeof(FragmentWrapper)
                      << " sources=" << source_count
                      << " source_pts=" << source_points
                      << " source_cap=" << source_point_capacity
                      << " source_point_bytes="
                      << source_point_capacity * sizeof(Clipper2Lib::Point64)
                      << " source_buckets=" << source_bucket_count
                      << std::endl;
        }
        const auto heal_t0 = std::chrono::steady_clock::now();
        auto heal_prev = heal_t0;
        auto heal_stage = [&](const char* name) {
            if (!mem_debug) return;
            const auto now = std::chrono::steady_clock::now();
            std::cout << "[MEM-DEBUG][heal] " << std::left << std::setw(22) << name
                      << " t=" << std::right << std::fixed << std::setprecision(1)
                      << std::chrono::duration<double, std::milli>(now - heal_prev).count()
                      << " ms" << std::endl;
            heal_prev = now;
        };

        std::vector<std::unique_ptr<io::StreamReader>> mmapped_readers;
        std::vector<const uint8_t*> file_ptrs;
        for (size_t i = 0; i < m_thread_files.size(); ++i) {
            if (m_thread_files[i]) {
                fflush(m_thread_files[i]);
                try {
                    mmapped_readers.push_back(std::make_unique<io::StreamReader>(m_file_paths[i]));
                    file_ptrs.push_back(mmapped_readers.back()->data());
                } catch (...) {
                    mmapped_readers.push_back(nullptr);
                    file_ptrs.push_back(nullptr);
                }
            } else {
                file_ptrs.push_back(nullptr);
            }
        }

        std::unordered_map<uint32_t, std::vector<FragmentWrapper>> layer_fragments;
        for (size_t tid = 0; tid < m_thread_indices.size(); ++tid) {
            for (const auto& kv : m_thread_indices[tid]) {
                auto& dest = layer_fragments[kv.first];
                dest.reserve(dest.size() + kv.second.size());
                for (const auto& idx : kv.second) {
                    FragmentWrapper fw;
                    fw.file_id = (int)tid;
                    fw.info = idx;
                    dest.push_back(fw);
                }
            }
        }
        m_thread_indices.clear();
        m_thread_indices.shrink_to_fit();
        heal_stage("fragments_gathered");

        std::vector<uint32_t> layers;
        layers.reserve(layer_fragments.size());
        for (const auto& kv : layer_fragments) {
            layers.push_back(kv.first);
        }
        std::sort(layers.begin(), layers.end());
        

        std::vector<HealingJob> global_jobs;
        std::mutex jobs_mutex;
        std::atomic<size_t> stats_total_fragments{0};

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < layers.size(); ++i) {
            uint32_t layer_key = layers[i];
            auto& fragments = layer_fragments[layer_key];
            if (fragments.empty()) continue;
            
            stats_total_fragments += fragments.size();

            UnionFind uf;
            uf.init(fragments.size());

            const size_t PARALLEL_THRESHOLD = 50000;
            
            if (fragments.size() < PARALLEL_THRESHOLD) {
                std::vector<size_t> p_indices(fragments.size());
                std::iota(p_indices.begin(), p_indices.end(), 0);
                std::sort(p_indices.begin(), p_indices.end(), [&](size_t a, size_t b) {
                    return fragments[a].info.min_x < fragments[b].info.min_x;
                });

                for (size_t cur = 0; cur < p_indices.size(); ++cur) {
                    size_t idx1 = p_indices[cur];
                    const auto& f1 = fragments[idx1].info;
                    const int64_t max_x_for_scan =
                        m_seam_grid.enabled && f1.max_x < std::numeric_limits<int64_t>::max()
                            ? f1.max_x + 1
                            : f1.max_x;
                    for (size_t next = cur + 1; next < p_indices.size(); ++next) {
                        size_t idx2 = p_indices[next];
                        const auto& f2 = fragments[idx2].info;
                        if (f2.min_x > max_x_for_scan) break;
                        if (check_overlap(f1, f2, m_seam_grid)) {
                            uf.unite(idx1, idx2);
                        }
                    }
                }
            } else {
                std::vector<OverlapEdge> overlaps;
                parallel_detect_overlaps(fragments, m_seam_grid, overlaps);
                
                for (const auto& edge : overlaps) {
                    uf.unite(edge.u, edge.v);
                }
            }

            std::unordered_map<size_t, std::vector<size_t>> clusters;
            for(size_t k=0; k<fragments.size(); ++k) {
                clusters[uf.find(k)].push_back(k);
            }

            std::vector<HealingJob> local_jobs;
            HealingJob current_batch;
            current_batch.layer_key = layer_key;
            current_batch.is_chunk = false;
            current_batch.is_batch = true;
            size_t current_batch_frags = 0;
            const size_t BATCH_TARGET = 2000;
            const size_t CHUNK_SIZE = 2000;
            const size_t CHUNK_TRIGGER = 8000;

            for(auto& [root, members] : clusters) {
                uint64_t cluster_source_path_hash = 0;
                bool cluster_has_source_path = false;
                if (!members.empty()) {
                    cluster_has_source_path = fragments[members.front()].info.has_source_path;
                    cluster_source_path_hash = fragments[members.front()].info.source_path_hash;
                    if (cluster_has_source_path) {
                        for (size_t idx : members) {
                            if (!fragments[idx].info.has_source_path ||
                                fragments[idx].info.source_path_hash != cluster_source_path_hash) {
                                cluster_has_source_path = false;
                                cluster_source_path_hash = 0;
                                break;
                            }
                        }
                    }
                }

                if (members.size() > CHUNK_TRIGGER) {
                    if(!current_batch.batch_clusters.empty()) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }

                    for(size_t k=0; k<members.size(); k+=CHUNK_SIZE) {
                        size_t end = std::min(k + CHUNK_SIZE, members.size());
                        HealingJob job;
                        job.layer_key = layer_key;
                        job.is_chunk = true;
                        job.chunk_cluster_id = root;
                        job.is_batch = false;
                        job.source_path_hash = cluster_source_path_hash;
                        job.has_source_path = cluster_has_source_path;
                        job.chunk_indices.insert(job.chunk_indices.end(), members.begin()+k, members.begin()+end);
                        local_jobs.push_back(std::move(job));
                    }
                } else if (cluster_has_source_path || members.size() >= BATCH_TARGET) {
                    if(!current_batch.batch_clusters.empty()) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }

                    HealingJob direct_job;
                    direct_job.layer_key = layer_key;
                    direct_job.is_chunk = false;
                    direct_job.chunk_cluster_id = 0;
                    direct_job.is_batch = true;
                    direct_job.source_path_hash = cluster_source_path_hash;
                    direct_job.has_source_path = cluster_has_source_path;
                    direct_job.batch_clusters.push_back(std::move(members));
                    local_jobs.push_back(std::move(direct_job));
                } else {
                    current_batch.batch_clusters.push_back(std::move(members));
                    current_batch_frags += current_batch.batch_clusters.back().size();
                    if(current_batch_frags >= BATCH_TARGET) {
                        local_jobs.push_back(std::move(current_batch));
                        current_batch = HealingJob{};
                        current_batch.layer_key = layer_key;
                        current_batch.is_chunk = false;
                        current_batch.is_batch = true;
                        current_batch_frags = 0;
                    }
                }
            }
            if(!current_batch.batch_clusters.empty()) {
                local_jobs.push_back(std::move(current_batch));
            }

            std::lock_guard<std::mutex> lock(jobs_mutex);
            global_jobs.insert(global_jobs.end(),
                               std::make_move_iterator(local_jobs.begin()),
                               std::make_move_iterator(local_jobs.end()));
        }


        heal_stage("clusters_and_jobs");

        int max_threads = omp_get_max_threads();
        std::unordered_map<uint32_t, std::unordered_map<uint64_t, Clipper2Lib::Path64>> source_paths_by_layer;
        for (auto& thread_map : m_thread_source_paths_by_layer) {
            for (auto& [layer_key, path_map] : thread_map) {
                auto& dst = source_paths_by_layer[layer_key];
                for (auto& [hash, path] : path_map) {
                    dst.try_emplace(hash, std::move(path));
                }
                path_map.clear();
            }
            thread_map.clear();
        }

        // Merge per-thread source-hash → properties maps into a single map
        // keyed by layer, used below to re-attach properties to healed
        // polygons via their job.source_path_hash.
        std::unordered_map<uint32_t, std::unordered_map<uint64_t, OutputPropertySet>> source_properties_by_layer;
        for (auto& thread_map : m_thread_source_properties_by_layer) {
            for (auto& [layer_key, prop_map] : thread_map) {
                auto& dst = source_properties_by_layer[layer_key];
                for (auto& [hash, prop_set] : prop_map) {
                    dst.try_emplace(hash, std::move(prop_set));
                }
                prop_map.clear();
            }
            thread_map.clear();
        }
        heal_stage("source_maps_merged");

        std::vector<std::unordered_map<uint32_t, LayerPolygons>> thread_results(max_threads);
        std::vector<std::vector<Clipper2Lib::Path64>> chunk_results(global_jobs.size());

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            std::vector<size_t> tls_indices;
            std::vector<Clipper2Lib::Path64> pool;

            #pragma omp for schedule(dynamic)
            for(size_t i=0; i<global_jobs.size(); ++i) {
                auto& job = global_jobs[i];
                const auto& fragments = layer_fragments[job.layer_key];
                
                tls_indices.clear();
                pool.clear();

                if(job.is_batch) {
                    for(const auto& c : job.batch_clusters) tls_indices.insert(tls_indices.end(), c.begin(), c.end());
                } else {
                    tls_indices = job.chunk_indices;
                }

                std::sort(tls_indices.begin(), tls_indices.end(), [&](size_t a, size_t b) {
                    const auto& fa = fragments[a];
                    const auto& fb = fragments[b];
                    if(fa.file_id != fb.file_id) return fa.file_id < fb.file_id;
                    return fa.info.file_offset < fb.info.file_offset;
                });

                for(size_t idx : tls_indices) {
                    pool.push_back(read_path_from_memory(file_ptrs[fragments[idx].file_id], fragments[idx].info));
                }

                if(job.is_batch) {
                    const bool allow_sloped_seam_cleanup = !job.has_source_path;
                    normalize_paired_seam_caps(pool, m_seam_grid);
                    Clipper2Lib::Paths64 res = PolygonStitcher::stitch(pool);
                    pool.clear();
                    normalize_seam_adjacent_orthogonal_endpoints(res, m_seam_grid);
                    remove_seam_spikes(res, m_seam_grid);
                    remove_seam_only_vertices(res, m_seam_grid, allow_sloped_seam_cleanup);
                    res = PolygonMerger::stitch_point_touching_paths(std::move(res));
                    normalize_seam_adjacent_orthogonal_endpoints(res, m_seam_grid);
                    remove_seam_spikes(res, m_seam_grid);
                    remove_seam_only_vertices(res, m_seam_grid, allow_sloped_seam_cleanup);
                    if (job.has_source_path) {
                        auto src_it = source_paths_by_layer.find(job.layer_key);
                        if (src_it != source_paths_by_layer.end() &&
                            src_it->second.contains(job.source_path_hash)) {
                            restore_canonical_source_paths_or_collapse_seams(
                                res,
                                src_it->second.at(job.source_path_hash),
                                m_seam_grid
                            );
                        }
                    } else {
                        auto src_it = source_paths_by_layer.find(job.layer_key);
                        if (src_it != source_paths_by_layer.end()) {
                            collapse_seam_vertices_against_fragment_sources(
                                res,
                                tls_indices,
                                fragments,
                                src_it->second,
                                m_seam_grid
                            );
                        }
                    }
                    LayerPolygons stitched_layer = build_topology_for_paths(job.layer_key, std::move(res));

                    // Re-attach the source path's properties (set in the
                    // input via path_property_set_idx) to every healed
                    // path in this stitched layer. Property attribution
                    // survives only when the cluster has a unique source
                    // path; mixed-source clusters drop properties.
                    if (job.has_source_path && !stitched_layer.paths.empty()) {
                        auto prop_it = source_properties_by_layer.find(job.layer_key);
                        if (prop_it != source_properties_by_layer.end()) {
                            auto hash_it = prop_it->second.find(job.source_path_hash);
                            if (hash_it != prop_it->second.end()) {
                                stitched_layer.property_sets.push_back(hash_it->second);
                                stitched_layer.path_property_set_idx.assign(
                                    stitched_layer.paths.size(), 0);
                            }
                        }
                    }

                    auto& layer_out = thread_results[tid][job.layer_key];
                    append_layer_with_shift(layer_out, std::move(stitched_layer));
                } else {
                    chunk_results[i] = std::move(pool);
                }
            }
        }

        heal_stage("jobs_executed");

        std::unordered_map<uint32_t, LayerPolygons> final_layer_paths;
        for(auto& t_map : thread_results) {
            for(auto& kv : t_map) {
                auto& dest = final_layer_paths[kv.first];
                append_layer_with_shift(dest, std::move(kv.second));
            }
        }

        std::unordered_map<uint32_t, std::unordered_map<size_t, std::vector<size_t>>> reduction_map;
        for(size_t i=0; i<global_jobs.size(); ++i) {
            if(global_jobs[i].is_chunk) {
                reduction_map[global_jobs[i].layer_key][global_jobs[i].chunk_cluster_id].push_back(i);
            }
        }

        std::vector<std::pair<uint32_t, size_t>> chunks_to_reduce;
        for(const auto& l_kv : reduction_map) {
            for(const auto& c_kv : l_kv.second) chunks_to_reduce.push_back({l_kv.first, c_kv.first});
        }

        heal_stage("thread_results_merged");

        if (mem_debug) {
            std::vector<size_t> component_paths;
            component_paths.reserve(chunks_to_reduce.size());
            for (const auto& entry : chunks_to_reduce) {
                auto l_it = reduction_map.find(entry.first);
                if (l_it == reduction_map.end()) continue;
                auto c_it = l_it->second.find(entry.second);
                if (c_it == l_it->second.end()) continue;
                size_t paths = 0;
                for (size_t idx : c_it->second) paths += chunk_results[idx].size();
                component_paths.push_back(paths);
            }
            std::sort(component_paths.begin(), component_paths.end());
            const size_t n = component_paths.size();
            size_t total = 0;
            for (size_t v : component_paths) total += v;
            std::cout << "[MEM-DEBUG][heal] reduction_components=" << n
                      << " total_paths=" << total
                      << " min=" << (n ? component_paths.front() : 0)
                      << " median=" << (n ? component_paths[n / 2] : 0)
                      << " max=" << (n ? component_paths.back() : 0)
                      << " largest_share="
                      << (total ? (100.0 * component_paths.back() / total) : 0.0)
                      << "%" << std::endl;
        }

        std::vector<std::unordered_map<uint32_t, LayerPolygons>> reduction_thread_results(max_threads);

        #pragma omp parallel for schedule(dynamic)
        for(size_t i=0; i<chunks_to_reduce.size(); ++i) {
            uint32_t l_key = chunks_to_reduce[i].first;
            size_t c_id = chunks_to_reduce[i].second;
            auto l_it = reduction_map.find(l_key);
            if (l_it == reduction_map.end()) continue;
            auto c_it = l_it->second.find(c_id);
            if (c_it == l_it->second.end()) continue;
            const auto& job_indices = c_it->second;

            if (job_indices.empty()) continue;

            size_t total_paths = 0;
            for (size_t idx : job_indices) {
                total_paths += chunk_results[idx].size();
            }
            if (total_paths == 0) continue;

            std::vector<Clipper2Lib::Path64> pool;
            pool.reserve(total_paths);
            for(size_t idx : job_indices) {
                if(!chunk_results[idx].empty()) {
                    pool.insert(pool.end(),
                                std::make_move_iterator(chunk_results[idx].begin()),
                                std::make_move_iterator(chunk_results[idx].end()));
                    chunk_results[idx].clear();
                }
            }

            uint64_t cluster_source_path_hash = 0;
            bool cluster_has_source_path = !job_indices.empty();
            for (size_t job_idx : job_indices) {
                if (job_idx >= global_jobs.size()) continue;
                if (!global_jobs[job_idx].has_source_path) {
                    cluster_has_source_path = false;
                    cluster_source_path_hash = 0;
                    break;
                }
                const uint64_t sid = global_jobs[job_idx].source_path_hash;
                if (!cluster_has_source_path) {
                    break;
                }
                if (cluster_source_path_hash == 0) {
                    cluster_source_path_hash = sid;
                } else if (cluster_source_path_hash != sid) {
                    cluster_has_source_path = false;
                    cluster_source_path_hash = 0;
                    break;
                }
            }
            const bool allow_sloped_seam_cleanup = !cluster_has_source_path;
            normalize_paired_seam_caps(pool, m_seam_grid);
            Clipper2Lib::Paths64 merged = PolygonStitcher::stitch(pool);
            Clipper2Lib::Paths64().swap(pool);
            normalize_seam_adjacent_orthogonal_endpoints(merged, m_seam_grid);
            remove_seam_spikes(merged, m_seam_grid);
            remove_seam_only_vertices(merged, m_seam_grid, allow_sloped_seam_cleanup);
            merged = PolygonMerger::stitch_point_touching_paths(std::move(merged));
            normalize_seam_adjacent_orthogonal_endpoints(merged, m_seam_grid);
            remove_seam_spikes(merged, m_seam_grid);
            remove_seam_only_vertices(merged, m_seam_grid, allow_sloped_seam_cleanup);
            if (cluster_has_source_path) {
                auto src_it = source_paths_by_layer.find(l_key);
                if (src_it != source_paths_by_layer.end() &&
                    src_it->second.contains(cluster_source_path_hash)) {
                    restore_canonical_source_paths_or_collapse_seams(
                        merged,
                        src_it->second.at(cluster_source_path_hash),
                        m_seam_grid
                    );
                }
            } else {
                auto src_it = source_paths_by_layer.find(l_key);
                if (src_it != source_paths_by_layer.end()) {
                    const auto& fragments = layer_fragments[l_key];
                    std::vector<uint64_t> source_hash_sequence;
                    for (size_t job_idx : job_indices) {
                        if (job_idx >= global_jobs.size()) continue;
                        std::vector<uint64_t> chunk_hashes =
                            fragment_source_hashes(
                                global_jobs[job_idx].chunk_indices,
                                fragments
                            );
                        source_hash_sequence.insert(
                            source_hash_sequence.end(),
                            chunk_hashes.begin(),
                            chunk_hashes.end()
                        );
                    }
                    collapse_seam_vertices_against_source_sequence(
                        merged,
                        source_hash_sequence,
                        src_it->second,
                        m_seam_grid
                    );
                }
            }
            int tid = omp_get_thread_num();
            LayerPolygons stitched_layer = build_topology_for_paths(l_key, std::move(merged));
            if (cluster_has_source_path && !stitched_layer.paths.empty()) {
                auto prop_it = source_properties_by_layer.find(l_key);
                if (prop_it != source_properties_by_layer.end()) {
                    auto hash_it = prop_it->second.find(cluster_source_path_hash);
                    if (hash_it != prop_it->second.end()) {
                        stitched_layer.property_sets.push_back(hash_it->second);
                        stitched_layer.path_property_set_idx.assign(
                            stitched_layer.paths.size(), 0);
                    }
                }
            }
            auto& local_out = reduction_thread_results[tid][l_key];
            append_layer_with_shift(local_out, std::move(stitched_layer));
        }

        heal_stage("chunk_reduce_parallel");

        for (auto& t_map : reduction_thread_results) {
            for (auto& kv : t_map) {
                auto& dest = final_layer_paths[kv.first];
                append_layer_with_shift(dest, std::move(kv.second));
            }
        }
        heal_stage("chunk_reduce_fold");

        if (m_seam_grid.enabled) {
            for (auto& kv : final_layer_paths) {
                auto& layer = kv.second;
                if (layer.paths.size() < 2U) {
                    continue;
                }
                // Snapshot properties + per-path mapping + bbox of each
                // input path so we can re-attach properties after the
                // final stitch via spatial containment. Each input path
                // had an exact property_set; output paths may be merged
                // or split versions of those. We attribute each output
                // path to the input path whose bbox center it contains
                // (cheap heuristic that works because the per-cluster
                // healing already produced spatially-disjoint groups).
                std::vector<OutputPropertySet> saved_property_sets =
                    std::move(layer.property_sets);
                std::vector<int32_t> saved_path_property_set_idx =
                    std::move(layer.path_property_set_idx);
                struct InputPathRef {
                    int64_t cx;
                    int64_t cy;
                    int32_t property_set_idx;
                };
                std::vector<InputPathRef> input_refs;
                const bool had_properties = !saved_property_sets.empty();
                if (had_properties) {
                    input_refs.reserve(layer.paths.size());
                    for (size_t i = 0; i < layer.paths.size(); ++i) {
                        const auto& path = layer.paths[i];
                        if (path.empty()) {
                            input_refs.push_back({0, 0, -1});
                            continue;
                        }
                        int64_t min_x = path[0].x, min_y = path[0].y;
                        int64_t max_x = min_x, max_y = min_y;
                        for (const auto& pt : path) {
                            if (pt.x < min_x) min_x = pt.x;
                            if (pt.y < min_y) min_y = pt.y;
                            if (pt.x > max_x) max_x = pt.x;
                            if (pt.y > max_y) max_y = pt.y;
                        }
                        int32_t prop_idx = -1;
                        if (i < saved_path_property_set_idx.size()) {
                            prop_idx = saved_path_property_set_idx[i];
                        }
                        input_refs.push_back({
                            (min_x + max_x) / 2,
                            (min_y + max_y) / 2,
                            prop_idx,
                        });
                    }
                }
                auto seam_t = std::chrono::steady_clock::now();
                auto seam_lap = [&](const char* name, const Clipper2Lib::Paths64& ps) {
                    if (!mem_debug) return;
                    const auto now = std::chrono::steady_clock::now();
                    size_t pts = 0;
                    for (const auto& q : ps) pts += q.size();
                    std::cout << "[MEM-DEBUG][seam]   " << std::left << std::setw(26) << name
                              << " t=" << std::right << std::fixed << std::setprecision(1)
                              << std::chrono::duration<double, std::milli>(now - seam_t).count()
                              << " ms paths=" << ps.size() << " pts=" << pts << std::endl;
                    seam_t = now;
                };

                Clipper2Lib::Paths64 paths = std::move(layer.paths);
                normalize_paired_seam_caps(paths, m_seam_grid);
                seam_lap("normalize_paired_caps", paths);
                Clipper2Lib::Paths64 stitched = PolygonStitcher::stitch(paths);
                Clipper2Lib::Paths64().swap(paths);
                seam_lap("PolygonStitcher::stitch", stitched);
                normalize_seam_adjacent_orthogonal_endpoints(stitched, m_seam_grid);
                remove_seam_spikes(stitched, m_seam_grid);
                remove_seam_only_vertices(stitched, m_seam_grid);
                seam_lap("per_path_round1", stitched);
                stitched = PolygonMerger::stitch_point_touching_paths(std::move(stitched));
                seam_lap("stitch_point_touching", stitched);
                normalize_seam_adjacent_orthogonal_endpoints(stitched, m_seam_grid);
                remove_seam_spikes(stitched, m_seam_grid);
                remove_seam_only_vertices(stitched, m_seam_grid);
                seam_lap("per_path_round2", stitched);
                layer = build_topology_for_paths(kv.first, std::move(stitched));
                seam_lap("build_topology", layer.paths);
                if (had_properties && !layer.paths.empty()) {
                    layer.property_sets = std::move(saved_property_sets);
                    layer.path_property_set_idx.assign(layer.paths.size(), -1);
                    // For each output path, find the input path whose bbox
                    // center sits inside it; assign that input's property
                    // index. Output paths whose bbox doesn't contain any
                    // input center get -1.
                    for (size_t out_i = 0; out_i < layer.paths.size(); ++out_i) {
                        const auto& out_path = layer.paths[out_i];
                        if (out_path.empty()) continue;
                        int64_t omin_x = out_path[0].x, omin_y = out_path[0].y;
                        int64_t omax_x = omin_x, omax_y = omin_y;
                        for (const auto& pt : out_path) {
                            if (pt.x < omin_x) omin_x = pt.x;
                            if (pt.y < omin_y) omin_y = pt.y;
                            if (pt.x > omax_x) omax_x = pt.x;
                            if (pt.y > omax_y) omax_y = pt.y;
                        }
                        for (const auto& ref : input_refs) {
                            if (ref.property_set_idx < 0) continue;
                            if (ref.cx >= omin_x && ref.cx <= omax_x &&
                                ref.cy >= omin_y && ref.cy <= omax_y) {
                                layer.path_property_set_idx[out_i] = ref.property_set_idx;
                                break;
                            }
                        }
                    }
                }
            }
        }

        std::vector<uint32_t> final_layers;
        final_layers.reserve(final_layer_paths.size());
        for (const auto& kv : final_layer_paths) {
            final_layers.push_back(kv.first);
        }
        std::sort(final_layers.begin(), final_layers.end());

        heal_stage("seam_grid_stitch");

        std::vector<LayerPolygons> output;
        output.reserve(final_layers.size());
        for (uint32_t layer : final_layers) {
            LayerPolygons layer_output;
            auto it = final_layer_paths.find(layer);
            if (it == final_layer_paths.end()) {
                output.push_back(std::move(layer_output));
                continue;
            }
            layer_output = std::move(it->second);
            layer_output.layer_key = layer;
            // The merged answer puts off-grid 45deg staircase bars in their
            // canonical form (staircase45_canonicalizer.hpp); apply it to
            // healed (seam-crossing) rings too so tiled and in-tile bars
            // canonicalize identically.
            canonicalize_offgrid_45_paths(layer_output.paths);
            output.push_back(std::move(layer_output));
        }

        heal_stage("canonicalize_output");
        if (mem_debug) {
            std::cout << "[MEM-DEBUG][heal] TOTAL t="
                      << std::fixed << std::setprecision(1)
                      << std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - heal_t0
                         ).count()
                      << " ms" << std::endl;
        }
        return output;
    }

    void drop_redundant_source_provenance(LayerPolygons& layer) {
        if (layer.source_paths.empty() ||
            layer.source_path_idx.size() != layer.paths.size()) {
            return;
        }

        const size_t n_sources = layer.source_paths.size();
        std::vector<int32_t> emit_count(n_sources, 0);
        std::vector<int32_t> sole_path(n_sources, -1);
        for (size_t i = 0; i < layer.paths.size(); ++i) {
            const int32_t s = layer.source_path_idx[i];
            if (s >= 0 && static_cast<size_t>(s) < n_sources) {
                ++emit_count[static_cast<size_t>(s)];
                sole_path[static_cast<size_t>(s)] = static_cast<int32_t>(i);
            }
        }

        std::vector<int32_t> remap(n_sources, -1);
        size_t kept = 0;
        for (size_t s = 0; s < n_sources; ++s) {
            if (emit_count[s] == 0) {
                continue;  // dangling source: nothing references it
            }
            if (emit_count[s] == 1 &&
                layer.paths[static_cast<size_t>(sole_path[s])] == layer.source_paths[s]) {
                layer.source_path_idx[static_cast<size_t>(sole_path[s])] = -1;
                continue;  // emitted path IS the source contour
            }
            remap[s] = static_cast<int32_t>(kept++);
        }

        if (kept == 0) {
            layer.invalidate_source_provenance();
            return;
        }
        if (kept == n_sources) {
            return;
        }

        Clipper2Lib::Paths64 compacted;
        compacted.reserve(kept);
        for (size_t s = 0; s < n_sources; ++s) {
            if (remap[s] >= 0) {
                compacted.push_back(std::move(layer.source_paths[s]));
            }
        }
        layer.source_paths = std::move(compacted);
        for (auto& idx : layer.source_path_idx) {
            if (idx >= 0 && static_cast<size_t>(idx) < n_sources) {
                idx = remap[static_cast<size_t>(idx)];
            }
        }
    }

} // namespace davinci::geometry
