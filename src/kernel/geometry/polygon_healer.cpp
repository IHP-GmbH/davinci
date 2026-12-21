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

namespace {

        static_assert(
            sizeof(Clipper2Lib::Point64) == sizeof(int64_t) * 2u,
            "Clipper2Lib::Point64 must be two int64 coordinates"
        );

        static constexpr double kSeamVertexTolSq = 4.0;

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

}  // namespace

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

namespace {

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

}  // namespace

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

        void remove_seam_only_vertices(
            Clipper2Lib::Path64& path,
            const SeamGridInfo& grid,
            bool allow_sloped_cleanup /* = false */) {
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

}  // namespace polygon_healer_detail

}  // namespace davinci::geometry
