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
#include "geometry/merge_snap.hpp"

namespace davinci::geometry {

namespace polygon_merger_detail {

namespace {

        uint64_t mix_stitch_point_hash(uint64_t value) noexcept {
            value ^= value >> 30U;
            value *= 0xbf58476d1ce4e5b9ULL;
            value ^= value >> 27U;
            value *= 0x94d049bb133111ebULL;
            return value ^ (value >> 31U);
        }

}  // namespace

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

namespace {

        struct StitchPathBounds {
            int64_t left = 0;
            int64_t top = 0;
            int64_t right = 0;
            int64_t bottom = 0;
        };

}  // namespace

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

namespace {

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

}  // namespace

        FlaggedPaths64 union_group_paths(Clipper2Lib::Paths64& paths,
                                         const std::vector<uint8_t>* precise_union_flags) {
            // The merge's snapping pass (merge_snap.hpp) ahead of either union.
            snap_rings_for_merge(paths);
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

namespace {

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

}  // namespace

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

namespace {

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

}  // namespace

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

namespace {

        static_assert(sizeof(VertexRef<uint32_t>) == 24U);
        static_assert(sizeof(AxisEdgeRef<uint32_t>) == 32U);

}  // namespace

}  // namespace polygon_merger_detail

}  // namespace davinci::geometry
