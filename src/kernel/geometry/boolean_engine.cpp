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

#include "geometry/boolean_engine.hpp"
#include "geometry/polygon_healer.hpp"
#include "geometry/polygon_merger.hpp"
#include "geometry/precise_clipper_union.hpp"
#include "geometry/topology.hpp"
#include "geometry/union_snap_rounding.hpp"
#include "common/grid_math.hpp"
#include "common/types.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <random>

namespace davinci::geometry {

    using namespace Clipper2Lib;

    void remove_collinear_vertices(Paths64& paths) {
        for (auto& path : paths) {
            if (path.size() < 3) continue;
            StripDuplicates(path, true);
            path = TrimCollinear(path, false);
        }
    }

    namespace {
        // The tile grid of a tiled boolean: square tiles of edge tile_dim,
        // cols x rows of them from the bbox's low corner.
        struct TileLayout {
            int64_t tile_dim = 1000;
            int cols = 1;
            int rows = 1;
        };

        // Lays square tiles over the bbox [min_x, max_x] x [min_y, max_y]
        // (min <= max) for about target_tiles (>= 1) tiles: the edge is
        // sqrt(bbox area / target_tiles), at least 1,000 dbu, doubled while
        // the grid would exceed kMaxTiles. That cap is never reached by a
        // real layer (it takes ~2e9 items at the 2,000-per-tile density); it
        // is what stops a bbox at the coordinate extremes from sizing -- or,
        // as the int products did, wrapping into -- a table the binning then
        // indexes far past. In the range a real layer has, the edge is the
        // same integer the unchecked formula gave, so tile seams are
        // unchanged. Spans are unsigned; for coordinates within +-2^61 every
        // tile corner (low corner + edge) stays in int64.
        TileLayout choose_tile_layout(int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y,
                                      double target_tiles) {
            constexpr uint64_t kMinTileEdge = 1000;
            constexpr uint64_t kMaxTiles = uint64_t{1} << 20;
            constexpr uint64_t kMaxTileEdge = uint64_t{1} << 61;
            // Below this an area per tile converts to int64 exactly as the
            // unchecked formula converted it.
            constexpr double kExactAreaBound = 4.0e18;
            const uint64_t span_x = davinci::common::coordinate_offset(max_x, min_x);
            const uint64_t span_y = davinci::common::coordinate_offset(max_y, min_y);
            const double area_per_tile = static_cast<double>(span_x) * static_cast<double>(span_y) /
                                         std::max(1.0, target_tiles);
            const double edge = area_per_tile < kExactAreaBound
                ? std::sqrt(static_cast<double>(std::max<int64_t>(1, static_cast<int64_t>(area_per_tile))))
                : std::sqrt(area_per_tile);
            uint64_t tile_edge = edge >= static_cast<double>(kMaxTileEdge)
                ? kMaxTileEdge
                : std::max<uint64_t>(kMinTileEdge, static_cast<uint64_t>(edge));
            uint64_t cols = 0;
            uint64_t rows = 0;
            tile_edge = davinci::common::fit_grid_cell_edge(span_x, span_y, tile_edge, kMaxTiles, cols, rows);
            return {static_cast<int64_t>(tile_edge), static_cast<int>(cols), static_cast<int>(rows)};
        }

        constexpr size_t kDirectBooleanMaxItems = 2048;
        constexpr size_t kConsumingUnionBatchVertices = 1u << 20;
        // Ceiling only; the grid is sized from the path count below. A cell
        // per path is what keeps the per-cell pair term near linear, so this
        // has to leave room for the largest layers -- metal1 is ~11M paths.
        // Counts and offsets are one uint32 per cell, so ~256 MB at the cap.
        constexpr size_t kComponentUnionMaxGridCells = 1u << 25;
        // A ring's cover is its bounding box minus its largest hole, so a
        // frame no longer claims the die. That makes covers bigger than the
        // old single box in cell count while being far more selective, and
        // the total is what actually bounds memory.
        constexpr size_t kComponentUnionMaxCellsPerPath = 65536;
        // Entries are one uint32 each, so this bounds the grid at ~256 MB.
        constexpr uint64_t kComponentUnionMaxGridReferences = 64'000'000ULL;
        // A bbox test is a few ns, so even the whole budget is seconds; the
        // bail it guards costs a ~1700-second serial union. Cheap to be
        // generous here, expensive to be strict.
        constexpr uint64_t kComponentUnionMaxPairChecks = 1'000'000'000ULL;
        // Floor only; the real gate is the fraction below. A path that cannot
        // be *proved* simple is not a problem -- it just goes through Clipper
        // as its own one-path component, which the work list already handles.
        constexpr size_t kComponentUnionMaxSeparateInvalidPaths = 4096;
        using BooleanPathPair = std::pair<Paths64, Paths64>;

        struct ComponentUnionStats {
            const char* decision = "not_attempted";
            size_t paths = 0;
            size_t components = 0;
            size_t singletons = 0;
            size_t max_component = 0;
            size_t oversized_paths = 0;
            size_t holes = 0;
            uint64_t grid_references = 0;
            uint64_t bbox_pair_checks = 0;
            double clustering_seconds = 0.0;
        };

        bool env_flag_enabled(const char* name) {
            const char* raw = std::getenv(name);
            return raw != nullptr &&
                   std::strcmp(raw, "0") != 0 &&
                   std::strcmp(raw, "false") != 0 &&
                   std::strcmp(raw, "off") != 0 &&
                   std::strcmp(raw, "no") != 0;
        }

        double boolean_tile_density() {
            // Smaller tiles improve load balancing on large, irregular flat
            // layouts. The previous 2000-item target left too few tiles for
            // high-core-count machines and made the slowest tile dominate.
            constexpr double kDefaultDensity = 1000.0;
            const char* raw = std::getenv("DAVINCI_BOOLEAN_TILE_DENSITY");
            if (raw == nullptr || *raw == '\0') {
                return kDefaultDensity;
            }
            char* end = nullptr;
            const double value = std::strtod(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(value) ||
                value < 16.0 || value > 1'000'000.0) {
                return kDefaultDensity;
            }
            return value;
        }

        bool consuming_union_enabled() {
            const char* raw = std::getenv("DAVINCI_CONSUMING_UNION");
            return raw == nullptr ||
                   (std::strcmp(raw, "0") != 0 &&
                    std::strcmp(raw, "false") != 0 &&
                    std::strcmp(raw, "off") != 0 &&
                    std::strcmp(raw, "no") != 0);
        }

        class FlatUnionFind {
        public:
            explicit FlatUnionFind(size_t count)
                : parent_(count), size_(count, 1U) {
                std::iota(parent_.begin(), parent_.end(), uint32_t{0});
            }

            uint32_t find(uint32_t value) {
                uint32_t root = value;
                while (parent_[root] != root) {
                    root = parent_[root];
                }
                while (parent_[value] != value) {
                    const uint32_t next = parent_[value];
                    parent_[value] = root;
                    value = next;
                }
                return root;
            }

            void unite(uint32_t first, uint32_t second) {
                uint32_t first_root = find(first);
                uint32_t second_root = find(second);
                if (first_root == second_root) return;
                if (size_[first_root] < size_[second_root]) {
                    std::swap(first_root, second_root);
                }
                parent_[second_root] = first_root;
                size_[first_root] += size_[second_root];
            }

        private:
            std::vector<uint32_t> parent_;
            std::vector<uint32_t> size_;
        };

        bool bounds_overlap(const Rect64& first, const Rect64& second) {
            return !(first.right < second.left || second.right < first.left ||
                     first.bottom < second.top || second.bottom < first.top);
        }

        int singleton_orient_sign(
            const Point64& first,
            const Point64& second,
            const Point64& probe
        ) {
            const __int128 first_x =
                static_cast<__int128>(second.x) - first.x;
            const __int128 first_y =
                static_cast<__int128>(second.y) - first.y;
            const __int128 probe_x =
                static_cast<__int128>(probe.x) - first.x;
            const __int128 probe_y =
                static_cast<__int128>(probe.y) - first.y;
            const __int128 cross = first_x * probe_y - first_y * probe_x;
            return (cross > 0) - (cross < 0);
        }

        bool singleton_point_on_segment(
            const Point64& first,
            const Point64& second,
            const Point64& probe
        ) {
            return probe.x >= std::min(first.x, second.x) &&
                   probe.x <= std::max(first.x, second.x) &&
                   probe.y >= std::min(first.y, second.y) &&
                   probe.y <= std::max(first.y, second.y);
        }

        bool singleton_segments_intersect(
            const Point64& first_a,
            const Point64& first_b,
            const Point64& second_a,
            const Point64& second_b
        ) {
            if (std::max(first_a.x, first_b.x) <
                    std::min(second_a.x, second_b.x) ||
                std::max(second_a.x, second_b.x) <
                    std::min(first_a.x, first_b.x) ||
                std::max(first_a.y, first_b.y) <
                    std::min(second_a.y, second_b.y) ||
                std::max(second_a.y, second_b.y) <
                    std::min(first_a.y, first_b.y)) {
                return false;
            }

            const int first_side_a =
                singleton_orient_sign(first_a, first_b, second_a);
            const int first_side_b =
                singleton_orient_sign(first_a, first_b, second_b);
            const int second_side_a =
                singleton_orient_sign(second_a, second_b, first_a);
            const int second_side_b =
                singleton_orient_sign(second_a, second_b, first_b);
            if (first_side_a == 0 &&
                singleton_point_on_segment(first_a, first_b, second_a)) {
                return true;
            }
            if (first_side_b == 0 &&
                singleton_point_on_segment(first_a, first_b, second_b)) {
                return true;
            }
            if (second_side_a == 0 &&
                singleton_point_on_segment(second_a, second_b, first_a)) {
                return true;
            }
            if (second_side_b == 0 &&
                singleton_point_on_segment(second_a, second_b, first_b)) {
                return true;
            }
            return ((first_side_a > 0) != (first_side_b > 0)) &&
                   ((second_side_a > 0) != (second_side_b > 0));
        }

        bool path_is_simple_for_singleton_passthrough(const Path64& path) {
            constexpr size_t kMaxProvedSimpleVertices = 64;
            const size_t count = path.size();
            if (count < 3U || count > kMaxProvedSimpleVertices) return false;

            for (size_t i = 0; i < count; ++i) {
                const size_t i_next = (i + 1U) % count;
                if (path[i] == path[i_next]) return false;
                for (size_t j = i + 1U; j < count; ++j) {
                    const size_t j_next = (j + 1U) % count;
                    if (i_next == j || j_next == i) continue;
                    if (singleton_segments_intersect(
                            path[i], path[i_next], path[j], path[j_next])) {
                        return false;
                    }
                }
            }
            return true;
        }

        Paths64 execute_consuming_union_direct(
            Paths64&& subject,
            double* ingestion_seconds = nullptr,
            double* execute_seconds = nullptr
        ) {
            const auto ingestion_started = std::chrono::steady_clock::now();
            Clipper64 clipper;
            clipper.PreserveCollinear(false);

            Paths64 batch;
            size_t batch_vertices = 0;
            auto flush_batch = [&]() {
                if (batch.empty()) return;
                clipper.AddSubject(batch);
                Paths64{}.swap(batch);
                batch_vertices = 0;
            };

            for (auto& path : subject) {
                const size_t path_vertices = path.size();
                if (!batch.empty() &&
                    batch_vertices + path_vertices > kConsumingUnionBatchVertices) {
                    flush_batch();
                }
                batch.emplace_back(std::move(path));
                batch_vertices += path_vertices;
                if (batch_vertices >= kConsumingUnionBatchVertices) {
                    flush_batch();
                }
            }
            flush_batch();
            Paths64{}.swap(subject);

            if (ingestion_seconds != nullptr) {
                *ingestion_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - ingestion_started).count();
            }

            const auto execute_started = std::chrono::steady_clock::now();
            Paths64 result;
            clipper.Execute(ClipType::Union, FillRule::NonZero, result);
            remove_collinear_vertices(result);
            if (execute_seconds != nullptr) {
                *execute_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - execute_started).count();
            }
            return result;
        }

        struct CellSpan {
            uint32_t x0 = 0;
            uint32_t y0 = 0;
            uint32_t x1 = 0;
            uint32_t y1 = 0;

            uint64_t references() const {
                return static_cast<uint64_t>(x1 - x0 + 1U) *
                       static_cast<uint64_t>(y1 - y0 + 1U);
            }
        };

        // The cells one ring can reach, as up to four rectangles.
        //
        // A single box is a poor stand-in for a ring with a big hole. A seal
        // ring's box is the whole die, so stamping it puts every path on the
        // layer in one component and forfeits the decomposition entirely --
        // which is exactly what the global_spanning_bbox and pair_budget
        // bail-outs used to do. Punching the largest hole out of the box
        // leaves the band the ring actually occupies.
        struct CellCover {
            CellSpan spans[4];
            uint8_t count = 0;

            void add(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
                if (x0 > x1 || y0 > y1) return;
                spans[count++] = CellSpan{x0, y0, x1, y1};
            }

            uint64_t references() const {
                uint64_t total = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    total += spans[i].references();
                }
                return total;
            }
        };

        bool try_component_union_consuming(
            Paths64& subject,
            const std::vector<int32_t>* owner_idx,
            Paths64& result,
            ComponentUnionStats& stats
        ) {
            const auto clustering_started = std::chrono::steady_clock::now();
            const size_t path_count = subject.size();
            stats.paths = path_count;
            if (path_count <= 1U ||
                path_count >= std::numeric_limits<uint32_t>::max()) {
                stats.decision = "unsupported_count";
                return false;
            }

            std::vector<Rect64> bounds(path_count);
            int64_t global_left = std::numeric_limits<int64_t>::max();
            int64_t global_top = std::numeric_limits<int64_t>::max();
            int64_t global_right = std::numeric_limits<int64_t>::min();
            int64_t global_bottom = std::numeric_limits<int64_t>::min();
            long double extent_sum_x = 0.0L;
            long double extent_sum_y = 0.0L;

#pragma omp parallel for reduction(min:global_left,global_top) \
    reduction(max:global_right,global_bottom) reduction(+:extent_sum_x,extent_sum_y) \
    if(path_count >= 10000U)
            for (int64_t i = 0; i < static_cast<int64_t>(path_count); ++i) {
                const size_t index = static_cast<size_t>(i);
                const Rect64 rect = GetBounds(subject[index]);
                bounds[index] = rect;
                global_left = std::min(global_left, rect.left);
                global_top = std::min(global_top, rect.top);
                global_right = std::max(global_right, rect.right);
                global_bottom = std::max(global_bottom, rect.bottom);
                extent_sum_x += static_cast<long double>(rect.right) -
                                static_cast<long double>(rect.left);
                extent_sum_y += static_cast<long double>(rect.bottom) -
                                static_cast<long double>(rect.top);
            }

            const long double mean_extent = std::max(
                extent_sum_x / static_cast<long double>(path_count),
                extent_sum_y / static_cast<long double>(path_count));
            int64_t cell_size = 1;
            if (std::isfinite(static_cast<double>(mean_extent)) &&
                mean_extent >= 1.0L) {
                const long double capped = std::min(
                    mean_extent + 1.0L,
                    static_cast<long double>(std::numeric_limits<int64_t>::max()));
                cell_size = static_cast<int64_t>(capped);
            }

            auto grid_dimension = [&](int64_t low, int64_t high) -> uint64_t {
                const __int128 span = static_cast<__int128>(high) -
                                      static_cast<__int128>(low);
                return static_cast<uint64_t>(span / cell_size) + 1ULL;
            };

            // A fixed grid puts a 7.9M-path layer at ~11 paths per cell, and
            // the pair budget below then rejects the decomposition outright --
            // trading a few tens of millions of cheap bbox tests for a
            // 1100-second serial union. Size the grid by the path count so
            // occupancy stays near one.
            const size_t max_grid_cells = std::min<size_t>(
                kComponentUnionMaxGridCells,
                std::max<size_t>(1u << 20, 2u * path_count));

            uint64_t columns = grid_dimension(global_left, global_right);
            uint64_t rows = grid_dimension(global_top, global_bottom);
            while (static_cast<unsigned __int128>(columns) * rows >
                       max_grid_cells &&
                   cell_size <= std::numeric_limits<int64_t>::max() / 2) {
                cell_size *= 2;
                columns = grid_dimension(global_left, global_right);
                rows = grid_dimension(global_top, global_bottom);
            }
            if (columns == 0U || rows == 0U ||
                static_cast<unsigned __int128>(columns) * rows >
                    max_grid_cells) {
                stats.decision = "grid_limits";
                return false;
            }

            const size_t cell_count = static_cast<size_t>(columns * rows);
            const auto coordinate = [&](int64_t value, int64_t origin,
                                        uint64_t dimension) -> uint32_t {
                const __int128 delta = static_cast<__int128>(value) -
                                       static_cast<__int128>(origin);
                uint64_t cell = static_cast<uint64_t>(delta / cell_size);
                if (cell >= dimension) cell = dimension - 1U;
                return static_cast<uint32_t>(cell);
            };
            const auto span_for = [&](const Rect64& rect) -> CellSpan {
                return {
                    coordinate(rect.left, global_left, columns),
                    coordinate(rect.top, global_top, rows),
                    coordinate(rect.right, global_left, columns),
                    coordinate(rect.bottom, global_top, rows),
                };
            };

            // A hole ring reaches other geometry only through the ring that
            // owns it, so it is tied to that owner outright and never stamped.
            // Stamping it would undo the point of the cover: a seal ring's
            // hole spans the die just as its outer ring does.
            const bool have_topology =
                owner_idx != nullptr && owner_idx->size() == path_count;
            std::vector<uint8_t> is_hole(path_count, 0U);
            std::vector<int32_t> largest_hole(path_count, -1);
            if (have_topology) {
                const auto box_area = [](const Rect64& r) -> __int128 {
                    return static_cast<__int128>(r.right - r.left) *
                           static_cast<__int128>(r.bottom - r.top);
                };
                for (size_t i = 0; i < path_count; ++i) {
                    const int32_t owner =
                        davinci::geometry::topology::normalize_owner_index(
                            (*owner_idx)[i], path_count, i);
                    if (owner == static_cast<int32_t>(i)) continue;
                    is_hole[i] = 1U;
                    int32_t& best = largest_hole[static_cast<size_t>(owner)];
                    if (best < 0 ||
                        box_area(bounds[i]) >
                            box_area(bounds[static_cast<size_t>(best)])) {
                        best = static_cast<int32_t>(i);
                    }
                }
            }
            stats.holes = static_cast<size_t>(
                std::count(is_hole.begin(), is_hole.end(), uint8_t{1}));

            const auto cover_for = [&](size_t i) -> CellCover {
                const CellSpan span = span_for(bounds[i]);
                CellCover cover;
                const int32_t hole = largest_hole[i];
                if (hole < 0) {
                    cover.add(span.x0, span.y0, span.x1, span.y1);
                    return cover;
                }
                // Drop only the cells the hole covers completely: a shape
                // touching the hole's rim shares a partly-covered cell with
                // this ring and has to stay in the same component.
                const Rect64& box = bounds[static_cast<size_t>(hole)];
                const int64_t ex0 = static_cast<int64_t>(
                    coordinate(box.left, global_left, columns)) + 1;
                const int64_t ey0 = static_cast<int64_t>(
                    coordinate(box.top, global_top, rows)) + 1;
                const int64_t ex1 = static_cast<int64_t>(
                    coordinate(box.right, global_left, columns)) - 1;
                const int64_t ey1 = static_cast<int64_t>(
                    coordinate(box.bottom, global_top, rows)) - 1;
                if (ex0 > ex1 || ey0 > ey1) {
                    cover.add(span.x0, span.y0, span.x1, span.y1);
                    return cover;
                }
                const int64_t sx0 = span.x0;
                const int64_t sy0 = span.y0;
                const int64_t sx1 = span.x1;
                const int64_t sy1 = span.y1;
                const auto emit = [&](int64_t x0, int64_t y0,
                                      int64_t x1, int64_t y1) {
                    if (x0 > x1 || y0 > y1) return;
                    cover.add(static_cast<uint32_t>(x0),
                              static_cast<uint32_t>(y0),
                              static_cast<uint32_t>(x1),
                              static_cast<uint32_t>(y1));
                };
                emit(sx0, sy0, sx1, std::min(sy1, ey0 - 1));
                emit(sx0, std::max(sy0, ey1 + 1), sx1, sy1);
                const int64_t mid_y0 = std::max(sy0, ey0);
                const int64_t mid_y1 = std::min(sy1, ey1);
                emit(sx0, mid_y0, std::min(sx1, ex0 - 1), mid_y1);
                emit(std::max(sx0, ex1 + 1), mid_y0, sx1, mid_y1);
                return cover;
            };

            std::vector<uint32_t> cell_counts(cell_count, 0U);
            std::vector<uint32_t> oversized_paths;
            std::vector<uint8_t> is_oversized(path_count, 0U);
            std::vector<CellCover> covers(path_count);
            uint64_t total_references = 0U;
            for (size_t i = 0; i < path_count; ++i) {
                if (is_hole[i] != 0U) continue;
                covers[i] = cover_for(i);
                const uint64_t references = covers[i].references();
                if (references > kComponentUnionMaxCellsPerPath) {
                    oversized_paths.push_back(static_cast<uint32_t>(i));
                    is_oversized[i] = 1U;
                    covers[i].count = 0U;
                    continue;
                }
                if (total_references + references >
                    kComponentUnionMaxGridReferences) {
                    stats.decision = "grid_reference_limits";
                    return false;
                }
                total_references += references;
                for (uint8_t s = 0; s < covers[i].count; ++s) {
                    const CellSpan& span = covers[i].spans[s];
                    for (uint32_t y = span.y0; y <= span.y1; ++y) {
                        const size_t row_offset = static_cast<size_t>(y) * columns;
                        for (uint32_t x = span.x0; x <= span.x1; ++x) {
                            uint32_t& count = cell_counts[row_offset + x];
                            if (count == std::numeric_limits<uint32_t>::max()) {
                                stats.decision = "cell_occupancy_limits";
                                return false;
                            }
                            ++count;
                        }
                    }
                }
            }
            stats.oversized_paths = oversized_paths.size();
            stats.grid_references = total_references;

            for (const uint32_t index : oversized_paths) {
                const auto& rect = bounds[index];
                if (rect.left <= global_left && rect.top <= global_top &&
                    rect.right >= global_right && rect.bottom >= global_bottom) {
                    stats.decision = "global_spanning_bbox";
                    return false;
                }
            }

            unsigned __int128 projected_checks =
                static_cast<unsigned __int128>(oversized_paths.size()) * path_count;
            for (const uint32_t count : cell_counts) {
                projected_checks +=
                    static_cast<unsigned __int128>(count) * (count - 1U) / 2U;
                if (projected_checks > kComponentUnionMaxPairChecks) {
                    stats.decision = "pair_budget";
                    return false;
                }
            }

            std::vector<uint32_t> cell_offsets(cell_count + 1U, 0U);
            for (size_t cell = 0; cell < cell_count; ++cell) {
                cell_offsets[cell + 1U] = cell_offsets[cell] + cell_counts[cell];
            }
            std::vector<uint32_t> entries(static_cast<size_t>(total_references));
            std::vector<uint32_t> cursor(
                cell_offsets.begin(), cell_offsets.end() - 1);
            for (size_t i = 0; i < path_count; ++i) {
                if (is_hole[i] != 0U || is_oversized[i] != 0U) continue;
                for (uint8_t s = 0; s < covers[i].count; ++s) {
                    const CellSpan& span = covers[i].spans[s];
                    for (uint32_t y = span.y0; y <= span.y1; ++y) {
                        const size_t row_offset = static_cast<size_t>(y) * columns;
                        for (uint32_t x = span.x0; x <= span.x1; ++x) {
                            const size_t cell = row_offset + x;
                            entries[cursor[cell]++] = static_cast<uint32_t>(i);
                        }
                    }
                }
            }
            std::vector<uint32_t>().swap(cursor);

            FlatUnionFind union_find(path_count);
            if (have_topology) {
                for (size_t i = 0; i < path_count; ++i) {
                    if (is_hole[i] == 0U) continue;
                    union_find.unite(
                        static_cast<uint32_t>(i),
                        static_cast<uint32_t>(
                            davinci::geometry::topology::normalize_owner_index(
                                (*owner_idx)[i], path_count, i)));
                }
            }
            uint64_t bbox_pair_checks = 0U;
            for (size_t cell = 0; cell < cell_count; ++cell) {
                const uint32_t begin = cell_offsets[cell];
                const uint32_t end = cell_offsets[cell + 1U];
                for (uint32_t first_at = begin; first_at < end; ++first_at) {
                    const uint32_t first = entries[first_at];
                    for (uint32_t second_at = first_at + 1U;
                         second_at < end; ++second_at) {
                        const uint32_t second = entries[second_at];
                        ++bbox_pair_checks;
                        if (!bounds_overlap(bounds[first], bounds[second])) continue;
                        // Covers are several disjoint rectangles, so the cell
                        // holding the top-left of the two boxes' overlap need
                        // not be one both rings occupy -- deduplicating on it
                        // would drop the pair. unite() is idempotent.
                        union_find.unite(first, second);
                    }
                }
            }

            for (const uint32_t first : oversized_paths) {
                for (uint32_t second = 0; second < path_count; ++second) {
                    if (first == second) continue;
                    // A hole's owner encloses it, so the owner's box catches
                    // anything the hole would have.
                    if (is_hole[second] != 0U) continue;
                    if (is_oversized[second] != 0U && second < first) continue;
                    ++bbox_pair_checks;
                    if (bounds_overlap(bounds[first], bounds[second])) {
                        union_find.unite(first, second);
                    }
                }
            }
            stats.bbox_pair_checks = bbox_pair_checks;

            std::vector<uint32_t> component_sizes(path_count, 0U);
            for (uint32_t i = 0; i < path_count; ++i) {
                ++component_sizes[union_find.find(i)];
            }
            size_t component_count = 0U;
            size_t singleton_count = 0U;
            size_t max_component = 0U;
            for (const uint32_t count : component_sizes) {
                if (count == 0U) continue;
                ++component_count;
                if (count == 1U) ++singleton_count;
                max_component = std::max(max_component, static_cast<size_t>(count));
            }
            stats.components = component_count;
            stats.singletons = singleton_count;
            stats.max_component = max_component;
            if (component_count <= 1U) {
                stats.decision = "single_component";
                return false;
            }
            stats.clustering_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - clustering_started).count();

            std::vector<Rect64>().swap(bounds);
            std::vector<uint32_t>().swap(entries);
            std::vector<uint32_t>().swap(cell_offsets);
            std::vector<uint32_t>().swap(cell_counts);
            std::vector<uint32_t>().swap(oversized_paths);
            std::vector<uint8_t>().swap(is_oversized);

            std::vector<uint8_t> singleton_mode(path_count, 0U);
            uint64_t invalid_singletons = 0U;
#pragma omp parallel for reduction(+:invalid_singletons) if(path_count >= 10000U)
            for (int64_t i = 0; i < static_cast<int64_t>(path_count); ++i) {
                const size_t index = static_cast<size_t>(i);
                if (component_sizes[index] != 1U) continue;
                const auto& path = subject[index];
                const Rect64 rect = GetBounds(path);
                const __int128 width = static_cast<__int128>(rect.right) -
                                       static_cast<__int128>(rect.left);
                const __int128 height = static_cast<__int128>(rect.bottom) -
                                        static_cast<__int128>(rect.top);
                if (path.size() >= 3U && width >= 2 && height >= 2 &&
                    IsPositive(path) &&
                    path_is_simple_for_singleton_passthrough(path)) {
                    singleton_mode[index] = 1U;
                } else {
                    ++invalid_singletons;
                }
            }
            // Only give up when so many singletons need Clipper that the
            // decomposition has stopped buying anything over one global union.
            // A fixed 4096 rejected every large layer outright: gatpoly has
            // 7.0M singletons, and merely a few thousand of them being thin,
            // reversed, or over 64 vertices cost a 1100-second serial union.
            const size_t max_invalid_singletons = std::max<size_t>(
                kComponentUnionMaxSeparateInvalidPaths, path_count / 2U);
            if (invalid_singletons > max_invalid_singletons) {
                stats.decision = "invalid_singleton_budget";
                return false;
            }

#pragma omp parallel for if(path_count >= 10000U)
            for (int64_t i = 0; i < static_cast<int64_t>(path_count); ++i) {
                const size_t index = static_cast<size_t>(i);
                if (singleton_mode[index] != 1U) continue;
                auto& path = subject[index];
                StripDuplicates(path, true);
                path = TrimCollinear(path, false);
                if (path.empty()) singleton_mode[index] = 2U;
            }

            std::vector<uint32_t> root_to_work(
                path_count, std::numeric_limits<uint32_t>::max());
            std::vector<uint32_t> work_roots;
            size_t work_member_count = 0U;
            for (uint32_t root = 0; root < path_count; ++root) {
                const uint32_t count = component_sizes[root];
                if (count == 0U) continue;
                if (count == 1U && singleton_mode[root] != 0U) continue;
                root_to_work[root] = static_cast<uint32_t>(work_roots.size());
                work_roots.push_back(root);
                work_member_count += count;
            }

            std::vector<size_t> work_offsets(work_roots.size() + 1U, 0U);
            for (size_t work = 0; work < work_roots.size(); ++work) {
                work_offsets[work + 1U] = work_offsets[work] +
                    component_sizes[work_roots[work]];
            }
            std::vector<uint32_t> work_members(work_member_count);
            std::vector<uint32_t> work_cursor(work_roots.size(), 0U);
            for (uint32_t i = 0; i < path_count; ++i) {
                const uint32_t root = union_find.find(i);
                const uint32_t work = root_to_work[root];
                if (work == std::numeric_limits<uint32_t>::max()) continue;
                work_members[work_offsets[work] + work_cursor[work]++] = i;
            }
            std::vector<uint32_t>().swap(work_cursor);

            std::vector<Paths64> work_outputs(work_roots.size());
            const int worker_count = static_cast<int>(std::max<size_t>(
                1U,
                std::min<size_t>(
                    static_cast<size_t>(std::max(1, omp_get_max_threads())),
                    work_roots.size())
            ));
#pragma omp parallel for schedule(dynamic, 1) num_threads(worker_count) \
    if(work_roots.size() > 1U)
            for (int64_t work_i = 0;
                 work_i < static_cast<int64_t>(work_roots.size()); ++work_i) {
                const size_t work = static_cast<size_t>(work_i);
                Paths64 component;
                component.reserve(work_offsets[work + 1U] - work_offsets[work]);
                for (size_t at = work_offsets[work];
                     at < work_offsets[work + 1U]; ++at) {
                    component.push_back(std::move(subject[work_members[at]]));
                }
                work_outputs[work] =
                    execute_consuming_union_direct(std::move(component));
            }

            result.clear();
            result.reserve(path_count);
            for (uint32_t root = 0; root < path_count; ++root) {
                if (component_sizes[root] == 0U) continue;
                if (component_sizes[root] == 1U && singleton_mode[root] != 0U) {
                    if (singleton_mode[root] == 1U) {
                        result.push_back(std::move(subject[root]));
                    }
                    continue;
                }
                const uint32_t work = root_to_work[root];
                if (work == std::numeric_limits<uint32_t>::max()) continue;
                for (auto& path : work_outputs[work]) {
                    result.push_back(std::move(path));
                }
            }
            Paths64{}.swap(subject);
            stats.decision = "components";
            return true;
        }

        bool positive_rectangle_bounds(const Path64& path, Rect64& bounds) {
            if (path.size() < 4 || !IsPositive(path)) {
                return false;
            }

            bounds = GetBounds(path);
            const int64_t width = bounds.right - bounds.left;
            const int64_t height = bounds.bottom - bounds.top;
            if (width <= 0 || height <= 0) {
                return false;
            }

            bool saw_nonzero_edge = false;
            __int128 area_twice = 0;
            for (size_t i = 0; i < path.size(); ++i) {
                const auto& a = path[i];
                const auto& b = path[(i + 1) % path.size()];
                const int64_t dx = b.x - a.x;
                const int64_t dy = b.y - a.y;
                if (dx != 0 || dy != 0) {
                    saw_nonzero_edge = true;
                }
                if (dx != 0 && dy != 0) {
                    return false;
                }
                area_twice +=
                    static_cast<__int128>(a.x) * static_cast<__int128>(b.y) -
                    static_cast<__int128>(b.x) * static_cast<__int128>(a.y);
            }

            if (!saw_nonzero_edge) {
                return false;
            }
            if (area_twice < 0) {
                area_twice = -area_twice;
            }
            const __int128 bounds_area_twice =
                static_cast<__int128>(width) * static_cast<__int128>(height) * 2;
            return area_twice == bounds_area_twice;
        }

        bool rectangles_are_pairwise_disjoint(std::vector<Rect64>& rectangles) {
            std::sort(
                rectangles.begin(),
                rectangles.end(),
                [](const Rect64& lhs, const Rect64& rhs) {
                    if (lhs.left != rhs.left) return lhs.left < rhs.left;
                    if (lhs.top != rhs.top) return lhs.top < rhs.top;
                    if (lhs.right != rhs.right) return lhs.right < rhs.right;
                    return lhs.bottom < rhs.bottom;
                }
            );

            // Until an intersection is found, active Y intervals are disjoint.
            // That lets a map keyed by the top coordinate answer each overlap
            // query using only lower_bound and its predecessor.
            std::map<int64_t, int64_t> active_y;
            using Expiry = std::pair<int64_t, int64_t>;  // right, top
            std::priority_queue<Expiry, std::vector<Expiry>, std::greater<Expiry>> expiry;

            for (const auto& rect : rectangles) {
                // Keep rectangles whose right edge equals this left edge:
                // touching boxes are merged by Clipper and cannot use the copy path.
                while (!expiry.empty() && expiry.top().first < rect.left) {
                    active_y.erase(expiry.top().second);
                    expiry.pop();
                }

                auto next = active_y.lower_bound(rect.top);
                if (next != active_y.end() && next->first <= rect.bottom) {
                    return false;
                }
                if (next != active_y.begin()) {
                    const auto prev = std::prev(next);
                    if (prev->second >= rect.top) {
                        return false;
                    }
                }

                active_y.emplace(rect.top, rect.bottom);
                expiry.emplace(rect.right, rect.top);
            }

            return true;
        }

        int orient_sign_i128(const Point64& a, const Point64& b, const Point64& c) {
            const __int128 abx = static_cast<__int128>(b.x) - static_cast<__int128>(a.x);
            const __int128 aby = static_cast<__int128>(b.y) - static_cast<__int128>(a.y);
            const __int128 acx = static_cast<__int128>(c.x) - static_cast<__int128>(a.x);
            const __int128 acy = static_cast<__int128>(c.y) - static_cast<__int128>(a.y);
            const __int128 cross = abx * acy - aby * acx;
            if (cross > 0) return 1;
            if (cross < 0) return -1;
            return 0;
        }

        bool on_segment_i64(const Point64& a, const Point64& b, const Point64& p) {
            return p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x) &&
                   p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
        }

        bool segments_touch_or_intersect_i64(const Point64& a,
                                             const Point64& b,
                                             const Point64& c,
                                             const Point64& d) {
            if (std::max(a.x, b.x) < std::min(c.x, d.x) ||
                std::max(c.x, d.x) < std::min(a.x, b.x) ||
                std::max(a.y, b.y) < std::min(c.y, d.y) ||
                std::max(c.y, d.y) < std::min(a.y, b.y)) {
                return false;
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

        bool rectangle_strictly_inside_path(const Rect64& rect, const Path64& path) {
            const std::array<Point64, 4> corners{
                Point64(rect.left, rect.top),
                Point64(rect.right, rect.top),
                Point64(rect.right, rect.bottom),
                Point64(rect.left, rect.bottom),
            };
            for (const auto& corner : corners) {
                if (PointInPolygon(corner, path) != PointInPolygonResult::IsInside) {
                    return false;
                }
            }

            for (size_t i = 0; i < path.size(); ++i) {
                const auto& a = path[i];
                const auto& b = path[(i + 1) % path.size()];
                for (size_t edge = 0; edge < corners.size(); ++edge) {
                    if (segments_touch_or_intersect_i64(
                            a, b, corners[edge], corners[(edge + 1) % corners.size()])) {
                        return false;
                    }
                }
            }
            return true;
        }

        bool are_disjoint_positive_rectangles_impl(const Paths64& paths) {
            std::vector<Rect64> rectangles;
            rectangles.reserve(paths.size());

            for (const auto& path : paths) {
                Rect64 bounds;
                if (!positive_rectangle_bounds(path, bounds)) {
                    return false;
                }
                rectangles.push_back(bounds);
            }
            return rectangles_are_pairwise_disjoint(rectangles);
        }

        inline ClipType clip_type_for(BooleanOp op) {
            switch (op) {
                case BooleanOp::UNION:
                    return ClipType::Union;
                case BooleanOp::INTERSECTION:
                    return ClipType::Intersection;
                case BooleanOp::DIFFERENCE:
                    return ClipType::Difference;
                case BooleanOp::XOR:
                    return ClipType::Xor;
            }
            return ClipType::Union;
        }

        Paths64 execute_boolean_direct(
            const Paths64& subject,
            const Paths64& clip,
            BooleanOp op
        ) {
            Clipper64 clipper;
            clipper.PreserveCollinear(false);
            clipper.AddSubject(subject);
            clipper.AddClip(clip);

            // Only the geometry is consumed here, so ask Clipper for flat paths:
            // a PolyTree64 would copy every path twice and have its topology
            // discarded on the next line.
            Paths64 result;
            clipper.Execute(clip_type_for(op), FillRule::NonZero, result);
            remove_collinear_vertices(result);
            return result;
        }

        BooleanPathPair execute_andnot_direct(
            const Paths64& subject,
            const Paths64& clip
        ) {
            if (subject.empty()) {
                return {};
            }

            if (clip.empty()) {
                Paths64 not_result = subject;
                remove_collinear_vertices(not_result);
                return {Paths64{}, std::move(not_result)};
            }

            return {
                execute_boolean_direct(subject, clip, BooleanOp::INTERSECTION),
                execute_boolean_direct(subject, clip, BooleanOp::DIFFERENCE)
            };
        }
    }

    Paths64 BooleanEngine::compute_union(const Paths64& subject, const Paths64& clip) {
        return execute_boolean(subject, clip, BooleanOp::UNION);
    }

    Paths64 BooleanEngine::compute_union_consuming(
        Paths64&& subject,
        const std::vector<int32_t>* owner_idx
    ) {
        subject.erase(
            std::remove_if(
                subject.begin(), subject.end(),
                [](const Path64& path) { return path.empty(); }),
            subject.end()
        );
        if (subject.empty()) return {};

        // Preserve the precise small-sloped path and the legacy opt-out.
        if (!consuming_union_enabled() ||
            subject.size() <= kDirectBooleanMaxItems) {
            return execute_boolean(subject, Paths64{}, BooleanOp::UNION);
        }

        const bool profile =
            env_flag_enabled("DAVINCI_COMPONENT_UNION_PROFILE");
        const auto total_started = std::chrono::steady_clock::now();
        ComponentUnionStats stats;
        Paths64 component_result;
        if (try_component_union_consuming(
                subject, owner_idx, component_result, stats)) {
            if (profile) {
                const double total_seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - total_started).count();
                std::fprintf(
                    stdout,
                    "COMPONENT_UNION|paths=%zu|decision=%s|components=%zu|"
                    "singletons=%zu|max_component=%zu|oversized=%zu|holes=%zu|"
                    "grid_references=%llu|bbox_checks=%llu|"
                    "cluster_seconds=%.6f|total_seconds=%.6f\n",
                    stats.paths, stats.decision, stats.components,
                    stats.singletons, stats.max_component,
                    stats.oversized_paths, stats.holes,
                    static_cast<unsigned long long>(stats.grid_references),
                    static_cast<unsigned long long>(stats.bbox_pair_checks),
                    stats.clustering_seconds, total_seconds
                );
                std::fflush(stdout);
            }
            return component_result;
        }

        stats.clustering_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - total_started).count();
        double ingestion_seconds = 0.0;
        double execute_seconds = 0.0;
        Paths64 result = execute_consuming_union_direct(
            std::move(subject), &ingestion_seconds, &execute_seconds);
        if (profile) {
            const double total_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - total_started).count();
            std::fprintf(
                stdout,
                "COMPONENT_UNION|paths=%zu|decision=%s|components=%zu|"
                "singletons=%zu|max_component=%zu|oversized=%zu|holes=%zu|"
                "grid_references=%llu|bbox_checks=%llu|"
                "cluster_seconds=%.6f|ingestion_seconds=%.6f|"
                "execute_seconds=%.6f|total_seconds=%.6f\n",
                stats.paths, stats.decision, stats.components,
                stats.singletons, stats.max_component,
                stats.oversized_paths, stats.holes,
                static_cast<unsigned long long>(stats.grid_references),
                static_cast<unsigned long long>(stats.bbox_pair_checks),
                stats.clustering_seconds, ingestion_seconds,
                execute_seconds, total_seconds
            );
            std::fflush(stdout);
        }
        return result;
    }

    bool BooleanEngine::normalize_disjoint_positive_rectangles(Paths64& paths) {
        if (!are_disjoint_positive_rectangles_impl(paths)) {
            return false;
        }
        remove_collinear_vertices(paths);
        return true;
    }

    bool BooleanEngine::normalize_disjoint_rectangles_inside_single_hole(
        LayerPolygons& layer
    ) {
        const size_t path_count = layer.paths.size();
        if (path_count < 3 || !layer.has_valid_topology()) {
            return false;
        }

        // The accepted topology has exactly one ring that belongs to another
        // positive body: the frame's hole. Positive islands geometrically
        // nested inside that hole may also have parent_idx >= 0, but remain
        // self-owned, so owner_idx (not parent_idx) is the reliable cheap
        // discriminator. Discover the hole before allocating rectangle storage
        // or walking any vertices, then get the outer frame from its parent.
        size_t hole = path_count;
        for (size_t i = 0; i < path_count; ++i) {
            if (layer.owner_idx[i] == static_cast<int32_t>(i)) {
                continue;
            }
            if (hole != path_count) {
                return false;
            }
            hole = i;
        }
        if (hole == path_count) {
            return false;
        }

        const int32_t outer_idx = layer.parent_idx[hole];
        if (outer_idx < 0 || static_cast<size_t>(outer_idx) >= path_count) {
            return false;
        }
        const size_t outer = static_cast<size_t>(outer_idx);
        if (outer == hole ||
            layer.parent_idx[outer] >= 0 ||
            layer.parent_idx[hole] != outer_idx ||
            layer.owner_idx[outer] != outer_idx ||
            layer.owner_idx[hole] != outer_idx) {
            return false;
        }

        std::vector<Rect64> rectangles;
        rectangles.reserve(path_count - 2);
        Rect64 rectangle_extent;
        bool have_rectangle_extent = false;

        for (size_t i = 0; i < path_count; ++i) {
            if (i == outer || i == hole) {
                continue;
            }
            Rect64 bounds;
            if (layer.owner_idx[i] != static_cast<int32_t>(i) ||
                !positive_rectangle_bounds(layer.paths[i], bounds)) {
                return false;
            }
            rectangles.push_back(bounds);
            if (!have_rectangle_extent) {
                rectangle_extent = bounds;
                have_rectangle_extent = true;
            } else {
                rectangle_extent.left = std::min(rectangle_extent.left, bounds.left);
                rectangle_extent.top = std::min(rectangle_extent.top, bounds.top);
                rectangle_extent.right = std::max(rectangle_extent.right, bounds.right);
                rectangle_extent.bottom = std::max(rectangle_extent.bottom, bounds.bottom);
            }
        }

        if (!have_rectangle_extent) {
            return false;
        }
        if (!rectangles_are_pairwise_disjoint(rectangles)) {
            return false;
        }

        if (!IsPositive(layer.paths[outer]) || IsPositive(layer.paths[hole]) ||
            !rectangle_strictly_inside_path(rectangle_extent, layer.paths[hole])) {
            return false;
        }

        remove_collinear_vertices(layer.paths);
        return true;
    }

    Paths64 BooleanEngine::compute_intersection(const Paths64& subject, const Paths64& clip) {
        return execute_boolean(subject, clip, BooleanOp::INTERSECTION);
    }

    Paths64 BooleanEngine::compute_difference(
        const Paths64& subject,
        const Paths64& clip,
        bool* output_has_self_topology
    ) {
        if (output_has_self_topology) {
            *output_has_self_topology = false;
        }

        if (clip.empty() && subject.size() > kDirectBooleanMaxItems &&
            are_disjoint_positive_rectangles_impl(subject)) {
            Paths64 result = subject;
            remove_collinear_vertices(result);
            if (output_has_self_topology) {
                *output_has_self_topology = true;
            }
            return result;
        }

        return execute_boolean(subject, clip, BooleanOp::DIFFERENCE);
    }

    Paths64 BooleanEngine::compute_xor(const Paths64& subject, const Paths64& clip) {
        return execute_boolean(subject, clip, BooleanOp::XOR);
    }

    std::pair<Paths64, Paths64> BooleanEngine::compute_andnot(
        const Paths64& subject,
        const Paths64& clip
    ) {
        return execute_andnot(subject, clip);
    }

    namespace {
        struct BBox64 {
            int64_t min_x = 0;
            int64_t min_y = 0;
            int64_t max_x = 0;
            int64_t max_y = 0;
            bool valid = false;
        };

        struct GroupPointGrid {
            int64_t min_x = 0;
            int64_t min_y = 0;
            int64_t max_x = 0;
            int64_t max_y = 0;
            int64_t cell_size = 1;
            int nx = 1;
            int ny = 1;
            std::vector<std::vector<size_t>> cells;
            const std::vector<size_t>* path_indices = nullptr;

            void build(
                const std::vector<size_t>& indices,
                const std::vector<BBox64>& bboxes) {
                path_indices = &indices;
                bool has_any = false;
                int64_t gmin_x = std::numeric_limits<int64_t>::max();
                int64_t gmin_y = std::numeric_limits<int64_t>::max();
                int64_t gmax_x = std::numeric_limits<int64_t>::min();
                int64_t gmax_y = std::numeric_limits<int64_t>::min();

                for (size_t i = 0; i < indices.size(); ++i) {
                    const size_t path_idx = indices[i];
                    if (path_idx >= bboxes.size()) continue;
                    const auto& bb = bboxes[path_idx];
                    if (!bb.valid) continue;
                    if (!has_any) {
                        has_any = true;
                        gmin_x = bb.min_x;
                        gmin_y = bb.min_y;
                        gmax_x = bb.max_x;
                        gmax_y = bb.max_y;
                    } else {
                        gmin_x = std::min(gmin_x, bb.min_x);
                        gmin_y = std::min(gmin_y, bb.min_y);
                        gmax_x = std::max(gmax_x, bb.max_x);
                        gmax_y = std::max(gmax_y, bb.max_y);
                    }
                }

                if (!has_any) {
                    min_x = min_y = max_x = max_y = 0;
                    cell_size = 1;
                    nx = ny = 1;
                    cells.assign(1, {});
                    return;
                }

                min_x = gmin_x;
                min_y = gmin_y;
                max_x = gmax_x;
                max_y = gmax_y;

                const int64_t span_x = std::max<int64_t>(1, max_x - min_x + 1);
                const int64_t span_y = std::max<int64_t>(1, max_y - min_y + 1);
                const int64_t n = static_cast<int64_t>(indices.size());
                const int64_t target_cells = std::max<int64_t>(
                    64, std::min<int64_t>(16384, n * 2)
                );
                const double area = static_cast<double>(span_x) * static_cast<double>(span_y);
                double cell = std::sqrt(area / static_cast<double>(target_cells));
                if (!std::isfinite(cell) || cell < 1.0) cell = 1.0;
                cell_size = static_cast<int64_t>(std::ceil(cell));
                if (cell_size < 1) cell_size = 1;

                nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
                constexpr int64_t kMaxCells = 262144;
                while (static_cast<int64_t>(nx) * static_cast<int64_t>(ny) > kMaxCells) {
                    cell_size *= 2;
                    nx = std::max<int>(1, static_cast<int>((span_x + cell_size - 1) / cell_size));
                    ny = std::max<int>(1, static_cast<int>((span_y + cell_size - 1) / cell_size));
                }

                cells.assign(static_cast<size_t>(nx) * static_cast<size_t>(ny), {});
                for (size_t local_pos = 0; local_pos < indices.size(); ++local_pos) {
                    const size_t path_idx = indices[local_pos];
                    if (path_idx >= bboxes.size()) continue;
                    const auto& bb = bboxes[path_idx];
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
                            cells[static_cast<size_t>(row_base + gx)].push_back(local_pos);
                        }
                    }
                }
            }

            void query_point(int64_t x, int64_t y, std::vector<size_t>& out_local_pos) const {
                out_local_pos.clear();
                if (cells.empty()) return;
                if (x < min_x || y < min_y || x > max_x || y > max_y) return;
                int gx = static_cast<int>((x - min_x) / cell_size);
                int gy = static_cast<int>((y - min_y) / cell_size);
                gx = std::max(0, std::min(gx, nx - 1));
                gy = std::max(0, std::min(gy, ny - 1));
                out_local_pos = cells[static_cast<size_t>(gy * nx + gx)];
            }
        };

        std::vector<BBox64> build_bboxes(const Paths64& paths) {
            std::vector<BBox64> out(paths.size(), BBox64{});
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto& p = paths[i];
                if (p.size() < 3) continue;
                const auto r = GetBounds(p);
                out[i] = BBox64{r.left, r.top, r.right, r.bottom, true};
            }
            return out;
        }

        int32_t map_point_to_group_from_grid(
            const Point64& probe,
            const Paths64& paths,
            const std::vector<size_t>& path_indices,
            const std::vector<int32_t>& ring_to_group,
            const GroupPointGrid& grid,
            std::vector<size_t>& candidate_local,
            std::vector<int32_t>& groups,
            std::vector<int32_t>& winding,
            std::vector<uint8_t>& on_edge) {
            grid.query_point(probe.x, probe.y, candidate_local);
            if (candidate_local.empty()) return -1;
            groups.clear();
            winding.clear();
            on_edge.clear();
            for (size_t local_pos : candidate_local) {
                if (local_pos >= path_indices.size()) continue;
                const size_t path_idx = path_indices[local_pos];
                if (path_idx >= paths.size() || path_idx >= ring_to_group.size()) continue;
                const int32_t gid = ring_to_group[path_idx];
                if (gid < 0) continue;
                const auto pip = PointInPolygon(probe, paths[path_idx]);
                if (pip == PointInPolygonResult::IsOutside) continue;

                size_t slot = 0;
                for (; slot < groups.size(); ++slot) {
                    if (groups[slot] == gid) break;
                }
                if (slot == groups.size()) {
                    groups.push_back(gid);
                    winding.push_back(0);
                    on_edge.push_back(0);
                }
                if (pip == PointInPolygonResult::IsOn) {
                    on_edge[slot] = 1;
                }
                winding[slot] += IsPositive(paths[path_idx]) ? 1 : -1;
            }

            for (size_t i = 0; i < groups.size(); ++i) {
                if (winding[i] != 0 || on_edge[i] != 0) return groups[i];
            }
            return -1;
        }

        int32_t map_fragment_to_group_from_grid(
            const Path64& fragment,
            const Paths64& paths,
            const std::vector<size_t>& path_indices,
            const std::vector<int32_t>& ring_to_group,
            const GroupPointGrid& grid,
            std::vector<size_t>& candidate_local,
            std::vector<int32_t>& groups,
            std::vector<int32_t>& winding,
            std::vector<uint8_t>& on_edge) {
            if (fragment.empty()) return -1;

            int32_t gid = map_point_to_group_from_grid(
                fragment[0], paths, path_indices, ring_to_group, grid,
                candidate_local, groups, winding, on_edge
            );
            if (gid >= 0) return gid;

            const size_t probe_count = std::min<size_t>(fragment.size(), 4u);
            for (size_t i = 1; i < probe_count; ++i) {
                gid = map_point_to_group_from_grid(
                    fragment[i], paths, path_indices, ring_to_group, grid,
                    candidate_local, groups, winding, on_edge
                );
                if (gid >= 0) return gid;
            }

            if (fragment.size() >= 2) {
                const auto& p0 = fragment[0];
                const auto& p1 = fragment[1];
                Point64 mid((p0.x + p1.x) / 2, (p0.y + p1.y) / 2);
                gid = map_point_to_group_from_grid(
                    mid, paths, path_indices, ring_to_group, grid,
                    candidate_local, groups, winding, on_edge
                );
            }
            return gid;
        }
    } // namespace

    std::vector<uint64_t> BooleanEngine::compute_intersection_group_pairs(
        const Paths64& subject,
        const Paths64& clip,
        const std::vector<int32_t>& subject_ring_to_group,
        const std::vector<int32_t>& clip_ring_to_group) {
        if (subject.empty() || clip.empty()) return {};

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
#pragma omp parallel reduction(min : min_x, min_y) reduction(max : max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
#pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    const auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);
        if (min_x > max_x || min_y > max_y) return {};

        const size_t total_items = subject.size() + clip.size();
        double target_num_tiles = static_cast<double>(total_items) / 2000.0;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;
        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
#pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[static_cast<size_t>(r * cols + c)].init(
                    min_x + c * tile_dim,
                    min_y + r * tile_dim,
                    tile_dim,
                    tile_dim
                );
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        const auto subject_bboxes = build_bboxes(subject);
        const auto clip_bboxes = build_bboxes(clip);

        const int num_threads = std::max(1, omp_get_max_threads());
        std::vector<std::vector<uint64_t>> tls_pairs(static_cast<size_t>(num_threads));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& local_pairs = tls_pairs[static_cast<size_t>(tid)];
            std::vector<size_t> subj_candidates;
            std::vector<size_t> clip_candidates;
            std::vector<int32_t> group_buf;
            std::vector<int32_t> winding_buf;
            std::vector<uint8_t> on_edge_buf;

#pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < static_cast<int64_t>(tiles.size()); ++i) {
                const auto& tile = tiles[static_cast<size_t>(i)];
                if (tile.subj_indices.empty() || tile.clip_indices.empty()) continue;

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) {
                        if (idx < src.size()) dst.push_back(src[idx]);
                    }
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));
                if (s_local.empty() || c_local.empty()) continue;

                Clipper64 c;
                c.PreserveCollinear(false);
                c.AddSubject(s_local);
                c.AddClip(c_local);
                Paths64 intersection_paths;
                c.Execute(ClipType::Intersection, FillRule::NonZero, intersection_paths);
                if (intersection_paths.empty()) continue;

                GroupPointGrid subj_grid;
                GroupPointGrid clip_grid;
                subj_grid.build(tile.subj_indices, subject_bboxes);
                clip_grid.build(tile.clip_indices, clip_bboxes);

                for (const auto& frag : intersection_paths) {
                    if (frag.size() < 3) continue;
                    const int32_t sg = map_fragment_to_group_from_grid(
                        frag,
                        subject,
                        tile.subj_indices,
                        subject_ring_to_group,
                        subj_grid,
                        subj_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    const int32_t cg = map_fragment_to_group_from_grid(
                        frag,
                        clip,
                        tile.clip_indices,
                        clip_ring_to_group,
                        clip_grid,
                        clip_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    if (sg < 0 || cg < 0) continue;
                    const uint64_t key =
                        (static_cast<uint64_t>(static_cast<uint32_t>(sg)) << 32) |
                        static_cast<uint32_t>(cg);
                    local_pairs.push_back(key);
                }
            }
        }

        std::vector<uint64_t> pairs;
        size_t total = 0;
        for (auto& lp : tls_pairs) {
            if (!lp.empty()) {
                std::sort(lp.begin(), lp.end());
                lp.erase(std::unique(lp.begin(), lp.end()), lp.end());
                total += lp.size();
            }
        }
        pairs.reserve(total);
        for (auto& lp : tls_pairs) {
            pairs.insert(pairs.end(), lp.begin(), lp.end());
        }
        if (!pairs.empty()) {
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        }
        return pairs;
    }

    std::vector<int32_t> BooleanEngine::compute_difference_subject_groups(
        const Paths64& subject,
        const Paths64& clip,
        const std::vector<int32_t>& subject_ring_to_group) {
        if (subject.empty()) return {};

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
#pragma omp parallel reduction(min : min_x, min_y) reduction(max : max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
#pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    const auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);
        if (min_x > max_x || min_y > max_y) return {};

        const size_t total_items = subject.size() + clip.size();
        double target_num_tiles = static_cast<double>(total_items) / 2000.0;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;
        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
#pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[static_cast<size_t>(r * cols + c)].init(
                    min_x + c * tile_dim,
                    min_y + r * tile_dim,
                    tile_dim,
                    tile_dim
                );
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        const auto subject_bboxes = build_bboxes(subject);

        const int num_threads = std::max(1, omp_get_max_threads());
        std::vector<std::vector<int32_t>> tls_groups(static_cast<size_t>(num_threads));

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& local_groups = tls_groups[static_cast<size_t>(tid)];
            std::vector<size_t> subj_candidates;
            std::vector<int32_t> group_buf;
            std::vector<int32_t> winding_buf;
            std::vector<uint8_t> on_edge_buf;

#pragma omp for schedule(dynamic)
            for (int64_t i = 0; i < static_cast<int64_t>(tiles.size()); ++i) {
                const auto& tile = tiles[static_cast<size_t>(i)];
                if (tile.subj_indices.empty()) continue;

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) {
                        if (idx < src.size()) dst.push_back(src[idx]);
                    }
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                if (s_local.empty()) continue;
                Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));

                Clipper64 c;
                c.PreserveCollinear(false);
                c.AddSubject(s_local);
                c.AddClip(c_local);
                Paths64 diff_paths;
                c.Execute(ClipType::Difference, FillRule::NonZero, diff_paths);
                if (diff_paths.empty()) continue;

                GroupPointGrid subj_grid;
                subj_grid.build(tile.subj_indices, subject_bboxes);

                for (const auto& frag : diff_paths) {
                    if (frag.size() < 3) continue;
                    const int32_t sg = map_fragment_to_group_from_grid(
                        frag,
                        subject,
                        tile.subj_indices,
                        subject_ring_to_group,
                        subj_grid,
                        subj_candidates,
                        group_buf,
                        winding_buf,
                        on_edge_buf
                    );
                    if (sg >= 0) local_groups.push_back(sg);
                }
            }
        }

        std::vector<int32_t> groups;
        size_t total = 0;
        for (auto& lg : tls_groups) {
            if (!lg.empty()) {
                std::sort(lg.begin(), lg.end());
                lg.erase(std::unique(lg.begin(), lg.end()), lg.end());
                total += lg.size();
            }
        }
        groups.reserve(total);
        for (auto& lg : tls_groups) {
            groups.insert(groups.end(), lg.begin(), lg.end());
        }
        if (!groups.empty()) {
            std::sort(groups.begin(), groups.end());
            groups.erase(std::unique(groups.begin(), groups.end()), groups.end());
        }
        return groups;
    }

    void BooleanEngine::bin_paths(
        const Paths64& paths,
        std::vector<BooleanTile>& tiles,
        int cols, int rows,
        int64_t grid_min_x, int64_t grid_min_y,
        int64_t tile_w, int64_t tile_h,
        bool is_clip_set
    ) {
        const int thread_capacity = omp_get_max_threads();
        int num_threads = 1;
        size_t num_tiles = tiles.size();
        std::vector<std::vector<std::vector<size_t>>> tls_bins(thread_capacity);
        
        #pragma omp parallel
        {
            // A runtime thread limit may admit fewer workers than requested.
            #pragma omp single
            num_threads = omp_get_num_threads();
            int tid = omp_get_thread_num();
            tls_bins[tid].resize(num_tiles);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < paths.size(); ++i) {
                const auto& path = paths[i];
                auto r = GetBounds(path);

                // Clamped to the grid before anything is narrowed to int.
                using davinci::common::clamped_cell_index;
                const auto ncols = static_cast<uint64_t>(cols);
                const auto nrows = static_cast<uint64_t>(rows);
                const auto edge_x = static_cast<uint64_t>(tile_w);
                const auto edge_y = static_cast<uint64_t>(tile_h);
                const int c1 = static_cast<int>(clamped_cell_index(r.left, grid_min_x, edge_x, ncols));
                const int c2 = static_cast<int>(clamped_cell_index(r.right, grid_min_x, edge_x, ncols));
                const int r1 = static_cast<int>(clamped_cell_index(r.top, grid_min_y, edge_y, nrows));
                const int r2 = static_cast<int>(clamped_cell_index(r.bottom, grid_min_y, edge_y, nrows));

                for (int row = r1; row <= r2; ++row) {
                    for (int col = c1; col <= c2; ++col) {
                        tls_bins[tid][row * cols + col].push_back(i);
                    }
                }
            }
        }

        #pragma omp parallel for schedule(static)
        for (size_t t = 0; t < num_tiles; ++t) {
            auto& tile = tiles[t];
            auto& target_vec = is_clip_set ? tile.clip_indices : tile.subj_indices;
            for (int tid = 0; tid < num_threads; ++tid) {
                const auto& local = tls_bins[tid][t];
                if (!local.empty()) target_vec.insert(target_vec.end(), local.begin(), local.end());
            }
        }
    }

    std::pair<Paths64, Paths64> BooleanEngine::execute_andnot(
        const Paths64& subject,
        const Paths64& clip
    ) {
        if (subject.empty()) {
            return {};
        }
        if (clip.empty()) {
            return execute_andnot_direct(subject, clip);
        }

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
            #pragma omp parallel reduction(min: min_x, min_y) reduction(max: max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
                #pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    auto r = GetBounds(p[i]);
                    if (r.left < l_min_x) l_min_x = r.left;
                    if (r.top < l_min_y) l_min_y = r.top;
                    if (r.right > l_max_x) l_max_x = r.right;
                    if (r.bottom > l_max_y) l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x);
                min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x);
                max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);

        if (min_x > max_x) {
            return {};
        }

        size_t total_items = subject.size() + clip.size();

        if (total_items <= kDirectBooleanMaxItems) {
            return execute_andnot_direct(subject, clip);
        }

        double density_target = 2000.0;
        double target_num_tiles = static_cast<double>(total_items) / density_target;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;

        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
        #pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[r * cols + c].init(min_x + c * tile_dim, min_y + r * tile_dim, tile_dim, tile_dim);
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        int num_threads = omp_get_max_threads();

        std::pair<Paths64, Paths64> final_results;
        {
            PolygonHealer and_healer(num_threads);
            PolygonHealer not_healer(num_threads);
            std::vector<Paths64> and_stable_results(num_threads);
            std::vector<Paths64> not_stable_results(num_threads);

            #pragma omp parallel for schedule(dynamic)
            for (size_t i = 0; i < tiles.size(); ++i) {
                auto& tile = tiles[i];
                if (tile.subj_indices.empty()) continue;

                int tid = omp_get_thread_num();

                Path64 tile_path_exact;
                tile_path_exact.reserve(4);
                tile_path_exact.emplace_back(tile.min_x, tile.min_y);
                tile_path_exact.emplace_back(tile.max_x, tile.min_y);
                tile_path_exact.emplace_back(tile.max_x, tile.max_y);
                tile_path_exact.emplace_back(tile.min_x, tile.max_y);

                const int64_t kSafetyMargin = 4096;
                Rect64 tile_rect_buffered(
                    tile.min_x - kSafetyMargin,
                    tile.min_y - kSafetyMargin,
                    tile.max_x + kSafetyMargin,
                    tile.max_y + kSafetyMargin
                );

                auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                    Paths64 dst;
                    dst.reserve(indices.size());
                    for (size_t idx : indices) dst.push_back(src[idx]);
                    return dst;
                };

                Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
                if (s_local.empty()) continue;

                Paths64 c_local;
                if (!tile.clip_indices.empty()) {
                    c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));
                }

                auto clip_paths_to_tile = [&](Paths64&& intermediate, LayerPolygons& out_layer) {
                    if (intermediate.empty()) return;
                    Clipper64 tile_clipper;
                    tile_clipper.PreserveCollinear(false);
                    tile_clipper.AddSubject(intermediate);
                    tile_clipper.AddClip({tile_path_exact});
                    // consume_output reads out_layer.paths only.
                    tile_clipper.Execute(
                        ClipType::Intersection,
                        FillRule::NonZero,
                        out_layer.paths
                    );
                };

                auto consume_output = [&](LayerPolygons& final_layer,
                                          Paths64& stable_paths,
                                          PolygonHealer& healer) {
                    if (final_layer.paths.empty()) return;

                    PolygonProcessResult tile_result;
                    LayerPolygons frac_layer;
                    frac_layer.layer_key = 0;

                    for (auto& poly : final_layer.paths) {
                        bool is_fractured = false;
                        for (const auto& pt : poly) {
                            if (pt.x <= tile.min_x || pt.x >= tile.max_x ||
                                pt.y <= tile.min_y || pt.y >= tile.max_y) {
                                is_fractured = true;
                                break;
                            }
                        }

                        if (is_fractured) {
                            frac_layer.paths.push_back(std::move(poly));
                        } else {
                            StripDuplicates(poly, true);
                            Path64 clean_poly = TrimCollinear(poly, false);
                            if (!clean_poly.empty()) {
                                stable_paths.push_back(std::move(clean_poly));
                            }
                        }
                    }

                    if (!frac_layer.paths.empty()) {
                        tile_result.fractured_layers.push_back(std::move(frac_layer));
                        healer.add_tile_result(tile_result, tid);
                    }
                };

                LayerPolygons and_final_layer;
                and_final_layer.layer_key = 0;
                LayerPolygons not_final_layer;
                not_final_layer.layer_key = 0;

                if (c_local.empty()) {
                    clip_paths_to_tile(std::move(s_local), not_final_layer);
                } else {
                    auto execute_local_boolean = [&](BooleanOp op, LayerPolygons& out_layer) {
                        Clipper64 c1;
                        c1.PreserveCollinear(false);
                        c1.AddSubject(s_local);
                        c1.AddClip(c_local);
                        Paths64 intermediate;
                        c1.Execute(clip_type_for(op), FillRule::NonZero, intermediate);
                        clip_paths_to_tile(std::move(intermediate), out_layer);
                    };

                    execute_local_boolean(BooleanOp::INTERSECTION, and_final_layer);
                    execute_local_boolean(BooleanOp::DIFFERENCE, not_final_layer);
                }

                consume_output(and_final_layer, and_stable_results[tid], and_healer);
                consume_output(not_final_layer, not_stable_results[tid], not_healer);

                tile.subj_indices.clear();
                tile.clip_indices.clear();
            }

            auto finalize_output = [](std::vector<Paths64>& stable_results, PolygonHealer& healer) {
                Paths64 final_result;
                auto healed_layers = healer.heal();

                for (auto& l : healed_layers) {
                    if (l.paths.empty()) continue;
                    l.paths = SimplifyPaths(l.paths, 2.0, true);
                    for (auto& p : l.paths) {
                        StripDuplicates(p, true);
                        p = TrimCollinear(p, false);
                    }
                }

                size_t count = 0;
                for (const auto& s : stable_results) count += s.size();
                for (const auto& l : healed_layers) count += l.paths.size();
                final_result.reserve(count);

                for (auto& s : stable_results) {
                    final_result.insert(final_result.end(), s.begin(), s.end());
                }
                for (auto& l : healed_layers) {
                    final_result.insert(final_result.end(), l.paths.begin(), l.paths.end());
                }

                remove_collinear_vertices(final_result);
                return final_result;
            };

            final_results.first = finalize_output(and_stable_results, and_healer);
            final_results.second = finalize_output(not_stable_results, not_healer);
        }

        return final_results;
    }

    Paths64 BooleanEngine::execute_boolean(const Paths64& subject, const Paths64& clip, BooleanOp op) {
        if (op == BooleanOp::XOR && !subject.empty() && !clip.empty()) {
            const auto a = GetBounds(subject), b = GetBounds(clip);
            if (a.right < b.left || b.right < a.left || a.bottom < b.top || b.bottom < a.top) {
                // Disjoint operands have no common material. Use the union's
                // crossing rounding for each operand's own overlapping rings.
                return execute_boolean(subject, clip, BooleanOp::UNION);
            }
        }
        if (op == BooleanOp::DIFFERENCE) {
            if (subject.empty()) {
                return {};
            }
            if (clip.empty()) {
                return execute_boolean_direct(subject, clip, op);
            }
        }

        if (subject.empty() && clip.empty()) return {};
        if (subject.empty() || clip.empty()) {
            // the sloped-union precise gate below must also cover the
            // one-operand merge case (e.g. self-merge of marker layers)
            if (op != BooleanOp::UNION ||
                subject.size() + clip.size() > kDirectBooleanMaxItems ||
                !(paths_have_sloped_edges(subject) || paths_have_sloped_edges(clip))) {
                return execute_boolean_direct(subject, clip, op);
            }
        }

        if (op == BooleanOp::UNION &&
            subject.size() + clip.size() <= kDirectBooleanMaxItems &&
            (paths_have_sloped_edges(subject) || paths_have_sloped_edges(clip))) {
            Paths64 all;
            all.reserve(subject.size() + clip.size());
            all.insert(all.end(), subject.begin(), subject.end());
            all.insert(all.end(), clip.begin(), clip.end());
            Paths64 result = precise_union_paths(all);
            // The reference's merged answer has no sub-DBU overhang at a
            // sloped crossing (union_snap_rounding.hpp); without this pass
            // they survive rounding as half-DBU^2 spikes (gf180 SB.14a).
            collapse_subpixel_union_overhangs(all, result);
            remove_collinear_vertices(result);
            return result;
        }

        int64_t min_x = std::numeric_limits<int64_t>::max();
        int64_t min_y = std::numeric_limits<int64_t>::max();
        int64_t max_x = std::numeric_limits<int64_t>::min();
        int64_t max_y = std::numeric_limits<int64_t>::min();

        auto update_bbox = [&](const Paths64& p) {
            #pragma omp parallel reduction(min: min_x, min_y) reduction(max: max_x, max_y)
            {
                int64_t l_min_x = min_x, l_min_y = min_y, l_max_x = max_x, l_max_y = max_y;
                #pragma omp for nowait
                for (size_t i = 0; i < p.size(); ++i) {
                    auto r = GetBounds(p[i]);
                    if (r.left < l_min_x)
                        l_min_x = r.left;
                    if (r.top < l_min_y)
                        l_min_y = r.top;
                    if (r.right > l_max_x)
                        l_max_x = r.right;
                    if (r.bottom > l_max_y)
                        l_max_y = r.bottom;
                }
                min_x = std::min(min_x, l_min_x); min_y = std::min(min_y, l_min_y);
                max_x = std::max(max_x, l_max_x); max_y = std::max(max_y, l_max_y);
            }
        };
        update_bbox(subject);
        update_bbox(clip);

        if (min_x > max_x) return {}; 

        size_t total_items = subject.size() + clip.size();

        if (op != BooleanOp::XOR && total_items <= kDirectBooleanMaxItems) {
            return execute_boolean_direct(subject, clip, op);
        }

        const double density_target = boolean_tile_density();
        double target_num_tiles = (double)total_items / density_target;
        if (target_num_tiles < 1.0) target_num_tiles = 1.0;

        const TileLayout layout = choose_tile_layout(min_x, min_y, max_x, max_y, target_num_tiles);
        const int64_t tile_dim = layout.tile_dim;
        const int cols = layout.cols;
        const int rows = layout.rows;

        std::vector<BooleanTile> tiles(static_cast<size_t>(cols) * static_cast<size_t>(rows));
        #pragma omp parallel for collapse(2)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                tiles[r * cols + c].init(min_x + c * tile_dim, min_y + r * tile_dim, tile_dim, tile_dim);
            }
        }

        bin_paths(subject, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, false);
        bin_paths(clip, tiles, cols, rows, min_x, min_y, tile_dim, tile_dim, true);

        int num_threads = omp_get_max_threads();

        PolygonHealer healer(num_threads);
        std::vector<Paths64> stable_results(num_threads);

        #pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < tiles.size(); ++i) {
            auto& tile = tiles[i];

            if (tile.subj_indices.empty() && tile.clip_indices.empty()) continue;

            if (op == BooleanOp::INTERSECTION) {
                if (tile.subj_indices.empty() || tile.clip_indices.empty()) continue;
            }

            if (op == BooleanOp::DIFFERENCE) {
                if (tile.subj_indices.empty()) continue;
            }

            int tid = omp_get_thread_num();

            Path64 tile_path_exact;
            tile_path_exact.reserve(4);
            tile_path_exact.emplace_back(tile.min_x, tile.min_y);
            tile_path_exact.emplace_back(tile.max_x, tile.min_y);
            tile_path_exact.emplace_back(tile.max_x, tile.max_y);
            tile_path_exact.emplace_back(tile.min_x, tile.max_y);

            const int64_t kSafetyMargin = 4096;
            Rect64 tile_rect_buffered(
                tile.min_x - kSafetyMargin,
                tile.min_y - kSafetyMargin,
                tile.max_x + kSafetyMargin,
                tile.max_y + kSafetyMargin
            );

            auto collect_paths = [&](const std::vector<size_t>& indices, const Paths64& src) {
                Paths64 dst;
                dst.reserve(indices.size());
                for (size_t idx : indices) dst.push_back(src[idx]);
                return dst;
            };

            Paths64 s_local = RectClip(tile_rect_buffered, collect_paths(tile.subj_indices, subject));
            Paths64 c_local = RectClip(tile_rect_buffered, collect_paths(tile.clip_indices, clip));

            if (s_local.empty() && c_local.empty()) continue;
            if (op == BooleanOp::INTERSECTION && (s_local.empty() || c_local.empty())) continue;
            if (op == BooleanOp::DIFFERENCE && s_local.empty()) continue;

            LayerPolygons final_layer;
            final_layer.layer_key = 0;

            auto clip_paths_to_tile = [&](Paths64&& intermediate) {
                if (intermediate.empty()) return;
                Clipper64 c2;
                c2.PreserveCollinear(false);
                c2.AddSubject(intermediate);
                c2.AddClip({tile_path_exact});
                // Only final_layer.paths is read below.
                c2.Execute(ClipType::Intersection, FillRule::NonZero, final_layer.paths);
            };

            if (op == BooleanOp::UNION) {
                Clipper64 merger;
                merger.PreserveCollinear(false);
                merger.AddSubject(s_local);
                merger.AddSubject(c_local);
                merger.AddClip({tile_path_exact});
                merger.Execute(ClipType::Intersection, FillRule::NonZero, final_layer.paths);
            } else {
                Paths64 intermediate;
                Clipper64 c1;
                c1.PreserveCollinear(false);
                c1.AddSubject(s_local);
                c1.AddClip(c_local);
                c1.Execute(clip_type_for(op), FillRule::NonZero, intermediate);
                clip_paths_to_tile(std::move(intermediate));
            }

            PolygonProcessResult tile_result;
            LayerPolygons frac_layer;
            frac_layer.layer_key = 0;

            for (auto& poly : final_layer.paths) {
                bool is_fractured = false;
                for (const auto& pt : poly) {
                    if (pt.x <= tile.min_x || pt.x >= tile.max_x ||
                        pt.y <= tile.min_y || pt.y >= tile.max_y) {
                        is_fractured = true;
                        break;
                    }
                }

                if (is_fractured) {
                    frac_layer.paths.push_back(std::move(poly));
                } else {
                    StripDuplicates(poly, true);
                    Path64 clean_poly = TrimCollinear(poly, false);
                    if (!clean_poly.empty()) {
                        stable_results[tid].push_back(std::move(clean_poly));
                    }
                }
            }

            if (!frac_layer.paths.empty()) {
                tile_result.fractured_layers.push_back(std::move(frac_layer));
                healer.add_tile_result(tile_result, tid);
            }

            tile.subj_indices.clear();
            tile.clip_indices.clear();
        }

        Paths64 final_result;
        {
            auto healed_layers = healer.heal();

            for(auto& l : healed_layers) {
                if (l.paths.empty()) continue;
                l.paths = SimplifyPaths(l.paths, 2.0, true);
                for(auto& p : l.paths) {
                    StripDuplicates(p, true);
                    p = TrimCollinear(p, false);
                }
            }

            size_t count = 0;
            for(const auto& s : stable_results) count += s.size();
            for(const auto& l : healed_layers) count += l.paths.size();
            final_result.reserve(count);

            for (auto& s : stable_results) final_result.insert(final_result.end(), s.begin(), s.end());
            for (auto& l : healed_layers) final_result.insert(final_result.end(), l.paths.begin(), l.paths.end());

            remove_collinear_vertices(final_result);
        }

        return final_result;
    }
}
