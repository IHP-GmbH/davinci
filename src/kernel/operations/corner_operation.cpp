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

#include "operations/corner_operation.hpp"

#include "api/edge_set.hpp"
#include "api/polygon_set.hpp"
#include "common/numeric_utils.hpp"
#include "io/polygon_cache_utils.hpp"

#include <clipper2/clipper.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using davinci::common::clamp_i64_to_i32;
using davinci::io::visit_polygon_cache_records;

void validate_corner_options(const davinci::operations::CornerOptions& options) {
    if (!std::isfinite(options.min_angle_deg) || !std::isfinite(options.max_angle_deg)) {
        throw std::runtime_error("corners expects finite angle bounds");
    }
    if (options.max_angle_deg < options.min_angle_deg) {
        throw std::runtime_error("corners expects min_angle <= max_angle");
    }

    double lower_limit;
    double upper_limit;
    if (options.interior_angle_mode) {
        lower_limit = 0.0;
        upper_limit = options.absolute ? 180.0 : 360.0;
    } else {
        lower_limit = options.absolute ? 0.0 : -180.0;
        upper_limit = 180.0;
    }
    if (options.min_angle_deg < lower_limit || options.max_angle_deg > upper_limit) {
        throw std::runtime_error("corners angle bounds are out of range");
    }
}

void normalize_corner_path(const Clipper2Lib::Point64* points,
                           size_t count,
                           Clipper2Lib::Path64& clean_path) {
    clean_path.clear();
    if (!points || count == 0) {
        return;
    }

    clean_path.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& point = points[i];
        if (clean_path.empty() || clean_path.back() != point) {
            clean_path.push_back(point);
        }
    }

    while (clean_path.size() > 1 && clean_path.front() == clean_path.back()) {
        clean_path.pop_back();
    }
}

bool corner_matches_selector(double angle_deg,
                             const davinci::operations::CornerOptions& options) {
    constexpr double kAngleEps = 1e-9;
    double value = angle_deg;
    if (options.interior_angle_mode) {
        // Davinci polygons are CCW: atan2(cross, dot) at convex corners is
        // negative, at reflex corners positive. Convert to interior angle:
        //   convex:  interior = -atan2,         range [0, 180]
        //   reflex:  interior = 360 - atan2,    range (180, 360]
        value = (value <= 0.0) ? (-value) : (360.0 - value);
        if (options.absolute) {
            // Fold [180, 360] back onto [0, 180] so the selector range
            // matches both a convex angle X and a reflex angle (360 - X).
            if (value > 180.0) {
                value = 360.0 - value;
            }
        }
    } else {
        // corners() measures the TURN from the incoming to the outgoing edge,
        // as the reference does, not the angle the two edges enclose: a
        // convex right angle is -90 either way, but a convex 45-degree
        // corner is -135 (a 135-degree turn) where the enclosed angle reads
        // -45. Convex corners stay negative, reflex ones positive.
        value = (value < 0.0) ? (-180.0 - value) : (180.0 - value);
        if (options.absolute) {
            value = std::abs(value);
        }
    }

    bool match = (value + kAngleEps) >= options.min_angle_deg;
    if (options.half_open_max) {
        match = match && (value + kAngleEps) < options.max_angle_deg;
    } else {
        match = match && (value - kAngleEps) <= options.max_angle_deg;
    }
    if (options.negative) {
        match = !match;
    }
    return match;
}

template <typename CornerVisitor>
void visit_selected_corners(const Clipper2Lib::Point64* points,
                            size_t count,
                            const davinci::operations::CornerOptions& options,
                            Clipper2Lib::Path64& clean_path,
                            CornerVisitor visitor) {
    normalize_corner_path(points, count, clean_path);
    const size_t n = clean_path.size();
    if (n < 3) {
        return;
    }

    constexpr long double kRadToDeg = 57.295779513082320876798154814105L;
    for (size_t i = 0; i < n; ++i) {
        const auto& prev_stored = clean_path[(i + n - 1) % n];
        const auto& corner = clean_path[i];
        const auto& next_stored = clean_path[(i + 1) % n];

        const long double prev_dx =
            static_cast<long double>(prev_stored.x) - static_cast<long double>(corner.x);
        const long double prev_dy =
            static_cast<long double>(prev_stored.y) - static_cast<long double>(corner.y);
        const long double next_dx =
            static_cast<long double>(next_stored.x) - static_cast<long double>(corner.x);
        const long double next_dy =
            static_cast<long double>(next_stored.y) - static_cast<long double>(corner.y);

        if ((prev_dx == 0.0L && prev_dy == 0.0L) || (next_dx == 0.0L && next_dy == 0.0L)) {
            continue;
        }

        const long double cross = (prev_dx * next_dy) - (prev_dy * next_dx);
        const long double dot = (prev_dx * next_dx) + (prev_dy * next_dy);
        if (cross == 0.0L) {
            continue;
        }

        const double angle_deg =
            static_cast<double>(std::atan2(static_cast<double>(cross),
                                           static_cast<double>(dot)) * kRadToDeg);
        if (!corner_matches_selector(angle_deg, options)) {
            continue;
        }

        visitor(next_stored, corner, prev_stored);
    }
}

template <typename CornerVisitor>
void visit_loaded_corners(const Clipper2Lib::Paths64& paths,
                          const davinci::operations::CornerOptions& options,
                          CornerVisitor visitor) {
    size_t workers = 1;
#ifdef _OPENMP
    if (!omp_in_parallel()) workers = static_cast<size_t>(omp_get_max_threads());
#endif
    workers = std::min(workers, paths.size());
    if (workers <= 1) {
        Clipper2Lib::Path64 clean_path;
        for (const auto& path : paths) {
            visit_selected_corners(path.data(), path.size(), options, clean_path, visitor);
        }
        return;
    }

    // Stage about one team's share of the input at a time (V / W vertices),
    // with at least one path per worker; the visitor owns the output streams
    // and is called only in input order. A stage holds at most one corner
    // (48 B) a vertex it stages; a path is never split, so a stage may run
    // past the share by one large path, and when the first W paths reach a
    // large one it may hold the whole input (worst case: 48 B x V).
    size_t vertices = 0;
    for (const auto& path : paths) vertices += path.size();
    const size_t budget = vertices / workers;
    using Corner = std::array<Clipper2Lib::Point64, 3>;
    struct Selection {
        size_t worker = 0;
        size_t first = 0;
        size_t count = 0;
    };
    for (size_t first = 0; first < paths.size();) {
        size_t last = first, points = 0;
        while (last < paths.size() && (last - first < workers || points < budget)) {
            points += paths[last++].size();
        }
        const size_t count = last - first;
        std::vector<std::vector<Corner>> selected;
        std::vector<Selection> spans;
        std::vector<std::exception_ptr> failures;
        try {
            selected.resize(workers);
            spans.resize(count);
            failures.resize(count);
        } catch (const std::bad_alloc&) {
            // No room to stage: the serial loop takes the rest of the input,
            // so its first failure (or the visitor's) is the serial one.
            std::vector<std::vector<Corner>>().swap(selected);
            std::vector<Selection>().swap(spans);
            std::vector<std::exception_ptr>().swap(failures);
            Clipper2Lib::Path64 clean_path;
            for (size_t p = first; p < paths.size(); ++p) {
                visit_selected_corners(paths[p].data(), paths[p].size(), options, clean_path, visitor);
            }
            return;
        }
#pragma omp parallel num_threads(workers)
        {
            Clipper2Lib::Path64 clean_path;
            size_t worker = 0;
#ifdef _OPENMP
            worker = static_cast<size_t>(omp_get_thread_num());
#endif
            auto& corners = selected[worker];
#pragma omp for schedule(guided)
            for (size_t local = 0; local < count; ++local) {
                try {
                    const auto& path = paths[first + local];
                    const size_t start = corners.size();
                    visit_selected_corners(path.data(), path.size(), options, clean_path,
                        [&](const auto& incoming, const auto& corner, const auto& outgoing) {
                            corners.push_back({incoming, corner, outgoing});
                        });
                    spans[local] = {worker, start, corners.size() - start};
                } catch (...) {
                    failures[local] = std::current_exception();
                }
            }
        }
        // A later worker's failure must not hide an earlier path's failure
        // (including an output failure in the visitor).
        for (size_t local = 0; local < count; ++local) {
            if (failures[local]) std::rethrow_exception(failures[local]);
            const auto& span = spans[local];
            for (size_t k = 0; k < span.count; ++k) {
                const auto& corner = selected[span.worker][span.first + k];
                visitor(corner[0], corner[1], corner[2]);
            }
        }
        first = last;
    }
}

template <typename CornerVisitor>
void visit_polygon_corners(const davinci::geometry::LayerPolygons& data,
                           bool is_offloaded,
                           bool is_streaming,
                           size_t streaming_count,
                           const std::string& cache_path,
                           const davinci::operations::CornerOptions& options,
                           CornerVisitor visitor) {
    validate_corner_options(options);

    const bool has_input =
        (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
    if (!has_input) {
        return;
    }

    Clipper2Lib::Path64 clean_path;
    clean_path.reserve(64);

    auto process_points = [&](const Clipper2Lib::Point64* points, size_t point_count) {
        visit_selected_corners(points, point_count, options, clean_path, visitor);
    };

    if (is_offloaded && !is_streaming) {
        if (!visit_polygon_cache_records(
                cache_path,
                [&](const Clipper2Lib::Point64* points, size_t point_count, int32_t, int32_t) {
                    process_points(points, point_count);
                })) {
            throw std::runtime_error("corners failed to scan polygon cache");
        }
        return;
    }

    visit_loaded_corners(data.paths, options, visitor);
}

} // namespace

namespace davinci::operations {

Clipper2Lib::Path64 selected_corner_triplets(const Clipper2Lib::Path64& path,
                                            const CornerOptions& options) {
    validate_corner_options(options);
    Clipper2Lib::Path64 clean, out;
    visit_selected_corners(path.data(), path.size(), options, clean,
        [&](const auto& next, const auto& corner, const auto& prev) {
            out.push_back(next);
            out.push_back(corner);
            out.push_back(prev);
        });
    return out;
}

std::unique_ptr<api::PolygonSet> build_corner_boxes(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
) {
    auto out = std::make_unique<api::PolygonSet>(data.layer_key);
    out->begin_streaming();

    constexpr size_t kCornerBatchSize = 4096;
    Clipper2Lib::Paths64 batch_paths;
    batch_paths.reserve(kCornerBatchSize);

    auto flush_batch = [&]() {
        if (batch_paths.empty()) {
            return;
        }
        out->append_paths(batch_paths, nullptr, nullptr);
        batch_paths.clear();
    };

    visit_polygon_corners(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        options,
        [&](const Clipper2Lib::Point64&, const Clipper2Lib::Point64& corner, const Clipper2Lib::Point64&) {
            batch_paths.emplace_back();
            auto& box = batch_paths.back();
            box.reserve(4);
            box.push_back(Clipper2Lib::Point64(corner.x - 1, corner.y - 1));
            box.push_back(Clipper2Lib::Point64(corner.x + 1, corner.y - 1));
            box.push_back(Clipper2Lib::Point64(corner.x + 1, corner.y + 1));
            box.push_back(Clipper2Lib::Point64(corner.x - 1, corner.y + 1));

            if (batch_paths.size() >= kCornerBatchSize) {
                flush_batch();
            }
        }
    );

    flush_batch();
    out->end_streaming();
    return out;
}

std::unique_ptr<api::EdgeSet> build_corner_dots(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
) {
    auto out = std::make_unique<api::EdgeSet>(data.layer_key);

    constexpr size_t kCornerChunkEdges = 262144;
    std::vector<int32_t> coord_buffer;
    coord_buffer.reserve(kCornerChunkEdges * 4u);

    auto flush_edges = [&]() {
        if (coord_buffer.empty()) {
            return;
        }
        out->append_raw_edges(coord_buffer.data(), coord_buffer.size() / 4u, nullptr);
        coord_buffer.clear();
    };

    visit_polygon_corners(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        options,
        [&](const Clipper2Lib::Point64&, const Clipper2Lib::Point64& corner, const Clipper2Lib::Point64&) {
            const int32_t x = clamp_i64_to_i32(corner.x);
            const int32_t y = clamp_i64_to_i32(corner.y);
            coord_buffer.push_back(x);
            coord_buffer.push_back(y);
            coord_buffer.push_back(x);
            coord_buffer.push_back(y);

            if ((coord_buffer.size() / 4u) >= kCornerChunkEdges) {
                flush_edges();
            }
        }
    );

    flush_edges();
    out->finalize_writes();
    return out;
}

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>> build_corner_edge_pairs(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
) {
    auto incoming = std::make_unique<api::EdgeSet>(data.layer_key);
    auto outgoing = std::make_unique<api::EdgeSet>(data.layer_key);

    constexpr size_t kCornerChunkPairs = 262144;
    std::vector<int32_t> incoming_coords;
    std::vector<int32_t> outgoing_coords;
    incoming_coords.reserve(kCornerChunkPairs * 4u);
    outgoing_coords.reserve(kCornerChunkPairs * 4u);

    auto flush_pairs = [&]() {
        if (incoming_coords.empty()) {
            return;
        }
        if (incoming_coords.size() != outgoing_coords.size()) {
            throw std::runtime_error("corners edge-pair buffers became inconsistent");
        }

        const size_t pair_count = incoming_coords.size() / 4u;
        incoming->append_raw_edges(incoming_coords.data(), pair_count, nullptr);
        outgoing->append_raw_edges(outgoing_coords.data(), pair_count, nullptr);
        incoming_coords.clear();
        outgoing_coords.clear();
    };

    visit_polygon_corners(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        options,
        [&](const Clipper2Lib::Point64& incoming_start,
            const Clipper2Lib::Point64& corner,
            const Clipper2Lib::Point64& outgoing_end) {
            incoming_coords.push_back(clamp_i64_to_i32(incoming_start.x));
            incoming_coords.push_back(clamp_i64_to_i32(incoming_start.y));
            incoming_coords.push_back(clamp_i64_to_i32(corner.x));
            incoming_coords.push_back(clamp_i64_to_i32(corner.y));

            outgoing_coords.push_back(clamp_i64_to_i32(corner.x));
            outgoing_coords.push_back(clamp_i64_to_i32(corner.y));
            outgoing_coords.push_back(clamp_i64_to_i32(outgoing_end.x));
            outgoing_coords.push_back(clamp_i64_to_i32(outgoing_end.y));

            if ((incoming_coords.size() / 4u) >= kCornerChunkPairs) {
                flush_pairs();
            }
        }
    );

    flush_pairs();
    incoming->finalize_writes();
    outgoing->finalize_writes();
    return {std::move(incoming), std::move(outgoing)};
}

// Whole-layer corner columns: visit_polygon_corners (the walk above, staged
// over OpenMP workers and visited in input order) with a sink that keeps the
// coordinates at 64 bits instead of the edge sets' 32.
std::pair<std::vector<int64_t>, std::vector<int64_t>> build_corner_edge_columns(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path,
    const CornerOptions& options
) {
    std::pair<std::vector<int64_t>, std::vector<int64_t>> columns;
    auto& first = columns.first;
    auto& second = columns.second;
    visit_polygon_corners(
        data,
        is_offloaded,
        is_streaming,
        streaming_count,
        cache_path,
        options,
        [&](const Clipper2Lib::Point64& incoming_start,
            const Clipper2Lib::Point64& corner,
            const Clipper2Lib::Point64& outgoing_end) {
            first.insert(first.end(), {incoming_start.x, incoming_start.y, corner.x, corner.y});
            second.insert(second.end(), {corner.x, corner.y, outgoing_end.x, outgoing_end.y});
        }
    );
    return columns;
}

} // namespace davinci::operations
