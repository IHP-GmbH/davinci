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

#include "geometry/density_analyzer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include <omp.h>

namespace davinci::geometry {

using namespace Clipper2Lib;

namespace {

struct PathMetrics {
    common::BBox bbox {};
    double signed_area = 0.0;
    bool valid = false;
};

struct TileGrid {
    int64_t origin_x = 0;
    int64_t origin_y = 0;
    int64_t tile_width = 0;
    int64_t tile_height = 0;
    int64_t base_width = 0;
    int64_t base_height = 0;
    int64_t step_x = 0;
    int64_t step_y = 0;
    int64_t border_low_x = 0;
    int64_t border_high_x = 0;
    int64_t border_low_y = 0;
    int64_t border_high_y = 0;
    int64_t cols = 0;
    int64_t rows = 0;
    bool backup_tiles = false;
    int64_t backup_max_shift_x = 0;
    int64_t backup_max_shift_y = 0;
    common::BBox analysis_bbox {};
};

inline int64_t floor_div(int64_t a, int64_t b) {
    if (b <= 0) {
        throw std::runtime_error("density analyzer requires positive divisor");
    }
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && r < 0) {
        --q;
    }
    return q;
}

inline int64_t ceil_div(int64_t a, int64_t b) {
    return -floor_div(-a, b);
}

inline int64_t positive_span(int64_t min_v, int64_t max_v) {
    return (max_v > min_v) ? (max_v - min_v) : 0;
}

int64_t auto_tile_count_for_span(int64_t span, int64_t tile_width, int64_t step) {
    if (span <= 0 || tile_width <= 0 || step <= 0) {
        return 0;
    }

    int64_t count = std::max<int64_t>(1, ceil_div(span, step));
    while (tile_width + (count - 1) * step < span) {
        ++count;
    }
    return count;
}

common::BBox layer_bbox(const LayerPolygons& layer) {
    common::BBox out;
    for (const auto& path : layer.paths) {
        for (const auto& pt : path) {
            out.update(pt.x, pt.y);
        }
    }
    return out;
}

Path64 rect_path(const common::BBox& bb) {
    return Path64{
        Point64(bb.min_x, bb.min_y),
        Point64(bb.max_x, bb.min_y),
        Point64(bb.max_x, bb.max_y),
        Point64(bb.min_x, bb.max_y),
    };
}

Rect64 to_rect64(const common::BBox& bb) {
    return Rect64(bb.min_x, bb.min_y, bb.max_x, bb.max_y);
}

bool bbox_intersects(const common::BBox& a, const common::BBox& b) {
    return !a.is_empty() &&
           !b.is_empty() &&
           a.max_x >= b.min_x &&
           a.min_x <= b.max_x &&
           a.max_y >= b.min_y &&
           a.min_y <= b.max_y;
}

bool bbox_inside(const common::BBox& inner, const common::BBox& outer) {
    return !inner.is_empty() &&
           !outer.is_empty() &&
           inner.min_x >= outer.min_x &&
           inner.max_x <= outer.max_x &&
           inner.min_y >= outer.min_y &&
           inner.max_y <= outer.max_y;
}

common::BBox intersect_bbox(const common::BBox& a, const common::BBox& b) {
    if (!bbox_intersects(a, b)) {
        return {};
    }
    return common::BBox{
        std::max(a.min_x, b.min_x),
        std::max(a.min_y, b.min_y),
        std::min(a.max_x, b.max_x),
        std::min(a.max_y, b.max_y),
    };
}

double bbox_area_dbu2(const common::BBox& bb) {
    return static_cast<double>(positive_span(bb.min_x, bb.max_x)) *
           static_cast<double>(positive_span(bb.min_y, bb.max_y));
}

int64_t abs_i64(int64_t value) {
    return value < 0 ? -value : value;
}

void validate_options(const DensityOptions& options) {
    if (options.tile_width <= 0 || options.tile_height <= 0) {
        throw std::runtime_error("density operation requires positive tile dimensions");
    }
    const int64_t step_x = (options.step_x > 0) ? options.step_x : options.tile_width;
    const int64_t step_y = (options.step_y > 0) ? options.step_y : options.tile_height;
    if (step_x <= 0 || step_y <= 0) {
        throw std::runtime_error("density operation requires positive tile steps");
    }
    if (options.has_tile_count &&
        (options.tile_count_x <= 0 || options.tile_count_y <= 0)) {
        throw std::runtime_error("density operation tile_count expects positive counts");
    }
}

common::BBox explicit_count_bbox(
    int64_t origin_x,
    int64_t origin_y,
    int64_t tile_width,
    int64_t tile_height,
    int64_t step_x,
    int64_t step_y,
    int64_t tile_count_x,
    int64_t tile_count_y
) {
    const int64_t span_x = tile_width + (tile_count_x - 1) * step_x;
    const int64_t span_y = tile_height + (tile_count_y - 1) * step_y;
    return common::BBox{
        origin_x,
        origin_y,
        origin_x + span_x,
        origin_y + span_y,
    };
}

void compute_tile_borders(TileGrid& grid) {
    grid.base_width = grid.step_x;
    grid.base_height = grid.step_y;

    const int64_t delta_x = grid.tile_width - grid.base_width;
    const int64_t delta_y = grid.tile_height - grid.base_height;

    grid.border_low_x = floor_div(delta_x, 2);
    grid.border_high_x = delta_x - grid.border_low_x;
    grid.border_low_y = floor_div(delta_y, 2);
    grid.border_high_y = delta_y - grid.border_low_y;
}

int64_t backup_shift_for_axis(
    int64_t tile_min,
    int64_t tile_max,
    int64_t frame_min,
    int64_t frame_max,
    int64_t tile_size
) {
    if (positive_span(frame_min, frame_max) < tile_size) {
        return 0;
    }
    if (tile_min < frame_min) {
        return frame_min - tile_min;
    }
    if (tile_max > frame_max) {
        return frame_max - tile_max;
    }
    return 0;
}

void backup_axis(
    int64_t& tile_min,
    int64_t& tile_max,
    int64_t frame_min,
    int64_t frame_max,
    int64_t tile_size
) {
    const int64_t shift = backup_shift_for_axis(
        tile_min,
        tile_max,
        frame_min,
        frame_max,
        tile_size
    );
    tile_min += shift;
    tile_max += shift;
}

void configure_backup_tiles(TileGrid& grid, const DensityOptions& options) {
    grid.backup_tiles =
        options.padding_mode == DensityPaddingMode::Backup &&
        !grid.analysis_bbox.is_empty() &&
        grid.cols > 0 &&
        grid.rows > 0;
    if (!grid.backup_tiles) {
        return;
    }

    const int64_t first_min_x = grid.origin_x - grid.border_low_x;
    const int64_t first_max_x = grid.origin_x + grid.base_width + grid.border_high_x;
    const int64_t last_base_x = grid.origin_x + (grid.cols - 1) * grid.step_x;
    const int64_t last_min_x = last_base_x - grid.border_low_x;
    const int64_t last_max_x = last_base_x + grid.base_width + grid.border_high_x;
    grid.backup_max_shift_x = std::max(
        abs_i64(backup_shift_for_axis(
            first_min_x,
            first_max_x,
            grid.analysis_bbox.min_x,
            grid.analysis_bbox.max_x,
            grid.tile_width
        )),
        abs_i64(backup_shift_for_axis(
            last_min_x,
            last_max_x,
            grid.analysis_bbox.min_x,
            grid.analysis_bbox.max_x,
            grid.tile_width
        ))
    );

    const int64_t first_min_y = grid.origin_y - grid.border_low_y;
    const int64_t first_max_y = grid.origin_y + grid.base_height + grid.border_high_y;
    const int64_t last_base_y = grid.origin_y + (grid.rows - 1) * grid.step_y;
    const int64_t last_min_y = last_base_y - grid.border_low_y;
    const int64_t last_max_y = last_base_y + grid.base_height + grid.border_high_y;
    grid.backup_max_shift_y = std::max(
        abs_i64(backup_shift_for_axis(
            first_min_y,
            first_max_y,
            grid.analysis_bbox.min_y,
            grid.analysis_bbox.max_y,
            grid.tile_height
        )),
        abs_i64(backup_shift_for_axis(
            last_min_y,
            last_max_y,
            grid.analysis_bbox.min_y,
            grid.analysis_bbox.max_y,
            grid.tile_height
        ))
    );
}

TileGrid build_grid(const common::BBox& bbox, const DensityOptions& options) {
    validate_options(options);

    TileGrid grid;
    grid.tile_width = options.tile_width;
    grid.tile_height = options.tile_height;
    grid.step_x = (options.step_x > 0) ? options.step_x : options.tile_width;
    grid.step_y = (options.step_y > 0) ? options.step_y : options.tile_height;
    compute_tile_borders(grid);

    if (options.has_tile_count) {
        grid.cols = options.tile_count_x;
        grid.rows = options.tile_count_y;

        if (options.has_origin) {
            grid.origin_x = options.origin_x;
            grid.origin_y = options.origin_y;
        } else if (!bbox.is_empty()) {
            const int64_t cover_w = grid.tile_width + (grid.cols - 1) * grid.step_x;
            const int64_t cover_h = grid.tile_height + (grid.rows - 1) * grid.step_y;
            const int64_t span_x = positive_span(bbox.min_x, bbox.max_x);
            const int64_t span_y = positive_span(bbox.min_y, bbox.max_y);
            grid.origin_x = bbox.min_x - (cover_w - span_x) / 2;
            grid.origin_y = bbox.min_y - (cover_h - span_y) / 2;
        } else {
            grid.origin_x = 0;
            grid.origin_y = 0;
        }

        grid.analysis_bbox = explicit_count_bbox(
            grid.origin_x,
            grid.origin_y,
            grid.tile_width,
            grid.tile_height,
            grid.step_x,
            grid.step_y,
            grid.cols,
            grid.rows
        );
        configure_backup_tiles(grid, options);
        return grid;
    }

    if (bbox.is_empty()) {
        return grid;
    }

    const int64_t span_x = positive_span(bbox.min_x, bbox.max_x);
    const int64_t span_y = positive_span(bbox.min_y, bbox.max_y);

    grid.cols = auto_tile_count_for_span(span_x, grid.tile_width, grid.step_x);
    grid.rows = auto_tile_count_for_span(span_y, grid.tile_height, grid.step_y);

    if (options.has_origin) {
        grid.origin_x = options.origin_x;
        grid.origin_y = options.origin_y;
    } else {
        const int64_t cover_w = grid.tile_width + (grid.cols - 1) * grid.step_x;
        const int64_t cover_h = grid.tile_height + (grid.rows - 1) * grid.step_y;
        grid.origin_x = bbox.min_x - (cover_w - span_x) / 2;
        grid.origin_y = bbox.min_y - (cover_h - span_y) / 2;
    }

    grid.analysis_bbox = bbox;
    configure_backup_tiles(grid, options);
    return grid;
}

std::vector<PathMetrics> build_metrics(const Paths64& paths) {
    std::vector<PathMetrics> out(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        const auto& path = paths[i];
        if (path.empty()) continue;
        const Rect64 r = GetBounds(path);
        if (r.IsEmpty()) continue;
        out[i].bbox = common::BBox{r.left, r.top, r.right, r.bottom};
        out[i].signed_area = Area(path);
        out[i].valid = true;
    }
    return out;
}

double clipped_signed_area(const Path64& path, const common::BBox& tile_bbox) {
    const Paths64 clipped = RectClip(to_rect64(tile_bbox), path);
    long double sum = 0.0;
    for (const auto& clipped_path : clipped) {
        sum += Area(clipped_path);
    }
    return static_cast<double>(sum);
}

long double accumulated_signed_area_in_tile(
    const Paths64& paths,
    const std::vector<PathMetrics>& metrics,
    const std::vector<uint32_t>& candidates,
    const common::BBox& tile_bbox
) {
    long double signed_area = 0.0;
    for (const uint32_t path_idx_u32 : candidates) {
        const size_t path_idx = static_cast<size_t>(path_idx_u32);
        const auto& metric = metrics[path_idx];
        if (!metric.valid) continue;
        if (!bbox_intersects(metric.bbox, tile_bbox)) continue;

        if (bbox_inside(metric.bbox, tile_bbox)) {
            signed_area += metric.signed_area;
        } else {
            signed_area += clipped_signed_area(paths[path_idx], tile_bbox);
        }
    }
    return signed_area;
}

std::vector<std::vector<uint32_t>> build_tile_candidates(
    const std::vector<PathMetrics>& metrics,
    const TileGrid& grid
) {
    const size_t tile_count = static_cast<size_t>(grid.cols) * static_cast<size_t>(grid.rows);
    std::vector<std::vector<uint32_t>> candidates(tile_count);
    const int64_t query_border_low_x = grid.border_low_x + grid.backup_max_shift_x;
    const int64_t query_border_high_x = grid.border_high_x + grid.backup_max_shift_x;
    const int64_t query_border_low_y = grid.border_low_y + grid.backup_max_shift_y;
    const int64_t query_border_high_y = grid.border_high_y + grid.backup_max_shift_y;

    for (size_t path_idx = 0; path_idx < metrics.size(); ++path_idx) {
        const auto& metric = metrics[path_idx];
        if (!metric.valid || metric.bbox.is_empty()) continue;

        int64_t col0 = ceil_div(
            metric.bbox.min_x - grid.origin_x - grid.base_width - query_border_high_x,
            grid.step_x
        );
        int64_t col1 = floor_div(
            metric.bbox.max_x - grid.origin_x + query_border_low_x,
            grid.step_x
        );
        int64_t row0 = ceil_div(
            metric.bbox.min_y - grid.origin_y - grid.base_height - query_border_high_y,
            grid.step_y
        );
        int64_t row1 = floor_div(
            metric.bbox.max_y - grid.origin_y + query_border_low_y,
            grid.step_y
        );

        col0 = std::max<int64_t>(0, col0);
        row0 = std::max<int64_t>(0, row0);
        col1 = std::min<int64_t>(grid.cols - 1, col1);
        row1 = std::min<int64_t>(grid.rows - 1, row1);

        if (col0 > col1 || row0 > row1) continue;

        for (int64_t row = row0; row <= row1; ++row) {
            const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(grid.cols);
            for (int64_t col = col0; col <= col1; ++col) {
                candidates[row_base + static_cast<size_t>(col)].push_back(
                    static_cast<uint32_t>(path_idx)
                );
            }
        }
    }

    return candidates;
}

common::BBox tile_bbox_at(const TileGrid& grid, int64_t col, int64_t row) {
    const int64_t base_min_x = grid.origin_x + col * grid.step_x;
    const int64_t base_min_y = grid.origin_y + row * grid.step_y;
    int64_t min_x = base_min_x - grid.border_low_x;
    int64_t min_y = base_min_y - grid.border_low_y;
    int64_t max_x = base_min_x + grid.base_width + grid.border_high_x;
    int64_t max_y = base_min_y + grid.base_height + grid.border_high_y;
    if (grid.backup_tiles) {
        backup_axis(
            min_x,
            max_x,
            grid.analysis_bbox.min_x,
            grid.analysis_bbox.max_x,
            grid.tile_width
        );
        backup_axis(
            min_y,
            max_y,
            grid.analysis_bbox.min_y,
            grid.analysis_bbox.max_y,
            grid.tile_height
        );
    }
    return common::BBox{
        min_x,
        min_y,
        max_x,
        max_y,
    };
}

void validate_density_bounds(double min_density, double max_density) {
    if (!std::isfinite(min_density) || !std::isfinite(max_density)) {
        throw std::runtime_error("density operation expects finite density bounds");
    }
    if (min_density < 0.0 || max_density > 1.0 || min_density > max_density) {
        throw std::runtime_error("density operation expects 0 <= min <= max <= 1");
    }
}

}  // namespace

common::BBox DensityAnalyzer::compute_analysis_bbox(
    const LayerPolygons& input,
    const DensityOptions& options
) {
    validate_options(options);

    common::BBox bbox = layer_bbox(input);
    if (options.boundary_layer != nullptr) {
        bbox.merge(layer_bbox(*options.boundary_layer));
    }

    if (options.has_tile_count) {
        const int64_t step_x = (options.step_x > 0) ? options.step_x : options.tile_width;
        const int64_t step_y = (options.step_y > 0) ? options.step_y : options.tile_height;
        if (options.has_origin) {
            return explicit_count_bbox(
                options.origin_x,
                options.origin_y,
                options.tile_width,
                options.tile_height,
                step_x,
                step_y,
                options.tile_count_x,
                options.tile_count_y
            );
        }

        TileGrid grid = build_grid(bbox, options);
        return grid.analysis_bbox;
    }

    return bbox;
}

DensityPreparedResult DensityAnalyzer::prepare(
    const LayerPolygons& input,
    const DensityOptions& options
) {
    DensityPreparedResult result;
    const common::BBox input_bbox = layer_bbox(input);
    const common::BBox analysis_bbox = compute_analysis_bbox(input, options);
    result.analysis_bbox = analysis_bbox;

    TileGrid grid = build_grid(analysis_bbox, options);
    result.cols = grid.cols;
    result.rows = grid.rows;

    if (grid.cols <= 0 || grid.rows <= 0) {
        return result;
    }
    // The tile tables below are cols * rows long, and the counts come from
    // the caller's tile options or from span / step: a product that wrapped
    // sized short tables the binning then indexed past. 2^26 tiles is far
    // beyond any density deck (a 10 mm die in 1 um steps is 10^8 / 100 um^2
    // windows ~ 10^4 tiles) and already ~2 GB of tables.
    constexpr uint64_t kMaxDensityTiles = uint64_t{1} << 26;
    if (static_cast<uint64_t>(grid.cols) > kMaxDensityTiles / static_cast<uint64_t>(grid.rows)) {
        throw std::length_error("density: the tile grid has more than 2^26 tiles");
    }

    const auto metrics = build_metrics(input.paths);
    const auto tile_candidates = build_tile_candidates(metrics, grid);
    const bool use_exact_boundary_area =
        options.padding_mode == DensityPaddingMode::Ignore &&
        options.boundary_layer != nullptr;
    const std::vector<PathMetrics> boundary_metrics = use_exact_boundary_area
        ? build_metrics(options.boundary_layer->paths)
        : std::vector<PathMetrics> {};
    const std::vector<std::vector<uint32_t>> boundary_tile_candidates = use_exact_boundary_area
        ? build_tile_candidates(boundary_metrics, grid)
        : std::vector<std::vector<uint32_t>> {};

    const size_t tile_count = static_cast<size_t>(grid.cols) * static_cast<size_t>(grid.rows);
    result.tile_info.resize(tile_count);

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t tile_idx = 0; tile_idx < tile_count; ++tile_idx) {
        const int64_t row = static_cast<int64_t>(tile_idx / static_cast<size_t>(grid.cols));
        const int64_t col = static_cast<int64_t>(tile_idx % static_cast<size_t>(grid.cols));
        const common::BBox tile_bbox = tile_bbox_at(grid, col, row);

        double considered_area = 0.0;
        if (options.padding_mode == DensityPaddingMode::Ignore) {
            if (use_exact_boundary_area) {
                const long double boundary_signed_area = accumulated_signed_area_in_tile(
                    options.boundary_layer->paths,
                    boundary_metrics,
                    boundary_tile_candidates[tile_idx],
                    tile_bbox
                );
                considered_area = std::abs(static_cast<double>(boundary_signed_area));
            } else {
                considered_area = bbox_area_dbu2(intersect_bbox(tile_bbox, input_bbox));
            }
        } else {
            considered_area = bbox_area_dbu2(tile_bbox);
        }
        if (considered_area <= 0.0) {
            continue;
        }

        const long double filled_signed_area = accumulated_signed_area_in_tile(
            input.paths,
            metrics,
            tile_candidates[tile_idx],
            tile_bbox
        );

        const double filled_area = std::abs(static_cast<double>(filled_signed_area));
        const double density = filled_area / considered_area;

        DensityTileInfo info;
        info.tile_bbox = tile_bbox;
        info.density = density;
        info.filled_area_dbu2 = filled_area;
        info.considered_area_dbu2 = considered_area;
        result.tile_info[tile_idx] = info;
    }

    return result;
}

DensityAnalysisResult DensityAnalyzer::select(
    const DensityPreparedResult& prepared,
    double min_density,
    double max_density,
    bool invert
) {
    validate_density_bounds(min_density, max_density);

    DensityAnalysisResult result;
    result.analysis_bbox = prepared.analysis_bbox;
    result.cols = prepared.cols;
    result.rows = prepared.rows;

    size_t kept = 0;
    for (const auto& info : prepared.tile_info) {
        if (info.considered_area_dbu2 <= 0.0 || info.tile_bbox.is_empty()) {
            continue;
        }
        const bool within_range = info.density >= min_density && info.density <= max_density;
        const bool keep_tile = invert ? !within_range : within_range;
        if (keep_tile) {
            ++kept;
        }
    }

    result.tiles.reserve(kept);
    result.tile_info.reserve(kept);
    for (const auto& info : prepared.tile_info) {
        if (info.considered_area_dbu2 <= 0.0 || info.tile_bbox.is_empty()) {
            continue;
        }
        const bool within_range = info.density >= min_density && info.density <= max_density;
        const bool keep_tile = invert ? !within_range : within_range;
        if (!keep_tile) {
            continue;
        }
        result.tiles.push_back(rect_path(info.tile_bbox));
        result.tile_info.push_back(info);
    }

    return result;
}

DensityAnalysisResult DensityAnalyzer::compute(
    const LayerPolygons& input,
    double min_density,
    double max_density,
    const DensityOptions& options,
    bool invert
) {
    return select(prepare(input, options), min_density, max_density, invert);
}

}  // namespace davinci::geometry
