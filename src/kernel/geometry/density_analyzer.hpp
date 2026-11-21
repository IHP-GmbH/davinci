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

#pragma once

#include <cstdint>
#include <vector>
#include <clipper2/clipper.h>
#include "common/types.hpp"
#include "geometry/types.hpp"

namespace davinci::geometry {

enum class DensityPaddingMode : uint8_t {
    Zero = 0,
    Ignore = 1,
    Backup = 2,
};

struct DensityOptions {
    int64_t tile_width = 0;
    int64_t tile_height = 0;

    // A zero step means "use tile size".
    int64_t step_x = 0;
    int64_t step_y = 0;

    bool has_origin = false;
    int64_t origin_x = 0;
    int64_t origin_y = 0;

    bool has_tile_count = false;
    int64_t tile_count_x = 0;
    int64_t tile_count_y = 0;

    DensityPaddingMode padding_mode = DensityPaddingMode::Zero;

    // Optional layer whose bbox contributes to the analysis window.
    // In padding=ignore mode its exact clipped area is used as the density
    // denominator, matching KLayout's boundary.area(tile) behavior.
    const LayerPolygons* boundary_layer = nullptr;
};

struct DensityTileInfo {
    common::BBox tile_bbox {};
    double density = 0.0;
    double filled_area_dbu2 = 0.0;
    double considered_area_dbu2 = 0.0;
};

struct DensityAnalysisResult {
    Clipper2Lib::Paths64 tiles;
    std::vector<DensityTileInfo> tile_info;
    common::BBox analysis_bbox {};
    int64_t cols = 0;
    int64_t rows = 0;
};

struct DensityPreparedResult {
    std::vector<DensityTileInfo> tile_info;
    common::BBox analysis_bbox {};
    int64_t cols = 0;
    int64_t rows = 0;
};

class DensityAnalyzer {
public:
    static common::BBox compute_analysis_bbox(
        const LayerPolygons& input,
        const DensityOptions& options
    );

    static DensityPreparedResult prepare(
        const LayerPolygons& input,
        const DensityOptions& options
    );

    static DensityAnalysisResult select(
        const DensityPreparedResult& prepared,
        double min_density,
        double max_density,
        bool invert = false
    );

    static DensityAnalysisResult compute(
        const LayerPolygons& input,
        double min_density,
        double max_density,
        const DensityOptions& options,
        bool invert = false
    );
};

}  // namespace davinci::geometry
