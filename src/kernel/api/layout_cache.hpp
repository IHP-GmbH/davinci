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

#include <memory>
#include <string>
#include <unordered_map>

#include "common/types.hpp"
#include "geometry/density_analyzer.hpp"
#include "io/parsers/oasis_index.hpp"
#include "spatial/oasis_tiling_manager.hpp"
#include "spatial/tiling_manager.hpp"

namespace davinci::api::detail {

struct DensityAnalysisCacheKey {
    int64_t tile_width = 0;
    int64_t tile_height = 0;
    int64_t step_x = 0;
    int64_t step_y = 0;
    bool has_origin = false;
    int64_t origin_x = 0;
    int64_t origin_y = 0;
    bool has_tile_count = false;
    int64_t tile_count_x = 0;
    int64_t tile_count_y = 0;
    uint8_t padding_mode = 0;
    bool has_boundary_signature = false;
    uint64_t boundary_signature = 0;
    davinci::common::BBox analysis_bbox {};

    bool operator==(const DensityAnalysisCacheKey& other) const;
};

struct DensityAnalysisCacheEntry {
    DensityAnalysisCacheKey key;
    davinci::geometry::DensityPreparedResult prepared;
};

class DensityAnalysisCache {
public:
    void invalidate() noexcept;
    void swap(DensityAnalysisCache& other) noexcept;
    const davinci::geometry::DensityPreparedResult& get_or_prepare(
        const davinci::geometry::LayerPolygons& input,
        const davinci::geometry::DensityOptions& options
    );

private:
    std::unique_ptr<DensityAnalysisCacheEntry> entry_;
};

} // namespace davinci::api::detail
