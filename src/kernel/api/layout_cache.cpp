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

#include "api/layout_cache.hpp"
#include "common/debug.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace davinci::api::detail {

namespace {

using OasisLayoutIndex = davinci::io::parsers::oasis::OasisLayoutIndex;

constexpr size_t MAX_CACHE_VECTOR_ELEMENTS = 200000000ULL;
constexpr size_t MAX_CACHE_STRING_BYTES = 1048576ULL;
constexpr uint64_t FNV_OFFSET_BASIS_64 = 1469598103934665603ULL;
constexpr uint64_t FNV_PRIME_64 = 1099511628211ULL;

inline void fnv1a_mix_u64(uint64_t& hash, uint64_t value) {
    hash ^= value;
    hash *= FNV_PRIME_64;
}

uint64_t hash_layer_geometry(const davinci::geometry::LayerPolygons& layer) {
    uint64_t hash = FNV_OFFSET_BASIS_64;
    fnv1a_mix_u64(hash, static_cast<uint64_t>(layer.layer_key));
    fnv1a_mix_u64(hash, static_cast<uint64_t>(layer.paths.size()));
    for (const auto& path : layer.paths) {
        fnv1a_mix_u64(hash, static_cast<uint64_t>(path.size()));
        for (const auto& pt : path) {
            fnv1a_mix_u64(hash, static_cast<uint64_t>(pt.x));
            fnv1a_mix_u64(hash, static_cast<uint64_t>(pt.y));
        }
    }
    return hash;
}

DensityAnalysisCacheKey make_density_cache_key(
    const davinci::geometry::LayerPolygons& input,
    const davinci::geometry::DensityOptions& options
) {
    DensityAnalysisCacheKey key;
    key.tile_width = options.tile_width;
    key.tile_height = options.tile_height;
    key.step_x = (options.step_x > 0) ? options.step_x : options.tile_width;
    key.step_y = (options.step_y > 0) ? options.step_y : options.tile_height;
    key.has_origin = options.has_origin;
    key.origin_x = options.origin_x;
    key.origin_y = options.origin_y;
    key.has_tile_count = options.has_tile_count;
    key.tile_count_x = options.tile_count_x;
    key.tile_count_y = options.tile_count_y;
    key.padding_mode = static_cast<uint8_t>(options.padding_mode);
    key.has_boundary_signature =
        options.boundary_layer != nullptr &&
        options.padding_mode == davinci::geometry::DensityPaddingMode::Ignore;
    if (key.has_boundary_signature) {
        key.boundary_signature = hash_layer_geometry(*options.boundary_layer);
    }
    key.analysis_bbox = davinci::geometry::DensityAnalyzer::compute_analysis_bbox(input, options);
    return key;
}

} // namespace

bool DensityAnalysisCacheKey::operator==(const DensityAnalysisCacheKey& other) const {
    return tile_width == other.tile_width &&
           tile_height == other.tile_height &&
           step_x == other.step_x &&
           step_y == other.step_y &&
           has_origin == other.has_origin &&
           origin_x == other.origin_x &&
           origin_y == other.origin_y &&
           has_tile_count == other.has_tile_count &&
           tile_count_x == other.tile_count_x &&
           tile_count_y == other.tile_count_y &&
           padding_mode == other.padding_mode &&
           has_boundary_signature == other.has_boundary_signature &&
           boundary_signature == other.boundary_signature &&
           analysis_bbox.min_x == other.analysis_bbox.min_x &&
           analysis_bbox.min_y == other.analysis_bbox.min_y &&
           analysis_bbox.max_x == other.analysis_bbox.max_x &&
           analysis_bbox.max_y == other.analysis_bbox.max_y;
}

void DensityAnalysisCache::invalidate() noexcept {
    entry_.reset();
}

void DensityAnalysisCache::swap(DensityAnalysisCache& other) noexcept {
    entry_.swap(other.entry_);
}

const davinci::geometry::DensityPreparedResult& DensityAnalysisCache::get_or_prepare(
    const davinci::geometry::LayerPolygons& input,
    const davinci::geometry::DensityOptions& options
) {
    const DensityAnalysisCacheKey key = make_density_cache_key(input, options);
    if (!entry_ || !(entry_->key == key)) {
        DensityAnalysisCacheEntry entry;
        entry.key = key;
        entry.prepared = davinci::geometry::DensityAnalyzer::prepare(input, options);
        entry_ = std::make_unique<DensityAnalysisCacheEntry>(std::move(entry));
    }
    return entry_->prepared;
}

} // namespace davinci::api::detail
