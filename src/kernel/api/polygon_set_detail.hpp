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

// What the parts of polygon_set.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: polygon_set.cpp, polygon_set_edges.cpp, polygon_set_filters.cpp,
// polygon_set_join.cpp, polygon_set_booleans.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "geometry/reference_perimeter.hpp"
#include "api/polygon_set.hpp"
#include "api/polygon/component_grouping.hpp"
#include "api/edge_set.hpp"
#include "api/angle_filter.hpp"
#include "api/layout_cache.hpp"
#include "common/numeric_utils.hpp"
#include "filtering/filters/geometric.hpp"
#include "filtering/hole_filter.hpp"
#include "filtering/perimeter_filter.hpp"
#include "filtering/polygon_relation.hpp"
#include "filtering/edge_relation.hpp"
#include "filtering/detail/edge_spatial_index.hpp"
#include "geometry/density_analyzer.hpp"
#include "geometry/layer_memory.hpp"
#include "geometry/packed_rings.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/topology.hpp"
#include "geometry/polygon_merger.hpp"
#include "io/polygon_cache_utils.hpp"
#include "io/memory_cache.hpp"
#include "io/stream_reader.hpp"
#include "io/parsers/gds_parser.hpp"
#include "operations/corner_operation.hpp"
#include "operations/middle_operation.hpp"
#include "operations/move_operation.hpp"
#include "operations/rotate_operation.hpp"
#include <fstream>
#include <filesystem>
#include <malloc.h>
#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <cstring>
#include <unordered_map>
#include "geometry/boolean_engine.hpp"
#include "geometry/edge_pair_marker.hpp"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace polygon_set_detail {}
using namespace polygon_set_detail;

namespace davinci::api {

namespace polygon_set_detail {}
using namespace polygon_set_detail;

}  // namespace davinci::api

namespace polygon_set_detail {

    using davinci::common::clamp_i64_to_i32;

    using davinci::io::PolygonCacheHeader;

    using davinci::io::read_polygon_cache_header;

    using davinci::io::read_polygon_cache_record;

    using davinci::io::visit_polygon_cache_records;

    using davinci::io::write_polygon_cache_record;

    constexpr size_t kPolygonStreamBufferBytes = 8u * 1024u * 1024u;

    constexpr size_t kPolygonCacheCopyBufferBytes = 1u * 1024u * 1024u;

    constexpr long double kPendingTransformSnapEps = 1e-12L;

    constexpr long double kPiLocal = 3.141592653589793238462643383279502884L;

    using davinci::filtering::detail::BBox64;

    using davinci::filtering::detail::EdgeSpatialIndex;

    using davinci::filtering::detail::segment_bbox_overlaps;

    inline int64_t expand_bbox_low(int64_t value, int64_t delta) noexcept {
        if (delta <= 0) return value;
        if (value < std::numeric_limits<int64_t>::min() + delta) {
            return std::numeric_limits<int64_t>::min();
        }
        return value - delta;
    }

    inline int64_t expand_bbox_high(int64_t value, int64_t delta) noexcept {
        if (delta <= 0) return value;
        if (value > std::numeric_limits<int64_t>::max() - delta) {
            return std::numeric_limits<int64_t>::max();
        }
        return value + delta;
    }

    inline bool relation_count_needs_merged_edges(int64_t min_count, int64_t max_count) noexcept {
        return min_count > 1 || max_count != std::numeric_limits<int64_t>::max();
    }

    enum class EdgeModeValue : int32_t {
        All = 0,
        Convex = 1,
        Concave = 2,
        StepIn = 3,
        StepOut = 4,
        Step = 5,
        NotConvex = 6,
        NotConcave = 7,
        NotStepIn = 8,
        NotStepOut = 9,
        NotStep = 10,
    };

    inline bool is_valid_edge_mode(int32_t mode) noexcept {
        return mode >= static_cast<int32_t>(EdgeModeValue::All) &&
               mode <= static_cast<int32_t>(EdgeModeValue::NotStep);
    }

    inline int8_t turn_sign(const Clipper2Lib::Point64& prev,
                     const Clipper2Lib::Point64& curr,
                     const Clipper2Lib::Point64& next) noexcept {
        const int64_t ax = curr.x - prev.x;
        const int64_t ay = curr.y - prev.y;
        const int64_t bx = next.x - curr.x;
        const int64_t by = next.y - curr.y;
        const __int128 cross =
            static_cast<__int128>(ax) * static_cast<__int128>(by) -
            static_cast<__int128>(ay) * static_cast<__int128>(bx);
        if (cross > 0) return 1;
        if (cross < 0) return -1;
        return 0;
    }

    inline int64_t round_move_delta_to_int64_local(double value) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("move expects finite dx and dy");
        }

        constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
        constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
        const long double wide = static_cast<long double>(value);
        if (wide < kInt64Min || wide > kInt64Max) {
            throw std::runtime_error("move shift is out of int64 range");
        }

        return static_cast<int64_t>(std::llround(value));
    }

    inline bool near_long_double_local(long double value, long double target) {
        return std::fabs(value - target) <= kPendingTransformSnapEps;
    }

    inline void validate_relation_count_bounds_local(
        const char* method_name,
        int64_t min_count,
        int64_t max_count) {
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error(std::string(method_name) + " expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error(std::string(method_name) + " expects min_count <= max_count");
        }
    }

    void normalize_pending_transform_local(long double& scale_value,
                                           long double& cos_value,
                                           long double& sin_value,
                                           long double& tx_dbu,
                                           long double& ty_dbu);

    inline void compose_pending_scale_local(long double& scale_value,
                                     long double& tx_dbu,
                                     long double& ty_dbu,
                                     double factor) {
        if (!std::isfinite(factor) || factor <= 0.0) {
            throw std::runtime_error("scale expects a finite factor > 0");
        }

        const long double factor_ld = static_cast<long double>(factor);
        scale_value *= factor_ld;
        tx_dbu *= factor_ld;
        ty_dbu *= factor_ld;
        long double cos_dummy = 1.0L;
        long double sin_dummy = 0.0L;
        normalize_pending_transform_local(scale_value, cos_dummy, sin_dummy, tx_dbu, ty_dbu);
    }

    inline void compose_pending_translation_local(long double& tx_dbu,
                                           long double& ty_dbu,
                                           int64_t dx_dbu,
                                           int64_t dy_dbu) {
        tx_dbu += static_cast<long double>(dx_dbu);
        ty_dbu += static_cast<long double>(dy_dbu);
    }

    using SteadyClock = std::chrono::steady_clock;

    inline double seconds_since(const SteadyClock::time_point& start) {
        return std::chrono::duration_cast<std::chrono::duration<double>>(SteadyClock::now() - start).count();
    }

    bool debug_flag_enabled_local(const char* name);

    inline std::unique_ptr<davinci::api::PolygonSet> wrap_density_analysis_result(
        uint32_t layer_key,
        davinci::geometry::DensityAnalysisResult&& analysis
    ) {
        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = layer_key;
        res_layer.paths = std::move(analysis.tiles);
        davinci::geometry::topology::assign_self_topology(res_layer);
        // Density markers are independent sampling windows.
        // Overlapping windows must not be geometrically unioned.
        res_layer.merge_normalized = false;
        res_layer.merge_sticky_raw = true;

        auto out = std::make_unique<davinci::api::PolygonSet>(std::move(res_layer));
        out->set_derived_layer(true);
        return out;
    }

    inline int64_t extent_min_coord_local(int64_t value, double enlargement_dbu) {
        return static_cast<int64_t>(
            std::floor(static_cast<double>(value) - enlargement_dbu)
        );
    }

    inline int64_t extent_max_coord_local(int64_t value, double enlargement_dbu) {
        return static_cast<int64_t>(
            std::ceil(static_cast<double>(value) + enlargement_dbu)
        );
    }

    inline Clipper2Lib::Path64 make_extent_box_path_local(
        int64_t min_x,
        int64_t min_y,
        int64_t max_x,
        int64_t max_y
    ) {
        Clipper2Lib::Path64 path;
        path.reserve(4);
        if (min_x == max_x && min_y != max_y) {
            path.push_back(Clipper2Lib::Point64(min_x, min_y));
            path.push_back(Clipper2Lib::Point64(max_x, max_y));
            path.push_back(Clipper2Lib::Point64(max_x, max_y));
            path.push_back(Clipper2Lib::Point64(min_x, min_y));
            return path;
        }

        path.push_back(Clipper2Lib::Point64(min_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, max_y));
        path.push_back(Clipper2Lib::Point64(min_x, max_y));
        return path;
    }

    inline bool extent_ref_request_is_degenerate_local(double fx1, double fy1, double fx2, double fy2) {
        return fx1 == fx2 || fy1 == fy2;
    }

    struct ExtentRefBoundsLocal {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        bool initialized = false;
    };

    inline void merge_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
                                       int64_t min_x,
                                       int64_t min_y,
                                       int64_t max_x,
                                       int64_t max_y) {
        if (!acc.initialized) {
            acc.min_x = min_x;
            acc.min_y = min_y;
            acc.max_x = max_x;
            acc.max_y = max_y;
            acc.initialized = true;
            return;
        }

        acc.min_x = std::min<int64_t>(acc.min_x, min_x);
        acc.min_y = std::min<int64_t>(acc.min_y, min_y);
        acc.max_x = std::max<int64_t>(acc.max_x, max_x);
        acc.max_y = std::max<int64_t>(acc.max_y, max_y);
    }

    inline void accumulate_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
                                            const Clipper2Lib::Point64* points,
                                            size_t point_count) {
        if (!points || point_count == 0) {
            return;
        }

        int64_t min_x = points[0].x;
        int64_t min_y = points[0].y;
        int64_t max_x = points[0].x;
        int64_t max_y = points[0].y;

        for (size_t i = 1; i < point_count; ++i) {
            const auto& point = points[i];
            if (point.x < min_x) min_x = point.x;
            if (point.y < min_y) min_y = point.y;
            if (point.x > max_x) max_x = point.x;
            if (point.y > max_y) max_y = point.y;
        }

        merge_extent_ref_bounds_local(acc, min_x, min_y, max_x, max_y);
    }

    inline void accumulate_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
                                            const Clipper2Lib::Path64& path) {
        accumulate_extent_ref_bounds_local(acc, path.data(), path.size());
    }

    inline int64_t round_half_up_to_int64_local(long double value, const char* context) {
        constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
        constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
        if (value < kInt64Min || value > kInt64Max) {
            throw std::runtime_error(std::string("extent_refs caused int64 overflow on ") + context);
        }
        return static_cast<int64_t>(std::floor(value + 0.5L));
    }

    inline int64_t extent_ref_coord_local(int64_t min_coord, int64_t max_coord, double fraction, const char* axis) {
        if (!std::isfinite(fraction)) {
            throw std::runtime_error("extent_refs expects finite relative coordinates");
        }

        const long double min_val = static_cast<long double>(min_coord);
        const long double max_val = static_cast<long double>(max_coord);
        const long double span = max_val - min_val;
        return round_half_up_to_int64_local(
            min_val + span * static_cast<long double>(fraction),
            axis
        );
    }

    inline bool validate_topology_indices(const std::vector<int32_t>& parent_idx,
                                   const std::vector<int32_t>& owner_idx,
                                   size_t path_count) {
        return davinci::geometry::topology::validate_indices(parent_idx, owner_idx, path_count);
    }

    inline void assign_self_topology(davinci::geometry::LayerPolygons& layer) {
        davinci::geometry::topology::assign_self_topology(layer);
    }

    void attach_boolean_topology(davinci::geometry::LayerPolygons& layer);

    inline void ensure_property_boolean_topology(
        davinci::geometry::LayerPolygons& layer,
        const char* context) {
        if (layer.has_valid_topology()) {
            return;
        }
        davinci::geometry::topology::attach_or_throw(layer, context);
    }

    inline void enforce_topology_invariant_or_throw(
        davinci::geometry::LayerPolygons& layer,
        const char* context) {
        davinci::geometry::topology::enforce_or_throw(layer, context);
    }

    struct PropertyBooleanGroup {
        std::string signature;
        int32_t property_set_idx = -1;
        Clipper2Lib::Paths64 paths;
    };

    inline int32_t owner_property_set_idx_local(
        const davinci::geometry::LayerPolygons& layer,
        size_t path_idx) {
        if (!layer.has_output_properties() || path_idx >= layer.paths.size()) {
            return -1;
        }
        const int32_t owner = davinci::geometry::topology::normalize_owner_index(
            layer.owner_idx[path_idx],
            layer.paths.size(),
            path_idx
        );
        if (owner < 0 || static_cast<size_t>(owner) >= layer.path_property_set_idx.size()) {
            return -1;
        }
        return layer.path_property_set_idx[static_cast<size_t>(owner)];
    }

    template <typename MetricFn>
    davinci::geometry::LayerPolygons select_owner_groups_without_metric(
        const davinci::geometry::LayerPolygons& input,
        double min_val,
        double max_val,
        const char* context,
        bool max_inclusive,
        MetricFn&& metric_fn) {
        if (max_val < min_val) {
            throw std::runtime_error(std::string(context) + " expects min_val <= max_val");
        }

        davinci::geometry::LayerPolygons out;
        out.layer_key = input.layer_key;
        if (input.paths.empty()) {
            return out;
        }
        if (!input.has_valid_topology()) {
            throw std::runtime_error(
                std::string(context) + " requires topology metadata for non-empty input"
            );
        }

        const std::vector<long double> owner_areas =
            davinci::filtering::filters::detail::compute_owner_filled_areas(input);
        const std::vector<davinci::filtering::filters::detail::OwnerBounds> owner_bounds =
            davinci::filtering::filters::detail::compute_owner_bounds(input);
        std::vector<uint8_t> owner_selected(input.paths.size(), 0);

        for (size_t i = 0; i < input.paths.size(); ++i) {
            const int32_t owner =
                davinci::geometry::topology::normalize_owner_index(input.owner_idx[i], input.paths.size(), i);
            if (owner != static_cast<int32_t>(i)) {
                continue;
            }

            const double metric = metric_fn(i, owner_areas, owner_bounds);
            const bool in_range = metric >= min_val
                && (max_inclusive ? metric <= max_val : metric < max_val);
            if (!in_range) {
                owner_selected[i] = 1;
            }
        }

        return davinci::filtering::filters::detail::select_owner_groups(input, owner_selected);
    }

    inline int32_t shift_topology_index(int32_t value, int64_t base_idx) {
        if (value < 0) {
            return -1;
        }
        return static_cast<int32_t>(base_idx + static_cast<int64_t>(value));
    }

    inline bool copy_remaining_stream_bytes(std::istream& in, std::ofstream& out) {
        std::vector<char> buffer(kPolygonCacheCopyBufferBytes);
        while (in) {
            in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize read_bytes = in.gcount();
            if (read_bytes <= 0) {
                break;
            }
            out.write(buffer.data(), read_bytes);
            if (!out) {
                return false;
            }
        }
        return !in.bad();
    }

    void append_layer_copy_with_shift(
        davinci::geometry::LayerPolygons& dst,
        const davinci::geometry::LayerPolygons& src);

}  // namespace polygon_set_detail
