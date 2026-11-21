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

namespace {
    using davinci::common::clamp_i64_to_i32;
    using davinci::io::PolygonCacheHeader;
    using davinci::io::PolygonCacheRecordView;
    using davinci::io::read_polygon_cache_header;
    using davinci::io::read_polygon_cache_record;
    using davinci::io::read_polygon_cache_record_view;
    using davinci::io::rewrite_polygon_cache_count;
    using davinci::io::visit_polygon_cache_records;
    using davinci::io::write_polygon_cache_header;
    using davinci::io::write_polygon_cache_record;

    constexpr size_t kPolygonStreamBufferBytes = 8u * 1024u * 1024u;
    constexpr size_t kPolygonCacheCopyBufferBytes = 1u * 1024u * 1024u;
    constexpr long double kPendingTransformSnapEps = 1e-12L;
    constexpr long double kPiLocal = 3.141592653589793238462643383279502884L;

    using davinci::filtering::detail::BBox64;
    using davinci::filtering::detail::EdgeSpatialIndex;
    using davinci::filtering::detail::segment_bbox_overlaps;

    int64_t expand_bbox_low(int64_t value, int64_t delta) noexcept {
        if (delta <= 0) return value;
        if (value < std::numeric_limits<int64_t>::min() + delta) {
            return std::numeric_limits<int64_t>::min();
        }
        return value - delta;
    }

    int64_t expand_bbox_high(int64_t value, int64_t delta) noexcept {
        if (delta <= 0) return value;
        if (value > std::numeric_limits<int64_t>::max() - delta) {
            return std::numeric_limits<int64_t>::max();
        }
        return value + delta;
    }

    uint64_t next_polygon_set_identity() noexcept {
        static std::atomic<uint64_t> next_id{1};
        uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        if (id == 0) {
            id = next_id.fetch_add(1, std::memory_order_relaxed);
            if (id == 0) id = 1;
        }
        return id;
    }

    bool relation_count_needs_merged_edges(int64_t min_count, int64_t max_count) noexcept {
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

    bool is_valid_edge_mode(int32_t mode) noexcept {
        return mode >= static_cast<int32_t>(EdgeModeValue::All) &&
               mode <= static_cast<int32_t>(EdgeModeValue::NotStep);
    }

    int8_t turn_sign(const Clipper2Lib::Point64& prev,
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

    // Edge classification predicate. Each vertex carries a raw turn sign:
    // +1 = left turn (convex on a CCW outer ring), -1 = right turn (concave
    // on a CCW outer ring or any corner on a CW hole), 0 = collinear.
    inline bool edge_mode_keep(int32_t mode, int s_start, int s_end) noexcept {
        switch (mode) {
            case static_cast<int32_t>(EdgeModeValue::All):
                return true;
            case static_cast<int32_t>(EdgeModeValue::Convex):
                return s_start > 0 && s_end > 0;
            case static_cast<int32_t>(EdgeModeValue::Concave):
                return s_start < 0 && s_end < 0;
            case static_cast<int32_t>(EdgeModeValue::Step):
                return (s_start > 0 && s_end < 0) || (s_start < 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::StepIn):
                return s_start < 0 && s_end > 0;
            case static_cast<int32_t>(EdgeModeValue::StepOut):
                return s_start > 0 && s_end < 0;
            case static_cast<int32_t>(EdgeModeValue::NotConvex):
                return !(s_start > 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::NotConcave):
                return !(s_start < 0 && s_end < 0);
            case static_cast<int32_t>(EdgeModeValue::NotStep):
                return !((s_start > 0 && s_end < 0) || (s_start < 0 && s_end > 0));
            case static_cast<int32_t>(EdgeModeValue::NotStepIn):
                return !(s_start < 0 && s_end > 0);
            case static_cast<int32_t>(EdgeModeValue::NotStepOut):
                return !(s_start > 0 && s_end < 0);
            default:
                return true;
        }
    }

    int64_t round_move_delta_to_int64_local(double value) {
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

    bool near_long_double_local(long double value, long double target) {
        return std::fabs(value - target) <= kPendingTransformSnapEps;
    }

    void validate_relation_count_bounds_local(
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
                                           long double& ty_dbu) {
        if (near_long_double_local(scale_value, 1.0L)) {
            scale_value = 1.0L;
        }

        if (near_long_double_local(cos_value, 1.0L) && near_long_double_local(sin_value, 0.0L)) {
            cos_value = 1.0L;
            sin_value = 0.0L;
        } else if (near_long_double_local(cos_value, 0.0L) && near_long_double_local(sin_value, 1.0L)) {
            cos_value = 0.0L;
            sin_value = 1.0L;
        } else if (near_long_double_local(cos_value, -1.0L) && near_long_double_local(sin_value, 0.0L)) {
            cos_value = -1.0L;
            sin_value = 0.0L;
        } else if (near_long_double_local(cos_value, 0.0L) && near_long_double_local(sin_value, -1.0L)) {
            cos_value = 0.0L;
            sin_value = -1.0L;
        }

        if (near_long_double_local(tx_dbu, 0.0L)) {
            tx_dbu = 0.0L;
        }
        if (near_long_double_local(ty_dbu, 0.0L)) {
            ty_dbu = 0.0L;
        }
    }

    bool pending_transform_is_identity_local(long double scale_value,
                                             long double cos_value,
                                             long double sin_value,
                                             long double tx_dbu,
                                             long double ty_dbu) {
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dbu, ty_dbu);
        return scale_value == 1.0L &&
               cos_value == 1.0L &&
               sin_value == 0.0L &&
               tx_dbu == 0.0L &&
               ty_dbu == 0.0L;
    }

    bool pending_transform_is_axis_aligned_local(long double scale_value,
                                                 long double cos_value,
                                                 long double sin_value) {
        long double tx_dummy = 0.0L;
        long double ty_dummy = 0.0L;
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dummy, ty_dummy);
        return scale_value == 1.0L &&
               ((cos_value == 1.0L && sin_value == 0.0L) ||
                (cos_value == 0.0L && sin_value == 1.0L) ||
                (cos_value == -1.0L && sin_value == 0.0L) ||
                (cos_value == 0.0L && sin_value == -1.0L));
    }

    void compose_pending_scale_local(long double& scale_value,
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

    void compose_pending_translation_local(long double& tx_dbu,
                                           long double& ty_dbu,
                                           int64_t dx_dbu,
                                           int64_t dy_dbu) {
        tx_dbu += static_cast<long double>(dx_dbu);
        ty_dbu += static_cast<long double>(dy_dbu);
    }

    void compose_pending_rotation_local(long double& scale_value,
                                        long double& cos_value,
                                        long double& sin_value,
                                        long double& tx_dbu,
                                        long double& ty_dbu,
                                        double angle_deg) {
        if (!std::isfinite(angle_deg)) {
            throw std::runtime_error("rotate expects a finite angle");
        }

        long double normalized = std::fmod(static_cast<long double>(angle_deg), 360.0L);
        if (normalized < 0.0L) {
            normalized += 360.0L;
        }

        long double rot_cos = 1.0L;
        long double rot_sin = 0.0L;
        if (near_long_double_local(normalized, 0.0L) || near_long_double_local(normalized, 360.0L)) {
            rot_cos = 1.0L;
            rot_sin = 0.0L;
        } else if (near_long_double_local(normalized, 90.0L)) {
            rot_cos = 0.0L;
            rot_sin = 1.0L;
        } else if (near_long_double_local(normalized, 180.0L)) {
            rot_cos = -1.0L;
            rot_sin = 0.0L;
        } else if (near_long_double_local(normalized, 270.0L)) {
            rot_cos = 0.0L;
            rot_sin = -1.0L;
        } else {
            const long double radians = normalized * kPiLocal / 180.0L;
            rot_cos = std::cos(radians);
            rot_sin = std::sin(radians);
        }

        const long double next_cos = rot_cos * cos_value - rot_sin * sin_value;
        const long double next_sin = rot_sin * cos_value + rot_cos * sin_value;
        const long double next_tx = rot_cos * tx_dbu - rot_sin * ty_dbu;
        const long double next_ty = rot_sin * tx_dbu + rot_cos * ty_dbu;

        cos_value = next_cos;
        sin_value = next_sin;
        tx_dbu = next_tx;
        ty_dbu = next_ty;
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dbu, ty_dbu);
    }

    int64_t round_long_double_to_int64_checked_local(long double value, const char* axis) {
        constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
        constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
        if (value < kInt64Min - 0.5L || value > kInt64Max + 0.5L) {
            throw std::runtime_error(std::string("transform caused int64 overflow on ") + axis + " coordinate");
        }
        return static_cast<int64_t>(std::llround(value));
    }

    void apply_pending_transform_to_loaded_local(davinci::geometry::LayerPolygons& data,
                                                 long double scale_value,
                                                 long double cos_value,
                                                 long double sin_value,
                                                 long double tx_dbu,
                                                 long double ty_dbu) {
        normalize_pending_transform_local(scale_value, cos_value, sin_value, tx_dbu, ty_dbu);
        if (scale_value == 1.0L && cos_value == 1.0L && sin_value == 0.0L) {
            if (tx_dbu != 0.0L || ty_dbu != 0.0L) {
                davinci::operations::translate_loaded_polygons_in_place(
                    data,
                    static_cast<double>(tx_dbu),
                    static_cast<double>(ty_dbu)
                );
                data.invalidate_source_provenance();
            }
            return;
        }

        for (auto& path : data.paths) {
            for (auto& point : path) {
                const long double x = static_cast<long double>(point.x);
                const long double y = static_cast<long double>(point.y);
                point.x = round_long_double_to_int64_checked_local(
                    scale_value * (x * cos_value - y * sin_value) + tx_dbu,
                    "x"
                );
                point.y = round_long_double_to_int64_checked_local(
                    scale_value * (x * sin_value + y * cos_value) + ty_dbu,
                    "y"
                );
            }
            if (path.size() >= 3) {
                path = Clipper2Lib::TrimCollinear(path, false);
            }
        }
        data.invalidate_source_provenance();
    }

    template <typename MetricFn>
    davinci::geometry::LayerPolygons select_paths_by_metric(
        const davinci::geometry::LayerPolygons& input,
        const davinci::filtering::NumericCondition& cond,
        MetricFn&& metric_fn,
        bool inverse
    ) {
        davinci::geometry::LayerPolygons result;
        result.layer_key = input.layer_key;
        result.paths.reserve(input.paths.size());

        if (input.paths.empty()) {
            return result;
        }
        if (!input.has_valid_topology()) {
            throw std::runtime_error(
                "select_paths_by_metric requires valid topology for non-empty input"
            );
        }

        const size_t n = input.paths.size();
        std::vector<int32_t> old_to_new(n, -1);

        for (size_t i = 0; i < n; ++i) {
            bool keep = cond.matches(metric_fn(input.paths[i]));
            if (inverse) {
                keep = !keep;
            }
            if (!keep) {
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(input.paths[i]);
        }

        if (result.paths.empty()) {
            return result;
        }

        result.parent_idx.assign(result.paths.size(), -1);
        result.owner_idx.assign(result.paths.size(), -1);

        for (size_t old_idx = 0; old_idx < n; ++old_idx) {
            const int32_t new_idx = old_to_new[old_idx];
            if (new_idx < 0) {
                continue;
            }

            int32_t parent = -1;
            const int32_t in_parent = input.parent_idx[old_idx];
            if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                if (remapped_parent >= 0) {
                    parent = remapped_parent;
                }
            }

            const int32_t owner_old =
                davinci::geometry::topology::normalize_owner_index(input.owner_idx[old_idx], n, old_idx);
            int32_t owner = new_idx;
            const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
            if (remapped_owner >= 0) {
                owner = remapped_owner;
            }

            result.parent_idx[static_cast<size_t>(new_idx)] = parent;
            result.owner_idx[static_cast<size_t>(new_idx)] = owner;
        }
        result.topology_valid = true;
        davinci::geometry::properties::copy_selected_path_properties(
            result,
            input,
            old_to_new,
            "select_paths_by_metric"
        );

        return result;
    }

    using SteadyClock = std::chrono::steady_clock;

    double seconds_since(const SteadyClock::time_point& start) {
        return std::chrono::duration_cast<std::chrono::duration<double>>(SteadyClock::now() - start).count();
    }

    bool debug_flag_enabled_local(const char* name) {
        const char* raw = std::getenv(name);
        if (!raw || raw[0] == '\0') return false;
        std::string value(raw);
        value.erase(
            value.begin(),
            std::find_if(
                value.begin(), value.end(),
                [](unsigned char c) { return !std::isspace(c); }
            )
        );
        value.erase(
            std::find_if(
                value.rbegin(), value.rend(),
                [](unsigned char c) { return !std::isspace(c); }
            ).base(),
            value.end()
        );
        if (value.empty()) return false;
        std::transform(
            value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); }
        );
        return value != "0" && value != "false" &&
               value != "off" && value != "no";
    }

    void log_reader_step(const std::string&, double) {
    }

    std::unique_ptr<davinci::api::PolygonSet> wrap_density_analysis_result(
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

    int64_t extent_min_coord_local(int64_t value, double enlargement_dbu) {
        return static_cast<int64_t>(
            std::floor(static_cast<double>(value) - enlargement_dbu)
        );
    }

    int64_t extent_max_coord_local(int64_t value, double enlargement_dbu) {
        return static_cast<int64_t>(
            std::ceil(static_cast<double>(value) + enlargement_dbu)
        );
    }

    Clipper2Lib::Path64 make_extent_box_path_local(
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

    bool extent_ref_request_is_degenerate_local(double fx1, double fy1, double fx2, double fy2) {
        return fx1 == fx2 || fy1 == fy2;
    }

    struct ExtentRefBoundsLocal {
        int64_t min_x = 0;
        int64_t min_y = 0;
        int64_t max_x = 0;
        int64_t max_y = 0;
        bool initialized = false;
    };

    void merge_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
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

    void accumulate_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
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

    void accumulate_extent_ref_bounds_local(ExtentRefBoundsLocal& acc,
                                            const Clipper2Lib::Path64& path) {
        accumulate_extent_ref_bounds_local(acc, path.data(), path.size());
    }

    int64_t round_half_up_to_int64_local(long double value, const char* context) {
        constexpr long double kInt64Min = static_cast<long double>(std::numeric_limits<int64_t>::min());
        constexpr long double kInt64Max = static_cast<long double>(std::numeric_limits<int64_t>::max());
        if (value < kInt64Min || value > kInt64Max) {
            throw std::runtime_error(std::string("extent_refs caused int64 overflow on ") + context);
        }
        return static_cast<int64_t>(std::floor(value + 0.5L));
    }

    int64_t extent_ref_coord_local(int64_t min_coord, int64_t max_coord, double fraction, const char* axis) {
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

    template <typename Visitor>
    void visit_extent_ref_bounds_local(const davinci::geometry::LayerPolygons& data,
                                       bool is_offloaded,
                                       bool is_streaming,
                                       size_t streaming_count,
                                       const std::string& cache_path,
                                       Visitor visitor) {
        const bool has_input =
            (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
        if (!has_input) {
            return;
        }

        auto emit_bounds = [&](const ExtentRefBoundsLocal& bounds) {
            if (!bounds.initialized) {
                return;
            }
            visitor(bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y);
        };

        if (is_offloaded && !is_streaming) {
            const size_t path_count = streaming_count;
            std::vector<int32_t> owner_order;
            owner_order.reserve(path_count);
            std::unordered_map<int32_t, ExtentRefBoundsLocal> owner_bounds;
            owner_bounds.reserve(path_count);

            if (!visit_polygon_cache_records(
                    cache_path,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64* points,
                        size_t point_count,
                        int32_t,
                        int32_t owner_idx) {
                        if (!points || point_count == 0) {
                            return;
                        }

                        const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                            owner_idx,
                            path_count,
                            path_index
                        );
                        auto [it, inserted] = owner_bounds.try_emplace(owner);
                        if (inserted) {
                            owner_order.push_back(owner);
                        }
                        accumulate_extent_ref_bounds_local(it->second, points, point_count);
                    })) {
                throw std::runtime_error("extent_refs failed to scan polygon cache");
            }

            for (int32_t owner : owner_order) {
                emit_bounds(owner_bounds.at(owner));
            }
            return;
        }

        const size_t n = data.paths.size();
        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            std::vector<int32_t> owner_order;
            owner_order.reserve(n);
            std::unordered_map<int32_t, ExtentRefBoundsLocal> owner_bounds;
            owner_bounds.reserve(n);

            for (size_t path_index = 0; path_index < n; ++path_index) {
                const auto& path = data.paths[path_index];
                if (path.empty()) {
                    continue;
                }

                const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[path_index],
                    n,
                    path_index
                );
                auto [it, inserted] = owner_bounds.try_emplace(owner);
                if (inserted) {
                    owner_order.push_back(owner);
                }
                accumulate_extent_ref_bounds_local(it->second, path);
            }

            for (int32_t owner : owner_order) {
                emit_bounds(owner_bounds.at(owner));
            }
            return;
        }

        for (const auto& path : data.paths) {
            if (path.empty()) {
                continue;
            }
            ExtentRefBoundsLocal bounds;
            accumulate_extent_ref_bounds_local(bounds, path);
            emit_bounds(bounds);
        }
    }

    bool validate_topology_indices(const std::vector<int32_t>& parent_idx,
                                   const std::vector<int32_t>& owner_idx,
                                   size_t path_count) {
        return davinci::geometry::topology::validate_indices(parent_idx, owner_idx, path_count);
    }

    void assign_self_topology(davinci::geometry::LayerPolygons& layer) {
        davinci::geometry::topology::assign_self_topology(layer);
    }

    // THE TOPOLOGY OF A UNION'S OR A BOOLEAN'S ANSWER, polygons touching at
    // a point joined first. KLayout's merged region holds polygons that touch
    // at a point as ONE polygon (a pinch vertex); Clipper2 emits them as
    // separate paths, which would split the body and lose the pairs a check
    // finds across the pinch (a width across it).
    //
    // EVERY ANSWER OF TWO PATHS OR MORE GOES THROUGH THE STITCH. It was
    // stitched only when two paths shared a vertex -- but a touch can also be
    // a vertex of one path lying inside an edge of another, and Clipper2
    // drops that point from the straight edge it lies on, so no vertex is
    // shared: a hexagon with a 100 dbu box resting by one corner on the
    // middle of each sloped side stayed 7 polygons (KLayout's merge: 1), and
    // a triangle whose apex rests inside a box's side stayed 2. The stitch's
    // own search finds every kind of touch (a shared vertex, a vertex inside
    // an axis-parallel or a sloped edge) and gives the paths back as they are
    // when there is none; its cost is a sort of the answer's vertices
    // (PolygonMerger::stitch_point_touching_paths). The product's merges
    // and booleans run the exact union (bridge/exact.cpp), which joins its
    // answers the same way; this is the geometry core's own.
    void attach_boolean_topology(davinci::geometry::LayerPolygons& layer) {
        if (layer.paths.size() >= 2) {
            layer.paths = davinci::geometry::PolygonMerger::stitch_point_touching_paths(
                std::move(layer.paths));
        }
        davinci::geometry::topology::attach_or_throw(layer, "attach_boolean_topology");
        layer.merge_normalized = true;
    }

    void ensure_property_boolean_topology(
        davinci::geometry::LayerPolygons& layer,
        const char* context) {
        if (layer.has_valid_topology()) {
            return;
        }
        davinci::geometry::topology::attach_or_throw(layer, context);
    }

    void enforce_topology_invariant_or_throw(
        davinci::geometry::LayerPolygons& layer,
        const char* context) {
        davinci::geometry::topology::enforce_or_throw(layer, context);
    }

    struct PropertyBooleanGroup {
        std::string signature;
        int32_t property_set_idx = -1;
        Clipper2Lib::Paths64 paths;
    };

    int32_t owner_property_set_idx_local(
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

    std::vector<PropertyBooleanGroup> build_property_boolean_groups(
        const davinci::geometry::LayerPolygons& layer) {
        std::vector<PropertyBooleanGroup> groups;
        groups.reserve(layer.paths.size());

        std::unordered_map<std::string, size_t> signature_to_group;
        signature_to_group.reserve(layer.paths.size());

        for (size_t i = 0; i < layer.paths.size(); ++i) {
            const int32_t prop_idx = owner_property_set_idx_local(layer, i);
            const std::string signature =
                davinci::geometry::properties::canonical_property_signature(layer, prop_idx);

            auto it = signature_to_group.find(signature);
            if (it == signature_to_group.end()) {
                const size_t group_idx = groups.size();
                signature_to_group.emplace(signature, group_idx);
                PropertyBooleanGroup group;
                group.signature = signature;
                group.property_set_idx = prop_idx;
                groups.push_back(std::move(group));
                it = signature_to_group.find(signature);
            } else if (groups[it->second].property_set_idx < 0 && prop_idx >= 0) {
                groups[it->second].property_set_idx = prop_idx;
            }
            groups[it->second].paths.push_back(layer.paths[i]);
        }
        return groups;
    }

    bool property_group_match(
        davinci::geometry::PropertyConstraint pc,
        const std::string& lhs_signature,
        const std::string& rhs_signature) noexcept {
        switch (pc) {
            case davinci::geometry::PropertyConstraint::IgnoreProperties:
            case davinci::geometry::PropertyConstraint::NoPropertyConstraint:
                return true;
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraint:
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop:
                return lhs_signature == rhs_signature;
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraint:
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop:
                return lhs_signature != rhs_signature;
        }
        return true;
    }

    davinci::geometry::PropertyConstraint property_keep_variant(
        davinci::geometry::PropertyConstraint pc) noexcept {
        switch (pc) {
            case davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop:
                return davinci::geometry::PropertyConstraint::SamePropertiesConstraint;
            case davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop:
                return davinci::geometry::PropertyConstraint::DifferentPropertiesConstraint;
            default:
                return pc;
        }
    }

    bool should_preserve_unmodified_not_sources(
        davinci::geometry::PropertyConstraint pc) noexcept {
        return pc == davinci::geometry::PropertyConstraint::SamePropertiesConstraintDrop ||
               pc == davinci::geometry::PropertyConstraint::DifferentPropertiesConstraintDrop;
    }

    Clipper2Lib::Paths64 collect_matching_group_paths(
        const PropertyBooleanGroup& subject_group,
        const std::vector<PropertyBooleanGroup>& clip_groups,
        davinci::geometry::PropertyConstraint pc) {
        size_t reserve_count = 0u;
        for (const auto& clip_group : clip_groups) {
            if (property_group_match(pc, subject_group.signature, clip_group.signature)) {
                reserve_count += clip_group.paths.size();
            }
        }

        Clipper2Lib::Paths64 out;
        out.reserve(reserve_count);
        for (const auto& clip_group : clip_groups) {
            if (!property_group_match(pc, subject_group.signature, clip_group.signature)) {
                continue;
            }
            out.insert(out.end(), clip_group.paths.begin(), clip_group.paths.end());
        }
        return out;
    }

    void split_paths_by_bbox_overlap(
        const Clipper2Lib::Paths64& subject_paths,
        const Clipper2Lib::Paths64& clip_paths,
        Clipper2Lib::Paths64& overlapping,
        Clipper2Lib::Paths64& non_overlapping) {
        std::vector<Clipper2Lib::Rect64> clip_bounds;
        clip_bounds.reserve(clip_paths.size());
        for (const auto& clip_path : clip_paths) {
            if (clip_path.empty()) {
                continue;
            }
            const auto bounds = Clipper2Lib::GetBounds(clip_path);
            if (!bounds.IsEmpty()) {
                clip_bounds.push_back(bounds);
            }
        }

        overlapping.clear();
        non_overlapping.clear();
        overlapping.reserve(subject_paths.size());
        non_overlapping.reserve(subject_paths.size());

        for (const auto& subject_path : subject_paths) {
            if (subject_path.empty() || clip_bounds.empty()) {
                non_overlapping.push_back(subject_path);
                continue;
            }

            const auto subject_bounds = Clipper2Lib::GetBounds(subject_path);
            bool intersects_clip = false;
            for (const auto& clip_bounds_item : clip_bounds) {
                if (subject_bounds.Intersects(clip_bounds_item)) {
                    intersects_clip = true;
                    break;
                }
            }

            if (intersects_clip) {
                overlapping.push_back(subject_path);
            } else {
                non_overlapping.push_back(subject_path);
            }
        }
    }

    void append_property_boolean_result(
        davinci::geometry::LayerPolygons& dst,
        Clipper2Lib::Paths64&& paths,
        const davinci::geometry::LayerPolygons& property_source,
        int32_t source_property_set_idx,
        davinci::geometry::PropertyConstraint pc) {
        if (paths.empty()) {
            return;
        }

        davinci::geometry::LayerPolygons group_layer;
        group_layer.layer_key = dst.layer_key;
        group_layer.paths = std::move(paths);
        attach_boolean_topology(group_layer);

        const size_t dst_begin = dst.paths.size();
        const size_t group_count = group_layer.paths.size();
        dst.paths.reserve(dst_begin + group_count);
        dst.parent_idx.reserve(dst_begin + group_count);
        dst.owner_idx.reserve(dst_begin + group_count);

        for (auto& path : group_layer.paths) {
            dst.paths.push_back(std::move(path));
        }
        for (const int32_t parent : group_layer.parent_idx) {
            dst.parent_idx.push_back(parent < 0 ? -1 : parent + static_cast<int32_t>(dst_begin));
        }
        for (const int32_t owner : group_layer.owner_idx) {
            dst.owner_idx.push_back(owner < 0 ? -1 : owner + static_cast<int32_t>(dst_begin));
        }

        if (!dst.property_sets.empty() || !dst.path_property_set_idx.empty() ||
            (davinci::geometry::pc_keep(pc) && source_property_set_idx >= 0)) {
            davinci::geometry::properties::ensure_path_property_index_size(dst);
        }

        if (davinci::geometry::pc_keep(pc) && source_property_set_idx >= 0) {
            const int32_t dst_property_set_idx =
                davinci::geometry::properties::clone_property_set(
                    dst,
                    property_source,
                    static_cast<size_t>(source_property_set_idx)
                );
            if (dst_property_set_idx >= 0) {
                for (size_t i = dst_begin; i < dst_begin + group_count; ++i) {
                    dst.path_property_set_idx[i] = dst_property_set_idx;
                }
            }
        }

        // Each property group is a separate logical polygon body; cross-group
        // nesting/overlap must not turn one property's rings into another's holes.
        dst.topology_valid = true;
    }

    // For a property-aware difference (NOT or ANDNOT), separates the subject
    // paths that pass through unmodified from those that must be sent to the
    // boolean engine. Passthrough paths are emitted to `dst` immediately with
    // keep semantics (so drop variants don't strip properties from polygons
    // the engine never touched). The returned paths are what the caller should
    // feed to Clipper; an empty return means the full subject was passthrough
    // and the engine call can be skipped entirely.
    Clipper2Lib::Paths64 split_subject_paths_for_property_difference(
        const PropertyBooleanGroup& subject_group,
        const Clipper2Lib::Paths64& clip_paths,
        davinci::geometry::PropertyConstraint property_constraint,
        const davinci::geometry::LayerPolygons& subject_data,
        davinci::geometry::LayerPolygons& dst) {
        if (clip_paths.empty()) {
            Clipper2Lib::Paths64 passthrough = subject_group.paths;
            append_property_boolean_result(
                dst,
                std::move(passthrough),
                subject_data,
                subject_group.property_set_idx,
                property_keep_variant(property_constraint)
            );
            return {};
        }

        if (!should_preserve_unmodified_not_sources(property_constraint)) {
            return subject_group.paths;
        }

        Clipper2Lib::Paths64 engine_subject;
        Clipper2Lib::Paths64 passthrough;
        split_paths_by_bbox_overlap(
            subject_group.paths,
            clip_paths,
            engine_subject,
            passthrough
        );

        if (!passthrough.empty()) {
            append_property_boolean_result(
                dst,
                std::move(passthrough),
                subject_data,
                subject_group.property_set_idx,
                property_keep_variant(property_constraint)
            );
        }

        return engine_subject;
    }

    std::pair<davinci::geometry::LayerPolygons, davinci::geometry::LayerPolygons>
    compute_property_andnot_layers(
        const davinci::geometry::LayerPolygons& subject_data,
        const std::vector<PropertyBooleanGroup>& subject_groups,
        const std::vector<PropertyBooleanGroup>& clip_groups,
        davinci::geometry::PropertyConstraint property_constraint) {
        davinci::geometry::LayerPolygons and_layer;
        and_layer.layer_key = subject_data.layer_key;
        davinci::geometry::LayerPolygons not_layer;
        not_layer.layer_key = subject_data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );

            auto engine_subject = split_subject_paths_for_property_difference(
                subject_group,
                clip_paths,
                property_constraint,
                subject_data,
                not_layer
            );
            if (engine_subject.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_andnot(
                engine_subject,
                clip_paths
            );
            append_property_boolean_result(
                and_layer,
                std::move(result_paths.first),
                subject_data,
                subject_group.property_set_idx,
                property_constraint
            );
            append_property_boolean_result(
                not_layer,
                std::move(result_paths.second),
                subject_data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!and_layer.topology_valid) {
            attach_boolean_topology(and_layer);
        }
        if (!not_layer.topology_valid) {
            attach_boolean_topology(not_layer);
        }
        return {std::move(and_layer), std::move(not_layer)};
    }

    std::vector<uint8_t> compute_depth_parity(const std::vector<int32_t>& parent_idx) {
        return davinci::geometry::topology::compute_depth_parity(parent_idx);
    }

    long double accumulate_topology_area(
        const std::vector<long double>& abs_areas,
        const std::vector<int32_t>& parent_idx) {
        if (abs_areas.size() != parent_idx.size()) {
            return 0.0L;
        }

        const std::vector<uint8_t> parity = compute_depth_parity(parent_idx);
        long double area_sum = 0.0L;
        for (size_t i = 0; i < abs_areas.size(); ++i) {
            area_sum += (parity[i] == 0 ? abs_areas[i] : -abs_areas[i]);
        }
        return area_sum;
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

    int32_t shift_topology_index(int32_t value, int64_t base_idx) {
        if (value < 0) {
            return -1;
        }
        return static_cast<int32_t>(base_idx + static_cast<int64_t>(value));
    }

    bool copy_remaining_stream_bytes(std::istream& in, std::ofstream& out) {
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
        const davinci::geometry::LayerPolygons& src) {
        if (src.paths.empty()) {
            return;
        }
        if (!src.has_valid_topology()) {
            throw std::runtime_error("join requires topology metadata for non-empty polygon input");
        }

        const size_t src_count = src.paths.size();
        if (dst.paths.empty()) {
            dst.paths = src.paths;
            dst.parent_idx = src.parent_idx;
            dst.owner_idx = src.owner_idx;
            dst.topology_valid = true;
            davinci::geometry::properties::append_copied_path_properties(
                dst,
                src,
                0,
                "join"
            );
            return;
        }

        const size_t begin = dst.paths.size();
        const int32_t base = static_cast<int32_t>(begin);
        dst.paths.reserve(dst.paths.size() + src_count);
        dst.parent_idx.reserve(dst.parent_idx.size() + src_count);
        dst.owner_idx.reserve(dst.owner_idx.size() + src_count);

        dst.paths.insert(dst.paths.end(), src.paths.begin(), src.paths.end());

        const size_t parent_offset = dst.parent_idx.size();
        const size_t owner_offset = dst.owner_idx.size();
        dst.parent_idx.resize(parent_offset + src_count);
        dst.owner_idx.resize(owner_offset + src_count);

        int32_t* dst_parent = dst.parent_idx.data() + parent_offset;
        int32_t* dst_owner = dst.owner_idx.data() + owner_offset;
        const int32_t* src_parent = src.parent_idx.data();
        const int32_t* src_owner = src.owner_idx.data();
        for (size_t i = 0; i < src_count; ++i) {
            dst_parent[i] = shift_topology_index(src_parent[i], base);
            dst_owner[i] = shift_topology_index(src_owner[i], base);
        }
        dst.topology_valid = true;
        davinci::geometry::properties::append_copied_path_properties(
            dst,
            src,
            begin,
            "join"
        );
    }

    // append_layer_copy_with_shift for an operand the caller releases next:
    // the same paths in the same order, with the same shifted topology and
    // properties, but each path's vertices MOVED out of `src` rather than
    // copied. `src` keeps its path count (its paths left empty) so the
    // property pass reads it as the copy does; the caller forgets it at once.
    // Memory: one path header per path in `dst`, no vertex copied -- a join
    // of operands made for it holds the geometry once instead of twice.
    void append_layer_moved_with_shift(
        davinci::geometry::LayerPolygons& dst,
        davinci::geometry::LayerPolygons& src) {
        if (src.paths.empty()) {
            return;
        }
        if (!src.has_valid_topology()) {
            throw std::runtime_error("join requires topology metadata for non-empty polygon input");
        }
        const size_t src_count = src.paths.size();
        const size_t begin = dst.paths.size();
        const int32_t base = static_cast<int32_t>(begin);
        dst.paths.insert(dst.paths.end(),
                         std::make_move_iterator(src.paths.begin()),
                         std::make_move_iterator(src.paths.end()));
        dst.parent_idx.reserve(dst.parent_idx.size() + src_count);
        dst.owner_idx.reserve(dst.owner_idx.size() + src_count);
        for (size_t i = 0; i < src_count; ++i) {
            dst.parent_idx.push_back(shift_topology_index(src.parent_idx[i], base));
            dst.owner_idx.push_back(shift_topology_index(src.owner_idx[i], base));
        }
        dst.topology_valid = true;
        davinci::geometry::properties::append_copied_path_properties(
            dst,
            src,
            begin,
            "join"
        );
    }

    // Coarse occupancy grid over a clip's filled region, for the sparse
    // difference's candidate test. A bbox test cannot serve a clip whose bounds
    // far exceed its material -- a seal ring's bbox can contain the whole
    // subject layer -- so this answers instead: is a subject that does not
    // straddle the boundary wholly inside the clip's material, or wholly out?
    //
    //   kBoundaryCell  a clip edge crosses it; nothing here is uniform
    //   kInsideCell    no clip edge, nonzero clip winding
    //   kOutsideCell   no clip edge, zero clip winding
    //
    // Segments are walked to mark kBoundaryCell, the rest is flood filled into
    // connected regions, and each region classified by one winding test at a
    // cell centre. Winding decides it, NOT reachability from the border: a
    // ring's hole is unreachable yet is not clip material, and treating it as
    // material would delete every shape the ring encloses. NonZero is the rule
    // BooleanEngine clips with.
    class ClipCoverage {
    public:
        enum Verdict : uint8_t {
            kEngine,  // straddles the clip boundary; only the engine can answer
            kKeep,    // provably clear of the clip; survives the difference as-is
            kDrop,    // provably covered by the clip; the difference erases it
        };

        // False when no useful grid can be built. The caller then falls back to
        // the plain bbox test, so this is always safe to decline.
        //
        // Only the paths with area count: fewer than three vertices, or bounds
        // that are a line or a point, enclose nothing, so they add no winding
        // at any cell centre and are left out of the grid's bounds. They are
        // left out of the edge walk and the winding test too (area_paths_):
        // a line far outside the bounds would otherwise be walked in steps of
        // one cell -- up to 2^62 of them, a CPU hang instead of an answer.
        bool build(const Clipper2Lib::Paths64& clip_paths) {
            size_t vertex_count = 0;
            bool have_bounds = false;
            area_paths_.clear();
            for (size_t index = 0; index < clip_paths.size(); ++index) {
                const auto& path = clip_paths[index];
                if (path.size() < 3) {
                    continue;
                }
                const auto path_bounds = Clipper2Lib::GetBounds(path);
                if (path_bounds.IsEmpty()) {
                    continue;
                }
                area_paths_.push_back(index);
                vertex_count += path.size();
                if (!have_bounds) {
                    bounds_ = path_bounds;
                    have_bounds = true;
                    continue;
                }
                bounds_.left = std::min(bounds_.left, path_bounds.left);
                bounds_.top = std::min(bounds_.top, path_bounds.top);
                bounds_.right = std::max(bounds_.right, path_bounds.right);
                bounds_.bottom = std::max(bounds_.bottom, path_bounds.bottom);
            }
            if (!have_bounds || vertex_count == 0 ||
                vertex_count > kMaxClipVertices) {
                return false;
            }
            // A clip beyond +-kMaxClipCoordinate is declined, which keeps
            // every quantity below in int64: spans <= 2^61, the grid's far
            // edge < 2^62, a segment's doubled reach <= 2^62. (int32
            // coordinates are 2^29 times inside the bound.)
            if (bounds_.left < -kMaxClipCoordinate || bounds_.top < -kMaxClipCoordinate ||
                bounds_.right > kMaxClipCoordinate || bounds_.bottom > kMaxClipCoordinate) {
                return false;
            }

            const int64_t span_x = bounds_.right - bounds_.left;
            const int64_t span_y = bounds_.bottom - bounds_.top;
            const int64_t span = std::max<int64_t>(std::max(span_x, span_y), 1);
            cell_ = std::max<int64_t>(1, (span + kAxisCells - 1) / kAxisCells);
            // One guard cell on each side, so the outermost ring is always
            // clip-free and can seed the fill.
            origin_x_ = bounds_.left - cell_;
            origin_y_ = bounds_.top - cell_;
            nx_ = span_x / cell_ + 3;
            ny_ = span_y / cell_ + 3;
            // nx_, ny_ <= kAxisCells + 3 by the choice of cell_; the product
            // is still checked before it is formed.
            if (nx_ <= 0 || ny_ <= 0 ||
                static_cast<uint64_t>(nx_) > kMaxCells / static_cast<uint64_t>(ny_)) {
                return false;
            }
            const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);
            grid_right_ = origin_x_ + nx_ * cell_;
            grid_bottom_ = origin_y_ + ny_ * cell_;
            cells_.assign(total, kOutsideCell);

            // Every vertex walked lies inside bounds_, so a segment's reach is
            // at most the span and its step count at most 2 * kAxisCells + 1.
            for (const size_t index : area_paths_) {
                const auto& path = clip_paths[index];
                const size_t n = path.size();
                for (size_t i = 0; i < n; ++i) {
                    mark_segment(path[i], path[(i + 1) % n]);
                }
            }

            return classify_regions(clip_paths, vertex_count);
        }

        // The verdict for a subject whose bbox is `box` (any int64 values):
        // kKeep / kDrop when every cell the box covers is uniformly outside
        // / inside the clip, kEngine when a covered cell holds a clip edge or
        // the box would cover more than kMaxQueryCells cells. Requires a
        // successful build(). O(cells covered).
        Verdict classify(const Clipper2Lib::Rect64& box) const {
            // Wholly off the grid, so wholly clear of the clip.
            if (box.right < origin_x_ || box.bottom < origin_y_ ||
                box.left > grid_right_ || box.top > grid_bottom_) {
                return kKeep;
            }
            // Anything reaching past the grid also covers ground the clip
            // cannot occupy.
            bool saw_outside = box.left < origin_x_ || box.top < origin_y_ ||
                               box.right >= grid_right_ || box.bottom >= grid_bottom_;

            const int64_t cx0 = cell_x(box.left);
            const int64_t cx1 = cell_x(box.right);
            const int64_t cy0 = cell_y(box.top);
            const int64_t cy1 = cell_y(box.bottom);
            if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > kMaxQueryCells) {
                return kEngine;
            }

            bool saw_inside = false;
            for (int64_t cy = cy0; cy <= cy1; ++cy) {
                const size_t row = static_cast<size_t>(cy) * static_cast<size_t>(nx_);
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    const uint8_t state = cells_[row + static_cast<size_t>(cx)];
                    if (state == kBoundaryCell) {
                        return kEngine;
                    }
                    if (state == kInsideCell) {
                        saw_inside = true;
                    } else {
                        saw_outside = true;
                    }
                }
            }
            // A box holding both states without holding a boundary cell should
            // be impossible; treat it as unproven rather than trusting it.
            if (saw_inside && saw_outside) {
                return kEngine;
            }
            return saw_inside ? kDrop : kKeep;
        }

    private:
        static constexpr uint8_t kOutsideCell = 0;
        static constexpr uint8_t kInsideCell = 1;
        static constexpr uint8_t kBoundaryCell = 2;
        static constexpr uint8_t kUnvisitedCell = 3;

        static constexpr int64_t kAxisCells = 2048;
        static constexpr size_t kMaxCells = 8u << 20;
        static constexpr size_t kMaxClipVertices = 1u << 20;
        // Winding costs one pass over the clip per region, so bound the product
        // rather than either factor.
        static constexpr size_t kWindingBudget = 64u << 20;
        static constexpr int64_t kMaxQueryCells = 4096;
        static constexpr int64_t kMaxClipCoordinate = int64_t{1} << 60;

        // The column / row holding x / y, clamped to the grid. A value off
        // the grid is clamped BEFORE the subtraction, so a subject box at
        // the int64 extremes cannot overflow it.
        int64_t cell_x(int64_t x) const {
            if (x <= origin_x_) return 0;
            if (x >= grid_right_) return nx_ - 1;
            return std::min<int64_t>((x - origin_x_) / cell_, nx_ - 1);
        }
        int64_t cell_y(int64_t y) const {
            if (y <= origin_y_) return 0;
            if (y >= grid_bottom_) return ny_ - 1;
            return std::min<int64_t>((y - origin_y_) / cell_, ny_ - 1);
        }

        void mark_block(int64_t x0, int64_t y0, int64_t x1, int64_t y1) {
            const int64_t cx0 = cell_x(std::min(x0, x1));
            const int64_t cx1 = cell_x(std::max(x0, x1));
            const int64_t cy0 = cell_y(std::min(y0, y1));
            const int64_t cy1 = cell_y(std::max(y0, y1));
            for (int64_t cy = cy0; cy <= cy1; ++cy) {
                const size_t row = static_cast<size_t>(cy) * static_cast<size_t>(nx_);
                for (int64_t cx = cx0; cx <= cx1; ++cx) {
                    cells_[row + static_cast<size_t>(cx)] = kBoundaryCell;
                }
            }
        }

        // Half-cell sampling: consecutive samples are at most one cell apart on
        // each axis, so marking the block spanning a sample and its predecessor
        // covers every cell the segment really crosses, including the diagonal
        // step a naive per-sample mark would skip.
        void mark_segment(const Clipper2Lib::Point64& a,
                          const Clipper2Lib::Point64& b) {
            const int64_t dx = b.x - a.x;
            const int64_t dy = b.y - a.y;
            const int64_t reach = std::max(dx < 0 ? -dx : dx, dy < 0 ? -dy : dy);
            const int64_t steps = std::max<int64_t>(1, (2 * reach) / cell_ + 1);
            int64_t px = a.x;
            int64_t py = a.y;
            for (int64_t s = 1; s <= steps; ++s) {
                const int64_t qx =
                    a.x + static_cast<int64_t>((static_cast<__int128>(dx) * s) / steps);
                const int64_t qy =
                    a.y + static_cast<int64_t>((static_cast<__int128>(dy) * s) / steps);
                mark_block(px, py, qx, qy);
                px = qx;
                py = qy;
            }
        }

        static int cross_sign(const Clipper2Lib::Point64& a,
                              const Clipper2Lib::Point64& b,
                              const Clipper2Lib::Point64& p) {
            const __int128 v = static_cast<__int128>(b.x - a.x) * (p.y - a.y) -
                               static_cast<__int128>(p.x - a.x) * (b.y - a.y);
            return v > 0 ? 1 : (v < 0 ? -1 : 0);
        }

        // True when the clip's nonzero winding number at `p` is not zero.
        // Walks the paths build() kept (area_paths_) only; the ones it left
        // out wind zero times around any point. O(vertices kept).
        bool nonzero_winding(const Clipper2Lib::Paths64& clip_paths,
                             const Clipper2Lib::Point64& p) const {
            int64_t winding = 0;
            for (const size_t index : area_paths_) {
                const auto& poly = clip_paths[index];
                const size_t n = poly.size();
                for (size_t i = 0; i < n; ++i) {
                    const auto& a = poly[i];
                    const auto& b = poly[(i + 1) % n];
                    if (a.y <= p.y) {
                        if (b.y > p.y && cross_sign(a, b, p) > 0) {
                            ++winding;
                        }
                    } else if (b.y <= p.y && cross_sign(a, b, p) < 0) {
                        --winding;
                    }
                }
            }
            return winding != 0;
        }

        bool classify_regions(const Clipper2Lib::Paths64& clip_paths,
                              size_t vertex_count) {
            const size_t total = cells_.size();
            for (size_t i = 0; i < total; ++i) {
                if (cells_[i] != kBoundaryCell) {
                    cells_[i] = kUnvisitedCell;
                }
            }

            size_t regions = 0;
            std::vector<size_t> stack;
            std::vector<size_t> members;
            for (size_t seed = 0; seed < total; ++seed) {
                if (cells_[seed] != kUnvisitedCell) {
                    continue;
                }
                if (++regions * vertex_count > kWindingBudget) {
                    return false;
                }
                members.clear();
                stack.clear();
                stack.push_back(seed);
                cells_[seed] = kOutsideCell;  // provisional; rewritten below
                while (!stack.empty()) {
                    const size_t cur = stack.back();
                    stack.pop_back();
                    members.push_back(cur);
                    const int64_t cx = static_cast<int64_t>(cur % static_cast<size_t>(nx_));
                    const int64_t cy = static_cast<int64_t>(cur / static_cast<size_t>(nx_));
                    const int64_t dxs[4] = {-1, 1, 0, 0};
                    const int64_t dys[4] = {0, 0, -1, 1};
                    for (int k = 0; k < 4; ++k) {
                        const int64_t ax = cx + dxs[k];
                        const int64_t ay = cy + dys[k];
                        if (ax < 0 || ay < 0 || ax >= nx_ || ay >= ny_) {
                            continue;
                        }
                        const size_t adj = static_cast<size_t>(ay) *
                                               static_cast<size_t>(nx_) +
                                           static_cast<size_t>(ax);
                        if (cells_[adj] != kUnvisitedCell) {
                            continue;
                        }
                        cells_[adj] = kOutsideCell;
                        stack.push_back(adj);
                    }
                }

                const int64_t sx = static_cast<int64_t>(seed % static_cast<size_t>(nx_));
                const int64_t sy = static_cast<int64_t>(seed / static_cast<size_t>(nx_));
                const Clipper2Lib::Point64 centre(
                    origin_x_ + sx * cell_ + cell_ / 2,
                    origin_y_ + sy * cell_ + cell_ / 2);
                if (nonzero_winding(clip_paths, centre)) {
                    for (const size_t member : members) {
                        cells_[member] = kInsideCell;
                    }
                }
            }
            return true;
        }

        Clipper2Lib::Rect64 bounds_{false};
        // Indices of the clip paths that enclose area (see build()): the only
        // ones walked and wound. 8 B per clip path, at most kMaxClipPaths.
        std::vector<size_t> area_paths_;
        std::vector<uint8_t> cells_;
        int64_t origin_x_ = 0;
        int64_t origin_y_ = 0;
        int64_t cell_ = 1;
        int64_t nx_ = 0;
        int64_t ny_ = 0;
        // origin + n * cell_ on each axis: the grid's far edges.
        int64_t grid_right_ = 0;
        int64_t grid_bottom_ = 0;
    };

    bool try_sparse_normalized_difference(
        const davinci::geometry::LayerPolygons& subject,
        const Clipper2Lib::Paths64& clip_paths,
        davinci::geometry::LayerPolygons& result) {
        constexpr size_t kMinSubjectPaths = 2048;
        constexpr size_t kMaxClipPaths = 64;

        const size_t subject_count = subject.paths.size();
        if (subject_count <= kMinSubjectPaths || clip_paths.empty() ||
            clip_paths.size() > kMaxClipPaths || !subject.merge_normalized ||
            !subject.has_valid_topology()) {
            return false;
        }

        std::vector<Clipper2Lib::Rect64> clip_bounds;
        clip_bounds.reserve(clip_paths.size());
        for (const auto& clip_path : clip_paths) {
            if (clip_path.empty()) {
                continue;
            }
            const auto bounds = Clipper2Lib::GetBounds(clip_path);
            if (!bounds.IsEmpty()) {
                clip_bounds.push_back(bounds);
            }
        }

        // Select complete PolyTree roots. In particular, a positive island
        // nested inside a hole has itself as owner but must still travel with
        // the outer/hole tree when that tree reaches the boolean engine.
        std::vector<int32_t> component_root(subject_count, -1);
        for (size_t i = 0; i < subject_count; ++i) {
            int32_t root = static_cast<int32_t>(i);
            int32_t parent = subject.parent_idx[i];
            while (parent >= 0) {
                root = parent;
                parent = subject.parent_idx[static_cast<size_t>(parent)];
            }
            component_root[i] = root;
        }

        // One verdict per component. kEngine wins over everything, and a
        // component whose own paths disagree is unproven, so it goes to the
        // engine too.
        std::vector<uint8_t> root_verdict(subject_count, ClipCoverage::kKeep);
        std::vector<uint8_t> root_seen(subject_count, 0);

        auto run_selection = [&](const ClipCoverage* coverage) {
            std::fill(root_verdict.begin(), root_verdict.end(), ClipCoverage::kKeep);
            std::fill(root_seen.begin(), root_seen.end(), 0);
            for (size_t i = 0; i < subject_count; ++i) {
                if (subject.paths[i].empty()) {
                    continue;
                }
                const auto subject_bounds = Clipper2Lib::GetBounds(subject.paths[i]);
                uint8_t verdict = ClipCoverage::kKeep;
                if (coverage != nullptr) {
                    verdict = coverage->classify(subject_bounds);
                } else {
                    for (const auto& clip_bounds_item : clip_bounds) {
                        if (subject_bounds.Intersects(clip_bounds_item)) {
                            verdict = ClipCoverage::kEngine;
                            break;
                        }
                    }
                }
                const size_t root = static_cast<size_t>(component_root[i]);
                if (root_seen[root] == 0) {
                    root_seen[root] = 1;
                    root_verdict[root] = verdict;
                } else if (root_verdict[root] != verdict) {
                    root_verdict[root] = ClipCoverage::kEngine;
                }
            }
        };

        size_t engine_path_count = 0;
        size_t drop_path_count = 0;
        auto count_verdicts = [&]() {
            engine_path_count = 0;
            drop_path_count = 0;
            for (size_t i = 0; i < subject_count; ++i) {
                const uint8_t verdict =
                    root_verdict[static_cast<size_t>(component_root[i])];
                if (verdict == ClipCoverage::kEngine) {
                    ++engine_path_count;
                } else if (verdict == ClipCoverage::kDrop) {
                    ++drop_path_count;
                }
            }
        };

        // Bbox first: a few Rect64 intersections per path, and it settles every
        // clip whose bounds approximate its material.
        run_selection(nullptr);
        count_verdicts();

        // Only a clip whose bounds far exceed its material reaches here.
        // ClipCoverage costs a multi-megabyte grid plus a flood fill PER CALL,
        // so it must stay a fallback -- building it on every difference cost
        // ~29% wall time on a full deck run. Here it is amortised against the
        // whole-layer boolean it avoids.
        if (engine_path_count * 2 >= subject_count) {
            ClipCoverage coverage;
            if (!coverage.build(clip_paths)) {
                return false;
            }
            run_selection(&coverage);
            count_verdicts();
        }

        // If the sparse proof cannot discard at least half of the input,
        // the regular spatial boolean is the better bounded implementation.
        if (engine_path_count * 2 >= subject_count) {
            return false;
        }

        result = {};
        result.layer_key = subject.layer_key;
        result.paths.reserve(subject_count - engine_path_count - drop_path_count);
        std::vector<int32_t> old_to_new(subject_count, -1);
        Clipper2Lib::Paths64 engine_subject;
        engine_subject.reserve(engine_path_count);

        for (size_t i = 0; i < subject_count; ++i) {
            const uint8_t verdict =
                root_verdict[static_cast<size_t>(component_root[i])];
            if (verdict == ClipCoverage::kEngine) {
                engine_subject.push_back(subject.paths[i]);
                continue;
            }
            if (verdict == ClipCoverage::kDrop) {
                // Wholly covered by the clip, so the difference erases it.
                // Leaving it out of old_to_new keeps the topology fixup below
                // from pointing at it.
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(subject.paths[i]);
        }

        result.parent_idx.assign(result.paths.size(), -1);
        result.owner_idx.assign(result.paths.size(), -1);
        for (size_t old_idx = 0; old_idx < subject_count; ++old_idx) {
            const int32_t new_idx = old_to_new[old_idx];
            if (new_idx < 0) {
                continue;
            }

            const int32_t old_parent = subject.parent_idx[old_idx];
            if (old_parent >= 0) {
                result.parent_idx[static_cast<size_t>(new_idx)] =
                    old_to_new[static_cast<size_t>(old_parent)];
            }
            const int32_t old_owner =
                davinci::geometry::topology::normalize_owner_index(
                    subject.owner_idx[old_idx], subject_count, old_idx);
            result.owner_idx[static_cast<size_t>(new_idx)] =
                old_to_new[static_cast<size_t>(old_owner)];
        }
        result.topology_valid = true;
        result.merge_normalized = true;

        if (!engine_subject.empty()) {
            davinci::geometry::LayerPolygons engine_result;
            engine_result.layer_key = subject.layer_key;
            engine_result.paths = davinci::geometry::BooleanEngine::compute_difference(
                engine_subject,
                clip_paths
            );
            attach_boolean_topology(engine_result);
            append_layer_copy_with_shift(result, engine_result);
        }
        result.merge_normalized = true;
        return true;
    }

    std::unique_ptr<davinci::api::EdgeSet> build_angle_filtered_edges_from_polygon_set(
        uint32_t layer_key,
        const davinci::geometry::LayerPolygons& data,
        bool is_offloaded,
        bool is_streaming,
        size_t streaming_count,
        const std::string& cache_path,
        const davinci::api::detail::AngleSelector& selector,
        bool inverse = false
    ) {
        using davinci::api::detail::edge_matches_angle;
        using davinci::api::detail::validate_angle_selector;

        validate_angle_selector(selector);

        const bool has_properties = data.has_output_properties() && !(is_offloaded && !is_streaming);
        auto eset = std::make_unique<davinci::api::EdgeSet>(layer_key, false, has_properties);
        if (has_properties) {
            eset->set_property_sets(data.property_sets);
        }
        const bool has_input =
            (is_offloaded && !is_streaming) ? (streaming_count > 0) : (!data.paths.empty());
        if (!has_input) {
            eset->finalize_writes();
            return eset;
        }

        constexpr size_t kEdgeFlushCount = 262144;
        std::vector<int32_t> coord_buffer;
        std::vector<int32_t> property_id_buffer;
        coord_buffer.reserve(kEdgeFlushCount * 4u);
        if (has_properties) {
            property_id_buffer.reserve(kEdgeFlushCount);
        }

        auto flush_edges = [&]() {
            if (coord_buffer.empty()) return;
            const size_t edge_count = coord_buffer.size() / 4u;
            eset->append_raw_edges(
                coord_buffer.data(),
                edge_count,
                nullptr,
                has_properties ? property_id_buffer.data() : nullptr
            );
            coord_buffer.clear();
            property_id_buffer.clear();
        };

        auto process_points = [&](const Clipper2Lib::Point64* points, size_t n, int32_t property_set_idx) {
            if (!points) return;
            if (n < 2) return;

            for (size_t i = 0; i < n; ++i) {
                const auto& p1 = points[i];
                const auto& p2 = points[(i + 1) % n];
                if (p1.x == p2.x && p1.y == p2.y) {
                    continue;
                }

                const int32_t x1 = static_cast<int32_t>(p1.x);
                const int32_t y1 = static_cast<int32_t>(p1.y);
                const int32_t x2 = static_cast<int32_t>(p2.x);
                const int32_t y2 = static_cast<int32_t>(p2.y);
                const bool matches = edge_matches_angle(x1, y1, x2, y2, selector);
                if (matches == inverse) {
                    continue;
                }

                coord_buffer.push_back(x1);
                coord_buffer.push_back(y1);
                coord_buffer.push_back(x2);
                coord_buffer.push_back(y2);
                if (has_properties) {
                    property_id_buffer.push_back(property_set_idx);
                }
            }

            if ((coord_buffer.size() / 4u) >= kEdgeFlushCount) {
                flush_edges();
            }
        };

        auto process_path = [&](const Clipper2Lib::Path64& path, int32_t property_set_idx) {
            process_points(path.data(), path.size(), property_set_idx);
        };

        if (is_offloaded && !is_streaming) {
            (void)visit_polygon_cache_records(
                cache_path,
                [&](const Clipper2Lib::Point64* points, size_t point_count, int32_t, int32_t) {
                    process_points(points, point_count, -1);
                }
            );
        } else {
            const size_t n_paths = data.paths.size();
            const bool can_use_topology = has_properties &&
                                          data.has_valid_topology() &&
                                          data.owner_idx.size() == n_paths;
            auto property_set_for_path = [&](size_t path_index) -> int32_t {
                if (!has_properties) {
                    return -1;
                }
                size_t owner_idx = path_index;
                if (can_use_topology) {
                    const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                        data.owner_idx[path_index],
                        n_paths,
                        path_index
                    );
                    if (owner >= 0) {
                        owner_idx = static_cast<size_t>(owner);
                    }
                }
                if (owner_idx < data.path_property_set_idx.size()) {
                    return data.path_property_set_idx[owner_idx];
                }
                return -1;
            };

            const bool can_use_source_paths = !data.source_path_idx.empty() &&
                                              !data.source_paths.empty() &&
                                              data.has_valid_source_provenance();
            if (can_use_source_paths) {
                std::vector<uint8_t> emitted_source_indices(data.source_paths.size(), 0);
                for (size_t i = 0; i < n_paths; ++i) {
                    int32_t source_idx = -1;
                    if (i < data.source_path_idx.size()) {
                        source_idx = data.source_path_idx[i];
                    }
                    if (source_idx >= 0 &&
                        static_cast<size_t>(source_idx) < data.source_paths.size()) {
                        const size_t source_path_idx = static_cast<size_t>(source_idx);
                        const auto& source_path = data.source_paths[source_path_idx];
                        if (emitted_source_indices[source_path_idx] == 0) {
                            emitted_source_indices[source_path_idx] = 1;
                            process_path(source_path, property_set_for_path(i));
                        }
                        continue;
                    }
                    process_path(data.paths[i], property_set_for_path(i));
                }
            } else {
                for (size_t i = 0; i < n_paths; ++i) {
                    process_path(data.paths[i], property_set_for_path(i));
                }
            }
        }

        flush_edges();
        eset->finalize_writes();
        malloc_trim(0);
        return eset;
    }

}

namespace davinci::api {

    namespace {
    // ensure_merge_normalized()'s global unions and their input paths.
    std::atomic<uint64_t> g_normalize_unions{0};
    std::atomic<uint64_t> g_normalize_union_paths{0};
    }  // namespace

    uint64_t merge_normalize_unions() { return g_normalize_unions.load(std::memory_order_relaxed); }
    uint64_t merge_normalize_union_paths() { return g_normalize_union_paths.load(std::memory_order_relaxed); }

    PolygonSet::PolygonSet(uint32_t layer_key) {
        data.layer_key = layer_key;
        m_is_derived_layer = false;
        m_identity_id = next_polygon_set_identity();
    }

    PolygonSet::PolygonSet(davinci::geometry::LayerPolygons&& raw_data)
        : data(std::move(raw_data)) {
        enforce_topology_invariant_or_throw(data, "PolygonSet::PolygonSet");
        m_is_derived_layer = false;
        m_identity_id = next_polygon_set_identity();
    }

    PolygonSet::~PolygonSet() {
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        release_cache_file();
    }

    // THE ENCODED CACHE LIVES IN MEMORY (io/memory_cache.hpp): made on the
    // first write, so a set that never streams holds no descriptor, and
    // reached by path at /proc/self/fd/<fd> by every reader of `cache_path`.
    // Throws std::ios_base::failure past the cache budget (an OSError in
    // Python, where the route hands the call to the command's interface,
    // which refuses it).
    void PolygonSet::ensure_cache_file() {
        if (m_cache_fd >= 0) {
            return;
        }
        m_cache_fd = davinci::io::open_memory_cache("dv_polygons");
        cache_path = davinci::io::memory_cache_path(m_cache_fd);
    }

    // Frees the cache's memory and its budget slot; cache_path is cleared.
    void PolygonSet::release_cache_file() noexcept {
        davinci::io::close_memory_cache(m_cache_fd);
        cache_path.clear();
    }

    // Copies this set's encoded cache into `out`'s (made if needed): the
    // clone of an offloaded set stays offloaded. Throws naming `what`.
    void PolygonSet::copy_cache_into(PolygonSet& out, const char* what) {
        out.ensure_cache_file();
        davinci::io::copy_cache_contents(cache_path, out.cache_path, what);
    }

    void PolygonSet::swap_storage(PolygonSet& other) noexcept {
        using std::swap;
        swap(data, other.data);
        swap(is_offloaded, other.is_offloaded);
        swap(is_streaming, other.is_streaming);
        swap(m_is_derived_layer, other.m_is_derived_layer);
        swap(m_pending_scale_value, other.m_pending_scale_value);
        swap(m_pending_cos_value, other.m_pending_cos_value);
        swap(m_pending_sin_value, other.m_pending_sin_value);
        swap(m_pending_tx_dbu, other.m_pending_tx_dbu);
        swap(m_pending_ty_dbu, other.m_pending_ty_dbu);
        swap(cache_path, other.cache_path);
        swap(m_cache_fd, other.m_cache_fd);
        swap(m_streaming_count, other.m_streaming_count);
        swap(m_stream_writer, other.m_stream_writer);
        swap(m_stream_write_buffer, other.m_stream_write_buffer);
        m_density_cache.invalidate();
        other.m_density_cache.invalidate();
        m_relation_cache.reset();
        other.m_relation_cache.reset();
        m_membership_cache.reset();
        other.m_membership_cache.reset();
        ++m_geometry_version;
        if (m_geometry_version == 0) m_geometry_version = 1;
        ++other.m_geometry_version;
        if (other.m_geometry_version == 0) other.m_geometry_version = 1;
    }

    void PolygonSet::invalidate_density_cache() noexcept {
        m_density_cache.invalidate();
        m_relation_cache.reset();
        m_membership_cache.reset();
        ++m_geometry_version;
        if (m_geometry_version == 0) {
            m_geometry_version = 1;
        }
    }

    void PolygonSet::forget() {
        if (m_is_forgotten) {
            return;
        }
        // Drop any in-flight stream writer without finalizing its cache.
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        std::vector<char>().swap(m_stream_write_buffer);
        // Free the offload/stream cache backing this layer, if any.
        release_cache_file();
        is_streaming = false;
        is_offloaded = false;
        m_streaming_count = 0;
        // Release all geometry storage by replacing the payload with an empty
        // one. Move-assignment frees the old (large) buffers immediately.
        davinci::geometry::LayerPolygons empty;
        empty.layer_key = data.layer_key;
        data = std::move(empty);
        // Clear any pending lazy transform so a stray read cannot resurrect it.
        m_pending_scale_value = 1.0L;
        m_pending_cos_value = 1.0L;
        m_pending_sin_value = 0.0L;
        m_pending_tx_dbu = 0.0L;
        m_pending_ty_dbu = 0.0L;
        // Reset self caches and bump the geometry version so any cross-layer
        // relation cache pointing at this layer re-validates and rebuilds.
        invalidate_density_cache();
        m_is_forgotten = true;
        malloc_trim(0);
    }

    bool PolygonSet::is_forgotten() const noexcept {
        return m_is_forgotten;
    }

    uint64_t PolygonSet::identity_id() const noexcept {
        return m_identity_id;
    }

    uint64_t PolygonSet::geometry_version() const noexcept {
        return m_geometry_version;
    }

    const davinci::filtering::PreparedPolygonMembership& PolygonSet::membership_cache() {
        if (!m_membership_cache) {
            m_membership_cache = std::make_shared<davinci::filtering::PreparedPolygonMembership>(
                davinci::filtering::prepare_polygon_membership(data)
            );
        }
        return *m_membership_cache;
    }

    const davinci::filtering::PreparedPolygonRelation& PolygonSet::relation_cache_for(PolygonSet& other) {
        const uint64_t primary_identity = identity_id();
        const uint64_t secondary_identity = other.identity_id();
        const uint64_t primary_version = geometry_version();
        const uint64_t secondary_version = other.geometry_version();
        if (m_relation_cache &&
            m_relation_cache->primary == this &&
            m_relation_cache->primary_identity == primary_identity &&
            m_relation_cache->primary_version == primary_version &&
            m_relation_cache->secondary == &other &&
            m_relation_cache->secondary_identity == secondary_identity &&
            m_relation_cache->secondary_version == secondary_version &&
            m_relation_cache->prepared) {
            return *m_relation_cache->prepared;
        }

        auto prepared = std::make_shared<davinci::filtering::PreparedPolygonRelation>(
            davinci::filtering::prepare_polygon_relation(data, other.data)
        );
        auto entry = std::make_unique<PolygonRelationCacheEntry>();
        entry->primary = this;
        entry->primary_identity = primary_identity;
        entry->primary_version = primary_version;
        entry->secondary = &other;
        entry->secondary_identity = secondary_identity;
        entry->secondary_version = secondary_version;
        entry->prepared = std::move(prepared);
        m_relation_cache = std::move(entry);
        return *m_relation_cache->prepared;
    }

    uint32_t PolygonSet::layer() const {
        return (data.layer_key >> 16) & 0xFFFF;
    }

    uint32_t PolygonSet::datatype() const {
        return data.layer_key & 0xFFFF;
    }

    bool PolygonSet::is_derived_layer() const {
        return m_is_derived_layer;
    }

    void PolygonSet::set_derived_layer(bool derived) {
        m_is_derived_layer = derived;
    }

    davinci::common::BBox PolygonSet::bbox() {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        davinci::common::BBox out;
        for (const auto& path : data.paths) {
            for (const auto& point : path) {
                out.update(point.x, point.y);
            }
        }
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::extents(double enlargement_dbu) {
        return extents(enlargement_dbu, enlargement_dbu);
    }

    std::unique_ptr<PolygonSet> PolygonSet::extents(double enlargement_x_dbu, double enlargement_y_dbu) {
        if (!std::isfinite(enlargement_x_dbu) || !std::isfinite(enlargement_y_dbu)) {
            throw std::runtime_error("extents expects finite enlargement values");
        }

        resolve_pending_translation_if_needed();
        ensure_loaded();

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = data.layer_key;

        const size_t n = data.paths.size();
        if (n == 0) {
            auto out = std::make_unique<PolygonSet>(std::move(res_layer));
            out->set_derived_layer(true);
            return out;
        }

        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            struct OwnerBounds {
                int64_t min_x = 0;
                int64_t min_y = 0;
                int64_t max_x = 0;
                int64_t max_y = 0;
                bool initialized = false;
            };

            std::vector<int32_t> owner_order;
            owner_order.reserve(n);
            std::unordered_map<int32_t, OwnerBounds> owner_bounds;
            owner_bounds.reserve(n);

            for (size_t i = 0; i < n; ++i) {
                const auto& path = data.paths[i];
                if (path.empty()) {
                    continue;
                }

                const int32_t owner = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[i],
                    n,
                    i
                );
                const auto bounds = Clipper2Lib::GetBounds(path);
                auto [it, inserted] = owner_bounds.try_emplace(owner);
                if (inserted) {
                    owner_order.push_back(owner);
                }

                OwnerBounds& acc = it->second;
                if (!acc.initialized) {
                    acc.min_x = bounds.left;
                    acc.min_y = bounds.top;
                    acc.max_x = bounds.right;
                    acc.max_y = bounds.bottom;
                    acc.initialized = true;
                    continue;
                }

                acc.min_x = std::min<int64_t>(acc.min_x, bounds.left);
                acc.min_y = std::min<int64_t>(acc.min_y, bounds.top);
                acc.max_x = std::max<int64_t>(acc.max_x, bounds.right);
                acc.max_y = std::max<int64_t>(acc.max_y, bounds.bottom);
            }

            res_layer.paths.reserve(owner_order.size());
            for (int32_t owner : owner_order) {
                const OwnerBounds& bounds = owner_bounds.at(owner);
                if (!bounds.initialized) {
                    continue;
                }
                const int64_t min_x = extent_min_coord_local(bounds.min_x, enlargement_x_dbu);
                const int64_t min_y = extent_min_coord_local(bounds.min_y, enlargement_y_dbu);
                const int64_t max_x = extent_max_coord_local(bounds.max_x, enlargement_x_dbu);
                const int64_t max_y = extent_max_coord_local(bounds.max_y, enlargement_y_dbu);
                if (min_x > max_x || min_y > max_y) {
                    continue;
                }
                res_layer.paths.push_back(make_extent_box_path_local(min_x, min_y, max_x, max_y));
            }
        } else {
            res_layer.paths.reserve(n);
            for (const auto& path : data.paths) {
                if (path.empty()) {
                    continue;
                }
                const auto bounds = Clipper2Lib::GetBounds(path);
                const int64_t min_x = extent_min_coord_local(bounds.left, enlargement_x_dbu);
                const int64_t min_y = extent_min_coord_local(bounds.top, enlargement_y_dbu);
                const int64_t max_x = extent_max_coord_local(bounds.right, enlargement_x_dbu);
                const int64_t max_y = extent_max_coord_local(bounds.bottom, enlargement_y_dbu);
                if (min_x > max_x || min_y > max_y) {
                    continue;
                }
                res_layer.paths.push_back(make_extent_box_path_local(min_x, min_y, max_x, max_y));
            }
        }

        if (!res_layer.paths.empty()) {
            davinci::geometry::topology::assign_self_topology(res_layer);
        }

        auto out = std::make_unique<PolygonSet>(std::move(res_layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::clone_storage(
        bool include_properties,
        const char* operation_name) {
        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->set_derived_layer(m_is_derived_layer);
        out->m_pending_scale_value = m_pending_scale_value;
        out->m_pending_cos_value = m_pending_cos_value;
        out->m_pending_sin_value = m_pending_sin_value;
        out->m_pending_tx_dbu = m_pending_tx_dbu;
        out->m_pending_ty_dbu = m_pending_ty_dbu;

        if (is_offloaded && !is_streaming) {
            copy_cache_into(*out, operation_name);

            out->is_offloaded = true;
            out->m_streaming_count = m_streaming_count;
            out->data.merge_normalized = data.merge_normalized;
            out->data.merge_sticky_raw = data.merge_sticky_raw;
            out->m_offload_merge_normalized = m_offload_merge_normalized;
            out->m_offload_merge_sticky_raw = m_offload_merge_sticky_raw;
            out->data.paths.clear();
            out->data.parent_idx.clear();
            out->data.owner_idx.clear();
            out->data.invalidate_topology();
        } else {
            out->data.layer_key = data.layer_key;
            out->data.paths = data.paths;
            out->data.source_path_idx = data.source_path_idx;
            out->data.source_paths = data.source_paths;
            out->data.parent_idx = data.parent_idx;
            out->data.owner_idx = data.owner_idx;
            out->data.topology_valid = data.topology_valid;
            out->data.merge_normalized = data.merge_normalized;
            out->data.merge_sticky_raw = data.merge_sticky_raw;
            if (include_properties) {
                out->data.path_property_set_idx = data.path_property_set_idx;
                out->data.property_sets = data.property_sets;
            }
            out->m_streaming_count = data.paths.size();
        }

        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::dup() {
        return clone_storage(true, "dup");
    }

    std::unique_ptr<PolygonSet> PolygonSet::raw() {
        // KLayout Layer#raw: subsequent selections operate on the stored
        // raw polygons instead of implicitly merging them first.
        auto out = clone_storage(true, "raw");
        out->data.merge_normalized = false;
        out->data.merge_sticky_raw = true;
        out->m_offload_merge_normalized = false;
        out->m_offload_merge_sticky_raw = true;
        return out;
    }

    size_t PolygonSet::path_count() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        return data.paths.size();
    }

    void PolygonSet::path_xy(size_t path_index, std::vector<int64_t>& xy) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (path_index >= data.paths.size()) {
            throw std::runtime_error("path index out of range");
        }

        const auto& path = data.paths[path_index];
        xy.clear();
        xy.reserve(path.size() * 2u);
        for (const auto& point : path) {
            xy.push_back(point.x);
            xy.push_back(point.y);
        }
    }

    void PolygonSet::component_roots(std::vector<int32_t>& out) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        const size_t n = data.paths.size();
        out.assign(n, -1);
        if (n == 0) {
            return;
        }

   
        if (data.has_valid_topology() && data.owner_idx.size() == n) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[i], n, i);
            }
            return;
        }

        // Fallback: derive the grouping from ring orientation and containment.
        out = davinci::api::detail::compute_component_roots(data.paths);
    }

    void PolygonSet::component_areas(std::vector<double>& out) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        const size_t n = data.paths.size();
        out.assign(n, 0.0);
        if (n == 0) {
            return;
        }

      
        if (data.has_valid_topology()) {
            const std::vector<long double> owner_areas =
                davinci::filtering::filters::detail::compute_owner_filled_areas(data);
            for (size_t i = 0; i < n; ++i) {
                const long double a = owner_areas[i];
                out[i] = static_cast<double>(a < 0.0L ? -a : a);
            }
            return;
        }

        // Fallback (no topology): accumulate signed winding areas per containment root.
        const std::vector<int32_t> roots = davinci::api::detail::compute_component_roots(data.paths);
        std::vector<long double> acc(n, 0.0L);
        for (size_t i = 0; i < n; ++i) {
            int32_t root = roots[i];
            if (root < 0) {
                root = static_cast<int32_t>(i);
            }
            acc[static_cast<size_t>(root)] +=
                static_cast<long double>(Clipper2Lib::Area(data.paths[i]));
        }
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<double>(acc[i] < 0.0L ? -acc[i] : acc[i]);
        }
    }

    std::unique_ptr<PolygonSet> PolygonSet::select_by_mask(const std::vector<uint8_t>& keep) {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        if (keep.size() != data.paths.size()) {
            throw std::runtime_error("select mask size does not match polygon path count");
        }

        davinci::geometry::LayerPolygons result;
        result.layer_key = data.layer_key;
        result.paths.reserve(data.paths.size());

        const size_t n = data.paths.size();
        std::vector<int32_t> old_to_new(n, -1);
        for (size_t i = 0; i < n; ++i) {
            if (!keep[i]) {
                continue;
            }
            old_to_new[i] = static_cast<int32_t>(result.paths.size());
            result.paths.push_back(data.paths[i]);
        }

        if (!data.source_path_idx.empty() && data.has_valid_source_provenance()) {
            result.source_paths = data.source_paths;
            result.source_path_idx.reserve(result.paths.size());
            for (size_t i = 0; i < n; ++i) {
                if (old_to_new[i] >= 0) {
                    result.source_path_idx.push_back(data.source_path_idx[i]);
                }
            }
        }

        if (!result.paths.empty() && data.has_valid_topology()) {
            result.parent_idx.assign(result.paths.size(), -1);
            result.owner_idx.assign(result.paths.size(), -1);

            for (size_t old_idx = 0; old_idx < n; ++old_idx) {
                const int32_t new_idx = old_to_new[old_idx];
                if (new_idx < 0) {
                    continue;
                }

                int32_t parent = -1;
                const int32_t in_parent = data.parent_idx[old_idx];
                if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                    const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                    if (remapped_parent >= 0) {
                        parent = remapped_parent;
                    }
                }

                const int32_t owner_old =
                    davinci::geometry::topology::normalize_owner_index(data.owner_idx[old_idx], n, old_idx);
                int32_t owner = new_idx;
                const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
                if (remapped_owner >= 0) {
                    owner = remapped_owner;
                }

                result.parent_idx[static_cast<size_t>(new_idx)] = parent;
                result.owner_idx[static_cast<size_t>(new_idx)] = owner;
            }
            result.topology_valid = true;
            result.merge_normalized = data.merge_normalized;
            result.merge_sticky_raw = data.merge_sticky_raw;
        }

        davinci::geometry::properties::copy_selected_path_properties(
            result,
            data,
            old_to_new,
            "PolygonSet::select_by_mask"
        );

        auto out = std::make_unique<PolygonSet>(std::move(result));
        out->set_derived_layer(m_is_derived_layer);
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::remove_props() {
        return clone_storage(false, "remove_props");
    }

    std::unique_ptr<PolygonSet> PolygonSet::select_props(const std::vector<std::string>& keys) {
        if (keys.empty()) {
            return remove_props();
        }

        auto out = clone_storage(false, "select_props");
        davinci::geometry::properties::map_layer_property_keys_from_source(
            out->data,
            data,
            davinci::geometry::properties::identity_property_key_mappings(keys),
            "PolygonSet::select_props"
        );
        return out;
    }

    std::unique_ptr<PolygonSet> PolygonSet::map_props(
        const std::vector<std::pair<std::string, std::string>>& key_map) {
        if (key_map.empty()) {
            return remove_props();
        }

        auto out = clone_storage(false, "map_props");
        davinci::geometry::properties::map_layer_property_keys_from_source(
            out->data,
            data,
            davinci::geometry::properties::property_key_mappings_from_pairs(key_map),
            "PolygonSet::map_props"
        );
        return out;
    }

    bool PolygonSet::has_output_properties() const {
        return data.has_output_properties();
    }

    void PolygonSet::ensure_merge_normalized() {
        if (data.merge_normalized || data.merge_sticky_raw ||
            data.paths.empty() || has_output_properties()) {
            return;
        }
        if (davinci::geometry::BooleanEngine::
                normalize_disjoint_positive_rectangles(data.paths)) {
            data.merge_normalized = true;
            return;
        }
        if (davinci::geometry::BooleanEngine::
                normalize_disjoint_rectangles_inside_single_hole(data)) {
            data.merge_normalized = true;
            return;
        }
        const std::vector<int32_t> owner_idx = std::move(data.owner_idx);
        g_normalize_unions.fetch_add(1, std::memory_order_relaxed);
        g_normalize_union_paths.fetch_add(data.paths.size(), std::memory_order_relaxed);
        auto merged_paths =
            davinci::geometry::BooleanEngine::compute_union_consuming(
                std::move(data.paths), &owner_idx);
        davinci::geometry::LayerPolygons res;
        res.layer_key = data.layer_key;
        res.paths = std::move(merged_paths);
        attach_boolean_topology(res);
        res.merge_normalized = true;
        data = std::move(res);
        invalidate_density_cache();
    }

    bool PolygonSet::is_merge_normalized() const {
        return (is_offloaded && !is_streaming)
            ? m_offload_merge_normalized
            : data.merge_normalized;
    }

    bool PolygonSet::is_merge_sticky_raw() const {
        return (is_offloaded && !is_streaming)
            ? m_offload_merge_sticky_raw
            : data.merge_sticky_raw;
    }

std::unique_ptr<PolygonSet> PolygonSet::merged_props(int64_t overlap_count) {
        if (overlap_count != 1) {
            throw std::runtime_error("merged_props currently supports only overlap_count=1");
        }

        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (!data.has_valid_topology() && !data.paths.empty()) {
            attach_boolean_topology(data);
        }

        auto merged = davinci::geometry::PolygonMerger::spatial_union_layer_with_contributors(data);
        davinci::geometry::properties::assign_merged_properties_from_source_owners(
            merged.layer,
            data,
            merged.contributor_owner_idx,
            "PolygonSet::merged_props"
        );

        davinci::geometry::probe_layer_memory("merged_props.source", data);
        davinci::geometry::probe_layer_memory("merged_props.result", merged.layer);
        auto result = std::make_unique<PolygonSet>(std::move(merged.layer));
        result->set_derived_layer(m_is_derived_layer);
        return result;
    }

    PolygonSet& PolygonSet::merge_props(int64_t overlap_count) {
        auto result = merged_props(overlap_count);
        swap_storage(*result);
        return *this;
    }

    void PolygonSet::begin_streaming() {
        invalidate_density_cache();
        is_streaming = true;
        m_streaming_count = 0;
        data.invalidate_source_provenance();
        if (m_stream_writer.is_open()) {
            m_stream_writer.close();
        }
        open_stream_writer(std::ios::binary | std::ios::trunc);
        if (!write_polygon_cache_header(m_stream_writer, m_streaming_count)) {
            throw std::runtime_error("PolygonSet: failed to write polygon cache header");
        }
    }

    void PolygonSet::begin_streaming(bool merge_normalized) {
        begin_streaming();
        data.merge_normalized = merge_normalized;
    }

    void PolygonSet::open_stream_writer(std::ios::openmode mode) {
        if (m_stream_writer.is_open()) {
            return;
        }

        m_stream_writer.clear();
        if (m_stream_write_buffer.size() != kPolygonStreamBufferBytes) {
            m_stream_write_buffer.resize(kPolygonStreamBufferBytes);
        }
        m_stream_writer.rdbuf()->pubsetbuf(
            m_stream_write_buffer.data(),
            static_cast<std::streamsize>(m_stream_write_buffer.size())
        );
        ensure_cache_file();
        m_stream_writer.open(cache_path, mode);
        if (!m_stream_writer) {
            throw std::runtime_error("PolygonSet: failed to open polygon cache for writing");
        }
    }

    void PolygonSet::append_paths(const Clipper2Lib::Paths64& paths,
                                  const std::vector<int32_t>* parent_idx,
                                  const std::vector<int32_t>* owner_idx,
                                  const Clipper2Lib::Paths64* source_paths,
                                  const std::vector<int32_t>* source_path_idx) {
        if (paths.empty()) return;
        (void)source_paths;
        (void)source_path_idx;
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        const bool has_topology = parent_idx &&
                                  owner_idx &&
                                  parent_idx->size() == paths.size() &&
                                  owner_idx->size() == paths.size();
        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            int32_t parent = -1;
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (has_topology) {
                const int32_t in_parent = (*parent_idx)[i];
                const int32_t in_owner = (*owner_idx)[i];
                parent = shift_topology_index(in_parent, base_idx);
                if (in_owner >= 0) {
                    owner = shift_topology_index(in_owner, base_idx);
                }
            }
            if (!write_polygon_cache_record(
                    m_stream_writer, path, m_streaming_count, parent, owner)) {
                throw std::runtime_error("PolygonSet: failed writing polygon cache record");
            }
            m_streaming_count++;
        }
    }

    void PolygonSet::append_paths_absolute_topology(const Clipper2Lib::Paths64& paths,
                                                    const std::vector<int32_t>& parent_idx,
                                                    const std::vector<int32_t>& owner_idx) {
        if (paths.empty()) return;
        if (parent_idx.size() != paths.size() || owner_idx.size() != paths.size()) {
            throw std::runtime_error("append_paths_absolute_topology: topology size mismatch");
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        for (size_t i = 0; i < paths.size(); ++i) {
            const auto& path = paths[i];
            const int32_t parent = parent_idx[i];
            const int32_t owner = owner_idx[i];
            if (!write_polygon_cache_record(
                    m_stream_writer, path, m_streaming_count, parent, owner)) {
                throw std::runtime_error("PolygonSet: failed writing polygon cache record");
            }
            m_streaming_count++;
        }
    }

    bool PolygonSet::append_stable_batch_from_stream(std::istream& in, size_t batch_count, size_t source_count) {
        if (batch_count == 0) {
            return true;
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }

        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);
        const size_t max_streaming_count =
            static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1u;
        if (m_streaming_count > max_streaming_count ||
            batch_count > max_streaming_count - m_streaming_count) {
            throw std::runtime_error(
                "PolygonSet: streamed path index exceeds topology range"
            );
        }
        const PolygonCacheHeader spill_header {};
        Clipper2Lib::Path64 path_buffer;
        // The source group carries geometry only; no consumer reads it back,
        // so decoding is just how its records are stepped over.
        for (size_t i = 0; i < source_count; ++i) {
            if (!read_polygon_cache_record(
                    in, spill_header, i, path_buffer, nullptr, nullptr)) {
                return false;
            }
        }
        for (size_t i = 0; i < batch_count; ++i) {
            int32_t in_parent = -1;
            int32_t in_owner = -1;
            if (!read_polygon_cache_record(
                    in, spill_header, i, path_buffer, &in_parent, &in_owner)) {
                return false;
            }

            const int32_t parent = shift_topology_index(in_parent, base_idx);
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (in_owner >= 0) {
                owner = shift_topology_index(in_owner, base_idx);
            }
            if (!write_polygon_cache_record(
                    m_stream_writer,
                    path_buffer,
                    m_streaming_count + i,
                    parent,
                    owner)) {
                return false;
            }
        }

        m_streaming_count += batch_count;
        return m_stream_writer.good();
    }

    bool PolygonSet::append_stable_batch_from_buffer(const uint8_t*& ptr,
                                                     const uint8_t* end,
                                                     size_t batch_count,
                                                     size_t source_count) {
        if (batch_count == 0) {
            return true;
        }
        invalidate_density_cache();
        if (!m_stream_writer.is_open()) {
            open_stream_writer(std::ios::binary | std::ios::app);
        }
        if (!ptr || !end || ptr > end) {
            return false;
        }

        const int64_t base_idx = static_cast<int64_t>(m_streaming_count);

        // The source group carries geometry only; no consumer reads it back,
        // so step over its encoded records without materializing Path64.
        for (size_t i = 0; i < source_count; ++i) {
            PolygonCacheRecordView view;
            if (!read_polygon_cache_record_view(ptr, end, i, view)) {
                return false;
            }
        }

        const uint8_t* raw_run_begin = nullptr;
        auto flush_raw_run = [&](const uint8_t* raw_run_end) -> bool {
            if (!raw_run_begin) return true;
            m_stream_writer.write(
                reinterpret_cast<const char*>(raw_run_begin),
                static_cast<std::streamsize>(raw_run_end - raw_run_begin)
            );
            raw_run_begin = nullptr;
            return m_stream_writer.good();
        };

        for (size_t i = 0; i < batch_count; ++i) {
            PolygonCacheRecordView view;
            if (!read_polygon_cache_record_view(ptr, end, i, view)) {
                return false;
            }

            const size_t output_index = m_streaming_count + i;
            // An implicit record is self-owned at its local index. Rebasing
            // keeps it self-owned at the output index, so an entire run can be
            // copied with one write instead of one write per polygon.
            if (!view.has_topology()) {
                if (!raw_run_begin) raw_run_begin = view.begin;
                continue;
            }
            if (!flush_raw_run(view.begin)) return false;

            const int32_t parent =
                shift_topology_index(view.parent_idx, base_idx);
            int32_t owner = static_cast<int32_t>(base_idx + static_cast<int64_t>(i));
            if (view.owner_idx >= 0) {
                owner = shift_topology_index(view.owner_idx, base_idx);
            }
            const bool output_has_topology =
                parent != -1 || owner != static_cast<int32_t>(output_index);

            // Explicit topology needs rebasing, but its geometry payload is
            // still copied byte-for-byte.
            uint32_t output_tag =
                view.tag & ~davinci::io::kPolygonCacheRecordHasTopology;
            if (output_has_topology) {
                output_tag |= davinci::io::kPolygonCacheRecordHasTopology;
            }
            m_stream_writer.write(
                reinterpret_cast<const char*>(&output_tag),
                sizeof(output_tag)
            );
            const uint8_t* payload_begin =
                view.begin + sizeof(uint32_t);
            m_stream_writer.write(
                reinterpret_cast<const char*>(payload_begin),
                static_cast<std::streamsize>(
                    view.geometry_end - payload_begin
                )
            );
            if (output_has_topology) {
                m_stream_writer.write(
                    reinterpret_cast<const char*>(&parent),
                    sizeof(parent)
                );
                m_stream_writer.write(
                    reinterpret_cast<const char*>(&owner),
                    sizeof(owner)
                );
            }
            if (!m_stream_writer.good()) {
                return false;
            }
        }
        if (!flush_raw_run(ptr)) return false;

        m_streaming_count += batch_count;
        return m_stream_writer.good();
    }

    void PolygonSet::end_streaming() {
        invalidate_density_cache();
        if (m_stream_writer.is_open()) {
            if (!rewrite_polygon_cache_count(m_stream_writer, m_streaming_count)) {
                throw std::runtime_error("PolygonSet: failed finalizing polygon cache header");
            }
            m_stream_writer.flush();
            m_stream_writer.close();
        } else {
            std::fstream ofs(cache_path, std::ios::binary | std::ios::in | std::ios::out);
            if (!rewrite_polygon_cache_count(ofs, m_streaming_count)) {
                throw std::runtime_error("PolygonSet: failed finalizing polygon cache header");
            }
        }
        std::vector<char>().swap(m_stream_write_buffer);
        is_offloaded = true;
        is_streaming = false;
        m_offload_merge_normalized = data.merge_normalized;
        m_offload_merge_sticky_raw = data.merge_sticky_raw;
        data.paths.clear();
        data.paths.shrink_to_fit();
        data.invalidate_topology();
        data.invalidate_source_provenance();
        malloc_trim(0);
    }

    void PolygonSet::ensure_loaded() {
        if (is_offloaded && !is_streaming) {
            reload();
        }
    }

    void PolygonSet::compact_storage() {
        if (is_streaming || is_offloaded || data.paths.empty()) {
            return;
        }
        // Copy everything FIRST and only then free the originals in one
        // sweep: releasing each block as it is copied hands it straight
        // back to the next copy (perfect-fit tcache), reproducing the same
        // scattered layout. Freeing all originals together lets the holes
        // coalesce into trimmable regions. The copies are independent, so
        // they can run across threads; the one-sweep free stays serial in
        // the move-assignment below.
        auto repack = [](Clipper2Lib::Paths64& paths) {
            const size_t n = paths.size();
            Clipper2Lib::Paths64 packed(n);
            #pragma omp parallel for schedule(static) if(n > 65536)
            for (size_t i = 0; i < n; ++i) {
                packed[i] = paths[i];       // exact-size copy
            }
            paths = std::move(packed);      // frees every original block at once
        };
        repack(data.paths);
        if (!data.source_paths.empty()) {
            repack(data.source_paths);
        }
        data.parent_idx.shrink_to_fit();
        data.owner_idx.shrink_to_fit();
        data.source_path_idx.shrink_to_fit();
        data.path_property_set_idx.shrink_to_fit();
    }

    void PolygonSet::resolve_pending_translation_if_needed() {
        if (pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu)) {
            return;
        }

        if (is_streaming) {
            end_streaming();
        }

        ensure_loaded();

        if (!data.paths.empty()) {
            apply_pending_transform_to_loaded_local(
                data,
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu
            );
            invalidate_density_cache();
        }

        m_pending_scale_value = 1.0L;
        m_pending_cos_value = 1.0L;
        m_pending_sin_value = 0.0L;
        m_pending_tx_dbu = 0.0L;
        m_pending_ty_dbu = 0.0L;
    }

    const davinci::geometry::LayerPolygons& PolygonSet::get_data() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        return data;
    }

    davinci::geometry::LayerGeometryView PolygonSet::geometry_view() {
        // A pending transform makes the cache stale, and resolving one loads
        // the layer anyway, so this runs first and the resident path picks it up.
        resolve_pending_translation_if_needed();

        // Deliberately no ensure_loaded() on this branch: reading the encoded
        // cache is the whole point, and is_offloaded/cache_path are left exactly
        // as they were so the layer stays spilled.
        if (is_offloaded && !is_streaming && !cache_path.empty()) {
            auto packed = davinci::geometry::PackedRings::from_cache_file(cache_path);
            if (packed && packed->ring_count() == m_streaming_count) {
                return davinci::geometry::LayerGeometryView::from_packed(
                    std::move(packed),
                    data.layer_key,
                    m_offload_merge_normalized
                );
            }
        }

        ensure_loaded();
        return davinci::geometry::LayerGeometryView::from_resident(data);
    }

    size_t PolygonSet::size() {
        if (is_offloaded) return m_streaming_count;
        return data.paths.size();
    }

    double PolygonSet::total_area_dbu2() {
        if (!pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu) &&
            !pending_transform_is_axis_aligned_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value)) {
            resolve_pending_translation_if_needed();
        }

        long double area_sum = 0.0L;

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return 0.0;
            }

            Clipper2Lib::Path64 scratch_path;
            std::vector<long double> abs_areas(header.count, 0.0L);
            std::vector<int32_t> parent_idx(header.count, -1);
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                if (!read_polygon_cache_record(
                        ifs,
                        header,
                        i,
                        scratch_path,
                        &parent,
                        nullptr)) {
                    throw std::runtime_error("Failed to read polygon cache while computing total area");
                }
                abs_areas[i] = std::abs(Clipper2Lib::Area(scratch_path));
                parent_idx[i] = parent;
            }
            area_sum = accumulate_topology_area(abs_areas, parent_idx);
            return static_cast<double>(area_sum);
        }

        ensure_loaded();
        if (!data.paths.empty() && !data.has_valid_topology()) {
            throw std::runtime_error("total_area_dbu2 requires topology metadata for non-empty data");
        }
        std::vector<long double> abs_areas(data.paths.size(), 0.0L);
        for (size_t i = 0; i < data.paths.size(); ++i) {
            abs_areas[i] = std::abs(Clipper2Lib::Area(data.paths[i]));
        }
        area_sum = accumulate_topology_area(abs_areas, data.parent_idx);
        return static_cast<double>(area_sum);
    }

    double PolygonSet::total_perimeter_dbu() {
        if (!pending_transform_is_identity_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value,
                m_pending_tx_dbu,
                m_pending_ty_dbu) &&
            !pending_transform_is_axis_aligned_local(
                m_pending_scale_value,
                m_pending_cos_value,
                m_pending_sin_value)) {
            resolve_pending_translation_if_needed();
        }

        long double perimeter_sum = 0.0L;

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return 0.0;
            }

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                if (!read_polygon_cache_record(
                        ifs,
                        header,
                        i,
                        scratch_path,
                        nullptr,
                        nullptr)) {
                    throw std::runtime_error("Failed to read polygon cache while computing total perimeter");
                }
                perimeter_sum += davinci::geometry::reference_perimeter_dbu(scratch_path);
            }
            return static_cast<double>(std::llround(perimeter_sum));
        }

        ensure_loaded();
        for (const auto& path : data.paths) {
            perimeter_sum += davinci::geometry::reference_perimeter_dbu(path);
        }
        return static_cast<double>(std::llround(perimeter_sum));
    }

    std::vector<std::string> PolygonSet::owner_property_signatures() {
        resolve_pending_translation_if_needed();
        ensure_loaded();

        std::vector<std::string> signatures(data.paths.size());
        if (data.paths.empty() || !data.has_output_properties()) {
            return signatures;
        }

        std::unordered_map<int32_t, std::string> property_signature_cache;
        property_signature_cache.reserve(data.property_sets.size());

        for (size_t i = 0; i < data.paths.size(); ++i) {
            const int32_t prop_idx = owner_property_set_idx_local(data, i);
            if (prop_idx < 0) {
                continue;
            }
            auto it = property_signature_cache.find(prop_idx);
            if (it == property_signature_cache.end()) {
                it = property_signature_cache
                    .emplace(
                        prop_idx,
                        davinci::geometry::properties::canonical_property_signature(data, prop_idx)
                    )
                    .first;
            }
            signatures[i] = it->second;
        }
        return signatures;
    }

    void PolygonSet::reload() {
        if (!is_offloaded || is_streaming) return;
        invalidate_density_cache();

        std::ifstream ifs(cache_path, std::ios::binary);
        if (!ifs) return;

        const PolygonCacheHeader header = read_polygon_cache_header(ifs);
        if (!header.ok) return;
        m_streaming_count = header.count;
        data.paths.resize(m_streaming_count);
        std::vector<int32_t> parent_idx(m_streaming_count);
        std::vector<int32_t> owner_idx(m_streaming_count);
        Clipper2Lib::Path64 tmp_path;
        for (size_t i = 0; i < m_streaming_count; ++i) {
            int32_t parent = -1;
            int32_t owner = -1;
            if (!read_polygon_cache_record(
                    ifs,
                    header,
                    i,
                    tmp_path,
                    &parent,
                    &owner)) {
                throw std::runtime_error("Failed to read polygon cache in PolygonSet::reload");
            }
            data.paths[i] = std::move(tmp_path);
            parent_idx[i] = parent;
            owner_idx[i] = owner;
        }

        data.parent_idx = std::move(parent_idx);
        data.owner_idx = std::move(owner_idx);
        data.topology_valid = validate_topology_indices(
            data.parent_idx,
            data.owner_idx,
            data.paths.size()
        );
        enforce_topology_invariant_or_throw(data, "PolygonSet::reload");
        data.merge_normalized = m_offload_merge_normalized;
        data.merge_sticky_raw = m_offload_merge_sticky_raw;
        ifs.close();
        release_cache_file();
        is_offloaded = false;
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_edges(int32_t mode) {
        const auto t_to_edges_total = SteadyClock::now();
        auto eset = to_edges_with_polygon_ids(mode);
        malloc_trim(0);
        log_reader_step("extract.to_edges", seconds_since(t_to_edges_total));
        return eset;
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_edges_with_polygon_ids(int32_t mode) {
        return to_edges_with_polygon_ids_impl(mode, true, nullptr);
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_raw_edges_with_polygon_ids(
        int32_t mode, bool* all_manhattan
    ) {
        return to_edges_with_polygon_ids_impl(mode, false, all_manhattan);
    }

    std::unique_ptr<EdgeSet> PolygonSet::to_edges_with_polygon_ids_impl(
        int32_t mode, bool normalize_merge, bool* all_manhattan
    ) {
        if (!is_valid_edge_mode(mode)) {
            throw std::runtime_error("to_edges received an unknown edge mode value");
        }
        const bool filtered = (mode != static_cast<int32_t>(EdgeModeValue::All));
        resolve_pending_translation_if_needed();
        if (all_manhattan != nullptr) {
            *all_manhattan = true;
        }

        //  default merged semantics apply when polygons are turned
        // into edges for geometry checks. Keep explicitly raw layers and
        // property-bearing layers untouched because their owners are observable.
        const bool has_offloaded_storage = is_offloaded && !is_streaming;
        const bool merge_normalized = has_offloaded_storage
            ? m_offload_merge_normalized
            : data.merge_normalized;
        const bool merge_sticky_raw = has_offloaded_storage
            ? m_offload_merge_sticky_raw
            : data.merge_sticky_raw;
        if (normalize_merge && !merge_normalized && !merge_sticky_raw &&
            !data.has_output_properties()) {
            ensure_loaded();
            ensure_merge_normalized();
        }

        const bool has_properties = data.has_output_properties() && !(is_offloaded && !is_streaming);
        auto eset = std::make_unique<EdgeSet>(data.layer_key, true, has_properties);
        if (has_properties) {
            eset->set_property_sets(data.property_sets);
        }

        constexpr size_t kEdgeFlushCount = 131072;
        std::vector<int32_t> coord_buffer;
        std::vector<int32_t> polygon_id_buffer;
        std::vector<int32_t> property_id_buffer;
        coord_buffer.reserve(kEdgeFlushCount * 4u);
        polygon_id_buffer.reserve(kEdgeFlushCount);
        if (has_properties) {
            property_id_buffer.reserve(kEdgeFlushCount);
        }

        auto flush_edges = [&]() {
            if (polygon_id_buffer.empty()) return;
            eset->append_raw_edges(
                coord_buffer.data(),
                polygon_id_buffer.size(),
                polygon_id_buffer.data(),
                has_properties ? property_id_buffer.data() : nullptr
            );
            coord_buffer.clear();
            polygon_id_buffer.clear();
            property_id_buffer.clear();
        };

        std::vector<int8_t> signs_scratch;
        auto process_path = [&](const Clipper2Lib::Point64* points,
                                size_t n,
                                int32_t polygon_id,
                                int32_t property_set_idx) {
            if (!points || n < 2) return;

            if (all_manhattan != nullptr && *all_manhattan) {
                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const auto& p2 = points[(i + 1u) % n];
                    if (p1.x != p2.x && p1.y != p2.y) {
                        *all_manhattan = false;
                        break;
                    }
                }
            }

            if (filtered) {
                if (n < 3u) return;

                // Walk past coincident neighbors when picking prev/next so that
                // duplicate vertices (e.g. an unclosed closing-vertex preserved
                // by ingest) inherit the geometric corner sign instead of being
                // forced to 0.
                signs_scratch.resize(n);
                auto same_pt = [&](size_t a, size_t b) {
                    return points[a].x == points[b].x && points[a].y == points[b].y;
                };
                for (size_t i = 0; i < n; ++i) {
                    size_t p = (i + n - 1u) % n;
                    size_t q = (i + 1u) % n;
                    while (p != i && same_pt(p, i)) p = (p + n - 1u) % n;
                    while (q != i && same_pt(q, i)) q = (q + 1u) % n;
                    if (p == i || q == i) {
                        signs_scratch[i] = 0;
                    } else {
                        signs_scratch[i] = turn_sign(points[p], points[i], points[q]);
                    }
                }

                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const size_t j = (i + 1u) % n;
                    const auto& p2 = points[j];

                    if (p1.x == p2.x && p1.y == p2.y) continue;
                    if (!edge_mode_keep(mode, signs_scratch[i], signs_scratch[j])) continue;

                    coord_buffer.push_back(static_cast<int32_t>(p1.x));
                    coord_buffer.push_back(static_cast<int32_t>(p1.y));
                    coord_buffer.push_back(static_cast<int32_t>(p2.x));
                    coord_buffer.push_back(static_cast<int32_t>(p2.y));
                    polygon_id_buffer.push_back(polygon_id);
                    if (has_properties) {
                        property_id_buffer.push_back(property_set_idx);
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const auto& p1 = points[i];
                    const auto& p2 = points[(i + 1) % n];

                    if (p1.x != p2.x || p1.y != p2.y) {
                        coord_buffer.push_back(static_cast<int32_t>(p1.x));
                        coord_buffer.push_back(static_cast<int32_t>(p1.y));
                        coord_buffer.push_back(static_cast<int32_t>(p2.x));
                        coord_buffer.push_back(static_cast<int32_t>(p2.y));
                        polygon_id_buffer.push_back(polygon_id);
                        if (has_properties) {
                            property_id_buffer.push_back(property_set_idx);
                        }
                    }
                }
            }

            if (polygon_id_buffer.size() >= kEdgeFlushCount) {
                flush_edges();
            }
        };

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs;
            std::vector<char> read_buffer(kPolygonStreamBufferBytes);
            ifs.rdbuf()->pubsetbuf(
                read_buffer.data(),
                static_cast<std::streamsize>(read_buffer.size())
            );
            ifs.open(cache_path, std::ios::binary);
            if (!ifs) {
                return eset;
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return eset;
            }

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, nullptr, &owner)) {
                    throw std::runtime_error("to_edges failed to read offloaded polygon cache");
                }
                const int32_t body_id = davinci::geometry::topology::normalize_owner_index(
                    owner,
                    header.count,
                    i
                );
                process_path(scratch_path.data(), scratch_path.size(), body_id, -1);
            }

            flush_edges();
            eset->finalize_writes();

            malloc_trim(0);
            return eset;
        }

        const size_t n_paths = data.paths.size();
        if (n_paths == 0) {
            return eset;
        }

        const bool can_use_topology = data.has_valid_topology() &&
                                      data.owner_idx.size() == n_paths;
        auto body_id_for_path = [&](size_t path_index) -> int32_t {
            if (can_use_topology) {
                return davinci::geometry::topology::normalize_owner_index(
                    data.owner_idx[path_index],
                    n_paths,
                    path_index
                );
            }
            return static_cast<int32_t>(path_index);
        };
        auto property_set_for_body = [&](int32_t body_id) -> int32_t {
            if (has_properties && body_id >= 0 &&
                static_cast<size_t>(body_id) < data.path_property_set_idx.size()) {
                return data.path_property_set_idx[static_cast<size_t>(body_id)];
            }
            return -1;
        };

        const bool can_use_source_paths = !data.source_path_idx.empty() &&
                                          !data.source_paths.empty() &&
                                          data.has_valid_source_provenance();
        if (can_use_source_paths) {
            std::vector<uint8_t> emitted_source_indices(data.source_paths.size(), 0);
            for (size_t i = 0; i < n_paths; ++i) {
                const int32_t body_id = body_id_for_path(i);
                const int32_t property_set_idx = property_set_for_body(body_id);
                int32_t source_idx = -1;
                if (i < data.source_path_idx.size()) {
                    source_idx = data.source_path_idx[i];
                }
                if (source_idx >= 0 &&
                    static_cast<size_t>(source_idx) < data.source_paths.size()) {
                    const size_t source_path_idx = static_cast<size_t>(source_idx);
                    const auto& source_path = data.source_paths[source_path_idx];
                    if (emitted_source_indices[source_path_idx] == 0) {
                        emitted_source_indices[source_path_idx] = 1;
                        process_path(source_path.data(), source_path.size(), body_id, property_set_idx);
                    }
                    continue;
                }
                process_path(data.paths[i].data(), data.paths[i].size(), body_id, property_set_idx);
            }
        } else {
            for (size_t i = 0; i < n_paths; ++i) {
                const int32_t body_id = body_id_for_path(i);
                const int32_t property_set_idx = property_set_for_body(body_id);
                process_path(data.paths[i].data(), data.paths[i].size(), body_id, property_set_idx);
            }
        }

        flush_edges();
        eset->finalize_writes();

        malloc_trim(0);
        return eset;
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_angle_range(double min_val, double max_val, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        // The reference's polygon window is HALF-OPEN, [min, max): a right
        // angle is outside (0, 90) and (90, 90) alike, and a bound below zero
        // is a constant side, not a refusal.
        options.min_angle_deg = std::max(min_val, 0.0);
        options.max_angle_deg = std::max(max_val, 0.0);
        options.absolute = absolute;
        options.negative = false;
        options.interior_angle_mode = true;
        options.half_open_max = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_angle_value(double value, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = value;
        options.max_angle_deg = value;
        options.absolute = absolute;
        options.negative = false;
        options.interior_angle_mode = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::with_angle_preset(int32_t preset) {
        resolve_pending_translation_if_needed();
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Preset;

        if (preset == static_cast<int32_t>(detail::AnglePreset::Ortho)) {
            selector.preset = detail::AnglePreset::Ortho;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::Diagonal)) {
            selector.preset = detail::AnglePreset::Diagonal;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::DiagonalOnly)) {
            selector.preset = detail::AnglePreset::DiagonalOnly;
        } else {
            throw std::runtime_error("with_angle expects a valid preset");
        }

        return build_angle_filtered_edges_from_polygon_set(
            data.layer_key,
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            selector,
            false
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_angle_range(double min_val, double max_val, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = std::max(min_val, 0.0);
        options.max_angle_deg = std::max(max_val, 0.0);
        options.absolute = absolute;
        options.negative = true;
        options.interior_angle_mode = true;
        options.half_open_max = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_angle_value(double value, bool absolute) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = value;
        options.max_angle_deg = value;
        options.absolute = absolute;
        options.negative = true;
        options.interior_angle_mode = true;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::without_angle_preset(int32_t preset) {
        resolve_pending_translation_if_needed();
        detail::AngleSelector selector{};
        selector.kind = detail::AngleSelectorKind::Preset;

        if (preset == static_cast<int32_t>(detail::AnglePreset::Ortho)) {
            selector.preset = detail::AnglePreset::Ortho;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::Diagonal)) {
            selector.preset = detail::AnglePreset::Diagonal;
        } else if (preset == static_cast<int32_t>(detail::AnglePreset::DiagonalOnly)) {
            selector.preset = detail::AnglePreset::DiagonalOnly;
        } else {
            throw std::runtime_error("without_angle expects a valid preset");
        }

        return build_angle_filtered_edges_from_polygon_set(
            data.layer_key,
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            selector,
            true
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::corners_as_boxes(double min_angle_deg,
                                                             double max_angle_deg,
                                                             bool absolute,
                                                             bool negative) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::corners_as_dots(double min_angle_deg,
                                                         double max_angle_deg,
                                                         bool absolute,
                                                         bool negative) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_dots(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::pair<std::unique_ptr<EdgeSet>, std::unique_ptr<EdgeSet>> PolygonSet::corners_as_edge_pairs(
        double min_angle_deg,
        double max_angle_deg,
        bool absolute,
        bool negative
    ) {
        resolve_pending_translation_if_needed();
        davinci::operations::CornerOptions options{};
        options.min_angle_deg = min_angle_deg;
        options.max_angle_deg = max_angle_deg;
        options.absolute = absolute;
        options.negative = negative;

        return davinci::operations::build_corner_edge_pairs(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            options
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::middle_as_boxes() {
        resolve_pending_translation_if_needed();
        return davinci::operations::build_middle_boxes(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path
        );
    }

    std::unique_ptr<EdgeSet> PolygonSet::middle_as_dots() {
        resolve_pending_translation_if_needed();
        return davinci::operations::build_middle_dots(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::extent_refs_as_boxes(double fx1,
                                                                 double fy1,
                                                                 double fx2,
                                                                 double fy2) {
        resolve_pending_translation_if_needed();

        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->begin_streaming();

        constexpr size_t kExtentRefBatchSize = 4096;
        const bool expand_degenerate_refs =
            extent_ref_request_is_degenerate_local(fx1, fy1, fx2, fy2);
        Clipper2Lib::Paths64 batch_paths;
        batch_paths.reserve(kExtentRefBatchSize);

        auto flush_batch = [&]() {
            if (batch_paths.empty()) {
                return;
            }
            out->append_paths(batch_paths, nullptr, nullptr);
            batch_paths.clear();
        };

        visit_extent_ref_bounds_local(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            [&](int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                int64_t x1 = extent_ref_coord_local(min_x, max_x, fx1, "x coordinate");
                int64_t y1 = extent_ref_coord_local(min_y, max_y, fy1, "y coordinate");
                int64_t x2 = extent_ref_coord_local(min_x, max_x, fx2, "x coordinate");
                int64_t y2 = extent_ref_coord_local(min_y, max_y, fy2, "y coordinate");

                int64_t box_min_x = std::min<int64_t>(x1, x2);
                int64_t box_max_x = std::max<int64_t>(x1, x2);
                int64_t box_min_y = std::min<int64_t>(y1, y2);
                int64_t box_max_y = std::max<int64_t>(y1, y2);

                if (expand_degenerate_refs &&
                    (box_min_x == box_max_x || box_min_y == box_max_y)) {
                    box_min_x = extent_min_coord_local(box_min_x, 1.0);
                    box_min_y = extent_min_coord_local(box_min_y, 1.0);
                    box_max_x = extent_max_coord_local(box_max_x, 1.0);
                    box_max_y = extent_max_coord_local(box_max_y, 1.0);
                }

                batch_paths.push_back(
                    make_extent_box_path_local(box_min_x, box_min_y, box_max_x, box_max_y)
                );

                if (batch_paths.size() >= kExtentRefBatchSize) {
                    flush_batch();
                }
            }
        );

        flush_batch();
        out->end_streaming();
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<EdgeSet> PolygonSet::extent_refs_as_edges(double fx1,
                                                              double fy1,
                                                              double fx2,
                                                              double fy2) {
        resolve_pending_translation_if_needed();

        auto out = std::make_unique<EdgeSet>(data.layer_key);

        constexpr size_t kExtentRefChunkEdges = 262144;
        std::vector<int32_t> coord_buffer;
        coord_buffer.reserve(kExtentRefChunkEdges * 4u);

        auto flush_edges = [&]() {
            if (coord_buffer.empty()) {
                return;
            }
            out->append_raw_edges(coord_buffer.data(), coord_buffer.size() / 4u, nullptr);
            coord_buffer.clear();
        };

        visit_extent_ref_bounds_local(
            data,
            is_offloaded,
            is_streaming,
            m_streaming_count,
            cache_path,
            [&](int64_t min_x, int64_t min_y, int64_t max_x, int64_t max_y) {
                int64_t x1 = extent_ref_coord_local(min_x, max_x, fx1, "x coordinate");
                int64_t y1 = extent_ref_coord_local(min_y, max_y, fy1, "y coordinate");
                int64_t x2 = extent_ref_coord_local(min_x, max_x, fx2, "x coordinate");
                int64_t y2 = extent_ref_coord_local(min_y, max_y, fy2, "y coordinate");

                coord_buffer.push_back(clamp_i64_to_i32(x1));
                coord_buffer.push_back(clamp_i64_to_i32(y1));
                coord_buffer.push_back(clamp_i64_to_i32(x2));
                coord_buffer.push_back(clamp_i64_to_i32(y2));

                if ((coord_buffer.size() / 4u) >= kExtentRefChunkEdges) {
                    flush_edges();
                }
            }
        );

        flush_edges();
        out->finalize_writes();
        return out;
    }


    std::unique_ptr<PolygonSet> PolygonSet::with_holes(int64_t min_count, int64_t max_count) {
        resolve_pending_translation_if_needed();
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error("with_holes expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error("with_holes expects min_count <= max_count");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building hole filter metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("with_holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_hole_selection_maps(
                parent_idx,
                owner_idx,
                min_count,
                max_count
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying hole filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying hole filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("with_holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_with_holes(data, min_count, max_count);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_holes(int64_t min_count, int64_t max_count) {
        resolve_pending_translation_if_needed();
        if (min_count < 0 || max_count < 0) {
            throw std::runtime_error("without_holes expects non-negative counts");
        }
        if (max_count < min_count) {
            throw std::runtime_error("without_holes expects min_count <= max_count");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building without_holes metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("without_holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_without_hole_selection_maps(
                parent_idx,
                owner_idx,
                min_count,
                max_count
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying without_holes filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying without_holes filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("without_holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_without_holes(data, min_count, max_count);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::holes() {
        resolve_pending_translation_if_needed();
        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building holes metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("holes requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_holes_selection_maps(
                parent_idx,
                owner_idx
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying holes filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying holes filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("holes requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_holes(data);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::hulls() {
        resolve_pending_translation_if_needed();
        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while building hulls metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("hulls requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps = davinci::filtering::build_hulls_selection_maps(
                parent_idx,
                owner_idx
            );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying hulls filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying hulls filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }
        if (!data.has_valid_topology()) {
            throw std::runtime_error("hulls requires topology metadata");
        }

        auto res_layer = davinci::filtering::select_hulls(data);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::rectilinear() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::RectilinearFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_rectilinear() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonRectilinearFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::rectangles() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::RectangleFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_rectangles() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonRectangleFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::squares() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::SquareFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::non_squares() {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        if (data.paths.empty()) {
            return std::make_unique<PolygonSet>(data.layer_key);
        }

        davinci::filtering::filters::NonSquareFilter filter;
        davinci::filtering::NumericCondition cond{1.0, 1.0};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_area(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        if (max_val < min_val) {
            throw std::runtime_error("with_area expects min_val <= max_val");
        }
        ensure_loaded();
        
        davinci::filtering::filters::AreaFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_area(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_area",
            false,
            [](size_t owner_idx,
               const std::vector<long double>& owner_areas,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>&) {
                // the reference's integer area, as with_area reads it
                return static_cast<double>(std::floor(std::abs(owner_areas[owner_idx])));
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::area(double min_val, double max_val) {
        return with_area(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_perimeter(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        if (max_val < min_val) {
            throw std::runtime_error("with_perimeter expects min_val <= max_val");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            std::vector<long double> owner_perimeters(header.count, 0.0L);

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while collecting with_perimeter metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;

                int32_t owner_norm = owner;
                if (owner_norm < 0 || static_cast<size_t>(owner_norm) >= header.count) {
                    owner_norm = static_cast<int32_t>(i);
                }
                owner_perimeters[static_cast<size_t>(owner_norm)] += Clipper2Lib::Length(scratch_path, true);
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("with_perimeter requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps =
                davinci::filtering::build_perimeter_selection_maps_from_owner_perimeters(
                    parent_idx,
                    owner_idx,
                    owner_perimeters,
                    min_val,
                    max_val
                );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying with_perimeter filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying with_perimeter filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        auto res_layer = davinci::filtering::select_perimeter(data, min_val, max_val);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_perimeter(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        if (max_val < min_val) {
            throw std::runtime_error("without_perimeter expects min_val <= max_val");
        }

        if (is_offloaded && !is_streaming) {
            std::ifstream ifs(cache_path, std::ios::binary);
            if (!ifs) {
                throw std::runtime_error("Cannot read offloaded polygon cache: " + cache_path);
            }

            const PolygonCacheHeader header = read_polygon_cache_header(ifs);
            if (!header.ok || header.count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            std::vector<int32_t> parent_idx(header.count, -1);
            std::vector<int32_t> owner_idx(header.count, -1);
            std::vector<long double> owner_perimeters(header.count, 0.0L);

            Clipper2Lib::Path64 scratch_path;
            for (size_t i = 0; i < header.count; ++i) {
                int32_t parent = -1;
                int32_t owner = -1;
                if (!read_polygon_cache_record(
                        ifs, header, i, scratch_path, &parent, &owner)) {
                    throw std::runtime_error("Failed to read polygon cache while collecting perimeter metadata");
                }
                parent_idx[i] = parent;
                owner_idx[i] = owner;

                int32_t owner_norm = owner;
                if (owner_norm < 0 || static_cast<size_t>(owner_norm) >= header.count) {
                    owner_norm = static_cast<int32_t>(i);
                }
                owner_perimeters[static_cast<size_t>(owner_norm)] += Clipper2Lib::Length(scratch_path, true);
            }

            if (!validate_topology_indices(parent_idx, owner_idx, header.count)) {
                throw std::runtime_error("without_perimeter requires valid topology metadata");
            }

            const davinci::filtering::HoleSelectionMaps maps =
                davinci::filtering::build_without_perimeter_selection_maps_from_owner_perimeters(
                    parent_idx,
                    owner_idx,
                    owner_perimeters,
                    min_val,
                    max_val
                );
            if (maps.selected_count == 0) {
                return std::make_unique<PolygonSet>(data.layer_key);
            }

            ifs.clear();
            ifs.seekg(0);
            const PolygonCacheHeader second_header = read_polygon_cache_header(ifs);
            if (!second_header.ok || second_header.count != header.count) {
                throw std::runtime_error("Failed to reread polygon cache while applying without_perimeter filter");
            }

            auto out = std::make_unique<PolygonSet>(data.layer_key);
            out->begin_streaming();

            constexpr size_t kBatchSize = 4096;
            Clipper2Lib::Paths64 batch_paths;
            std::vector<int32_t> batch_parent;
            std::vector<int32_t> batch_owner;
            batch_paths.reserve(kBatchSize);
            batch_parent.reserve(kBatchSize);
            batch_owner.reserve(kBatchSize);

            auto flush_batch = [&]() {
                if (batch_paths.empty()) return;
                out->append_paths_absolute_topology(batch_paths, batch_parent, batch_owner);
                batch_paths.clear();
                batch_parent.clear();
                batch_owner.clear();
            };

            for (size_t old_idx = 0; old_idx < second_header.count; ++old_idx) {
                int32_t ignored_parent = -1;
                int32_t ignored_owner = -1;
                if (!read_polygon_cache_record(
                        ifs, second_header, old_idx, scratch_path,
                        &ignored_parent, &ignored_owner)) {
                    throw std::runtime_error("Failed to read polygon cache while applying without_perimeter filter");
                }
                if (maps.selected_mask[old_idx] == 0) {
                    continue;
                }

                const int32_t new_idx = maps.old_to_new[old_idx];
                batch_paths.push_back(std::move(scratch_path));
                batch_parent.push_back(maps.remapped_parent[static_cast<size_t>(new_idx)]);
                batch_owner.push_back(maps.remapped_owner[static_cast<size_t>(new_idx)]);

                if (batch_paths.size() >= kBatchSize) {
                    flush_batch();
                }
            }

            flush_batch();
            out->end_streaming();
            return out;
        }

        ensure_loaded();
        auto res_layer = davinci::filtering::select_without_perimeter(data, min_val, max_val);
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_bbox_width(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        
        davinci::filtering::filters::BBoxWidthFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::bbox_width(double min_val, double max_val) {
        return with_bbox_width(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_bbox_width(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_bbox_width",
            false,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                return static_cast<double>(bounds.right - bounds.left);
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_bbox_height(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        
        davinci::filtering::filters::BBoxHeightFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::bbox_height(double min_val, double max_val) {
        return with_bbox_height(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_bbox_height(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_bbox_height",
            false,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                return static_cast<double>(bounds.bottom - bounds.top);
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_bbox_max(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::BBoxMaxFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::bbox_max(double min_val, double max_val) {
        return with_bbox_max(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_bbox_min(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::BBoxMinFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::bbox_min(double min_val, double max_val) {
        return with_bbox_min(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_bbox_max(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_bbox_max",
            false,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                const double w = static_cast<double>(bounds.right - bounds.left);
                const double h = static_cast<double>(bounds.bottom - bounds.top);
                return std::max(w, h);
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_bbox_min(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_bbox_min",
            false,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                const double w = static_cast<double>(bounds.right - bounds.left);
                const double h = static_cast<double>(bounds.bottom - bounds.top);
                return std::min(w, h);
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_area_ratio(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::AreaRatioFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val, true};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_area_ratio(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::AreaRatioFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val, true};
        filter.configure(data.layer_key, cond);
        filter.set_inverse(true);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::area_ratio(double min_val, double max_val) {
        return with_area_ratio(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_relative_height(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::RelativeHeightFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val, true};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_relative_height(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_relative_height",
            true,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                const double w = static_cast<double>(bounds.right - bounds.left);
                const double h = static_cast<double>(bounds.bottom - bounds.top);
                if (w <= 0.0) {
                    return h > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
                }
                if (h <= 0.0) {
                    return 0.0;
                }
                return h / w;
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_bbox_aspect_ratio(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        davinci::filtering::filters::BBoxAspectRatioFilter filter;
        davinci::filtering::NumericCondition cond{min_val, max_val, true};
        filter.configure(data.layer_key, cond);
        return std::make_unique<PolygonSet>(filter.apply(data));
    }

    std::unique_ptr<PolygonSet> PolygonSet::bbox_aspect_ratio(double min_val, double max_val) {
        return with_bbox_aspect_ratio(min_val, max_val);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_bbox_aspect_ratio(double min_val, double max_val) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        auto res_layer = select_owner_groups_without_metric(
            data,
            min_val,
            max_val,
            "without_bbox_aspect_ratio",
            true,
            [](size_t owner_idx,
               const std::vector<long double>&,
               const std::vector<davinci::filtering::filters::detail::OwnerBounds>& owner_bounds) {
                const auto& bounds = owner_bounds[owner_idx];
                const double w = static_cast<double>(bounds.right - bounds.left);
                const double h = static_cast<double>(bounds.bottom - bounds.top);
                if (h == 0.0 || w == 0.0) return 0.0;
                return (w > h) ? (w / h) : (h / w);
            }
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::density_select(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        bool invert
    ) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        const auto& prepared = m_density_cache.get_or_prepare(data, options);

        return wrap_density_analysis_result(
            data.layer_key,
            davinci::geometry::DensityAnalyzer::select(
                prepared,
                min_density,
                max_density,
                invert
            )
        );
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options
    ) {
        return density_select(min_density, max_density, options, false);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options
    ) {
        return density_select(min_density, max_density, options, true);
    }

    std::unique_ptr<PolygonSet> PolygonSet::with_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        PolygonSet& boundary
    ) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        const davinci::geometry::LayerPolygons& boundary_data = boundary.get_data();

        davinci::geometry::DensityOptions local_options = options;
        local_options.boundary_layer = &boundary_data;
        return with_density(min_density, max_density, local_options);
    }

    std::unique_ptr<PolygonSet> PolygonSet::without_density(
        double min_density,
        double max_density,
        const davinci::geometry::DensityOptions& options,
        PolygonSet& boundary
    ) {
        resolve_pending_translation_if_needed();
        ensure_loaded();
        const davinci::geometry::LayerPolygons& boundary_data = boundary.get_data();

        davinci::geometry::DensityOptions local_options = options;
        local_options.boundary_layer = &boundary_data;
        return without_density(min_density, max_density, local_options);
    }

    PolygonSet& PolygonSet::move(double dx_dbu, double dy_dbu) {
        const int64_t dx = round_move_delta_to_int64_local(dx_dbu);
        const int64_t dy = round_move_delta_to_int64_local(dy_dbu);
        if (dx == 0 && dy == 0) {
            return *this;
        }
        invalidate_density_cache();

        if (is_streaming) {
            end_streaming();
        }

        if (size() == 0) {
            m_pending_scale_value = 1.0L;
            m_pending_cos_value = 1.0L;
            m_pending_sin_value = 0.0L;
            m_pending_tx_dbu = 0.0L;
            m_pending_ty_dbu = 0.0L;
            return *this;
        }

        compose_pending_translation_local(m_pending_tx_dbu, m_pending_ty_dbu, dx, dy);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::moved(double dx_dbu, double dy_dbu) {
        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->set_derived_layer(m_is_derived_layer);
        out->m_pending_scale_value = m_pending_scale_value;
        out->m_pending_cos_value = m_pending_cos_value;
        out->m_pending_sin_value = m_pending_sin_value;
        out->m_pending_tx_dbu = m_pending_tx_dbu;
        out->m_pending_ty_dbu = m_pending_ty_dbu;

        if (is_offloaded && !is_streaming) {
            copy_cache_into(*out, "moved");

            out->is_offloaded = true;
            out->m_streaming_count = m_streaming_count;
            out->data.paths.clear();
            out->data.parent_idx.clear();
            out->data.owner_idx.clear();
            out->data.invalidate_topology();
        } else {
            out->data = data;
            out->m_streaming_count = data.paths.size();
        }

        out->move(dx_dbu, dy_dbu);
        return out;
    }

    PolygonSet& PolygonSet::scale(double factor) {
        if (!std::isfinite(factor) || factor <= 0.0) {
            throw std::runtime_error("scale expects a finite factor > 0");
        }
        invalidate_density_cache();

        if (is_streaming) {
            end_streaming();
        }

        if (size() == 0) {
            m_pending_scale_value = 1.0L;
            m_pending_cos_value = 1.0L;
            m_pending_sin_value = 0.0L;
            m_pending_tx_dbu = 0.0L;
            m_pending_ty_dbu = 0.0L;
            return *this;
        }

        compose_pending_scale_local(
            m_pending_scale_value,
            m_pending_tx_dbu,
            m_pending_ty_dbu,
            factor
        );
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::scaled(double factor) {
        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->set_derived_layer(m_is_derived_layer);
        out->m_pending_scale_value = m_pending_scale_value;
        out->m_pending_cos_value = m_pending_cos_value;
        out->m_pending_sin_value = m_pending_sin_value;
        out->m_pending_tx_dbu = m_pending_tx_dbu;
        out->m_pending_ty_dbu = m_pending_ty_dbu;

        if (is_offloaded && !is_streaming) {
            copy_cache_into(*out, "scaled");

            out->is_offloaded = true;
            out->m_streaming_count = m_streaming_count;
            out->data.paths.clear();
            out->data.parent_idx.clear();
            out->data.owner_idx.clear();
            out->data.invalidate_topology();
        } else {
            out->data = data;
            out->m_streaming_count = data.paths.size();
        }

        out->scale(factor);
        return out;
    }

    PolygonSet& PolygonSet::rotate(double angle_deg) {
        if (!std::isfinite(angle_deg)) {
            throw std::runtime_error("rotate expects a finite angle");
        }
        invalidate_density_cache();

        if (is_streaming) {
            end_streaming();
        }

        if (size() == 0) {
            m_pending_scale_value = 1.0L;
            m_pending_cos_value = 1.0L;
            m_pending_sin_value = 0.0L;
            m_pending_tx_dbu = 0.0L;
            m_pending_ty_dbu = 0.0L;
            return *this;
        }

        compose_pending_rotation_local(
            m_pending_scale_value,
            m_pending_cos_value,
            m_pending_sin_value,
            m_pending_tx_dbu,
            m_pending_ty_dbu,
            angle_deg
        );
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::rotated(double angle_deg) {
        auto out = std::make_unique<PolygonSet>(data.layer_key);
        out->set_derived_layer(m_is_derived_layer);
        out->m_pending_scale_value = m_pending_scale_value;
        out->m_pending_cos_value = m_pending_cos_value;
        out->m_pending_sin_value = m_pending_sin_value;
        out->m_pending_tx_dbu = m_pending_tx_dbu;
        out->m_pending_ty_dbu = m_pending_ty_dbu;

        if (is_offloaded && !is_streaming) {
            copy_cache_into(*out, "rotated");

            out->is_offloaded = true;
            out->m_streaming_count = m_streaming_count;
            out->data.paths.clear();
            out->data.parent_idx.clear();
            out->data.owner_idx.clear();
            out->data.invalidate_topology();
        } else {
            out->data = data;
            out->m_streaming_count = data.paths.size();
        }

        out->rotate(angle_deg);
        return out;
    }

    void PolygonSet::append_join_operand_to(PolygonSet& destination) {
        const bool source_offloaded = is_offloaded && !is_streaming;
        if (!source_offloaded) {
            ensure_loaded();
            enforce_topology_invariant_or_throw(data, "PolygonSet::join_many");
            destination.append_paths(
                data.paths,
                &data.parent_idx,
                &data.owner_idx,
                &data.source_paths,
                &data.source_path_idx
            );
            return;
        }

        if (!destination.m_stream_writer.is_open()) {
            destination.open_stream_writer(std::ios::binary | std::ios::app);
        }

        std::unique_ptr<davinci::io::StreamReader> reader;
        try {
            reader = std::make_unique<davinci::io::StreamReader>(cache_path);
        } catch (...) {
            reader.reset();
        }

        if (reader) {
            const uint8_t* ptr = reader->data();
            const uint8_t* end = ptr + reader->size();
            PolygonCacheHeader header;
            if (!read_polygon_cache_header(ptr, end, header)) {
                throw std::runtime_error("join_many failed to parse polygon cache header");
            }
            if (header.count == 0u) {
                return;
            }

            if (destination.m_streaming_count == 0u) {
                destination.m_stream_writer.write(
                    reinterpret_cast<const char*>(ptr),
                    static_cast<std::streamsize>(end - ptr)
                );
                if (!destination.m_stream_writer) {
                    throw std::runtime_error(
                        "join_many failed while copying polygon cache payload");
                }
                destination.m_streaming_count += header.count;
                return;
            }

            if (!destination.append_stable_batch_from_buffer(
                    ptr, end, header.count, 0u)) {
                throw std::runtime_error(
                    "join_many failed while rebasing polygon cache buffer");
            }
            return;
        }

        std::ifstream input(cache_path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("join_many failed to open polygon cache for reading");
        }

        const PolygonCacheHeader header = read_polygon_cache_header(input);
        if (!header.ok) {
            throw std::runtime_error("join_many failed to parse polygon cache header");
        }
        if (header.count == 0u) {
            return;
        }

        if (destination.m_streaming_count == 0u) {
            if (!copy_remaining_stream_bytes(input, destination.m_stream_writer) ||
                !destination.m_stream_writer.good()) {
                throw std::runtime_error(
                    "join_many failed while copying polygon cache stream");
            }
            destination.m_streaming_count += header.count;
            return;
        }

        if (!destination.append_stable_batch_from_stream(
                input, header.count, 0u)) {
            throw std::runtime_error(
                "join_many failed while rebasing polygon cache stream");
        }
    }

    std::unique_ptr<PolygonSet> PolygonSet::join(PolygonSet& other) {
        const std::vector<PolygonSet*> others{&other};
        return join_many(others);
    }

    std::unique_ptr<PolygonSet> PolygonSet::join_many(
        const std::vector<PolygonSet*>& others,
        bool consume_inputs
    ) {
        std::vector<PolygonSet*> inputs;
        inputs.reserve(others.size() + 1u);
        inputs.push_back(this);
        for (PolygonSet* other : others) {
            if (other != nullptr) {
                inputs.push_back(other);
            }
        }

        auto stored_path_count = [](const PolygonSet& polygons) -> size_t {
            if (polygons.is_offloaded || polygons.is_streaming) {
                return polygons.m_streaming_count;
            }
            return polygons.data.paths.size();
        };
        auto is_sticky_raw = [](const PolygonSet& polygons) -> bool {
            if (polygons.is_offloaded && !polygons.is_streaming) {
                return polygons.m_offload_merge_sticky_raw;
            }
            return polygons.data.merge_sticky_raw;
        };

        std::vector<PolygonSet*> nonempty;
        nonempty.reserve(inputs.size());
        for (PolygonSet* input : inputs) {
            input->resolve_pending_translation_if_needed();
            if (stored_path_count(*input) != 0u) {
                nonempty.push_back(input);
            }
        }

        // Match repeated join identity behavior: empty operands do not carry
        // raw/normalized state into the result, and the first non-empty input
        // determines the layer key. With zero or one non-empty input, joining
        // is just a duplicate rather than a derived concatenation.
        // Degenerate folds still owe the caller the consume contract: every
        // operand is released, so nothing is left half-consumed.
        auto consume_all = [&inputs, consume_inputs]() {
            if (!consume_inputs) {
                return;
            }
            for (PolygonSet* input : inputs) {
                input->forget();
            }
        };

        if (nonempty.empty()) {
            auto result = dup();
            consume_all();
            return result;
        }
        if (nonempty.size() == 1u) {
            auto result = nonempty.front()->dup();
            consume_all();
            return result;
        }

        constexpr size_t kMaxTopologyPaths =
            static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 1u;
        size_t total_paths = 0u;
        bool any_offloaded = false;
        bool joined_sticky_raw = false;
        for (PolygonSet* input : nonempty) {
            const size_t count = stored_path_count(*input);
            if (count > kMaxTopologyPaths - total_paths) {
                throw std::runtime_error(
                    "join_many result exceeds polygon topology index range");
            }
            total_paths += count;
            any_offloaded = any_offloaded ||
                (input->is_offloaded && !input->is_streaming);
            joined_sticky_raw = joined_sticky_raw || is_sticky_raw(*input);
        }

        const uint32_t result_layer_key = nonempty.front()->data.layer_key;
        // Consume an operand after its last occurrence without searching the
        // remaining operand list for every part of a row-wise operation.
        std::unordered_map<PolygonSet*, size_t> remaining;
        if (consume_inputs) {
            remaining.reserve(nonempty.size());
            for (auto* input : nonempty) ++remaining[input];
        }
        if (!any_offloaded) {
            davinci::geometry::LayerPolygons result_layer;
            result_layer.layer_key = result_layer_key;
            result_layer.paths.reserve(total_paths);
            result_layer.parent_idx.reserve(total_paths);
            result_layer.owner_idx.reserve(total_paths);

            for (size_t i = 0; i < nonempty.size(); ++i) {
                PolygonSet* input = nonempty[i];
                input->ensure_loaded();
                // A consumed operand listed only here has its paths MOVED in
                // and is released at once, so the geometry is never held
                // twice; one listed again later is copied, and released only
                // after its last copy.
                const bool used_again = consume_inputs && --remaining[input] != 0;
                if (consume_inputs && !used_again) {
                    append_layer_moved_with_shift(result_layer, input->data);
                    input->forget();
                } else {
                    append_layer_copy_with_shift(result_layer, input->data);
                }
            }
            davinci::geometry::probe_layer_memory("join_many.result", result_layer);

            result_layer.merge_normalized = false;
            result_layer.merge_sticky_raw = joined_sticky_raw;
            auto result = std::make_unique<PolygonSet>(std::move(result_layer));
            result->set_derived_layer(true);
            result->m_offload_merge_normalized = false;
            result->m_offload_merge_sticky_raw = joined_sticky_raw;
            return result;
        }

        auto result = std::make_unique<PolygonSet>(result_layer_key);
        result->set_derived_layer(true);
        result->begin_streaming();
        for (size_t i = 0; i < nonempty.size(); ++i) {
            PolygonSet* input = nonempty[i];
            input->append_join_operand_to(*result);
            if (consume_inputs) {
                const bool used_again = --remaining[input] != 0;
                if (!used_again) {
                    input->forget();
                }
            }
        }
        result->end_streaming();

        result->data.merge_normalized = false;
        result->data.merge_sticky_raw = joined_sticky_raw;
        result->m_offload_merge_normalized = false;
        result->m_offload_merge_sticky_raw = joined_sticky_raw;
        return result;
    }

    std::unique_ptr<PolygonSet> PolygonSet::distance_bbox_candidates(
        EdgeSet& partner_edges,
        int64_t distance_dbu
    ) {
        resolve_pending_translation_if_needed();

        // A partially written stream is not a stable polygon set. This state
        // is internal today, but treating it as "cannot reduce" prevents a
        // future caller from silently pruning it to an empty result.
        if (is_streaming) {
            return nullptr;
        }

        const bool source_offloaded = is_offloaded;
        const size_t input_count = source_offloaded
            ? m_streaming_count
            : data.paths.size();
        const bool debug_timing =
            debug_flag_enabled_local("DAVINCI_SEPARATION_DEBUG") ||
            debug_flag_enabled_local("DAVINCI_DEBUG");
        double index_seconds = 0.0;
        double mark_seconds = 0.0;
        double remap_seconds = 0.0;
        double copy_seconds = 0.0;

        auto log_timing = [&](const char* result) {
            if (!debug_timing) return;
            std::cout
                << "[SEPARATION-DEBUG][bbox_prefilter.native] storage="
                << (source_offloaded ? "offloaded" : "memory")
                << " index=" << index_seconds
                << " mark=" << mark_seconds
                << " remap=" << remap_seconds
                << " copy=" << copy_seconds
                << " result=" << result
                << std::endl;
        };

        auto empty_result = [&]() {
            auto result = std::make_unique<PolygonSet>(data.layer_key);
            result->set_derived_layer(true);
            return result;
        };

        if (input_count == 0u || partner_edges.size() == 0u) {
            log_timing("empty");
            return empty_result();
        }
        const bool source_merge_normalized = is_merge_normalized();

        // Properties and explicit raw mode expose input owner identity. The
        // distance prefilter is intentionally limited to ordinary merged
        // semantics, where reducing the union input is unobservable.
        if (has_output_properties() || is_merge_sticky_raw()) {
            log_timing("unsupported");
            return nullptr;
        }
        // Every public in-memory construction path establishes topology, but
        // pruning rings independently would be unsound if that invariant were
        // ever violated by a future internal caller.
        if (!source_offloaded && !data.has_valid_topology()) {
            log_timing("invalid-topology");
            return nullptr;
        }

        const auto index_started = SteadyClock::now();
        EdgeSpatialIndex partner_index;
        partner_index.build(partner_edges);
        index_seconds = seconds_since(index_started);
        if (partner_index.grid.empty()) {
            log_timing("empty");
            return empty_result();
        }

        const int64_t expansion = std::max<int64_t>(0, distance_dbu);
        // One byte per input path is bounded even for very large streamed
        // joins. Selection is per owner, so a polygon body and every one of
        // its holes survive or disappear together. This preserves grouping,
        // intra-body shielding, and union-boundary context for the eventual
        // merged distance check.
        std::vector<uint8_t> selected_owner(input_count, uint8_t{0});

        auto owner_for = [&](size_t path_index, int32_t owner_idx) -> size_t {
            const int32_t owner =
                davinci::geometry::topology::normalize_owner_index(
                    owner_idx, input_count, path_index);
            return owner >= 0 ? static_cast<size_t>(owner) : path_index;
        };

        auto bbox_can_reach_partner = [&](const Clipper2Lib::Point64* points,
                                          size_t point_count) -> bool {
            if (!points || point_count < 2u) return false;
            int64_t min_x = points[0].x;
            int64_t min_y = points[0].y;
            int64_t max_x = points[0].x;
            int64_t max_y = points[0].y;
            for (size_t i = 1; i < point_count; ++i) {
                min_x = std::min(min_x, points[i].x);
                min_y = std::min(min_y, points[i].y);
                max_x = std::max(max_x, points[i].x);
                max_y = std::max(max_y, points[i].y);
            }

            const BBox64 query{
                expand_bbox_low(min_x, expansion),
                expand_bbox_low(min_y, expansion),
                expand_bbox_high(max_x, expansion),
                expand_bbox_high(max_y, expansion),
                true,
            };
            bool found = false;
            partner_index.grid_walk(query, [&](size_t cell) {
                if (found) return;
                const uint32_t begin = partner_index.grid.offsets[cell];
                const uint32_t end = partner_index.grid.offsets[cell + 1u];
                for (uint32_t i = begin; i < end; ++i) {
                    const int32_t candidate = partner_index.grid.entries[i];
                    if (candidate < 0) continue;
                    const size_t segment_index = static_cast<size_t>(candidate);
                    if (segment_index >= partner_index.segments.size()) continue;
                    if (segment_bbox_overlaps(
                            partner_index.segments[segment_index], query)) {
                        found = true;
                        break;
                    }
                }
            });
            return found;
        };

        auto mark_candidate = [&](size_t path_index,
                                  const Clipper2Lib::Point64* points,
                                  size_t point_count,
                                  int32_t owner_idx) {
            const size_t owner = owner_for(path_index, owner_idx);
            if (owner < selected_owner.size() &&
                bbox_can_reach_partner(points, point_count)) {
                selected_owner[owner] = uint8_t{1};
            }
        };

        const auto mark_started = SteadyClock::now();
        if (source_offloaded) {
            std::ifstream scan(cache_path, std::ios::binary);
            if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                    scan,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64* points,
                        size_t point_count,
                        int32_t,
                        int32_t owner_idx) {
                        mark_candidate(
                            path_index, points, point_count, owner_idx);
                    })) {
                throw std::runtime_error(
                    "distance bbox prefilter failed to scan polygon cache");
            }
        } else {
            ensure_loaded();
            const bool topology_valid = data.has_valid_topology() &&
                                        data.owner_idx.size() == data.paths.size();
            for (size_t i = 0; i < data.paths.size(); ++i) {
                const int32_t owner = topology_valid
                    ? data.owner_idx[i]
                    : static_cast<int32_t>(i);
                mark_candidate(
                    i, data.paths[i].data(), data.paths[i].size(), owner);
            }
        }
        mark_seconds = seconds_since(mark_started);

        std::vector<uint8_t> keep;
        std::vector<int32_t> old_to_new;
        if (source_offloaded) {
            old_to_new.assign(input_count, int32_t{-1});
        } else {
            keep.assign(input_count, uint8_t{0});
        }
        size_t output_count = 0u;

        auto assign_candidate_index = [&](size_t path_index,
                                          int32_t owner_idx) {
            const size_t owner = owner_for(path_index, owner_idx);
            if (owner >= selected_owner.size() || !selected_owner[owner]) {
                return;
            }
            if (source_offloaded) {
                if (output_count >
                    static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                    throw std::runtime_error(
                        "distance bbox prefilter output exceeds topology range");
                }
                old_to_new[path_index] = static_cast<int32_t>(output_count);
            } else {
                keep[path_index] = uint8_t{1};
            }
            ++output_count;
        };

        const auto remap_started = SteadyClock::now();
        if (source_offloaded) {
            std::ifstream scan(cache_path, std::ios::binary);
            if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                    scan,
                    [&](size_t path_index,
                        const Clipper2Lib::Point64*,
                        size_t,
                        int32_t,
                        int32_t owner_idx) {
                        assign_candidate_index(path_index, owner_idx);
                    })) {
                throw std::runtime_error(
                    "distance bbox prefilter failed to index candidates");
            }
        } else {
            const bool topology_valid = data.has_valid_topology() &&
                                        data.owner_idx.size() == data.paths.size();
            for (size_t i = 0; i < data.paths.size(); ++i) {
                assign_candidate_index(
                    i,
                    topology_valid
                        ? data.owner_idx[i]
                        : static_cast<int32_t>(i));
            }
        }
        remap_seconds = seconds_since(remap_started);

        if (output_count == 0u) {
            log_timing("empty");
            return empty_result();
        }
        if (output_count == input_count) {
            log_timing("unchanged");
            return nullptr;
        }
        if (!source_offloaded) {
            auto result = select_by_mask(keep);
            // A subset of disjoint merged owner groups remains merged. Keep
            // this flag so downstream edge extraction does not merge again.
            result->data.merge_normalized = source_merge_normalized;
            result->data.merge_sticky_raw = false;
            result->m_offload_merge_normalized = source_merge_normalized;
            result->m_offload_merge_sticky_raw = false;
            log_timing("reduced");
            return result;
        }

        // The mark and remap scans cannot be fused because a later ring may
        // select an earlier owner. The remap and copy scans also stay separate:
        // cache topology does not promise that parent/owner references point
        // backward, so every selected output index must exist before copying.
        const auto copy_started = SteadyClock::now();
        auto result = empty_result();
        result->data.merge_normalized = source_merge_normalized;
        result->data.merge_sticky_raw = false;
        result->begin_streaming();
        std::ifstream scan(cache_path, std::ios::binary);
        if (!scan || !davinci::io::visit_polygon_cache_records_stream(
                scan,
                [&](size_t path_index,
                    const Clipper2Lib::Point64* points,
                    size_t point_count,
                    int32_t parent_idx,
                    int32_t owner_idx) {
                    const int32_t output_index = old_to_new[path_index];
                    if (output_index < 0) return;

                    int32_t output_parent = -1;
                    if (parent_idx >= 0) {
                        if (static_cast<size_t>(parent_idx) >= old_to_new.size() ||
                            old_to_new[static_cast<size_t>(parent_idx)] < 0) {
                            throw std::runtime_error(
                                "distance bbox prefilter selected a ring without its parent");
                        }
                        output_parent = old_to_new[static_cast<size_t>(parent_idx)];
                    }
                    const size_t owner = owner_for(path_index, owner_idx);
                    int32_t output_owner = output_index;
                    if (owner < old_to_new.size() && old_to_new[owner] >= 0) {
                        output_owner = old_to_new[owner];
                    }

                    if (!write_polygon_cache_record(
                            result->m_stream_writer,
                            points,
                            point_count,
                            static_cast<size_t>(output_index),
                            output_parent,
                            output_owner)) {
                        throw std::runtime_error(
                            "distance bbox prefilter failed to write candidate");
                    }
                    ++result->m_streaming_count;
                })) {
            throw std::runtime_error(
                "distance bbox prefilter failed to copy candidates");
        }
        result->end_streaming();
        copy_seconds = seconds_since(copy_started);
        result->data.merge_normalized = source_merge_normalized;
        result->data.merge_sticky_raw = false;
        result->m_offload_merge_normalized = source_merge_normalized;
        result->m_offload_merge_sticky_raw = false;
        log_timing("reduced");
        return result;
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_or(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        
        if (other.get_data().paths.empty()) {
            return this->dup();
        }
        if (this->data.paths.empty()) {
            return other.dup();
        }

        //  boolean OR takes a bounding-box shortcut: when the two
        // operands' bboxes do not overlap, the result is the plain
        // concatenation of both sides — still raw, intra-operand overlaps
        // preserved. The merging boolean runs only when the boxes overlap.
        // Match it so or-chains of marker layers keep  granularity.
        {
            const auto b1 = Clipper2Lib::GetBounds(this->data.paths);
            const auto b2 = Clipper2Lib::GetBounds(other.get_data().paths);
            const bool bbox_overlap =
                b1.left <= b2.right && b2.left <= b1.right &&
                b1.top <= b2.bottom && b2.top <= b1.bottom;
            if (!bbox_overlap) {
                davinci::geometry::LayerPolygons res_layer;
                res_layer.layer_key = this->data.layer_key;
                const size_t total_paths =
                    this->data.paths.size() + other.data.paths.size();
                res_layer.paths.reserve(total_paths);
                res_layer.parent_idx.reserve(total_paths);
                res_layer.owner_idx.reserve(total_paths);
                append_layer_copy_with_shift(res_layer, this->data);
                append_layer_copy_with_shift(res_layer, other.data);
                res_layer.merge_normalized = false;
                res_layer.merge_sticky_raw = false;
                auto out = std::make_unique<PolygonSet>(std::move(res_layer));
                out->set_derived_layer(true);
                return out;
            }
        }

        auto result_paths = davinci::geometry::BooleanEngine::compute_union(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);
        
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_and(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        other.ensure_loaded();
        if (other.get_data().paths.empty()) {
            davinci::geometry::LayerPolygons res_layer;
            res_layer.layer_key = this->data.layer_key;
            attach_boolean_topology(res_layer);
            return std::make_unique<PolygonSet>(std::move(res_layer));
        }

        this->ensure_loaded();
        if (this->data.paths.empty()) {
            return this->dup();
        }

        auto result_paths = davinci::geometry::BooleanEngine::compute_intersection(
            this->data.paths, 
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);

        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_and_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return boolean_and(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        other.ensure_loaded();
        if (other.get_data().paths.empty()) {
            davinci::geometry::LayerPolygons res_layer;
            res_layer.layer_key = this->data.layer_key;
            attach_boolean_topology(res_layer);
            return std::make_unique<PolygonSet>(std::move(res_layer));
        }

        this->ensure_loaded();
        if (this->data.paths.empty()) {
            return this->dup();
        }
        ensure_property_boolean_topology(this->data, "PolygonSet::boolean_and_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::boolean_and_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );
            if (clip_paths.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_intersection(
                subject_group.paths,
                clip_paths
            );
            append_property_boolean_result(
                res_layer,
                std::move(result_paths),
                this->data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!res_layer.topology_valid) {
            attach_boolean_topology(res_layer);
        }
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_not(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        // Clip first; the subject only once the clip is known non-empty. An
        // offloaded subject with an empty clip is then answered below without
        // materialising -- clone_storage() copies the cache file and leaves
        // both sides spilled.
        other.ensure_loaded();

        // Nothing to subtract: A - {} is the merged subject. Normalizing in
        // place answers that without the difference engine and caches the
        // union on the source layer, so the next consumer does not repeat it.
        //
        // This stays confined to the degenerate case on purpose. Normalizing
        // ahead of an ordinary clip would prepend a full union to a
        // difference that already unions the subject through NonZero fill --
        // measured 4x slower on a 50k-path subject with a 100-path clip --
        // and it would mutate a source layer the caller still holds.
        // ensure_merge_normalized() is a no-op for raw and property-bearing
        // layers, which fall through to the general path below.
        if (other.get_data().paths.empty()) {
            // Already spilled and normalized: the answer is a copy of the
            // cache. m_offload_merge_normalized is the spilled layer's record
            // of the flag, so this reads it without loading.
            if (is_offloaded && !is_streaming && m_offload_merge_normalized) {
                return dup();
            }
            this->ensure_loaded();
            this->ensure_merge_normalized();
            if (this->data.merge_normalized) {
                // A subject this large would cost a full second copy to return
                // geometry identical to its own. Spill the answer instead:
                // ensure_loaded() is the single materialisation chokepoint, so
                // a consumer needing points still gets them, while one needing
                // only bounds and winding (a collapsing erosion) reads the
                // packed cache. Size-gated: spilling a small result would trade
                // a cheap copy for disk.
                constexpr size_t kSpillEmptyClipResultPaths = 4u << 20;
                if (!data.has_output_properties() &&
                    data.paths.size() >= kSpillEmptyClipResultPaths) {
                    auto out = std::make_unique<PolygonSet>(data.layer_key);
                    out->set_derived_layer(m_is_derived_layer);
                    out->begin_streaming(data.merge_normalized);
                    out->append_paths(
                        data.paths,
                        &data.parent_idx,
                        &data.owner_idx,
                        &data.source_paths,
                        &data.source_path_idx
                    );
                    out->end_streaming();
                    return out;
                }
                return dup();
            }
        }

        this->ensure_loaded();

        davinci::geometry::LayerPolygons sparse_result;
        if (try_sparse_normalized_difference(
                this->data,
                other.get_data().paths,
                sparse_result)) {
            return std::make_unique<PolygonSet>(std::move(sparse_result));
        }

        bool output_has_self_topology = false;
        auto result_paths = davinci::geometry::BooleanEngine::compute_difference(
            this->data.paths,
            other.get_data().paths,
            &output_has_self_topology
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        if (output_has_self_topology) {
            davinci::geometry::topology::assign_self_topology(res_layer);
            res_layer.merge_normalized = true;
        } else {
            attach_boolean_topology(res_layer);
        }

        return std::make_unique<PolygonSet>(std::move(res_layer)); 
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_not_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return boolean_not(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        ensure_property_boolean_topology(this->data, "PolygonSet::boolean_not_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::boolean_not_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;

        for (const auto& subject_group : subject_groups) {
            auto clip_paths = collect_matching_group_paths(
                subject_group,
                clip_groups,
                property_constraint
            );

            auto engine_subject = split_subject_paths_for_property_difference(
                subject_group,
                clip_paths,
                property_constraint,
                this->data,
                res_layer
            );
            if (engine_subject.empty()) {
                continue;
            }

            auto result_paths = davinci::geometry::BooleanEngine::compute_difference(
                engine_subject,
                clip_paths
            );
            append_property_boolean_result(
                res_layer,
                std::move(result_paths),
                this->data,
                subject_group.property_set_idx,
                property_constraint
            );
        }

        if (!res_layer.topology_valid) {
            attach_boolean_topology(res_layer);
        }
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::boolean_xor(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_paths = davinci::geometry::BooleanEngine::compute_xor(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons res_layer;
        res_layer.layer_key = this->data.layer_key;
        res_layer.paths = std::move(result_paths);
        attach_boolean_topology(res_layer);

        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::andnot(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_paths = davinci::geometry::BooleanEngine::compute_andnot(
            this->data.paths,
            other.get_data().paths
        );

        davinci::geometry::LayerPolygons and_layer;
        and_layer.layer_key = this->data.layer_key;
        and_layer.paths = std::move(result_paths.first);
        attach_boolean_topology(and_layer);

        davinci::geometry::LayerPolygons not_layer;
        not_layer.layer_key = this->data.layer_key;
        not_layer.paths = std::move(result_paths.second);
        attach_boolean_topology(not_layer);

        return {
            std::make_unique<PolygonSet>(std::move(and_layer)),
            std::make_unique<PolygonSet>(std::move(not_layer))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>>
    PolygonSet::andnot_with_properties(
        PolygonSet& other,
        davinci::geometry::PropertyConstraint property_constraint) {
        if (davinci::geometry::pc_skip(property_constraint)) {
            return andnot(other);
        }

        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        ensure_property_boolean_topology(this->data, "PolygonSet::andnot_with_properties");
        ensure_property_boolean_topology(other.data, "PolygonSet::andnot_with_properties");

        const auto subject_groups = build_property_boolean_groups(this->data);
        const auto clip_groups = build_property_boolean_groups(other.data);
        auto result_layers = compute_property_andnot_layers(
            this->data,
            subject_groups,
            clip_groups,
            property_constraint
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::unique_ptr<PolygonSet> PolygonSet::in_(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_members_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_in(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_nonmembers_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::in_and_out(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_members_and_nonmembers_by_polygon_relation(
            this->membership_cache(),
            other.membership_cache()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_in_and_out_by_polygon_relation(
            this->data,
            other.get_data()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_outside_and_not_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_overlapping_and_not_overlapping_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();

        auto result_layers = davinci::filtering::select_interacting_and_not_interacting_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );
        result_layers.first.merge_normalized = this->data.merge_normalized;
        result_layers.second.merge_normalized = this->data.merge_normalized;
        result_layers.first.merge_sticky_raw = this->data.merge_sticky_raw;
        result_layers.second.merge_sticky_raw = this->data.merge_sticky_raw;

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        this->ensure_loaded();
        this->ensure_merge_normalized();
        other.finalize_writes();

        EdgeSet* relation_edges = &other;
        std::unique_ptr<EdgeSet> merged_edges;
        if (relation_count_needs_merged_edges(min_count, max_count)) {
            merged_edges = other.boolean_or(other);
            relation_edges = merged_edges.get();
        }

        auto result_layers = davinci::filtering::split_interacting_polygons_by_edge_relation(
            *relation_edges,
            this->data,
            min_count,
            max_count
        );
        result_layers.first.merge_normalized = this->data.merge_normalized;
        result_layers.second.merge_normalized = this->data.merge_normalized;
        result_layers.first.merge_sticky_raw = this->data.merge_sticky_raw;
        result_layers.second.merge_sticky_raw = this->data.merge_sticky_raw;

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::pair<std::unique_ptr<PolygonSet>, std::unique_ptr<PolygonSet>> PolygonSet::split_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("split_covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto result_layers = davinci::filtering::select_covering_and_not_covering_by_polygon_relation(
            this->data,
            other.get_data(),
            min_count,
            max_count
        );

        return {
            std::make_unique<PolygonSet>(std::move(result_layers.first)),
            std::make_unique<PolygonSet>(std::move(result_layers.second))
        };
    }

    std::unique_ptr<PolygonSet> PolygonSet::outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_outside(PolygonSet& other) {
        auto selected = outside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_outside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_not_outside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_outside(PolygonSet& other) {
        auto selected = not_outside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_inside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        auto res_layer = davinci::filtering::select_inside_by_polygon_relation(
            other.get_data(),
            this->data
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("pull_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        const auto& relation = other.relation_cache_for(*this);
        auto res_layer = davinci::filtering::select_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::pull_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("pull_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        const auto& relation = other.relation_cache_for(*this);
        auto res_layer = davinci::filtering::select_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_inside(PolygonSet& other) {
        auto selected = inside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_inside(PolygonSet& other) {
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        
        if (other.get_data().paths.empty()) {
            return this->dup();
        }

        this->ensure_merge_normalized();
        auto res_layer = davinci::filtering::select_not_inside_by_polygon_relation(
            this->data,
            other.get_data()
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_inside(PolygonSet& other) {
        auto selected = not_inside(other);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = overlapping(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_overlapping", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_overlapping_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_overlapping(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_overlapping(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();

        if (davinci::filtering::streamed_interacting_applies(this->data, other.data, min_count, max_count)) {
            // A counted window against a much larger argument: streamed,
            // nothing cached (the relation would index the argument).
            // false: the receiver's index is dense or the stream passed its
            // work budget -- the prepared relation answers below.
            davinci::geometry::LayerPolygons res_layer;
            if (davinci::filtering::select_interacting_streamed(
                    this->data, other.data, true, min_count, max_count, res_layer)) {
                res_layer.merge_normalized = this->data.merge_normalized;
                res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
                return std::make_unique<PolygonSet>(std::move(res_layer));
            }
        }
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        this->ensure_loaded();
        this->ensure_merge_normalized();
        other.finalize_writes();

        EdgeSet* relation_edges = &other;
        std::unique_ptr<EdgeSet> merged_edges;
        if (relation_count_needs_merged_edges(min_count, max_count)) {
            merged_edges = other.boolean_or(other);
            relation_edges = merged_edges.get();
        }

        auto res_layer = davinci::filtering::pull_interacting_polygons_by_edge_relation(
            *relation_edges,
            this->data,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    PolygonSet& PolygonSet::select_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto selected = interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_interacting", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();
        this->ensure_merge_normalized();

        if (davinci::filtering::streamed_interacting_applies(this->data, other.data, min_count, max_count)) {
            // false: the receiver's index is dense or the stream passed its
            // work budget -- the prepared relation answers below.
            davinci::geometry::LayerPolygons res_layer;
            if (davinci::filtering::select_interacting_streamed(
                    this->data, other.data, false, min_count, max_count, res_layer)) {
                res_layer.merge_normalized = this->data.merge_normalized;
                res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
                return std::make_unique<PolygonSet>(std::move(res_layer));
            }
        }
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_interacting_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto result = split_interacting(other, min_count, max_count);
        return std::move(result.second);
    }

    PolygonSet& PolygonSet::select_not_interacting(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    PolygonSet& PolygonSet::select_not_interacting(EdgeSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_interacting(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_covering_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = covering(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> PolygonSet::not_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        validate_relation_count_bounds_local("not_covering", min_count, max_count);
        this->resolve_pending_translation_if_needed();
        other.resolve_pending_translation_if_needed();
        this->ensure_loaded();
        other.ensure_loaded();

        this->ensure_merge_normalized();
        const auto& relation = relation_cache_for(other);
        auto res_layer = davinci::filtering::select_not_covering_by_polygon_relation(
            relation,
            min_count,
            max_count
        );
        res_layer.merge_normalized = this->data.merge_normalized;
        res_layer.merge_sticky_raw = this->data.merge_sticky_raw;
        return std::make_unique<PolygonSet>(std::move(res_layer));
    }

    PolygonSet& PolygonSet::select_not_covering(PolygonSet& other, int64_t min_count, int64_t max_count) {
        auto selected = not_covering(other, min_count, max_count);
        swap_storage(*selected);
        return *this;
    }

    std::unique_ptr<PolygonSet> make_bbox_polygon_set(uint32_t layer_key,
                                                      int64_t min_x,
                                                      int64_t min_y,
                                                      int64_t max_x,
                                                      int64_t max_y) {
        if (min_x > max_x || min_y > max_y) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        Clipper2Lib::Path64 path;
        path.reserve(4);
        path.push_back(Clipper2Lib::Point64(min_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, min_y));
        path.push_back(Clipper2Lib::Point64(max_x, max_y));
        path.push_back(Clipper2Lib::Point64(min_x, max_y));
        layer.paths.push_back(std::move(path));

        assign_self_topology(layer);

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> make_polygon_set(uint32_t layer_key,
                                                 const int64_t* xy_coords,
                                                 size_t point_count) {
        if (xy_coords == nullptr || point_count < 3) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        Clipper2Lib::Path64 path;
        path.reserve(point_count);
        for (size_t i = 0; i < point_count; ++i) {
            const size_t idx = i * 2u;
            path.push_back(Clipper2Lib::Point64(xy_coords[idx], xy_coords[idx + 1u]));
        }

        if (path.size() >= 2u && path.front() == path.back()) {
            path.pop_back();
        }
        if (path.size() < 3u) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        if (Clipper2Lib::Area(path) < 0.0) {
            std::reverse(path.begin(), path.end());
        }
        if (Clipper2Lib::Area(path) == 0.0) {
            return std::make_unique<PolygonSet>(layer_key);
        }

        layer.paths.push_back(std::move(path));
        assign_self_topology(layer);

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

    std::unique_ptr<PolygonSet> make_edge_pair_polygons_set(uint32_t layer_key,
                                                            const int32_t* source_a,
                                                            size_t source_a_count,
                                                            const int32_t* source_b,
                                                            size_t source_b_count,
                                                            const int32_t* indices,
                                                            size_t pair_count,
                                                            int64_t enlargement_dbu) {
        auto make_empty = [layer_key]() {
            auto out = std::make_unique<PolygonSet>(layer_key);
            out->set_derived_layer(true);
            return out;
        };

        if (source_a == nullptr || source_b == nullptr || indices == nullptr ||
            source_a_count == 0u || source_b_count == 0u || pair_count == 0u) {
            return make_empty();
        }

        davinci::geometry::LayerPolygons layer;
        layer.layer_key = layer_key;

        const bool use_parallel = pair_count >= 16384u;
        size_t chunk_count = 1u;
#ifdef _OPENMP
        if (use_parallel) {
            const int max_threads = std::max(1, omp_get_max_threads());
            chunk_count = std::min(pair_count, static_cast<size_t>(max_threads));
        }
#endif

        std::vector<Clipper2Lib::Paths64> chunk_paths(chunk_count);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(use_parallel)
#endif
        for (int64_t chunk_idx = 0; chunk_idx < static_cast<int64_t>(chunk_count); ++chunk_idx) {
            const size_t chunk = static_cast<size_t>(chunk_idx);
            const size_t begin = (pair_count * chunk) / chunk_count;
            const size_t end = (pair_count * (chunk + 1u)) / chunk_count;
            auto& local_paths = chunk_paths[chunk];
            local_paths.reserve(end - begin);

            for (size_t i = begin; i < end; ++i) {
                Clipper2Lib::Path64 marker;
                if (davinci::geometry::build_edge_pair_marker_polygon(
                        source_a,
                        source_a_count,
                        source_b,
                        source_b_count,
                        indices + i * 2u,
                        enlargement_dbu,
                        marker)) {
                    local_paths.push_back(std::move(marker));
                }
            }
        }

        size_t total_paths = 0u;
        for (const auto& paths : chunk_paths) {
            total_paths += paths.size();
        }
        if (total_paths == 0u) {
            return make_empty();
        }

        layer.paths.reserve(total_paths);
        layer.parent_idx.reserve(total_paths);
        layer.owner_idx.reserve(total_paths);
        for (auto& paths : chunk_paths) {
            for (auto& path : paths) {
                layer.paths.push_back(std::move(path));
                layer.parent_idx.push_back(-1);
                layer.owner_idx.push_back(static_cast<int32_t>(layer.owner_idx.size()));
            }
        }
        layer.topology_valid = true;

        auto out = std::make_unique<PolygonSet>(std::move(layer));
        out->set_derived_layer(true);
        return out;
    }

}
