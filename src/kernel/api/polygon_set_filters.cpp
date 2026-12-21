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

#include "api/polygon_set_detail.hpp"

namespace polygon_set_detail {

namespace {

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

}  // namespace

}  // namespace polygon_set_detail

namespace davinci::api {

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

}  // namespace davinci::api
