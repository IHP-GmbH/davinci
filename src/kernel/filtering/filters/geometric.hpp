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
#include "filtering/filter_interface.hpp"
#include "filtering/perimeter_filter.hpp"
#include "geometry/property_sidecar.hpp"
#include "geometry/reference_perimeter.hpp"
#include "geometry/topology.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>
#include <clipper2/clipper.h>

namespace davinci::filtering::filters {

    namespace detail {
        struct OwnerBounds {
            int64_t left = 0;
            int64_t top = 0;
            int64_t right = 0;
            int64_t bottom = 0;
            bool valid = false;
        };

        inline bool is_rectilinear_path(const Clipper2Lib::Path64& path) {
            if (path.size() < 3) {
                return false;
            }

            bool saw_non_zero_edge = false;
            const size_t n = path.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = path[i];
                const auto& b = path[(i + 1) % n];
                const int64_t dx = b.x - a.x;
                const int64_t dy = b.y - a.y;
                if (dx == 0 && dy == 0) {
                    continue;
                }
                saw_non_zero_edge = true;
                if (dx != 0 && dy != 0) {
                    return false;
                }
            }

            return saw_non_zero_edge;
        }

        inline __int128 abs_area_twice(const Clipper2Lib::Path64& path) {
            __int128 area_twice = 0;
            const size_t n = path.size();
            for (size_t i = 0; i < n; ++i) {
                const auto& a = path[i];
                const auto& b = path[(i + 1) % n];
                area_twice +=
                    static_cast<__int128>(a.x) * static_cast<__int128>(b.y) -
                    static_cast<__int128>(b.x) * static_cast<__int128>(a.y);
            }
            return area_twice < 0 ? -area_twice : area_twice;
        }

        inline bool is_rectangle_path(const Clipper2Lib::Path64& path) {
            if (!is_rectilinear_path(path)) {
                return false;
            }

            const auto bounds = Clipper2Lib::GetBounds(path);
            const int64_t width = bounds.right - bounds.left;
            const int64_t height = bounds.bottom - bounds.top;
            if (width <= 0 || height <= 0) {
                return false;
            }

            const __int128 bbox_area_twice =
                static_cast<__int128>(width) * static_cast<__int128>(height) * 2;
            return abs_area_twice(path) == bbox_area_twice;
        }

        inline bool is_square_path(const Clipper2Lib::Path64& path) {
            if (!is_rectangle_path(path)) {
                return false;
            }

            const auto bounds = Clipper2Lib::GetBounds(path);
            const int64_t width = bounds.right - bounds.left;
            const int64_t height = bounds.bottom - bounds.top;
            return width == height;
        }

        inline geometry::LayerPolygons select_owner_groups(
            const geometry::LayerPolygons& input,
            const std::vector<uint8_t>& owner_selected
        ) {
            geometry::LayerPolygons result;
            result.layer_key = input.layer_key;
            // Selecting complete owner groups cannot introduce overlap between
            // components. Preserve the input's merge state so downstream
            // booleans can retain their normalized-input fast paths.
            result.merge_normalized = input.merge_normalized;
            result.merge_sticky_raw = input.merge_sticky_raw;
            if (input.paths.empty()) {
                return result;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "select_owner_groups requires valid topology for non-empty input"
                );
            }

            const size_t n = input.paths.size();
            std::vector<uint8_t> selected_mask(n, 0);
            std::vector<int32_t> old_to_new(n, -1);

            size_t selected_count = 0;
            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                if (owner_selected[static_cast<size_t>(owner)] == 0) {
                    continue;
                }
                selected_mask[i] = 1;
                old_to_new[i] = static_cast<int32_t>(selected_count++);
            }

            if (selected_count == 0) {
                return result;
            }

            result.paths.reserve(selected_count);
            result.parent_idx.assign(selected_count, -1);
            result.owner_idx.assign(selected_count, -1);

            for (size_t old_idx = 0; old_idx < n; ++old_idx) {
                if (selected_mask[old_idx] == 0) continue;
                result.paths.push_back(input.paths[old_idx]);
            }

            for (size_t old_idx = 0; old_idx < n; ++old_idx) {
                const int32_t new_idx = old_to_new[old_idx];
                if (new_idx < 0) continue;

                int32_t parent = -1;
                const int32_t in_parent = input.parent_idx[old_idx];
                if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                    const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                    if (remapped_parent >= 0) {
                        parent = remapped_parent;
                    }
                }

                const int32_t owner_old =
                    geometry::topology::normalize_owner_index(input.owner_idx[old_idx], n, old_idx);
                int32_t owner = new_idx;
                const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
                if (remapped_owner >= 0) {
                    owner = remapped_owner;
                }

                result.parent_idx[static_cast<size_t>(new_idx)] = parent;
                result.owner_idx[static_cast<size_t>(new_idx)] = owner;
            }
            result.topology_valid = true;
            geometry::properties::copy_selected_path_properties(
                result,
                input,
                old_to_new,
                "select_owner_groups"
            );

            return result;
        }

        inline std::vector<long double> compute_owner_filled_areas(
            const geometry::LayerPolygons& input
        ) {
            const size_t n = input.paths.size();
            std::vector<long double> owner_areas(n, 0.0L);
            if (n == 0) {
                return owner_areas;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "compute_owner_filled_areas requires valid topology for non-empty input"
                );
            }

            const std::vector<uint8_t> parity =
                geometry::topology::compute_depth_parity(input.parent_idx);
            if (parity.size() != n) {
                throw std::runtime_error("Invalid topology parity size for area selection");
            }

            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const long double area = std::abs(static_cast<long double>(Clipper2Lib::Area(input.paths[i])));
                owner_areas[static_cast<size_t>(owner)] += (parity[i] == 0 ? area : -area);
            }

            return owner_areas;
        }

        inline std::vector<OwnerBounds> compute_owner_bounds(
            const geometry::LayerPolygons& input
        ) {
            const size_t n = input.paths.size();
            std::vector<OwnerBounds> owner_bounds(n);
            if (n == 0) {
                return owner_bounds;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "compute_owner_bounds requires valid topology for non-empty input"
                );
            }

            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const auto bounds = Clipper2Lib::GetBounds(input.paths[i]);
                auto& owner_box = owner_bounds[static_cast<size_t>(owner)];
                if (!owner_box.valid) {
                    owner_box.left = bounds.left;
                    owner_box.top = bounds.top;
                    owner_box.right = bounds.right;
                    owner_box.bottom = bounds.bottom;
                    owner_box.valid = true;
                    continue;
                }

                owner_box.left = std::min(owner_box.left, bounds.left);
                owner_box.top = std::min(owner_box.top, bounds.top);
                owner_box.right = std::max(owner_box.right, bounds.right);
                owner_box.bottom = std::max(owner_box.bottom, bounds.bottom);
            }

            return owner_bounds;
        }
    } // namespace detail

    class ScalarGeometricFilter : public PolygonFilter {
    protected:
        virtual double calculate_metric(const Clipper2Lib::Path64& path) = 0;

    public:
        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }

            geometry::LayerPolygons result;
            result.layer_key = input.layer_key;
            result.paths.reserve(input.paths.size());

            if (input.paths.empty()) {
                return result;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "ScalarGeometricFilter::apply requires valid topology for non-empty input"
                );
            }

            const size_t n = input.paths.size();
            std::vector<int32_t> old_to_new(n, -1);

            for (size_t i = 0; i < n; ++i) {
                const double val = calculate_metric(input.paths[i]);
                if (m_condition.matches(val)) {
                    old_to_new[i] = static_cast<int32_t>(result.paths.size());
                    result.paths.push_back(input.paths[i]);
                }
            }

            if (result.paths.empty()) {
                return result;
            }

            result.parent_idx.assign(result.paths.size(), -1);
            result.owner_idx.assign(result.paths.size(), -1);

            for (size_t old_idx = 0; old_idx < n; ++old_idx) {
                const int32_t new_idx = old_to_new[old_idx];
                if (new_idx < 0) continue;

                int32_t parent = -1;
                const int32_t in_parent = input.parent_idx[old_idx];
                if (in_parent >= 0 && static_cast<size_t>(in_parent) < n) {
                    const int32_t remapped_parent = old_to_new[static_cast<size_t>(in_parent)];
                    if (remapped_parent >= 0) {
                        parent = remapped_parent;
                    }
                }

                const int32_t owner_old =
                    geometry::topology::normalize_owner_index(input.owner_idx[old_idx], n, old_idx);
                int32_t owner = new_idx;
                const int32_t remapped_owner = old_to_new[static_cast<size_t>(owner_old)];
                if (remapped_owner >= 0) {
                    owner = remapped_owner;
                }

                result.parent_idx[static_cast<size_t>(new_idx)] = parent;
                result.owner_idx[static_cast<size_t>(new_idx)] = owner;
            }
            result.topology_valid = true;
            geometry::properties::copy_selected_path_properties(
                result,
                input,
                old_to_new,
                "ScalarGeometricFilter::apply"
            );

            return result;
        }
    };

    class OwnerScalarGeometricFilter : public PolygonFilter {
    protected:
        bool m_inverse = false;

        virtual double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>& owner_areas,
            const std::vector<detail::OwnerBounds>& owner_bounds) = 0;

    public:
        void set_inverse(bool inverse) {
            m_inverse = inverse;
        }

        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }
            if (input.paths.empty()) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "OwnerScalarGeometricFilter::apply requires valid topology for non-empty input"
                );
            }

            const std::vector<long double> owner_areas =
                detail::compute_owner_filled_areas(input);
            const std::vector<detail::OwnerBounds> owner_bounds =
                detail::compute_owner_bounds(input);
            std::vector<uint8_t> owner_selected(input.paths.size(), 0);

            for (size_t i = 0; i < input.paths.size(); ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], input.paths.size(), i);
                if (owner != static_cast<int32_t>(i)) {
                    continue;
                }

                const double metric = calculate_owner_metric(i, owner_areas, owner_bounds);
                bool keep = m_condition.matches(metric);
                if (m_inverse) {
                    keep = !keep;
                }
                if (keep) {
                    owner_selected[i] = 1;
                }
            }

            return detail::select_owner_groups(input, owner_selected);
        }
    };

    // Concrete Implementations

    class AreaFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>& owner_areas,
            const std::vector<detail::OwnerBounds>&) override {
            // The reference's area is an INTEGER: twice the area halved by
            // integer division, so a polygon of 501 000.5 dbu^2 is 501 000
            // there and a window is tested against that integer.
            return static_cast<double>(std::floor(std::abs(owner_areas[owner_idx])));
        }
    };

    class PerimeterFilter : public ScalarGeometricFilter {
        double calculate_metric(const Clipper2Lib::Path64& path) override {
            return davinci::geometry::reference_perimeter_dbu(path);
        }

    public:
        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }
            return davinci::filtering::select_perimeter(
                input,
                m_condition.min_val,
                m_condition.max_val
            );
        }
    };

    class BBoxWidthFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            return static_cast<double>(bounds.right - bounds.left);
        }
    };

    class BBoxHeightFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            return static_cast<double>(bounds.bottom - bounds.top);
        }
    };

    class BBoxMaxFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            double w = static_cast<double>(bounds.right - bounds.left);
            double h = static_cast<double>(bounds.bottom - bounds.top);
            return std::max(w, h);
        }
    };

    class BBoxMinFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            double w = static_cast<double>(bounds.right - bounds.left);
            double h = static_cast<double>(bounds.bottom - bounds.top);
            return std::min(w, h);
        }
    };

    class AreaRatioFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>& owner_areas,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            const double poly_area = static_cast<double>(std::abs(owner_areas[owner_idx]));
            const double bbox_area =
                static_cast<double>(bounds.right - bounds.left) *
                static_cast<double>(bounds.bottom - bounds.top);

            if (poly_area <= 0.0) {
                return bbox_area > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
            }
            return bbox_area / poly_area;
        }
    };

    class RelativeHeightFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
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
    };

    class BBoxAspectRatioFilter : public OwnerScalarGeometricFilter {
        double calculate_owner_metric(
            size_t owner_idx,
            const std::vector<long double>&,
            const std::vector<detail::OwnerBounds>& owner_bounds) override {
            const auto& bounds = owner_bounds[owner_idx];
            const double w = static_cast<double>(bounds.right - bounds.left);
            const double h = static_cast<double>(bounds.bottom - bounds.top);

            if (h == 0.0 || w == 0.0) return 0.0;
            return std::max(w, h) / std::min(w, h);
        }
    };

    class RectilinearityFilterBase : public PolygonFilter {
    protected:
        explicit RectilinearityFilterBase(bool keep_rectilinear)
            : m_keep_rectilinear(keep_rectilinear) {}

    public:
        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }

            geometry::LayerPolygons result;
            result.layer_key = input.layer_key;
            if (input.paths.empty()) {
                return result;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "RectilinearityFilterBase::apply requires valid topology for non-empty input"
                );
            }

            const size_t n = input.paths.size();
            std::vector<uint8_t> owner_rectilinear(n, 1);

            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                if (!detail::is_rectilinear_path(input.paths[i])) {
                    owner_rectilinear[static_cast<size_t>(owner)] = 0;
                }
            }

            std::vector<uint8_t> owner_selected(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const bool is_rectilinear =
                    owner_rectilinear[static_cast<size_t>(owner)] != 0;
                if (is_rectilinear != m_keep_rectilinear) {
                    continue;
                }
                owner_selected[static_cast<size_t>(owner)] = 1;
            }

            return detail::select_owner_groups(input, owner_selected);
        }

    private:
        bool m_keep_rectilinear;
    };

    class RectilinearFilter : public RectilinearityFilterBase {
    public:
        RectilinearFilter() : RectilinearityFilterBase(true) {}
    };

    class NonRectilinearFilter : public RectilinearityFilterBase {
    public:
        NonRectilinearFilter() : RectilinearityFilterBase(false) {}
    };

    class RectangleFilterBase : public PolygonFilter {
    protected:
        explicit RectangleFilterBase(bool keep_rectangles)
            : m_keep_rectangles(keep_rectangles) {}

    public:
        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }

            geometry::LayerPolygons result;
            result.layer_key = input.layer_key;
            if (input.paths.empty()) {
                return result;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "RectangleFilterBase::apply requires valid topology for non-empty input"
                );
            }

            const size_t n = input.paths.size();
            std::vector<uint8_t> owner_is_rectangle(n, 1);
            std::vector<int32_t> owner_path_count(n, 0);

            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const size_t owner_idx = static_cast<size_t>(owner);
                ++owner_path_count[owner_idx];
                if (owner_path_count[owner_idx] > 1 ||
                    !detail::is_rectangle_path(input.paths[i])) {
                    owner_is_rectangle[owner_idx] = 0;
                }
            }

            std::vector<uint8_t> owner_selected(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const bool is_rectangle =
                    owner_is_rectangle[static_cast<size_t>(owner)] != 0;
                if (is_rectangle != m_keep_rectangles) {
                    continue;
                }
                owner_selected[static_cast<size_t>(owner)] = 1;
            }

            return detail::select_owner_groups(input, owner_selected);
        }

    private:
        bool m_keep_rectangles;
    };

    class RectangleFilter : public RectangleFilterBase {
    public:
        RectangleFilter() : RectangleFilterBase(true) {}
    };

    class NonRectangleFilter : public RectangleFilterBase {
    public:
        NonRectangleFilter() : RectangleFilterBase(false) {}
    };

    class SquareFilterBase : public PolygonFilter {
    protected:
        explicit SquareFilterBase(bool keep_squares)
            : m_keep_squares(keep_squares) {}

    public:
        geometry::LayerPolygons apply(const geometry::LayerPolygons& input) override {
            if (input.layer_key != m_target_layer) {
                geometry::LayerPolygons empty;
                empty.layer_key = input.layer_key;
                return empty;
            }

            geometry::LayerPolygons result;
            result.layer_key = input.layer_key;
            if (input.paths.empty()) {
                return result;
            }
            if (!input.has_valid_topology()) {
                throw std::runtime_error(
                    "SquareFilterBase::apply requires valid topology for non-empty input"
                );
            }

            const size_t n = input.paths.size();
            std::vector<uint8_t> owner_is_square(n, 1);
            std::vector<int32_t> owner_path_count(n, 0);

            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const size_t owner_idx = static_cast<size_t>(owner);
                ++owner_path_count[owner_idx];
                if (owner_path_count[owner_idx] > 1 ||
                    !detail::is_square_path(input.paths[i])) {
                    owner_is_square[owner_idx] = 0;
                }
            }

            std::vector<uint8_t> owner_selected(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const int32_t owner =
                    geometry::topology::normalize_owner_index(input.owner_idx[i], n, i);
                const bool is_square =
                    owner_is_square[static_cast<size_t>(owner)] != 0;
                if (is_square != m_keep_squares) {
                    continue;
                }
                owner_selected[static_cast<size_t>(owner)] = 1;
            }

            return detail::select_owner_groups(input, owner_selected);
        }

    private:
        bool m_keep_squares;
    };

    class SquareFilter : public SquareFilterBase {
    public:
        SquareFilter() : SquareFilterBase(true) {}
    };

    class NonSquareFilter : public SquareFilterBase {
    public:
        NonSquareFilter() : SquareFilterBase(false) {}
    };
}
