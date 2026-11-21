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

#include "filtering/hole_filter.hpp"
#include "geometry/types.hpp"

#include <cstdint>
#include <vector>

namespace davinci::filtering {

std::vector<long double> compute_owner_perimeters(const Clipper2Lib::Paths64& paths,
                                                  const std::vector<int32_t>& owner_idx);

HoleSelectionMaps build_perimeter_selection_maps_from_owner_perimeters(
    const std::vector<int32_t>& parent_idx,
    const std::vector<int32_t>& owner_idx,
    const std::vector<long double>& owner_perimeters,
    double min_val,
    double max_val);

HoleSelectionMaps build_without_perimeter_selection_maps_from_owner_perimeters(
    const std::vector<int32_t>& parent_idx,
    const std::vector<int32_t>& owner_idx,
    const std::vector<long double>& owner_perimeters,
    double min_val,
    double max_val);

HoleSelectionMaps build_perimeter_selection_maps(const Clipper2Lib::Paths64& paths,
                                                 const std::vector<int32_t>& parent_idx,
                                                 const std::vector<int32_t>& owner_idx,
                                                 double min_val,
                                                 double max_val);

HoleSelectionMaps build_without_perimeter_selection_maps(const Clipper2Lib::Paths64& paths,
                                                         const std::vector<int32_t>& parent_idx,
                                                         const std::vector<int32_t>& owner_idx,
                                                         double min_val,
                                                         double max_val);

geometry::LayerPolygons select_perimeter(const geometry::LayerPolygons& input,
                                         double min_val,
                                         double max_val);

geometry::LayerPolygons select_without_perimeter(const geometry::LayerPolygons& input,
                                                 double min_val,
                                                 double max_val);

} // namespace davinci::filtering
