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

#include "geometry/types.hpp"
#include <cstdint>
#include <vector>

namespace davinci::filtering {

struct HoleSelectionMaps {
    std::vector<uint8_t> selected_mask;
    std::vector<int32_t> old_to_new;
    std::vector<int32_t> remapped_parent;
    std::vector<int32_t> remapped_owner;
    size_t selected_count = 0;
};

HoleSelectionMaps build_hole_selection_maps(const std::vector<int32_t>& parent_idx,
                                            const std::vector<int32_t>& owner_idx,
                                            int64_t min_count,
                                            int64_t max_count);
HoleSelectionMaps build_without_hole_selection_maps(const std::vector<int32_t>& parent_idx,
                                                    const std::vector<int32_t>& owner_idx,
                                                    int64_t min_count,
                                                    int64_t max_count);

HoleSelectionMaps build_holes_selection_maps(const std::vector<int32_t>& parent_idx,
                                             const std::vector<int32_t>& owner_idx);

HoleSelectionMaps build_hulls_selection_maps(const std::vector<int32_t>& parent_idx,
                                             const std::vector<int32_t>& owner_idx);

geometry::LayerPolygons select_with_holes(const geometry::LayerPolygons& input,
                                          int64_t min_count,
                                          int64_t max_count);
geometry::LayerPolygons select_without_holes(const geometry::LayerPolygons& input,
                                             int64_t min_count,
                                             int64_t max_count);

geometry::LayerPolygons select_holes(const geometry::LayerPolygons& input);

geometry::LayerPolygons select_hulls(const geometry::LayerPolygons& input);

} // namespace davinci::filtering
