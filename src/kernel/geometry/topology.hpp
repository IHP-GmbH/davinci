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
#include <string_view>
#include <vector>

namespace davinci::geometry::topology {

inline int32_t normalize_owner_index(int32_t owner_idx, size_t path_count, size_t fallback_idx) {
    if (owner_idx < 0 || static_cast<size_t>(owner_idx) >= path_count) {
        return static_cast<int32_t>(fallback_idx);
    }
    return owner_idx;
}

bool validate_indices(const std::vector<int32_t>& parent_idx,
                      const std::vector<int32_t>& owner_idx,
                      size_t path_count);

void assign_self_topology(LayerPolygons& layer);

bool has_negative_ring(const Clipper2Lib::Paths64& paths);

bool build_sidecar_from_paths(const Clipper2Lib::Paths64& paths,
                              std::vector<int32_t>& parent_idx,
                              std::vector<int32_t>& owner_idx);

void attach_or_throw(LayerPolygons& layer, std::string_view context);

void enforce_or_throw(LayerPolygons& layer, std::string_view context);

std::vector<uint8_t> compute_depth_parity(const std::vector<int32_t>& parent_idx);

} // namespace davinci::geometry::topology
