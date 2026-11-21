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

#include <cstddef>
#include <memory>
#include <string>

namespace davinci::api {
class PolygonSet;
class EdgeSet;
}

namespace davinci::operations {

std::unique_ptr<api::PolygonSet> build_middle_boxes(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path
);

std::unique_ptr<api::EdgeSet> build_middle_dots(
    const geometry::LayerPolygons& data,
    bool is_offloaded,
    bool is_streaming,
    size_t streaming_count,
    const std::string& cache_path
);

} // namespace davinci::operations
