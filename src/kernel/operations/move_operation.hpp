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
#include <string>

namespace davinci::operations {

void translate_loaded_polygons_in_place(geometry::LayerPolygons& data,
                                        double dx_dbu,
                                        double dy_dbu);

void translate_edge_cache_in_place(const std::string& cache_path,
                                   size_t expected_count,
                                   double dx_dbu,
                                   double dy_dbu);

} // namespace davinci::operations
