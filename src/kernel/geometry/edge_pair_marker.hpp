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

#include <cstddef>
#include <cstdint>

#include <clipper2/clipper.h>

namespace davinci::geometry {

bool build_edge_pair_marker_polygon(const int32_t* source_a,
                                    size_t source_a_count,
                                    const int32_t* source_b,
                                    size_t source_b_count,
                                    const int32_t* pair_indices,
                                    int64_t enlargement_dbu,
                                    Clipper2Lib::Path64& out_path);

} // namespace davinci::geometry
