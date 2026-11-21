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

#include <memory>

namespace davinci::api {
class EdgeSet;
class PolygonSet;
}

namespace davinci::operations {

std::unique_ptr<api::PolygonSet> build_extended_polygons(
    api::EdgeSet& source,
    double begin_dbu,
    double end_dbu,
    double outside_dbu,
    double inside_dbu,
    bool joined
);

}  // namespace davinci::operations
