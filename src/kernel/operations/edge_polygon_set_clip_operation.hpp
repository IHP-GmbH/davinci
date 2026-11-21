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

#include <memory>
#include <utility>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::operations {

enum class EdgePolygonSetClipMode {
    InsideOnly,
    InsideOrBoundary,
    OutsideOnly,
    OutsideOrBoundary,
};

std::unique_ptr<api::EdgeSet> clip_edges_against_polygon_set(
    api::EdgeSet& source,
    const geometry::LayerPolygons& polygon_set,
    EdgePolygonSetClipMode mode
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>>
clip_edges_inside_outside_polygon_set(
    api::EdgeSet& source,
    const geometry::LayerPolygons& polygon_set
);

} // namespace davinci::operations
