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

#include "geometry/property_constraint.hpp"

#include <memory>
#include <utility>

namespace davinci::api {
class EdgeSet;
}

namespace davinci::operations {

enum class EdgeBooleanOp {
    Or,
    And,
    Xor,
    Not,
};

std::unique_ptr<api::EdgeSet> boolean_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs,
    EdgeBooleanOp op
);

std::unique_ptr<api::EdgeSet> boolean_edges_with_properties(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs,
    EdgeBooleanOp op,
    davinci::geometry::PropertyConstraint property_constraint
);

std::pair<std::unique_ptr<api::EdgeSet>, std::unique_ptr<api::EdgeSet>> andnot_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs
);

std::unique_ptr<api::EdgeSet> intersections_edges(
    api::EdgeSet& lhs,
    api::EdgeSet& rhs
);

} // namespace davinci::operations
