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

#include <clipper2/clipper.h>

#include <cmath>
#include <cstddef>

namespace davinci::geometry {

// THE REFERENCE'S PERIMETER IS AN INTEGER PER CONTOUR: the exact length of
// a ring, rounded half up to a database unit once, and a polygon's perimeter
// adds its contours' integers. Measured on the oracle: a square with a
// diamond hole is 56 971 (40 000 + round(16 970.56)); rounding every edge
// would give 56 972, rounding the polygon's exact sum once 56 971 as well,
// and the antenna oracle separates the two (22.628 um per contour against
// 22.627 for the net at once). Every perimeter this engine compares or
// reports is formed here.
inline double reference_perimeter_dbu(const Clipper2Lib::Path64& path) {
    if (path.size() < 2) {
        return 0.0;
    }
    return std::floor(Clipper2Lib::Length(path, true) + 0.5);
}

} // namespace davinci::geometry
