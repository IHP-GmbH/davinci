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

#include <cstdint>
#include <string>
#include <vector>

#include "common/types.hpp"

// Geometry-layer types. Free of any third-party polygon library: rings are
// common::Ring (a vector of integer common::Point).
//
// SOURCE PROPERTIES ARE NOT READ. GDS PROPATTR/PROPVALUE and OASIS PROPERTY
// records are skipped for stream alignment and nothing is retained: they are
// not geometry, the engine reasons about none of them, and carrying them cost
// a per-path sidecar on every layer.

namespace davinci::geometry {

// GDS/OASIS PATH end styles.
enum class PathType : uint8_t {
    Flush = 0,      // no extension
    Round = 1,      // semicircular ends
    HalfWidth = 2,  // extend by half the width at both ends
    Extended = 4,   // extend by the explicit bg_ext / end_ext amounts,
                    // which are signed: a negative one shortens the end
};

struct PathInfo {
    int32_t width = 0;
    int32_t bg_ext = 0;
    int32_t end_ext = 0;
    PathType path_type = PathType::Flush;
};

} // namespace davinci::geometry
