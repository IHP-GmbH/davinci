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

// What the parts of interactions.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: interactions.cpp, interactions_lift.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "port/p5/interactions.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <tuple>
#include "bridge/rings.hpp"
#include "bridge/exact.hpp"
#include "bridge/box_grid.hpp"
#include <map>
#include "api/polygon_set.hpp"
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <omp.h>
#include "port/p5/transforms.hpp"
#include "port/p2/operations.hpp"
#include "hier/regular_frames.hpp"
#include <limits>

namespace davinci::port::p5 {

namespace interactions_detail {}
using namespace interactions_detail;

}  // namespace davinci::port::p5
