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

// What the parts of distance.cpp share: the types, constants and small helpers more
// than one part reads (moved here unchanged), and the declarations of the larger helpers one part
// defines for another. Parts: distance.cpp, distance_nets.cpp.
// Internal to those sources; nothing else includes this.

#pragma once

#include "port/p4/distance.hpp"
#include "port/p4/pair_rows.hpp"
#include "api/polygon_set.hpp"
#include "hier/index.hpp"
#include "checks/parallel.hpp"
#include "bridge/region_probe.hpp"
#include "bridge/rings.hpp"
#include "geometry/topology.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <numeric>
#include <cmath>
#include <map>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace davinci::port::p4 {

namespace distance_detail {}
using namespace distance_detail;

namespace distance_detail {

using I = std::int64_t;

}  // namespace distance_detail

}  // namespace davinci::port::p4
