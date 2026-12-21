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

// THE RELATIONS ON THE DEVICE LANE, at the polygon-set level (defined in
// polygon_set_booleans.cpp, beside PolygonSet::interacting).

#pragma once

#include <cstdint>
#include <memory>

namespace davinci::api {

class PolygonSet;

// `mine.interacting(other, min_count, max_count)` (or `not_interacting` with `negate`) answered on
// the device lane (filtering::select_interacting_on_device), or null when the lane does not take
// it -- the caller then calls `interacting` / `not_interacting`, which answers the same polygons.
// `lane_budget`, `lane_min_rings` and `lane_min_join_rings` are the lane's options as a net
// extraction gets them (connectivity::NetLaneOptions: host bytes the session may pin, the
// smallest stack it takes -- 0 keeps the call on the CPU -- and the smallest join the device
// runs); `threads` the team, 0 for the runtime's default. Loads both sets and merges `mine` as
// `interacting` does; a count window `interacting` would refuse is left to it (null).
// O(vertices) plus the device's join.
std::unique_ptr<PolygonSet> interacting_on_device(PolygonSet& mine, PolygonSet& other, std::int64_t min_count,
                                                  std::int64_t max_count, bool negate, std::int64_t lane_budget,
                                                  std::int64_t lane_min_rings, std::int64_t lane_min_join_rings,
                                                  int threads);

}  // namespace davinci::api
