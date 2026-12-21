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
#include <memory>
#include <vector>

#include "api/polygon_set.hpp"
#include "port/p4/pair_rows.hpp"
#include "port/p7/rows.hpp"

namespace davinci::port::commands {

// The polygons of a merged receiver that a two-layer check can pair, copied whole, or null when the
// receiver itself is to be read: the partner holds more than one vertex per `few_partners` of the
// receiver's vertices (it reaches most rows), or the selection decides nothing (the bound on the reached
// polygons' vertices, a set carrying properties or provenance, a partner past a box grid). A negative
// reach throws std::invalid_argument, but only once the partner is known to be small enough to select.
std::unique_ptr<api::PolygonSet> near_partner(api::PolygonSet& region, api::PolygonSet& partner,
                                              std::int64_t reach, std::int64_t sloped_reach,
                                              std::int64_t few_partners);

// What a two-layer check reads of an unmerged receiver, by how many of its rows a partner reaches.
enum class ReachedRows { Many, Most, Some };

// Decides, for the receiver's rows and a merged partner, which rows are merged: `Many` when the partner holds
// more than one polygon per `few_partners` rows (they reach most rows: nothing is asked), `Most` when
// more than half the rows are reached (the whole merge follows), else `Some` with the reached rows ascending in
// `rows_out` (`bridge::rows_in_reach`, which refuses a negative reach, and only once the partner is few).
ReachedRows reached_rows(api::PolygonSet& rows, api::PolygonSet& partner, std::int64_t few_partners,
                         std::int64_t reach, std::int64_t sloped_reach, bool whole_clusters,
                         std::vector<std::int64_t>& rows_out);

// Two edge-pair row tables (four int64 per row: the pair's first edge, and its second edge) as a pass's
// tables followed by an edge-pair answer's rows: `first` (`first_rows` rows) then the answer's columns 0-3,
// and `second` (`second_rows` rows, which need not equal `first_rows`) then its columns 4-7.
p7::PairTables appended_pair_rows(const std::int64_t* first, std::int64_t first_rows,
                                  const std::int64_t* second, std::int64_t second_rows,
                                  const p4::PairView& pairs);

// The rows of an edge-pair answer whose first edge's midpoint lies in the half-open tile `tile` (x0, y0, x1, y1),
// both edges of each, in the answer's order (`p7::owned_pairs` on the answer's row tables).
p7::PairTables owned_pair_rows(const p4::PairView& pairs, const std::int64_t* tile);

}  // namespace davinci::port::commands
