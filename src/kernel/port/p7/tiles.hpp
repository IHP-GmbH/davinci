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
#include <array>
#include "port/p7/rows.hpp"
#include "bridge/distance.hpp"

namespace davinci::port::p7 {
struct TileBatch {
    std::vector<i64> bounds, boxes, near;
};
struct TilePairs {
    PairTables pairs;
    i64 tiles = 0;
};

// Owns all mutable planning columns. The binding keeps the audit alive.
// A next() call retains only one tile's images, as on the reference route.
class TileCursor {
public:
    TileCursor(hier::MergeAudit& audit, const u8* keep, i64 nk, i64 images,
               const i64* partners, i64 np, bool partnered, i64 halo,
               i64 cap, bool cells, i64 grow, i64 cell_halos, i64 grid_side);
    bool next(TileBatch& out);
    std::vector<i64> gather();
    i64 count();
    // One native traversal, retaining one tile's geometry at a time. The
    // caller supplies the existing route's reach and selection settings.
    TilePairs check(api::PolygonSet& partner, std::uint32_t key,
                    const checks::CheckOptions& options, bool by_rows,
                    i64 reach, i64 sloped_reach, i64 few_partners, bool wide,
                    api::PolygonSet* negative_part);
private:
    struct State { std::array<i64, 4> bounds; std::vector<i64> near; };
    hier::MergeAudit& audit_;
    std::vector<u8> keep_;
    std::vector<i64> partners_;
    std::vector<State> stack_;
    bool partnered_, cells_;
    i64 halo_, cap_, grow_, cell_halos_, grid_side_;
    void grid(const hier::Box& box, i64 images);
};
}  // namespace davinci::port::p7
