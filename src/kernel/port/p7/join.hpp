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
#include "port/p7/tiles.hpp"
#include "api/polygon_set.hpp"
#include <memory>

namespace davinci::port::p7 {
struct JoinCarrier {
    std::unique_ptr<api::PolygonSet> rows, merged;
    i64 images = 0, operands = 0;
};

// Operands are exported and admitted one whole stream at a time. Only
// selected rows survive add(), including during the second (slope) pass.
// The binding retains the audit and partner for this state's lifetime.
class NearJoin {
public:
    NearJoin(hier::MergeAudit& audit, const u8* keep, i64 nk, i64 images,
             api::PolygonSet& partner, uint32_t key, i64 reach, i64 sloped_reach,
             i64 cap, bool cells, i64 cell_halos, i64 cell_grid, i64 zone_grid);
    void add(const i64* x, const i64* y, i64 nv, const i64* sizes, i64 n);
    // 0: declined; 1: ready; 2: stream operands once more for slope cutters.
    int prepare();
    JoinCarrier finish();
private:
    hier::MergeAudit& audit_;
    api::PolygonSet& partner_;
    std::vector<u8> keep_;
    uint32_t key_;
    i64 reach_, sloped_reach_, grid_, every_, operands_ = 0;
    int phase_ = 0;
    std::unique_ptr<Zone> zone_, slopes_;
    std::vector<i64> near_, reached_;
    Stream stream_;
    std::unique_ptr<api::PolygonSet> held_;
    void assemble();
};
}  // namespace davinci::port::p7
