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

#include <memory>
#include <mutex>
#include <utility>

#include "bridge/rings.hpp"
#include "hier/two_layer.hpp"

namespace davinci::hier::operand {

using PairRows = std::pair<std::vector<i64>, std::vector<i64>>;

// The pass shares its context answers across queries. Each call owns the
// resulting columns independently once it releases the cache.
class TwoLayerPass {
public:
    TwoLayerPass(const HierarchyView& hierarchy, const RowsView& subject, const RowsView& intruder,
                 i64 reach, bool use_band, int threads, bool partners, bool cut_partners, bool share_lattices);
    i64 reach() const noexcept { return pass_.reach(); }
    bool exact() const noexcept { return pass_.exact(); }
    TwoLayerStats stats() const;
    void distance(bool space, bool le, double rule, checks::Metric metric, double angle,
                  checks::ZeroDistance zero_distance, bool shielded, bool whole_edges,
                  i64 min_projection, i64 max_projection, i64 lane_budget, i64 lane_min_edges,
                  unsigned rect_modes, bool negative, PairRows& out);
    void subtract(bridge::RingStream& out);
    i64 not_rows();

private:
    mutable std::mutex mutex_;
    TwoLayer pass_;
};

}  // namespace davinci::hier::operand
