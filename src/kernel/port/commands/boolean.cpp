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

#include "port/commands/boolean.hpp"
#include "bridge/rings.hpp"

#include <utility>

namespace davinci::port::commands {

BooleanTake BooleanCommand::gate(int32_t op, bool mine_empty, bool theirs_empty) noexcept {
    if (mine_empty) return (op == 1 || op == 2) ? BooleanTake::Mine : BooleanTake::Theirs;
    if (theirs_empty) return op == 1 ? BooleanTake::Theirs : BooleanTake::Mine;
    return (op < 1 || op > 4) ? BooleanTake::Unknown : BooleanTake::Compute;
}

BooleanTake BooleanCommand::answer(api::PolygonSet& mine, api::PolygonSet& theirs, int32_t op,
                                   BooleanPieces& out) {
    const BooleanTake take = gate(op, mine.path_count() == 0, theirs.path_count() == 0);
    if (take != BooleanTake::Compute) return take;
    auto got = bridge::boolean_exact_split(mine, theirs, op);
    out.pieces = std::move(got.first);
    out.merged = std::move(got.second);
    return take;
}

namespace {

bool rectilinear(api::PolygonSet& set) {
    auto sloped = set.non_rectilinear();
    return bridge::polygon_count(*sloped) == 0;
}

}  // namespace

PartedGate BooleanCommand::parted_gate(api::PolygonSet& mine, api::PolygonSet& theirs, bool enabled,
                                       int64_t min_polygons, int64_t& whole_count) {
    if (!enabled || mine.path_count() == 0 || theirs.path_count() == 0) return PartedGate::Declined;
    const auto mine_count = static_cast<int64_t>(bridge::polygon_count(mine));
    const auto theirs_count = static_cast<int64_t>(bridge::polygon_count(theirs));
    const bool mine_whole = mine_count >= theirs_count;
    api::PolygonSet& whole = mine_whole ? mine : theirs;
    api::PolygonSet& other = mine_whole ? theirs : mine;
    whole_count = mine_whole ? mine_count : theirs_count;
    if (whole_count < min_polygons || !rectilinear(whole) || !rectilinear(other)) return PartedGate::Declined;
    return mine_whole ? PartedGate::MineWhole : PartedGate::TheirsWhole;
}

PartedOverlap BooleanCommand::parted_overlap(api::PolygonSet& whole, api::PolygonSet& other, double near_share,
                                             int64_t whole_count, std::unique_ptr<api::PolygonSet>& overlap) {
    std::vector<int64_t> rows = bridge::polygon_rows_near(whole, other);
    if (static_cast<double>(rows.size()) > static_cast<double>(whole_count) * near_share) {
        return PartedOverlap::TooNear;
    }
    auto near = bridge::select_polygons(whole, rows.data(), rows.size());
    std::vector<int64_t>().swap(rows);
    bridge::mark_subset_merged(*near, whole);
    auto got = bridge::boolean_exact_split(other, *near, 1);
    near.reset();
    overlap = got.second ? std::move(got.second) : std::move(got.first);
    got = {};
    const bool disjoint = overlap->path_count() == 0;
    if (!bridge::rings_exportable(whole) || !bridge::rings_exportable(other)) return PartedOverlap::Unexportable;
    return disjoint ? PartedOverlap::Disjoint : PartedOverlap::Overlap;
}

}  // namespace davinci::port::commands
