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

#include "port/commands/distance.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include "bridge/rings.hpp"

namespace davinci::port::commands {

std::unique_ptr<api::PolygonSet> near_partner(api::PolygonSet& region, api::PolygonSet& partner,
                                              std::int64_t reach, std::int64_t sloped_reach,
                                              std::int64_t few_partners) {
    const auto mine = static_cast<__int128>(bridge::vertex_count(region));
    const auto theirs = static_cast<__int128>(bridge::vertex_count(partner));
    if (theirs * few_partners > mine) return nullptr;
    // at most a quarter of the receiver's vertices may be reached
    return bridge::polygons_near_partner_edges(region, partner, reach, sloped_reach,
                                               static_cast<std::int64_t>(mine / 4));
}

ReachedRows reached_rows(api::PolygonSet& rows, api::PolygonSet& partner, std::int64_t few_partners,
                         std::int64_t reach, std::int64_t sloped_reach, bool whole_clusters,
                         std::vector<std::int64_t>& rows_out) {
    const auto count = static_cast<std::int64_t>(bridge::polygon_count(rows));
    const auto partners = static_cast<__int128>(bridge::polygon_count(partner));
    if (partners * few_partners > count) return ReachedRows::Many;
    rows_out = bridge::rows_in_reach(rows, partner, reach, count / 2, whole_clusters, sloped_reach);
    return 2 * static_cast<__int128>(rows_out.size()) > count ? ReachedRows::Most : ReachedRows::Some;
}

p7::PairTables appended_pair_rows(const std::int64_t* first, std::int64_t first_rows,
                                  const std::int64_t* second, std::int64_t second_rows,
                                  const p4::PairView& pairs) {
    const auto count = static_cast<std::int64_t>(pairs.columns[0].size());
    p7::PairTables out;
    out.first.resize(static_cast<std::size_t>(4 * (first_rows + count)));
    out.second.resize(static_cast<std::size_t>(4 * (second_rows + count)));
    if (first_rows) std::copy_n(first, 4 * first_rows, out.first.data());
    if (second_rows) std::copy_n(second, 4 * second_rows, out.second.data());
    std::int64_t* const head = out.first.data() + 4 * first_rows;
    std::int64_t* const tail = out.second.data() + 4 * second_rows;
    #pragma omp parallel for schedule(static) if(count >= 4096)
    for (std::int64_t row = 0; row < count; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            head[row * 4 + column] = pairs.columns[column][row];
            tail[row * 4 + column] = pairs.columns[column + 4][row];
        }
    }
    return out;
}

p7::PairTables owned_pair_rows(const p4::PairView& pairs, const std::int64_t* tile) {
    using wide = __int128;
    using word = std::uint64_t;
    const auto count = static_cast<std::int64_t>(pairs.columns[0].size());
    std::vector<std::int64_t> slot(static_cast<std::size_t>(count));
    // 1 where the first edge's doubled midpoint (the int64 sum of its end coordinates, wrapping) is inside the
    // doubled tile bounds
    #pragma omp parallel for schedule(static) if(count >= 4096)
    for (std::int64_t row = 0; row < count; ++row) {
        const auto x = static_cast<std::int64_t>(word(pairs.columns[0][row]) + word(pairs.columns[2][row]));
        const auto y = static_cast<std::int64_t>(word(pairs.columns[1][row]) + word(pairs.columns[3][row]));
        slot[row] = wide(x) >= 2 * wide(tile[0]) && wide(x) < 2 * wide(tile[2]) &&
                    wide(y) >= 2 * wide(tile[1]) && wide(y) < 2 * wide(tile[3]);
    }
    // the kept rows' output positions
    const std::int64_t kept = std::reduce(slot.begin(), slot.end(), std::int64_t(0));
    std::exclusive_scan(slot.begin(), slot.end(), slot.begin(), std::int64_t(0));
    p7::PairTables out;
    out.first.resize(static_cast<std::size_t>(4 * kept));
    out.second.resize(static_cast<std::size_t>(4 * kept));
    #pragma omp parallel for schedule(static) if(count >= 4096)
    for (std::int64_t row = 0; row < count; ++row) {
        const std::int64_t at = slot[row];
        const std::int64_t next = row + 1 < count ? slot[row + 1] : kept;
        if (next == at) continue;
        for (std::size_t column = 0; column < 4; ++column) {
            out.first[at * 4 + column] = pairs.columns[column][row];
            out.second[at * 4 + column] = pairs.columns[column + 4][row];
        }
    }
    return out;
}

}  // namespace davinci::port::commands
