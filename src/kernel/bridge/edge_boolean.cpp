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

#include "bridge/edge_boolean.hpp"

#include "api/edge_set.hpp"
#include "bridge/edge_lines.hpp"
#include "bridge/rings.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace davinci::bridge {

namespace {

// The answer is handed to its set in chunks of this many edges (16 MiB of rows).
constexpr std::size_t kChunkEdges = std::size_t{1} << 20;

// One end of a chain member: its position along the line, the point, and how it changes
// the count of the operand it belongs to (+1 at an edge's start, -1 at its end, 0 for the
// other operand).
struct MemberEnd {
    __int128 at;
    std::int32_t x, y;
    std::int8_t first_change, second_change;
};

// -1, 0 or +1.
int sign_of(int value) { return (value > 0) - (value < 0); }

}  // namespace

std::unique_ptr<api::EdgeSet> edge_sets_boolean(api::EdgeSet& first, api::EdgeSet& second, EdgeBooleanKeep keep) {
    auto answer = std::make_unique<api::EdgeSet>(first.layer_key(), false);
    std::vector<std::int32_t> rows;
    edges_from_edge_set(first, false, rows);  // as stored; the answer keeps that orientation
    const std::size_t first_count = rows.size() / 4u;
    if (first_count == 0 || (keep == EdgeBooleanKeep::Both && second.size() == 0)) {
        answer->finalize_writes();
        return answer;
    }
    if (second.size() == 0) {
        // nothing to subtract: the first operand as it is, unmerged -- the reference's answer
        answer->append_raw_edges(rows.data(), first_count, nullptr);
        answer->finalize_writes();
        return answer;
    }
    {
        std::vector<std::int32_t> second_rows;
        edges_from_edge_set(second, false, second_rows);
        rows.insert(rows.end(), second_rows.begin(), second_rows.end());
    }
    if (rows.size() / 4u >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::length_error("an edge boolean: 2^32 or more edges");
    }

    std::vector<std::int32_t> pending;
    pending.reserve(std::min(rows.size(), kChunkEdges * 4u));
    auto flush = [&]() {
        if (!pending.empty()) {
            answer->append_raw_edges(pending.data(), pending.size() / 4u, nullptr);
            pending.clear();
        }
    };
    // writes the stretch from `low` to `high` (points in order along the line), running
    // the canonical way for a positive `way` and against it otherwise
    auto emit = [&](std::int32_t lx, std::int32_t ly, std::int32_t hx, std::int32_t hy, int way) {
        if (way > 0) {
            pending.insert(pending.end(), {lx, ly, hx, hy});
        } else {
            pending.insert(pending.end(), {hx, hy, lx, ly});
        }
        if (pending.size() >= kChunkEdges * 4u) flush();
    };
    // the way a stretch with these two counts is kept: the sign of the first operand's
    // count, or 0 when the boolean drops it
    auto kept_way = [&](int first_count_here, int second_count_here) {
        const bool other = keep == EdgeBooleanKeep::Both ? second_count_here != 0 : second_count_here == 0;
        return first_count_here != 0 && other ? sign_of(first_count_here) : 0;
    };

    std::vector<MemberEnd> ends;
    for_each_line_chain(
        rows,
        [&](const LineChain& chain) {
            std::size_t from_first = 0;
            for (std::size_t k = 0; k < chain.count; ++k) from_first += chain.members[k] < first_count ? 1u : 0u;
            if (from_first == 0 || (keep == EdgeBooleanKeep::Both && from_first == chain.count)) {
                return;  // nothing of the first operand here, or nothing of the second to share
            }
            if (chain.count == 1) {
                // a first-operand edge nothing else touches: kept whole by `-`, dropped by `&`
                if (keep == EdgeBooleanKeep::FirstOnly) {
                    const std::size_t r = chain.members[0];
                    pending.insert(pending.end(), rows.begin() + 4 * r, rows.begin() + 4 * r + 4);
                    if (pending.size() >= kChunkEdges * 4u) flush();
                }
                return;
            }
            ends.clear();
            for (std::size_t k = 0; k < chain.count; ++k) {
                const std::uint32_t r = chain.members[k];
                const bool mine = r < first_count;
                const std::int32_t* e = rows.data() + row_start(r);
                ends.push_back(MemberEnd{chain.along(e[0], e[1]), e[0], e[1], static_cast<std::int8_t>(mine ? 1 : 0),
                                         static_cast<std::int8_t>(mine ? 0 : 1)});
                ends.push_back(MemberEnd{chain.along(e[2], e[3]), e[2], e[3], static_cast<std::int8_t>(mine ? -1 : 0),
                                         static_cast<std::int8_t>(mine ? 0 : -1)});
            }
            std::sort(ends.begin(), ends.end(), [](const MemberEnd& l, const MemberEnd& r) { return l.at < r.at; });
            // read from low to high, an edge's start raises its operand's count and its end
            // lowers it, so each count is that operand's signed cover of the stretch ahead
            int first_here = 0, second_here = 0, way = 0;
            std::int32_t open_x = 0, open_y = 0;
            for (std::size_t e = 0; e < ends.size();) {
                const MemberEnd& here = ends[e];  // every end at this position is this point
                int first_next = first_here, second_next = second_here;
                for (; e < ends.size() && ends[e].at == here.at; ++e) {
                    first_next += ends[e].first_change;
                    second_next += ends[e].second_change;
                }
                const int next_way = kept_way(first_next, second_next);
                if (next_way != way) {
                    if (way != 0) emit(open_x, open_y, here.x, here.y, way);
                    open_x = here.x;
                    open_y = here.y;
                }
                way = next_way;
                first_here = first_next;
                second_here = second_next;
            }
        },
        nullptr);
    flush();
    answer->finalize_writes();
    return answer;
}

}  // namespace davinci::bridge
