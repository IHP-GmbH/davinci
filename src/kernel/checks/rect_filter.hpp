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

// Rectangle error filtering. Index only marker keys and owners they touch;
// never allocate a side table proportional to the subject edge population.
#pragma once
#include "checks/pair_rules.hpp"
#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace davinci::checks {
using RectKey = std::array<std::int64_t, 5>;
inline RectKey rect_key(const Edge& e, std::int64_t frame = 0) {
    return {e.x1, e.y1, e.x2, e.y2, frame};
}
inline bool rect_allowed(unsigned modes, unsigned sides) {
    const unsigned count = __builtin_popcount(sides);
    const bool opposite = sides == 5 || sides == 10;
    return ((modes & 1) && count == 1) ||
           ((modes & 2) && count == 2) ||
           ((modes & 4) && count == 2 && !opposite) ||
           ((modes & 8) && count == 2 && opposite) ||
           ((modes & 16) && count == 3) || ((modes & 32) && count == 4);
}

// Accessors read the marker's source row and its owner directly. For rounded
// pieces, scan subject rows against an O(markers) key index: an oblique piece
// can round onto another polygon's complete side. Frame is part of identity.
template<class EdgeAt, class OwnerAt, class SubjectAt, class FrameAt,
         class MarkerAt, class RowAt, class MarkerFrameAt>
std::vector<std::uint8_t> rect_keep(std::int64_t edges, std::int64_t markers,
        unsigned modes, bool whole, EdgeAt edge, OwnerAt owner,
        SubjectAt subject, FrameAt frame, MarkerAt marker, RowAt row,
        MarkerFrameAt marker_frame) {
    using I = std::int64_t;
    std::vector<std::uint8_t> keep(markers, 1);
    if (!modes || !markers) return keep;
    std::vector<I> match(markers, -1);
    if (whole) {
        for (I m = 0; m < markers; ++m) {
            const I r = row(m);
            if (r >= 0 && r < edges && subject(r) && rect_key(marker(m)) == rect_key(edge(r))) match[m] = r;
        }
    } else {
        std::map<RectKey, I> keys;
        for (I m = 0; m < markers; ++m) keys.emplace(rect_key(marker(m), marker_frame(m)), -1);
        for (I r = 0; r < edges; ++r) {
            if (!subject(r)) continue;
            auto at = keys.find(rect_key(edge(r), frame(r)));
            if (at != keys.end()) at->second = r;
        }
        for (I m = 0; m < markers; ++m) match[m] = keys.at(rect_key(marker(m), marker_frame(m)));
    }
    // Only a run of exactly four rows can be a box. Looking four rows in
    // each direction proves both boundaries without walking a large owner.
    std::map<I, unsigned> sides;
    std::vector<I> box(markers, -1);
    for (I m = 0; m < markers; ++m) {
        const I r = match[m];
        if (r < 0) continue;
        I lo = r, hi = r + 1;
        while (lo > 0 && r - lo < 4 && owner(lo - 1) == owner(r)) --lo;
        while (hi < edges && hi - r <= 4 && owner(hi) == owner(r)) ++hi;
        if (hi - lo != 4) continue;
        unsigned code[4];
        for (I s = 0; s < 4; ++s) {
            const auto e = edge(lo + s);
            code[s] = e.x1 == e.x2 && e.y1 != e.y2 ? 1 :
                      e.y1 == e.y2 && e.x1 != e.x2 ? 2 : 0;
        }
        if (!code[0] || !code[1] || code[0] == code[1] || code[0] != code[2] || code[1] != code[3]) continue;
        box[m] = lo;
        sides[lo] |= 1u << (r - lo);
    }
    for (I m = 0; m < markers; ++m)
        if (box[m] >= 0 && rect_allowed(modes, sides.at(box[m]))) keep[m] = 0;
    return keep;
}
// Borrowed columns of the Python scanner; no geometry is retained here.
struct RectColumns { const std::int64_t *x1, *y1, *x2, *y2; };
inline Edge rect_edge(RectColumns c, std::int64_t r) { return {c.x1[r], c.y1[r], c.x2[r], c.y2[r]}; }
inline std::vector<std::uint8_t> rect_keep_columns(RectColumns first, std::int64_t markers,
        RectColumns wide, std::int64_t edges, const std::int64_t* owner,
        const std::int64_t* layer, unsigned modes, const std::int64_t* rows,
        const std::int64_t* edge_frames, const std::int64_t* marker_frames) {
    return rect_keep(edges, markers, modes, rows != nullptr,
        [&](auto r) { return rect_edge(wide, r); }, [&](auto r) { return owner[r]; },
        [&](auto r) { return layer[r] == 0; }, [&](auto r) { return edge_frames ? edge_frames[r] : 0; },
        [&](auto m) { return rect_edge(first, m); }, [&](auto m) { return rows ? rows[m] : -1; },
        [&](auto m) { return marker_frames ? marker_frames[m] : 0; });
}
}  // namespace davinci::checks
