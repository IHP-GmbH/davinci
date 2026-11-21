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

// Per-polygon winding checks over raw ring spans.

#pragma once

#include "api/polygon_set.hpp"
#include "bridge/rings.hpp"
#include <algorithm>
#include <atomic>
#include <stdexcept>

namespace davinci::bridge {

// Serial per-polygon sweeps: geometry from different source rows never meets.
// The counters count source polygons, not sweep passes or placements.
inline std::atomic<uint64_t> strange_quick{0}, strange_swept{0}, strange_flagged{0};

inline std::vector<uint64_t> strange_polygon_stats(bool reset) {
    if (reset) return {strange_quick.exchange(0), strange_swept.exchange(0),
                       strange_flagged.exchange(0)};
    return {strange_quick.load(), strange_swept.load(), strange_flagged.load()};
}

struct StrangePolygons {
    RingStream rings;
    std::vector<int64_t> variants;
};

inline bool strange_simple_box(const Clipper2Lib::Path64& p) {
    if (p.size() < 4) return true;  // triangles and zero-area rows
    if (p.size() != 4) return false;
    const auto& a = p[0]; const auto& b = p[1];
    const auto& c = p[2]; const auto& d = p[3];
    return ((a.x == b.x && b.y == c.y && c.x == d.x && d.y == a.y) ||
            (a.y == b.y && b.x == c.x && c.y == d.y && d.x == a.x));
}

inline Clipper2Lib::Paths64 strange_fill(const Clipper2Lib::Paths64& paths,
                                        Clipper2Lib::FillRule rule) {
    Clipper2Lib::Clipper64 sweep;
    sweep.PreserveCollinear(false);
    sweep.AddSubject(paths);
    Clipper2Lib::Paths64 answer;
    if (!sweep.Execute(Clipper2Lib::ClipType::Union, rule, answer))
        throw std::runtime_error("strange_polygon_check: winding sweep failed");
    return answer;
}

inline Clipper2Lib::Paths64 strange_parts(Clipper2Lib::Path64 path) {
    using namespace Clipper2Lib;
    // Separate signs before any normalization: signed-area orientation alone
    // loses a figure eight's negative lobe. Both signs mean non-orientability;
    // report its entire nonzero-winding support, including both lobes.
    auto positive = strange_fill({path}, FillRule::Positive);
    auto negative = strange_fill({path}, FillRule::Negative);
    if (!positive.empty() && !negative.empty()) {
        positive.insert(positive.end(), negative.begin(), negative.end());
        return positive;
    }
    if (positive.empty() && negative.empty()) return {};
    if (positive.empty()) std::reverse(path.begin(), path.end());
    // A clockwise bounding rectangle subtracts exactly one from the winding
    // everywhere the source can have material. Positive fill now selects
    // w - 1 > 0, including winding 3, 4, ... (parity would miss odd counts).
    const auto box = GetBounds(path);
    Path64 subtract_one{{box.left, box.top}, {box.left, box.bottom},
                        {box.right, box.bottom}, {box.right, box.top}};
    return strange_fill({path, subtract_one}, FillRule::Positive);
}

inline StrangePolygons strange_polygon_check(const int64_t* x, const int64_t* y,
        const int64_t* sizes, size_t count, const int64_t* variants) {
    using namespace Clipper2Lib;
    StrangePolygons out;
    size_t start = 0;
    for (size_t r = 0; r < count; ++r) {
        Path64 path;
        path.reserve(static_cast<size_t>(sizes[r]));
        for (int64_t v = 0; v < sizes[r]; ++v) {
            const Point64 p{x[start + v], y[start + v]};
            if (path.empty() || path.back() != p) path.push_back(p);
        }
        start += static_cast<size_t>(sizes[r]);
        if (path.size() > 1 && path.front() == path.back()) path.pop_back();
        if (strange_simple_box(path)) { ++strange_quick; continue; }
        ++strange_swept;
        auto parts = strange_parts(std::move(path));
        if (parts.empty()) continue;
        ++strange_flagged;
        // This builds topology, never unions source polygons. The existing
        // native exporter stitches marker holes by legal antiparallel cuts.
        auto set = polygon_set_from_merged_paths(0, std::move(parts));
        RingStream rings;
        rings_from_polygon_set(*set, rings);
        out.rings.x.insert(out.rings.x.end(), rings.x.begin(), rings.x.end());
        out.rings.y.insert(out.rings.y.end(), rings.y.begin(), rings.y.end());
        out.rings.sizes.insert(out.rings.sizes.end(), rings.sizes.begin(), rings.sizes.end());
        out.variants.insert(out.variants.end(), rings.sizes.size(), variants ? variants[r] : 0);
    }
    return out;
}

}  // namespace davinci::bridge
