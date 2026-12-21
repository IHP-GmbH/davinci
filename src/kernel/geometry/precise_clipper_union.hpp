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

#include <algorithm>
#include <cstdint>
#include <limits>

#include <clipper2/clipper.h>

namespace davinci::geometry {

constexpr int kPreciseClipperUnionPrecision = 4;

inline int64_t round_coord_half_away_from_zero(double value) {
    return static_cast<int64_t>(value > 0.0 ? value + 0.5 : value - 0.5);
}

inline Clipper2Lib::Path64 round_pathd_to_path64_precise(const Clipper2Lib::PathD& path,
                                                         bool normalize_positive = false) {
    Clipper2Lib::Path64 rounded;
    rounded.reserve(path.size());
    for (const auto& pt : path) {
        rounded.emplace_back(round_coord_half_away_from_zero(pt.x),
                             round_coord_half_away_from_zero(pt.y));
    }
    Clipper2Lib::StripDuplicates(rounded, true);
    if (normalize_positive && rounded.size() >= 3 && !Clipper2Lib::IsPositive(rounded)) {
        std::reverse(rounded.begin(), rounded.end());
    }
    return rounded;
}

inline bool path_has_sloped_edges(const Clipper2Lib::Path64& path) {
    if (path.size() < 2) {
        return false;
    }
    for (size_t i = 0; i < path.size(); ++i) {
        const auto& a = path[i];
        const auto& b = path[(i + 1U) % path.size()];
        if (a.x != b.x && a.y != b.y) {
            return true;
        }
    }
    return false;
}

inline bool paths_have_sloped_edges(const Clipper2Lib::Paths64& paths) {
    for (const auto& path : paths) {
        if (path_has_sloped_edges(path)) {
            return true;
        }
    }
    return false;
}

inline Clipper2Lib::PathsD paths64_to_pathsd(const Clipper2Lib::Paths64& paths) {
    Clipper2Lib::PathsD out;
    out.reserve(paths.size());
    for (const auto& path : paths) {
        Clipper2Lib::PathD path_d;
        path_d.reserve(path.size());
        for (const auto& pt : path) {
            path_d.emplace_back(static_cast<double>(pt.x), static_cast<double>(pt.y));
        }
        out.push_back(std::move(path_d));
    }
    return out;
}

// The rounding to the grid can fold a vertex onto its neighbour or onto the
// line of its neighbours (a spike of two points a fraction of a dbu apart
// becomes a repeated point or a 180-degree turn), which a reader of the
// ring takes for a zero-length edge: every ring is stripped of repeated and
// straight-through points until none is left, and a ring of fewer than
// three points goes.
inline Clipper2Lib::Paths64 round_pathsd_to_paths64_precise(const Clipper2Lib::PathsD& paths) {
    Clipper2Lib::Paths64 rounded;
    rounded.reserve(paths.size());
    for (const auto& path : paths) {
        Clipper2Lib::Path64 rounded_path = round_pathd_to_path64_precise(path, false);
        while (rounded_path.size() >= 3) {
            const size_t before = rounded_path.size();
            rounded_path = Clipper2Lib::TrimCollinear(rounded_path, false);
            Clipper2Lib::StripDuplicates(rounded_path, true);
            if (rounded_path.size() == before) {
                break;
            }
        }
        if (rounded_path.size() >= 3) {
            rounded.push_back(std::move(rounded_path));
        }
    }
    return rounded;
}

// A boolean of integer rings computed at 10^-precision dbu (Clipper2's own
// engine on the scaled coordinates) and rounded back: the engine's scan line
// rounds its crossings at that scale, so no crossing or touch of the rings
// as given is moved by a whole dbu -- the merge's snapping is the
// reference's alone (merge_snap.hpp).
inline Clipper2Lib::Paths64 precise_boolean_paths(const Clipper2Lib::Paths64& subjects,
                                                  const Clipper2Lib::Paths64& clips,
                                                  Clipper2Lib::ClipType type,
                                                  Clipper2Lib::FillRule rule = Clipper2Lib::FillRule::NonZero,
                                                  int precision = kPreciseClipperUnionPrecision) {
    if (subjects.empty()) {
        return {};
    }
    // The rings are moved to a local origin first: Clipper2's scaled
    // coordinates must fit int64, and a scene far from the origin (an
    // int64 layout) would not; an integer move changes no rounding. A scene
    // whose own extent does not fit at this scale takes the plain engine.
    int64_t min_x = std::numeric_limits<int64_t>::max();
    int64_t min_y = std::numeric_limits<int64_t>::max();
    int64_t max_x = std::numeric_limits<int64_t>::min();
    int64_t max_y = std::numeric_limits<int64_t>::min();
    for (const auto* set : {&subjects, &clips}) {
        for (const auto& path : *set) {
            for (const auto& pt : path) {
                min_x = std::min(min_x, pt.x);
                min_y = std::min(min_y, pt.y);
                max_x = std::max(max_x, pt.x);
                max_y = std::max(max_y, pt.y);
            }
        }
    }
    double scale = 1.0;
    for (int k = 0; k < precision; ++k) scale *= 10.0;
    const double extent = std::max(static_cast<double>(max_x) - static_cast<double>(min_x),
                                   static_cast<double>(max_y) - static_cast<double>(min_y));
    if (!(extent * scale < 4.0e18)) {
        Clipper2Lib::Clipper64 plain;
        plain.PreserveCollinear(false);
        plain.AddSubject(subjects);
        if (!clips.empty()) {
            plain.AddClip(clips);
        }
        Clipper2Lib::Paths64 answer;
        plain.Execute(type, rule, answer);
        return answer;
    }
    const int64_t ox = min_x / 2 + max_x / 2;
    const int64_t oy = min_y / 2 + max_y / 2;
    auto moved = [&](const Clipper2Lib::Paths64& paths) {
        Clipper2Lib::PathsD out;
        out.reserve(paths.size());
        for (const auto& path : paths) {
            Clipper2Lib::PathD path_d;
            path_d.reserve(path.size());
            for (const auto& pt : path) {
                path_d.emplace_back(static_cast<double>(pt.x - ox), static_cast<double>(pt.y - oy));
            }
            out.push_back(std::move(path_d));
        }
        return out;
    };
    Clipper2Lib::ClipperD clipper(precision);
    clipper.PreserveCollinear(false);
    clipper.AddSubject(moved(subjects));
    if (!clips.empty()) {
        clipper.AddClip(moved(clips));
    }
    Clipper2Lib::PathsD answer;
    clipper.Execute(type, rule, answer);
    Clipper2Lib::Paths64 rounded = round_pathsd_to_paths64_precise(answer);
    for (auto& path : rounded) {
        for (auto& pt : path) {
            pt.x += ox;
            pt.y += oy;
        }
    }
    return rounded;
}

inline Clipper2Lib::Paths64 precise_union_paths(const Clipper2Lib::Paths64& subjects,
                                                int precision = kPreciseClipperUnionPrecision) {
    return precise_boolean_paths(subjects, {}, Clipper2Lib::ClipType::Union,
                                 Clipper2Lib::FillRule::NonZero, precision);
}

}  // namespace davinci::geometry
