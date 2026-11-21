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

inline Clipper2Lib::Paths64 precise_union_paths(const Clipper2Lib::Paths64& subjects,
                                                int precision = kPreciseClipperUnionPrecision) {
    if (subjects.empty()) {
        return {};
    }

    Clipper2Lib::PathsD subjects_d;
    subjects_d.reserve(subjects.size());
    for (const auto& path : subjects) {
        Clipper2Lib::PathD path_d;
        path_d.reserve(path.size());
        for (const auto& pt : path) {
            path_d.emplace_back(static_cast<double>(pt.x), static_cast<double>(pt.y));
        }
        subjects_d.push_back(std::move(path_d));
    }

    Clipper2Lib::PathsD unioned = Clipper2Lib::Union(
        subjects_d,
        Clipper2Lib::FillRule::NonZero,
        precision
    );

    Clipper2Lib::Paths64 rounded;
    rounded.reserve(unioned.size());
    for (const auto& path : unioned) {
        Clipper2Lib::Path64 rounded_path = round_pathd_to_path64_precise(path, false);
        if (rounded_path.size() >= 3) {
            rounded.push_back(std::move(rounded_path));
        }
    }
    return rounded;
}

}  // namespace davinci::geometry
