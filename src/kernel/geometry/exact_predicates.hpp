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

// Exact integer geometric predicates shared across the geometry subsystem.
// All cross products are evaluated in 128-bit precision so int64 coordinate
// inputs never overflow.
namespace davinci::geometry {

    inline __int128 abs_i128(__int128 value) noexcept {
        return value < 0 ? -value : value;
    }

    inline __int128 cross_i64(int64_t ax, int64_t ay, int64_t bx, int64_t by) noexcept {
        return static_cast<__int128>(ax) * static_cast<__int128>(by) -
               static_cast<__int128>(ay) * static_cast<__int128>(bx);
    }

    inline int sign_i128(__int128 value) noexcept {
        return (value > 0) - (value < 0);
    }

    inline bool point_eq(const Clipper2Lib::Point64& lhs,
                         const Clipper2Lib::Point64& rhs) noexcept {
        return lhs.x == rhs.x && lhs.y == rhs.y;
    }

    // Sign of the cross product (b - a) x (c - a): +1 left turn, -1 right turn,
    // 0 collinear.
    inline int orientation(const Clipper2Lib::Point64& a,
                           const Clipper2Lib::Point64& b,
                           const Clipper2Lib::Point64& c) noexcept {
        return sign_i128(cross_i64(b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y));
    }

    inline bool point_on_segment(const Clipper2Lib::Point64& a,
                                 const Clipper2Lib::Point64& b,
                                 const Clipper2Lib::Point64& p) noexcept {
        if (orientation(a, b, p) != 0) {
            return false;
        }
        return p.x >= std::min(a.x, b.x) && p.x <= std::max(a.x, b.x) &&
               p.y >= std::min(a.y, b.y) && p.y <= std::max(a.y, b.y);
    }

    inline bool segments_touch_or_cross(const Clipper2Lib::Point64& a0,
                                        const Clipper2Lib::Point64& a1,
                                        const Clipper2Lib::Point64& b0,
                                        const Clipper2Lib::Point64& b1) noexcept {
        if (point_eq(a0, a1) || point_eq(b0, b1)) {
            return false;
        }

        const int o1 = orientation(a0, a1, b0);
        const int o2 = orientation(a0, a1, b1);
        const int o3 = orientation(b0, b1, a0);
        const int o4 = orientation(b0, b1, a1);

        if (o1 != o2 && o3 != o4) {
            return true;
        }
        if (o1 == 0 && point_on_segment(a0, a1, b0)) return true;
        if (o2 == 0 && point_on_segment(a0, a1, b1)) return true;
        if (o3 == 0 && point_on_segment(b0, b1, a0)) return true;
        if (o4 == 0 && point_on_segment(b0, b1, a1)) return true;
        return false;
    }

} // namespace davinci::geometry
