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

#include "common/types.hpp"

#include <algorithm>
#include <numeric>

namespace davinci::common {

void BBox::update(int64_t x, int64_t y) {
    min_x = std::min(min_x, x);
    min_y = std::min(min_y, y);
    max_x = std::max(max_x, x);
    max_y = std::max(max_y, y);
}

void BBox::merge(const BBox& other) {
    if (other.is_empty()) return;
    min_x = std::min(min_x, other.min_x);
    min_y = std::min(min_y, other.min_y);
    max_x = std::max(max_x, other.max_x);
    max_y = std::max(max_y, other.max_y);
}

bool BBox::is_empty() const {
    return min_x > max_x || min_y > max_y;
}

int64_t signed_area_2x(const Ring& ring) noexcept {
    const size_t count = ring.size();
    if (count < 3u) return 0;

    // R3c rebased shoelace: every term is a cross product of two vectors from
    // ring[0], so the operands are LOCAL differences, not absolute
    // coordinates. With |coord| bounded by 2^29 the differences fit in 2^30,
    // each product in 2^60, and the running sum keeps two spare bits inside
    // int64 -- which is why the bound is 2^29 and not 2^30 (a cross product
    // is a DIFFERENCE of two products, costing one bit more than a product).
    // The sum is taken in uint64 (modulo 2^64): inside the bound it is the
    // exact signed area; past it (the reader accepts larger coordinates) it
    // is the same wrapped value signed int64 would give, but without the
    // undefined behaviour of a signed overflow.
    const uint64_t ox = static_cast<uint64_t>(ring[0].x);
    const uint64_t oy = static_cast<uint64_t>(ring[0].y);

    uint64_t total = 0;
    for (size_t i = 1; i + 1 < count; ++i) {
        const uint64_t ax = static_cast<uint64_t>(ring[i].x) - ox;
        const uint64_t ay = static_cast<uint64_t>(ring[i].y) - oy;
        const uint64_t bx = static_cast<uint64_t>(ring[i + 1].x) - ox;
        const uint64_t by = static_cast<uint64_t>(ring[i + 1].y) - oy;
        total += ax * by - ay * bx;
    }
    return static_cast<int64_t>(total);
}

bool is_collinear(const Ring& ring) noexcept {
    if (ring.size() < 3) return true;
    const Point& a = ring.front();
    // Compare reduced integer directions. Unsigned subtraction gives the
    // exact magnitude even across the full int64 coordinate range, without
    // overflowing a determinant or using a floating-point predicate.
    uint64_t ux = 0, uy = 0;
    bool slope_sign = false, have_direction = false;
    for (const auto& b : ring) {
        const uint64_t dx = b.x >= a.x ? uint64_t(b.x) - uint64_t(a.x) : uint64_t(a.x) - uint64_t(b.x);
        const uint64_t dy = b.y >= a.y ? uint64_t(b.y) - uint64_t(a.y) : uint64_t(a.y) - uint64_t(b.y);
        const uint64_t divisor = std::gcd(dx, dy);
        if (!divisor) continue;
        const bool sign = dx && dy && ((b.x >= a.x) == (b.y >= a.y));
        if (!have_direction) {
            ux = dx / divisor; uy = dy / divisor;
            slope_sign = sign; have_direction = true;
        } else if (ux != dx / divisor || uy != dy / divisor || slope_sign != sign) {
            return false;
        }
    }
    return true;
}

bool is_clockwise(const Ring& ring) noexcept {
    // Cartesian convention: counter-clockwise is positive area, so a
    // clockwise ring is strictly negative. A degenerate ring (zero area) is
    // reported as not clockwise; callers that care must reject it first.
    return signed_area_2x(ring) < 0;
}

void strip_duplicates(Ring& ring, bool is_closed_path) {
    // Behaviour copied from Clipper2's StripDuplicates (clipper.core.h):
    // collapse runs of equal adjacent points, then, for a closed path, drop a
    // trailing point that repeats the first. Reimplemented on our own Point so
    // that no Clipper2 header is required.
    if (ring.empty()) return;

    ring.erase(std::unique(ring.begin(), ring.end()), ring.end());

    if (is_closed_path) {
        while (ring.size() > 1u && ring.back() == ring.front()) {
            ring.pop_back();
        }
    }
}

} // namespace davinci::common
