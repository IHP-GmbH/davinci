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

#include "bridge/edge_length.hpp"

#include "api/edge_set.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace davinci::bridge {

namespace {

// Edges per block read from the cache: 16 B each, so 1 MiB.
constexpr size_t kBlockEdges = size_t{1} << 16;

using U = __uint128_t;

// Restoring integer square root. An int32 endpoint difference can span
// UINT32_MAX, so two squared differences require 65 bits, independent of
// the absolute placement coordinates. The resulting length fits int64.
int64_t integer_sqrt(U value) {
    U root = 0, bit = U{1} << 126;
    while (bit > value) bit >>= 2;
    while (bit) {
        if (value >= root + bit) {
            value -= root + bit;
            root = (root >> 1) + bit;
        } else root >>= 1;
        bit >>= 2;
    }
    return static_cast<int64_t>(root);
}

// An edge's length in dbu, rounded to the nearest integer: with r = isqrt(len2) the root
// lies in [r, r + 1) and rounds up exactly when len2 - r*r > r (no tie is possible).
int64_t rounded_length(int64_t dx, int64_t dy) {
    const U squared = U(__int128(dx) * dx) + U(__int128(dy) * dy);
    const int64_t root = integer_sqrt(squared);
    return root + (squared - U(root) * root > U(root) ? 1 : 0);
}

// Whether `window` keeps a live edge of rounded length `length`.
bool window_keeps(const LengthWindow& window, int64_t length) {
    bool inside = true;
    if (window.has_lo) {
        inside = inside && length >= window.lo;
    }
    if (window.has_hi) {
        inside = inside && (window.hi_inclusive ? length <= window.hi : length < window.hi);
    }
    return window.negate ? !inside : inside;
}

}  // namespace

bool edge_rows_by_length(api::EdgeSet& set, const LengthWindow& window,
                         std::vector<int64_t>& rows) {
    rows.clear();
    const size_t total = set.size();
    if (total == 0) {
        return true;
    }
    set.finalize_writes();
    const std::string path = set.path();
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        throw std::runtime_error("edge length: cannot open edge cache " + path);
    }
    // THE CACHE IS READ IN BLOCKS, never whole: the filter needs one edge at a time, and a
    // whole read held 16 B per edge for an answer of 8 B per KEPT edge.
    std::vector<int32_t> block(kBlockEdges * 4u);
    size_t position = 0;
    while (position < total) {
        const size_t want = std::min(kBlockEdges, total - position);
        const size_t got = std::fread(block.data(), sizeof(int32_t), want * 4u, file);
        if (got != want * 4u) {
            std::fclose(file);
            throw std::runtime_error("edge length: short read from edge cache " + path);
        }
        for (size_t e = 0; e < want; ++e) {
            const int32_t* edge = block.data() + 4 * e;
            const int64_t dx = static_cast<int64_t>(edge[2]) - edge[0];
            const int64_t dy = static_cast<int64_t>(edge[3]) - edge[1];
            // A point has length 0; it takes part only when the window says points are live.
            const bool live = dx != 0 || dy != 0 || window.points_live;
            if (live && window_keeps(window, rounded_length(dx, dy))) {
                rows.push_back(static_cast<int64_t>(position + e));
            }
        }
        position += want;
    }
    std::fclose(file);
    return true;
}

}  // namespace davinci::bridge
