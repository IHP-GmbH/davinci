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

#include "port/p7/measures.hpp"
#include "bridge/rings.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace davinci::port::p7 {
namespace {
void validate(const std::vector<api::PolygonSet*>& parts, const std::vector<i64>& signs) {
    if (parts.size() != signs.size()) throw std::invalid_argument("signed region counts differ");
    for (std::size_t i = 0; i < parts.size(); ++i)
        if (!parts[i] || (signs[i] != -1 && signs[i] != 1))
            throw std::invalid_argument("signed regions require a handle and a unit sign");
}
}

std::string signed_area(const std::vector<api::PolygonSet*>& parts, const std::vector<i64>& signs) {
    validate(parts, signs);
    __int128 total = 0;
    // Each area fits int64 and signs are unit; even the maximum vector
    // length cannot overflow this accumulator. Keep each part's refusal.
    for (std::size_t i = 0; i < parts.size(); ++i) {
        i64 area;
        if (!bridge::exact_area_dbu2(*parts[i], area)) return {};
        total += static_cast<__int128>(signs[i])*area;
    }
    const bool negative = total < 0;
    if (negative) total = -total;
    std::string out;
    do { out.push_back('0'+total%10); total /= 10; } while (total);
    if (negative) out.push_back('-');
    std::reverse(out.begin(), out.end());
    return out;
}

bool signed_windows(const std::vector<api::PolygonSet*>& parts, const std::vector<i64>& signs,
                     const bridge::WindowGrid& grid, std::vector<i64>& out) {
    validate(parts, signs);
    out.clear();
    if (parts.empty()) return false;
    std::vector<i64> window;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (!bridge::window_twice_areas(*parts[i], grid, window)) { out.clear(); return false; }
        if (!i) out.resize(window.size());
        const bool positive = signs[i] > 0;
        // Match the old int64 array arithmetic modulo 2^64, rather than
        // introducing signed overflow or a new refusal for the final sum.
        #pragma omp parallel for schedule(static)
        for (i64 j = 0; j < static_cast<i64>(window.size()); ++j) {
            auto a = std::bit_cast<std::uint64_t>(out[j]);
            auto b = std::bit_cast<std::uint64_t>(window[j]);
            out[j] = std::bit_cast<i64>(positive ? a+b : a-b);
        }
    }
    return true;
}
}  // namespace davinci::port::p7
