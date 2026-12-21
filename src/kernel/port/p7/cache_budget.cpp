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

#include "port/p7/cache_budget.hpp"

#include <limits>

namespace davinci::port::p7 {

std::pair<std::uint64_t, std::uint64_t> region_bytes(std::uint64_t vertices,
                                                     std::uint64_t polygons) noexcept {
    using Wide = unsigned __int128;
    const Wide size = 16 * Wide(vertices) + 64 * Wide(polygons);
    return {static_cast<std::uint64_t>(size >> 64), static_cast<std::uint64_t>(size)};
}

bool CacheBudget::charge(std::uint64_t size) noexcept {
    return keep_if_fits(size, std::numeric_limits<std::uint64_t>::max());
}

bool CacheBudget::discharge(std::uint64_t size) noexcept {
    if (size > bytes_) return false;
    bytes_ -= size;
    return true;
}

bool CacheBudget::keep_if_fits(std::uint64_t size, std::uint64_t limit) noexcept {
    if (bytes_ > limit || size > limit - bytes_) return false;
    bytes_ += size;
    return true;
}

bool CacheOrder::newest(std::size_t& position) noexcept {
    if (begin_ == end_) return false;
    position = --end_;
    return true;
}

bool CacheOrder::oldest(std::size_t& position) noexcept {
    if (begin_ == end_) return false;
    position = begin_++;
    return true;
}

bool CacheOrder::oldest_over(const CacheBudget& held, std::uint64_t limit,
                             std::size_t& position) noexcept {
    return !held.within(limit) && oldest(position);
}

}  // namespace davinci::port::p7
