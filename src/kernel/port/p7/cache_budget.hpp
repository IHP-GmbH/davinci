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

#include <cstddef>
#include <cstdint>
#include <utility>

namespace davinci::port::p7 {

// High and low words of the byte estimate from the two native region counts.
std::pair<std::uint64_t, std::uint64_t> region_bytes(std::uint64_t vertices,
                                                     std::uint64_t polygons) noexcept;

// One walk's accounting. The owner decides whether a release actually happened.
class CacheBudget {
public:
    std::uint64_t bytes() const noexcept { return bytes_; }
    // Newest-first walks charge affordable entries immediately and charge a pin on refusal.
    bool keep_if_fits(std::uint64_t size, std::uint64_t limit) noexcept;
    bool charge(std::uint64_t size) noexcept;

    // Oldest-first walks start with the published total and debit each live victim.
    bool within(std::uint64_t limit) const noexcept { return bytes_ <= limit; }
    bool discharge(std::uint64_t size) noexcept;

private:
    std::uint64_t bytes_ = 0;
};

// Positions in the owner's one snapshot. A release can change the next live
// charge, so each walk resumes only after the owner has finished that release.
class CacheOrder {
public:
    explicit CacheOrder(std::size_t count = 0) noexcept : end_(count) {}
    bool newest(std::size_t& position) noexcept;
    bool oldest(std::size_t& position) noexcept;
    bool oldest_over(const CacheBudget& held, std::uint64_t limit, std::size_t& position) noexcept;

private:
    std::size_t begin_ = 0;
    std::size_t end_;
};

}  // namespace davinci::port::p7
