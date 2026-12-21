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

#include "port/stream/admission.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace davinci::port::stream {
namespace {

template <class T>
T load(const unsigned char* address) noexcept {
    T value;
    std::memcpy(&value, address, sizeof(value));
    return value;
}

std::int64_t size_at(SizeColumn sizes, std::int64_t i) noexcept {
    return load<std::int64_t>(reinterpret_cast<const unsigned char*>(sizes.data) + i * sizeof(std::int64_t));
}

template <class Word>
void write_flags(StridedColumn input, Word mask, std::uint8_t* flags) noexcept {
    #pragma omp simd
    for (std::int64_t i = 0; i < input.count; ++i) {
        flags[i] = (load<Word>(input.data + i * input.stride) & mask) != 0;
    }
}

}  // namespace

Result check_range(StridedColumn words, Field field, bool is_unsigned, bool swapped) noexcept {
    constexpr std::int64_t limit = std::int64_t{1} << 60;
    bool outside = false;
    #pragma omp simd reduction(||:outside)
    for (std::int64_t i = 0; i < words.count; ++i) {
        const auto raw = load<std::uint64_t>(words.data + i * words.stride);
        const auto bits = swapped ? __builtin_bswap64(raw) : raw;
        const auto value = std::bit_cast<std::int64_t>(bits);
        const bool beyond_signed = value > limit || value < -limit;
        outside |= is_unsigned ? bits > limit : beyond_signed;
    }
    return {outside ? Failure::coordinate : Failure::none, field};
}

Result check_sizes(SizeColumn sizes, std::int64_t vertices) noexcept {
    bool negative = false;
    std::int64_t maximum = 0;
    unsigned __int128 total = 0;
    #pragma omp simd reduction(||:negative) reduction(max:maximum) reduction(+:total)
    for (std::int64_t i = 0; i < sizes.count; ++i) {
        const auto value = size_at(sizes, i);
        negative |= value < 0;
        maximum = std::max(maximum, value);
        total += static_cast<std::uint64_t>(value);
    }
    if (negative) return {Failure::negative_size, Field::sizes};
    if (maximum > vertices) return {Failure::large_size, Field::sizes, static_cast<std::uint64_t>(maximum)};
    if (total != static_cast<std::uint64_t>(vertices)) {
        return {Failure::total, Field::sizes, static_cast<std::uint64_t>(total),
                static_cast<std::uint64_t>(total >> 64)};
    }
    return {};
}

bool tiles(SizeColumn sizes, std::int64_t nx, std::int64_t ny) noexcept {
    return nx == ny && check_sizes(sizes, nx).failure == Failure::none;
}

void mirror_flags(StridedColumn input, int item_bytes, bool floating, bool swapped,
                  std::uint8_t* flags) noexcept {
    // Integers use every bit. For IEEE binary16/32/64, clear only the sign bit
    // so both zeros compare equal and all NaNs compare unequal to zero.
    const auto sign = swapped ? 7 : item_bytes * 8 - 1;
    const auto mask = floating ? ~(std::uint64_t{1} << sign) : ~std::uint64_t{0};
    switch (item_bytes) {
        case 1: write_flags<std::uint8_t>(input, mask, flags); break;
        case 2: write_flags<std::uint16_t>(input, mask, flags); break;
        case 4: write_flags<std::uint32_t>(input, mask, flags); break;
        case 8: write_flags<std::uint64_t>(input, mask, flags); break;
    }
}

}  // namespace davinci::port::stream
