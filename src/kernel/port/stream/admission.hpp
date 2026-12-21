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

namespace davinci::port::stream {

// Borrowed array storage. Integer coordinates can be reversed, broadcast, unaligned,
// or foreign-endian before conversion to the consumer's coordinate width.
struct StridedColumn {
    const unsigned char* data;
    std::ptrdiff_t stride;
    std::int64_t count;
};

struct SizeColumn {
    const std::int64_t* data;
    std::int64_t count;
};

enum class Field { x, y, sizes };
enum class Failure { none, coordinate, negative_size, large_size, total };

struct Result {
    Failure failure{};
    Field field{};
    std::uint64_t low{};
    std::uint64_t high{};
};

// Called only for eight-byte coordinates. Narrow integers always fit the window.
Result check_range(StridedColumn words, Field field, bool is_unsigned, bool swapped) noexcept;
Result check_sizes(SizeColumn sizes, std::int64_t vertices) noexcept;

// Each nonnegative ring covers part of the exact vertex count.
bool tiles(SizeColumn sizes, std::int64_t nx, std::int64_t ny) noexcept;

// One byte per nonzero input. Floating zero has two representations.
void mirror_flags(StridedColumn input, int item_bytes, bool floating, bool swapped,
                  std::uint8_t* flags) noexcept;

}  // namespace davinci::port::stream
