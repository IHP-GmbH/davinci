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

#include "port/stream/admission.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace davinci::port::stream {

// The stride is in bytes. External integer columns can be unaligned or byte-swapped.
struct StreamColumn {
    const unsigned char* data = nullptr;
    std::int64_t count = 0;
    std::ptrdiff_t stride = 0;
    std::size_t width = 0;
    bool is_unsigned = false;
    bool swapped = false;
    bool writable = false;

    Result range(Field field) const noexcept;
    void copy_to(std::size_t output_width, void* out) const noexcept;
};

class StreamBuffer {
public:
    void assign(StreamColumn source, std::size_t width);
    const void* data() const noexcept { return data_; }
    Result sizes(std::int64_t count, std::int64_t vertices) const noexcept;

private:
    std::unique_ptr<std::int32_t[]> narrow_;
    std::unique_ptr<std::int64_t[]> wide_;
    const void* data_ = nullptr;
};

void fill64(std::vector<std::int64_t>& out, StreamColumn source);
void copy64(const std::vector<std::int64_t>& values, std::int64_t* out) noexcept;
void release64(std::vector<std::int64_t>& values) noexcept;

}  // namespace davinci::port::stream
