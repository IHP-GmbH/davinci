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

#include "port/p8/columns.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace davinci::bridge { struct RingStream; }
namespace davinci::hier { struct Box; }

namespace davinci::port::geom {

bool fits_i32(const int64_t* values, size_t n);
void copy_i32(const int64_t* values, size_t n, int32_t* target);
bool copy_u32(const int64_t* values, size_t n, uint32_t* target);
void copy_bytes(const int64_t* values, size_t n, uint8_t* target, bool boolean);
bool indices_below(const uint32_t* values, size_t n, int64_t limit);
void mark_rows(const int64_t* rows, size_t n, std::vector<uint8_t>& mask);

struct FrameLengths {
    size_t vertices = 0, rings = 0;
};
FrameLengths frame_lengths(const std::vector<bridge::RingStream>& streams);
void gather_frames(std::vector<bridge::RingStream>& streams, const std::vector<int64_t>& frames,
                   int64_t* x, int64_t* y, int64_t* sizes, int64_t* owners);
void gather_frames(std::vector<bridge::RingStream>& streams, const std::vector<int64_t>& frames,
                   int32_t* x, int32_t* y, int64_t* sizes, int64_t* owners);
void import_boxes(const int64_t* rows, size_t n, std::vector<::davinci::hier::Box>& boxes);
void export_boxes(const std::vector<::davinci::hier::Box>& boxes, int64_t* rows);

std::shared_ptr<p8::Buffer> gather_column(const int64_t* source, int64_t n, const int64_t* rows, int64_t count);
std::shared_ptr<p8::Buffer> query_flags(const std::vector<uint8_t>& flags, const p8::Buffer& inverse);
void point_windows(int64_t* starts, int64_t* sizes, size_t n);
int64_t implicit_count(const int64_t* sizes, size_t n);
void implicit_positions(const int64_t* first, size_t starts, const int64_t* sizes, size_t windows,
                        const int64_t* picked, size_t count, int64_t* out);

// A buffer stride is in bytes and can be negative, zero, or unaligned.
template<class In, class Out>
void copy_strided(const In* data, ptrdiff_t stride, size_t n, std::vector<Out>& out) {
    out.resize(n);
    const auto* bytes = reinterpret_cast<const char*>(data);
    #pragma omp simd
    for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        In value;
        std::memcpy(&value, bytes + i * stride, sizeof(In));
        out[i] = static_cast<Out>(value);
    }
}

}
