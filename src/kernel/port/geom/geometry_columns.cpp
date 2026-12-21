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

#include "port/geom/geometry_columns.hpp"
#include "bridge/rings.hpp"
#include "hier/index.hpp"

#include <algorithm>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace davinci::port::geom {

namespace {
// NumPy permits a contiguous array to begin at an unaligned byte offset.
template<class T>
T read_at(const T* values, size_t index) {
    T value;
    std::memcpy(&value, reinterpret_cast<const char*>(values) + index * sizeof(T), sizeof(T));
    return value;
}
}

bool fits_i32(const int64_t* values, size_t n) {
    return std::ranges::all_of(std::views::iota(size_t{0}, n), [&](size_t i) {
        const int64_t v = read_at(values, i);
        return v >= INT32_MIN && v <= INT32_MAX;
    });
}

void copy_i32(const int64_t* values, size_t n, int32_t* target) {
    std::ranges::transform(std::views::iota(size_t{0}, n), target, [&](size_t i) {
        return static_cast<int32_t>(read_at(values, i));
    });
}

bool copy_u32(const int64_t* values, size_t n, uint32_t* target) {
    const std::span column(values, n);
    if (!std::all_of(column.begin(), column.end(), [](int64_t v) {
        return v >= 0 && v <= UINT32_MAX;
    })) return false;
    std::copy(column.begin(), column.end(), target);
    return true;
}

void copy_bytes(const int64_t* values, size_t n, uint8_t* target, bool boolean) {
    const std::span column(values, n);
    if (boolean) {
        std::transform(column.begin(), column.end(), target, [](int64_t v) { return v != 0; });
    } else {
        std::copy(column.begin(), column.end(), target);
    }
}

bool indices_below(const uint32_t* values, size_t n, int64_t limit) {
    return std::ranges::all_of(std::views::iota(size_t{0}, n), [&](size_t i) {
        return read_at(values, i) < limit;
    });
}

void mark_rows(const int64_t* rows, size_t n, std::vector<uint8_t>& mask) {
    const auto ids = std::views::iota(size_t{0}, n);
    if (std::ranges::any_of(ids, [&](size_t i) {
            const auto row = read_at(rows, i);
            return row < 0 || static_cast<uint64_t>(row) >= mask.size();
        })) throw std::out_of_range("edge row outside its owner");
    std::ranges::for_each(ids, [&](size_t i) { mask[read_at(rows, i)] = 1; });
}

FrameLengths frame_lengths(const std::vector<bridge::RingStream>& streams) {
    return std::accumulate(streams.begin(), streams.end(), FrameLengths{},
        [](FrameLengths total, const auto& frame) {
            return FrameLengths{total.vertices + frame.x.size(), total.rings + frame.sizes.size()};
        });
}

template<class Coord>
static void gather_frames_to(std::vector<bridge::RingStream>& streams, const std::vector<int64_t>& frames,
                             Coord* x, Coord* y, int64_t* sizes, int64_t* owners) {
    size_t f = 0;
    std::for_each(streams.begin(), streams.end(), [&](auto& stream) {
        if (!stream.x.empty()) {
            x = std::copy(stream.x.begin(), stream.x.end(), x);
            y = std::copy_n(stream.y.begin(), stream.x.size(), y);
        }
        if (!stream.sizes.empty()) {
            sizes = std::copy(stream.sizes.begin(), stream.sizes.end(), sizes);
            owners = std::fill_n(owners, stream.sizes.size(), frames[f]);
        }
        ++f;
        stream = bridge::RingStream{};
    });
}

void gather_frames(std::vector<bridge::RingStream>& streams, const std::vector<int64_t>& frames,
                   int64_t* x, int64_t* y, int64_t* sizes, int64_t* owners) {
    gather_frames_to(streams, frames, x, y, sizes, owners);
}

void gather_frames(std::vector<bridge::RingStream>& streams, const std::vector<int64_t>& frames,
                   int32_t* x, int32_t* y, int64_t* sizes, int64_t* owners) {
    gather_frames_to(streams, frames, x, y, sizes, owners);
}

// Both buffers contain packed x0/y0/x1/y1 records; copy object representations.
static_assert(std::is_trivially_copyable_v<hier::Box> && std::is_standard_layout_v<hier::Box>);
static_assert(sizeof(hier::Box) == 4 * sizeof(int64_t));
static_assert(offsetof(hier::Box, x0) == 0 && offsetof(hier::Box, y0) == sizeof(int64_t) &&
              offsetof(hier::Box, x1) == 2 * sizeof(int64_t) && offsetof(hier::Box, y1) == 3 * sizeof(int64_t));

void import_boxes(const int64_t* rows, size_t n, std::vector<::davinci::hier::Box>& boxes) {
    boxes.resize(n);
    if (n) std::memcpy(static_cast<void*>(boxes.data()), rows, n * sizeof(hier::Box));
}

void export_boxes(const std::vector<::davinci::hier::Box>& boxes, int64_t* rows) {
    if (!boxes.empty()) std::memcpy(rows, boxes.data(), boxes.size() * sizeof(hier::Box));
}

std::shared_ptr<p8::Buffer> gather_column(const int64_t* source, int64_t n, const int64_t* rows, int64_t count) {
    const p8::Column values{source, n, sizeof(int64_t), p8::I64};
    const p8::Column indices{rows, count, sizeof(int64_t), p8::I64};
    try {
        return p8::convert(values, p8::I64, indices, true);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument("row index outside column");
    }
}

std::shared_ptr<p8::Buffer> query_flags(const std::vector<uint8_t>& flags, const p8::Buffer& inverse) {
    const p8::Column values{flags.data(), static_cast<int64_t>(flags.size()), 1, p8::U8};
    const p8::Column indices{inverse.words.data(), inverse.size, sizeof(int64_t), p8::I64};
    return p8::convert(values, p8::U8, indices, true);
}

void point_windows(int64_t* starts, int64_t* sizes, size_t n) {
    if (!n) return;
    std::iota(starts, starts + n, int64_t{0});
    std::fill_n(sizes, n, 1);
}

int64_t implicit_count(const int64_t* sizes, size_t n) {
    const auto rows = std::views::iota(size_t{0}, n);
    return std::accumulate(rows.begin(), rows.end(), int64_t{0}, [&](int64_t total, size_t row) {
        const int64_t size = read_at(sizes, row);
        if (size < 0 || size > INT64_MAX - total) throw std::invalid_argument("invalid implicit edge count");
        return total + size;
    });
}

void implicit_positions(const int64_t* first, size_t starts, const int64_t* sizes, size_t windows,
                        const int64_t* picked, size_t count, int64_t* out) {
    const auto selected = std::span(picked, count);
    size_t row = 0;
    int64_t offset = 0;
    std::transform(selected.begin(), selected.end(), out, [&](int64_t position) {
        while (row < windows) {
            const int64_t size = read_at(sizes, row);
            if (position - offset < size) break;
            offset += size;
            ++row;
        }
        if (row >= windows || row >= starts)
            throw std::out_of_range("implicit edge outside its windows");
        const int64_t start = read_at(first, row);
        if (start < 0) throw std::invalid_argument("negative implicit edge start");
        int64_t index;
        if (__builtin_add_overflow(start, position - offset, &index))
            throw std::overflow_error("implicit edge position exceeds int64");
        return index;
    });
}

}
