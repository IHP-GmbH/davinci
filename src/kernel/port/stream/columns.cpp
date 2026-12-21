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

#include "port/stream/columns.hpp"

#include <bit>
#include <cstring>
#include <type_traits>

namespace davinci::port::stream {
namespace {

template<class T>
T word_at(const unsigned char* address, bool swapped) noexcept {
    std::make_unsigned_t<T> word;
    std::memcpy(&word, address, sizeof(word));
    if (swapped) {
        if constexpr (sizeof(T) == 2) word = __builtin_bswap16(word);
        if constexpr (sizeof(T) == 4) word = __builtin_bswap32(word);
        if constexpr (sizeof(T) == 8) word = __builtin_bswap64(word);
    }
    return std::bit_cast<T>(word);
}

template<class Input, class Output>
void cast_column(StreamColumn source, Output* out) noexcept {
    #pragma omp simd
    for (std::int64_t i = 0; i < source.count; ++i) {
        out[i] = static_cast<Output>(word_at<Input>(source.data + i * source.stride, source.swapped));
    }
}

template<class Output>
void write_column(StreamColumn source, Output* out) noexcept {
    if (!source.swapped && source.width == sizeof(Output) && source.stride == sizeof(Output)) {
        std::memcpy(out, source.data, source.count * sizeof(Output));
        return;
    }
    switch (source.width) {
    case 1:
        if (source.is_unsigned) cast_column<std::uint8_t>(source, out);
        else cast_column<std::int8_t>(source, out);
        break;
    case 2:
        if (source.is_unsigned) cast_column<std::uint16_t>(source, out);
        else cast_column<std::int16_t>(source, out);
        break;
    case 4:
        if (source.is_unsigned) cast_column<std::uint32_t>(source, out);
        else cast_column<std::int32_t>(source, out);
        break;
    case 8:
        // An unsigned 64-bit size becomes the signed word with the same bits.
        cast_column<std::int64_t>(source, out);
        break;
    }
}

}  // namespace

Result StreamColumn::range(Field field) const noexcept {
    if (width != 8 || !count) return {};
    return check_range({data, stride, count}, field, is_unsigned, swapped);
}

void StreamColumn::copy_to(std::size_t output_width, void* out) const noexcept {
    if (!count) return;
    if (output_width == sizeof(std::int8_t)) write_column(*this, static_cast<std::int8_t*>(out));
    else if (output_width == sizeof(std::int16_t)) write_column(*this, static_cast<std::int16_t*>(out));
    else if (output_width == sizeof(std::int32_t)) write_column(*this, static_cast<std::int32_t*>(out));
    else write_column(*this, static_cast<std::int64_t*>(out));
}

void StreamBuffer::assign(StreamColumn source, std::size_t width) {
    static constexpr std::int64_t empty = 0;
    if (!source.count) {
        data_ = &empty;
        return;
    }
    if (!source.swapped && !source.is_unsigned && source.width == width &&
        (source.count == 1 || source.stride == static_cast<std::ptrdiff_t>(width)) &&
        reinterpret_cast<std::uintptr_t>(source.data) % width == 0) {
        data_ = source.data;
        return;
    }
    if (width == 4) {
        narrow_ = std::make_unique_for_overwrite<std::int32_t[]>(source.count);
        write_column(source, narrow_.get());
        data_ = narrow_.get();
    } else {
        wide_ = std::make_unique_for_overwrite<std::int64_t[]>(source.count);
        write_column(source, wide_.get());
        data_ = wide_.get();
    }
}

Result StreamBuffer::sizes(std::int64_t count, std::int64_t vertices) const noexcept {
    return check_sizes({static_cast<const std::int64_t*>(data_), count}, vertices);
}

void fill64(std::vector<std::int64_t>& out, StreamColumn source) {
    if (!source.count) {
        out.clear();
        return;
    }
    if (!source.swapped && source.width == sizeof(std::int64_t) &&
        source.stride == sizeof(std::int64_t) &&
        reinterpret_cast<std::uintptr_t>(source.data) % alignof(std::int64_t) == 0 &&
        !source.is_unsigned) {
        const auto* first = reinterpret_cast<const std::int64_t*>(source.data);
        out.assign(first, first + source.count);
    } else {
        out.resize(source.count);
        write_column(source, out.data());
    }
}

void copy64(const std::vector<std::int64_t>& values, std::int64_t* out) noexcept {
    if (!values.empty()) std::memcpy(out, values.data(), values.size() * sizeof(*out));
}

void release64(std::vector<std::int64_t>& values) noexcept {
    std::vector<std::int64_t>().swap(values);
}

}  // namespace davinci::port::stream
