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
#include "table.hpp"

#include <algorithm>
#include <cstring>

namespace davinci::port::arrays {

void bind_buffer(StoreColumn& target, const std::shared_ptr<p8::Buffer>& buffer) {
    constexpr unsigned widths[] = {1, 1, 4, 4, 8, 8, 8, 1, 2, 2};
    constexpr char formats[] = "?BiIqQdbhH";
    target.own(buffer);
    target.data = buffer->data();
    target.count = buffer->size;
    target.width = widths[buffer->type];
    target.stride = target.width;
    target.format = formats[buffer->type];
}

EdgeIssue edge_schema(const EdgeField* fields) noexcept {
    if (!std::all_of(fields + 1, fields + 5, [](auto f) { return f.same_rows; }))
        return EdgeIssue::Length;
    if (fields[0].type != p8::I64) return EdgeIssue::PolygonId;
    const auto width = fields[1].type;
    if ((width != p8::I32 && width != p8::I64) ||
        !std::all_of(fields + 2, fields + 5, [width](auto f) { return f.type == width; }))
        return EdgeIssue::Coordinates;
    return EdgeIssue::Valid;
}

static int format_type(const char* format, std::size_t width) noexcept {
    if (!format) return -1;
    if (*format == '@' || *format == '=') ++format;
    if (!*format || format[1]) return -1;
    switch (*format) {
    case '?': return p8::Bool;
    case 'b': return p8::I8;
    case 'B': return p8::U8;
    case 'h': return p8::I16;
    case 'H': return p8::U16;
    case 'i': return p8::I32;
    case 'I': return p8::U32;
    case 'l': return width == 4 ? p8::I32 : p8::I64;
    case 'L': return width == 4 ? p8::U32 : p8::U64;
    case 'q': return p8::I64;
    case 'Q': return p8::U64;
    case 'd': return p8::F64;
    default: return -1;
    }
}

p8::Column stored_view(const StoreColumn& col) {
    return {col.data, col.count, col.stride, format_type(col.format.c_str(), col.width)};
}

namespace {
bool scalar_at(p8::Column col, int64_t index, BoxScalar& value) {
    const auto row = index < 0 ? index + col.size : index;
    if (col.type < 0 || row < 0 || row >= col.size) return false;
    value.type = col.type;
    if (col.type == p8::F64) {
        value.real = col.real(row);
    } else if (col.type == p8::U64) {
        const auto* data = static_cast<const std::byte*>(col.data) + row * col.stride;
        std::memcpy(&value.positive, data, sizeof(value.positive));
    } else {
        value.integer = col.integer(row);
        if (col.type == p8::Bool) value.integer = value.integer != 0;
    }
    return true;
}

template<class ReadColumn>
bool read_box(ReadColumn column, int64_t index, BoxRow& box) {
    BoxScalar has;
    if (!scalar_at(column(4), index, has)) return false;
    box.present = has.integer || has.positive || has.real != 0;
    if (box.present) {
        for (unsigned i = 0; i < 4; ++i) {
            if (!scalar_at(column(i), index, box.corners[i])) return false;
        }
    }
    return true;
}

}  // namespace

bool bbox_at(const owners::StoredTable& table, int64_t index, BoxRow& box) {
    // The binding holds the GIL across this scalar lookup and slot changes.
    return read_box([&table](unsigned field) {
        const auto slot = table.column(field);
        return slot && slot->private_header ? stored_view(*slot) : p8::Column{nullptr, 0, 0, -1};
    }, index, box);
}

bool bbox_at(const p8::Column* columns, int64_t index, BoxRow& box) {
    return read_box([columns](unsigned field) { return columns[field]; }, index, box);
}

}  // namespace davinci::port::arrays
