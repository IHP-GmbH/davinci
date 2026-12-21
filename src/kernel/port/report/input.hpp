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

#include "port/owners/store_payload.hpp"
#include "port/p4/pair_payload.hpp"
#include "port/p8/columns.hpp"

#include <algorithm>
#include <ranges>

namespace davinci::port::report {

inline bool owns_generated(const owners::StoredPayload& owner) noexcept {
    return !owner.original.value.load();
}

inline bool flat_generated_rows(const owners::StoredPayload& owner) noexcept {
    return !owner.deep_rows.load();
}

inline void check_ids(p8::Column ids, int64_t size) {
    if (std::ranges::any_of(std::views::iota(int64_t{0}, ids.size), [&](int64_t i) {
            const auto id = ids.integer(i);
            return id < 0 || id >= size;
        }))
        throw std::out_of_range("column row outside bounds");
}

inline p8::Buffers pair_columns(const p4::PairPayload& owner, int64_t count, int type,
                                p8::Column rows, bool subset) {
    const auto* block = static_cast<const std::byte*>(owner.packed_data());
    const int64_t width = type == p8::I32 ? 4 : 8;
    p8::Buffers fields;
    fields.reserve(9);
    for (size_t i = 0; i < 8; ++i) {
        const p8::Column column{count ? block + i * count * width : nullptr, count, width, type};
        fields.push_back(p8::convert(column, type, rows, subset));
    }
    if (owner.has_symmetric()) {
        const p8::Column flags{owner.symmetry_data(), count, 1, p8::Bool};
        fields.push_back(p8::convert(flags, p8::U8, rows, subset));
    } else {
        fields.push_back(p8::sequence(subset ? rows.size : count, p8::U8, 0, false));
    }
    return fields;
}

// Each projected row owns exactly two adjacent points. Restore source-row order
// with one stable permutation shared by all four endpoint columns and the properties.
inline p8::Buffers ordered_endpoints(p8::Column x, p8::Column y, p8::Column sources) {
    auto order = p8::stable_order(sources);
    const auto rows = p8::buffer_column(*order);
    const auto endpoint = [&](p8::Column c, int side) {
        if (c.size / 2 != sources.size || c.size % 2)
            throw std::invalid_argument("projected edges need two vertices per row");
        if (c.size) c.data = static_cast<const std::byte*>(c.data) + side * c.stride;
        c.size /= 2;
        c.stride *= 2;
        return p8::convert(c, c.type, rows, true);
    };
    return {endpoint(x, 0), endpoint(y, 0), endpoint(x, 1), endpoint(y, 1),
            std::move(order)};
}

} // namespace davinci::port::report
