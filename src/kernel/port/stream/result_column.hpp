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

#include "../core/hierarchy/owner_view.hpp"

namespace davinci::port::stream {

// The vector's allocation stays fixed from publication to the last consumer.
template<class T>
hierarchy::TypedSpan take_result(std::vector<T>& values) {
    auto owner = std::make_shared<std::vector<T>>(std::move(values));
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
        owner, std::span(*owner));
}

inline hierarchy::TypedSpan take_mask(std::vector<uint8_t>& flags) {
    auto owner = std::make_shared<std::vector<uint8_t>>(std::move(flags));
    static_assert(sizeof(bool) == sizeof(uint8_t));
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(
        owner, std::span(reinterpret_cast<bool*>(owner->data()), owner->size()));
}

}  // namespace davinci::port::stream
