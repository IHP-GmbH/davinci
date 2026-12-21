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

#include "../../../core/hierarchy/owner_view.hpp"

namespace davinci::port::p2 {

// Each published span owns just its column, even if its siblings are released.
template<class T>
hierarchy::TypedSpan own_column(std::vector<T>&& values, bool readonly = false) {
    struct Column {
        hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 1};
        std::vector<T> values;
    };
    auto col = std::make_shared<Column>();
    col->values = std::move(values);
    hierarchy::OwnerToken owner(std::shared_ptr<const hierarchy::OwnerGeneration>(col, &col->generation));
    if (readonly) return hierarchy::TypedSpan::from_buffer(std::move(owner), std::span<const T>(col->values));
    return hierarchy::TypedSpan::from_column(std::move(owner), col->values);
}

// Transfer an lvalue produced by a kernel into an ABI span without copying it.
template<class T>
hierarchy::TypedSpan take_column(std::vector<T>& values, bool readonly = false) {
    return own_column(std::move(values), readonly);
}

// The placement kernel fills the entire answer, including every source index.
template<class T>
hierarchy::TypedSpan allocate_column(size_t count, T*& data) {
    struct Column {
        hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 1};
        std::unique_ptr<T[]> values;
    };
    auto col = std::make_shared<Column>();
    if (count) col->values = std::make_unique_for_overwrite<T[]>(count);
    data = col->values.get();
    return hierarchy::TypedSpan::from_buffer(hierarchy::OwnerToken(
        std::shared_ptr<const hierarchy::OwnerGeneration>(col, &col->generation)), std::span<T>(data, count));
}

}  // namespace davinci::port::p2
