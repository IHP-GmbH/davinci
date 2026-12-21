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

namespace davinci::port::layout {
using hierarchy::CheckedView;
using hierarchy::ColumnKind;
using hierarchy::OwnerGeneration;
using hierarchy::OwnerToken;
using hierarchy::OwnerType;
using hierarchy::TypedSpan;

template<class T>
struct Owned : OwnerGeneration {
    T storage;
    explicit Owned(T value)
        : OwnerGeneration{OwnerType::KernelColumn, 1}, storage(std::move(value)) {}
};

template<class T>
TypedSpan own(std::vector<T> values) {
    auto owner = std::make_shared<Owned<std::vector<T>>>(std::move(values));
    return TypedSpan::from_column(OwnerToken(owner), owner->storage);
}

inline TypedSpan flags(std::vector<uint8_t> values) {
    auto owner = std::make_shared<Owned<std::vector<uint8_t>>>(std::move(values));
    return TypedSpan::from_flags(OwnerToken(owner), owner->storage);
}

inline CheckedView admit(const TypedSpan& span) {
    return span.view(span.kind(), span.width(), 0, span.length());
}

template<class T, class Source>
std::vector<T> cast_column(const Source& source) {
    return {source.begin(), source.end()};
}

struct PlacementSnapshot {
    int64_t cells = 0, top = 0;
    bool overflow = false;
    std::vector<TypedSpan> variants, hierarchy, selected, single, lattice;
};
} // namespace davinci::port::layout
