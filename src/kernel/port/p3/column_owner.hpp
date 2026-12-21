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
#include "port/p5/graph.hpp"
#include "port/stream/columns.hpp"

namespace davinci::port::p3 {

using RowView = p5::ColumnView;

// A result moves the kernel's own allocation into its generation token.
// Views handed to another command or to an explicit export share that pin.
template<class Storage>
struct ColumnOwner {
    hierarchy::OwnerGeneration generation{hierarchy::OwnerType::KernelColumn, 0};
    Storage values;
};

template<class T>
hierarchy::TypedSpan take_column(std::vector<T>& values) {
    auto store = std::make_shared<ColumnOwner<std::vector<T>>>();
    store->values.swap(values);
    hierarchy::OwnerToken token({store, &store->generation});
    return hierarchy::TypedSpan::from_column(std::move(token), store->values);
}

hierarchy::TypedSpan take_flags(std::vector<uint8_t>& flags);
hierarchy::TypedSpan projection_buffer(size_t count, bool wide);

// Strides, unaligned integers and non-native byte order follow the stream
// reader. A vector-style external argument is captured before later callbacks.
class InputColumn {
public:
    void bind(stream::StreamColumn source, bool snapshot);
    bool bind_numeric(const hierarchy::CheckedView& view, bool coerce, bool snapshot);
    void sequence(size_t count);
    void bind(std::vector<int64_t>& source) {
        wide_.swap(source);
        rows = RowView(wide_);
    }
    RowView rows;
    const int64_t* words();
private:
    std::vector<int32_t> narrow_;
    std::vector<int64_t> wide_;
    std::vector<uint8_t> bytes_;
};

}  // namespace davinci::port::p3
