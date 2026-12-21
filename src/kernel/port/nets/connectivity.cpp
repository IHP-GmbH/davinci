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
#include "port/p5/graph_columns.hpp"
#include "port/nets/connectivity.hpp"

#include <algorithm>
#include <numeric>

namespace davinci::port::nets {

void ConnectivityState::clear() {
    auto implicit = std::make_shared<Rules>();
    auto explicit_names = std::make_shared<Rules>();
    ConnectivitySession::clear();
    implicit_.swap(implicit);
    explicit_.swap(explicit_names);
}

ConnectivityState::Base ConnectivityState::extension_base(bool named, bool deep, bool extracted) noexcept {
    if (named) return Base::None;
    return deep && extracted ? Base::Current : Base::Previous;
}

bool ConnectivityState::same_prefix(_object* const* previous, size_t length,
                                    _object* const* current, size_t available) noexcept {
    return length <= available && (length == 0 || std::equal(previous, previous + length, current));
}

bool ConnectivityState::any_deep(const uint8_t* preferences, size_t count) noexcept {
    return std::find(preferences, preferences + count, uint8_t{1}) != preferences + count;
}

hierarchy::TypedSpan ConnectivityState::row_indices(int64_t count) {
    if (count < 0) throw std::invalid_argument("components: negative node count");
    int64_t* rows = nullptr;
    auto span = p5::component_labels(count, rows);
    std::iota(rows, rows + count, int64_t{0});
    return span;
}

std::vector<std::pair<uint32_t, uint32_t>> ConnectivityState::links(
        const std::vector<connectivity::Link>& pairs, size_t layers) {
    std::vector<std::pair<uint32_t, uint32_t>> result(pairs.size());
    std::ranges::transform(pairs, result.begin(), [layers](const auto& link) {
        auto [a, b] = link;
        if (a < 0 || b < 0 || static_cast<uint64_t>(a) >= layers || static_cast<uint64_t>(b) >= layers)
            throw std::out_of_range("net_components: the pair (" + std::to_string(a) + ", " +
                                    std::to_string(b) + ") names a layer past the " +
                                    std::to_string(layers) + " given");
        return std::pair{static_cast<uint32_t>(a), static_cast<uint32_t>(b)};
    });
    return result;
}

using hierarchy::CheckedView;
using hierarchy::ColumnKind;
using hierarchy::OwnerType;
using hierarchy::TypedSpan;

static TypedSpan label_range(const std::shared_ptr<CheckedView>& pin, size_t first, size_t count) {
    const auto* data = static_cast<const int64_t*>(pin->data);
    if (first != 0) data += first;
    if (pin->writable)
        return TypedSpan::from_result<OwnerType::KernelColumn>(pin, std::span(const_cast<int64_t*>(data), count));
    return TypedSpan::from_result<OwnerType::KernelColumn>(pin, std::span(data, count));
}

std::vector<TypedSpan> ConnectivityState::partition(const TypedSpan& labels, const std::vector<int64_t>& lengths) {
    auto pin = std::make_shared<CheckedView>(labels.view(ColumnKind::Int64, sizeof(int64_t), 0, labels.length()));
    if (pin->stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
    std::vector<TypedSpan> result;
    result.reserve(lengths.size());
    size_t offset = 0;
    std::ranges::for_each(lengths, [&](int64_t count) {
        if (count < 0) throw std::out_of_range("column row out of range");
        // NumPy slices clip at the dense answer's end even if an external
        // provider changed its size header after the component call.
        const size_t extent = std::min<size_t>(count, pin->length - offset);
        result.emplace_back(label_range(pin, offset, extent));
        offset += extent;
    });
    return result;
}

TypedSpan ConnectivityState::copy_labels(const TypedSpan& labels, int64_t first, int64_t count) {
    auto pin = std::make_shared<CheckedView>(labels.view(ColumnKind::Int64, sizeof(int64_t), first, count));
    if (pin->stride != 1) throw std::invalid_argument("Buffer not C contiguous.");
    return label_range(pin, 0, count);
}

} // namespace davinci::port::nets
