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
#include "port/connectivity/session.hpp"
#include <algorithm>
#include <ranges>

namespace davinci::port::connectivity {

std::vector<Link> stack_pairs(const std::set<Link>& hard, int64_t layer_count) {
    auto self = std::views::iota(int64_t{0}, layer_count)
              | std::views::transform([](int64_t k) { return Link{k, k}; });
    std::vector<Link> result;
    result.reserve(std::max(hard.size(), static_cast<size_t>(layer_count)));
    std::ranges::set_union(hard, self, std::back_inserter(result));
    return result;
}

bool includes_pairs(const std::vector<Link>& all, const std::vector<Link>& subset) {
    return std::ranges::includes(all, subset);
}

Handle DefaultSessions::default_for_layout(uintptr_t layout) const {
    std::lock_guard lock(mutex_);
    auto it = sessions_.find(layout);
    return it == sessions_.end() ? Handle{} : it->second.second;
}

Handle DefaultSessions::default_for_layout(const hierarchy::OwnerToken& layout) const {
    const auto pin = layout.pin();
    return default_for_layout(reinterpret_cast<uintptr_t>(pin.get()));
}

void ConnectivitySession::retire() {
    if (!defaults_) return;
    decltype(defaults_->sessions_)::node_type retired;
    std::lock_guard lock(defaults_->mutex_);
    auto it = defaults_->sessions_.find(layout_);
    if (it != defaults_->sessions_.end() && it->second.first == this)
        retired = defaults_->sessions_.extract(it);
}

ConnectivitySession::~ConnectivitySession() { retire(); }

void ConnectivitySession::publish(std::shared_ptr<DefaultSessions> defaults,
                                  uintptr_t layout, Handle weak) {
    retire();
    layout_pin_.reset();
    defaults_ = std::move(defaults);
    layout_ = layout;
    std::lock_guard lock(defaults_->mutex_);
    auto& entry = defaults_->sessions_[layout];
    entry.first = this;
    entry.second.swap(weak);
}

void ConnectivitySession::publish(std::shared_ptr<DefaultSessions> defaults,
                                  const hierarchy::OwnerToken& layout, Handle weak) {
    auto pin = layout.pin();
    publish(std::move(defaults), reinterpret_cast<uintptr_t>(pin.get()), std::move(weak));
    layout_pin_ = std::move(pin);
}

int64_t ConnectivitySession::find(uintptr_t id) const {
    auto it = index_.find(id);
    return it == index_.end() ? -1 : it->second;
}

void ConnectivitySession::register_layer(uintptr_t id, uintptr_t source, int64_t position) {
    auto [it, inserted] = index_.try_emplace(id, position);
    if (source == id) {
        it->second = position;
        return;
    }
    try {
        index_.insert_or_assign(source, position);
    } catch (...) {
        if (inserted) index_.erase(id);
        throw;
    }
    index_.at(id) = position;
}

void ConnectivitySession::connect(int64_t first, int64_t second, bool soft) {
    if (second >= 0) hard_.insert(std::minmax(first, second));
    if (soft) soft_.emplace(first, second);
}

const std::set<Link>& ConnectivitySession::pairs(bool soft) const {
    return soft ? soft_ : hard_;
}

void ConnectivitySession::clear() {
    index_.clear();
    hard_.clear();
    soft_.clear();
}

Handle Extraction::cached(int64_t layer, unsigned kind) const {
    auto found = cache_.find({layer, kind});
    return found == cache_.end() ? Handle{} : found->second;
}

void Extraction::remember(int64_t layer, unsigned kind, Handle value) {
    cache_.insert_or_assign({layer, kind}, std::move(value));
}

std::vector<Handle> Extraction::values() const {
    std::vector<Handle> out;
    out.reserve(cache_.size());
    std::ranges::transform(cache_, std::back_inserter(out), [](const auto& item) { return item.second; });
    return out;
}

hierarchy::TypedSpan label_slice(const hierarchy::CheckedView& column,
                                 const int64_t* start, size_t count) {
    const auto address = reinterpret_cast<uintptr_t>(start);
    const auto base = reinterpret_cast<uintptr_t>(column.data);
    if (column.kind != hierarchy::ColumnKind::Int64 || column.stride != 1 ||
        address < base || (address - base) % sizeof(int64_t))
        throw std::invalid_argument("invalid extraction label slice");
    const auto offset = (address - base) / sizeof(int64_t);
    if (offset > column.length || count > column.length - offset)
        throw std::invalid_argument("invalid extraction label slice");
    auto pin = std::make_shared<hierarchy::CheckedView>(column);
    if (!column.writable)
        return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(pin, std::span(start, count));
    return geometry_column(std::move(pin), const_cast<int64_t*>(start), count);
}

hierarchy::TypedSpan geometry_column(Handle geometry, int64_t* data, size_t count) {
    return hierarchy::TypedSpan::from_result<hierarchy::OwnerType::KernelColumn>(geometry, std::span(data, count));
}

} // namespace davinci::port::connectivity
