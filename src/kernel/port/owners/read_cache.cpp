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

#include "port/owners/read_cache.hpp"

#include <iterator>

namespace davinci::port::owners {

uint64_t RecencyBook::assign(uint64_t key, bool lent) {
    const uint64_t serial = ++serial_;
    const auto found = index_.find(key);
    if (found != index_.end()) {
        *found->second = CacheSlot{key, serial, lent};
        return serial;
    }
    order_.push_back(CacheSlot{key, serial, lent});
    index_.emplace(key, std::prev(order_.end()));
    return serial;
}

bool RecencyBook::find(uint64_t key, CacheSlot& out) const {
    const auto found = index_.find(key);
    if (found == index_.end()) return false;
    out = *found->second;
    return true;
}

bool RecencyBook::current(uint64_t key, uint64_t serial) const {
    const auto found = index_.find(key);
    return found != index_.end() && found->second->serial == serial;
}

bool RecencyBook::oldest(CacheSlot& out) const {
    if (order_.empty()) return false;
    out = order_.front();
    return true;
}

bool RecencyBook::touch(uint64_t key) {
    const auto found = index_.find(key);
    if (found == index_.end()) return false;
    order_.splice(order_.end(), order_, found->second);
    return true;
}

bool RecencyBook::erase(uint64_t key) {
    const auto found = index_.find(key);
    if (found == index_.end()) return false;
    order_.erase(found->second);
    index_.erase(found);
    return true;
}

void RecencyBook::clear() {
    order_.clear();
    index_.clear();
}

std::vector<CacheSlot> RecencyBook::slots() const {
    return std::vector<CacheSlot>(order_.begin(), order_.end());
}

RecencyWalk::RecencyWalk(const RecencyBook& book, bool newest_first)
    : slots_(book.slots()), order_(slots_.size()), newest_first_(newest_first) {}

bool RecencyWalk::next(CacheSlot& slot) noexcept {
    std::size_t position = 0;
    if (!(newest_first_ ? order_.newest(position) : order_.oldest(position))) return false;
    slot = slots_[position];
    return true;
}

}  // namespace davinci::port::owners
