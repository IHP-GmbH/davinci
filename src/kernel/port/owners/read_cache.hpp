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

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

#include "port/p7/cache_budget.hpp"

namespace davinci::port::owners {

// One recorded owner. `key` is the identity the interface gives the owner,
// `serial` names its current record (a record that is replaced gets a new
// serial, so a walk can tell its own record from a newer one under the same
// key), `lent` marks a record whose payload is held here on the owner's behalf.
struct CacheSlot {
    uint64_t key = 0;
    uint64_t serial = 0;
    bool lent = false;
};

// Owners in recency order, oldest first: O(1) lookup, touch, erase and append.
// Assigning a key that is present replaces its record where it stands.
class RecencyBook {
public:
    uint64_t assign(uint64_t key, bool lent);
    bool find(uint64_t key, CacheSlot& out) const;
    bool current(uint64_t key, uint64_t serial) const;
    bool oldest(CacheSlot& out) const;
    bool touch(uint64_t key);
    bool erase(uint64_t key);
    void clear();
    std::size_t size() const noexcept { return index_.size(); }
    std::vector<CacheSlot> slots() const;

private:
    uint64_t serial_ = 0;
    std::list<CacheSlot> order_;
    std::unordered_map<uint64_t, std::list<CacheSlot>::iterator> index_;
};

// A cursor over the owners present when it was made. Each step hands out the
// next position of that order; whether the owner still has that record, and
// what it holds now, is the caller's question to the live book after every
// release that ran before it.
class RecencyWalk {
public:
    RecencyWalk() = default;
    RecencyWalk(const RecencyBook& book, bool newest_first);
    bool next(CacheSlot& slot) noexcept;

private:
    std::vector<CacheSlot> slots_;
    p7::CacheOrder order_;
    bool newest_first_ = true;
};

}  // namespace davinci::port::owners
