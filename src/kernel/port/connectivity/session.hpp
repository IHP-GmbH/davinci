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
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace davinci::port::connectivity {

using Handle = std::shared_ptr<void>;
using Link = std::pair<int64_t, int64_t>;

std::vector<Link> stack_pairs(const std::set<Link>& hard, int64_t layer_count);
bool includes_pairs(const std::vector<Link>& all, const std::vector<Link>& subset);

class ConnectivitySession;
class Extraction;

// A registration holds only the interface weak reference. Destroying a
// superseded session never revives it or erases its successor.
class DefaultSessions {
    friend class ConnectivitySession;
    mutable std::mutex mutex_;
    std::unordered_map<uintptr_t, std::pair<const ConnectivitySession*, Handle>> sessions_;
public:
    Handle default_for_layout(uintptr_t layout) const;
    Handle default_for_layout(const hierarchy::OwnerToken& layout) const;
};

class ConnectivitySession {
    std::shared_ptr<DefaultSessions> defaults_;
    uintptr_t layout_ = 0;
    std::shared_ptr<const hierarchy::OwnerGeneration> layout_pin_;
    std::shared_ptr<Extraction> extraction_;
    std::unordered_map<uintptr_t, int64_t> index_;
    std::set<Link> hard_, soft_;
    void retire();
public:
    ~ConnectivitySession();
    void publish(std::shared_ptr<DefaultSessions> defaults, uintptr_t layout, Handle weak);
    void publish(std::shared_ptr<DefaultSessions> defaults, const hierarchy::OwnerToken& layout, Handle weak);
    int64_t find(uintptr_t id) const;
    void register_layer(uintptr_t id, uintptr_t source, int64_t position);
    void connect(int64_t first, int64_t second, bool soft);
    const std::set<Link>& pairs(bool soft) const;
    const std::unordered_map<uintptr_t, int64_t>& index() const { return index_; }
    void clear();
    void invalidate(std::shared_ptr<Extraction> fresh) noexcept { extraction_.swap(fresh); }
    static bool has_nets(const void* column) noexcept { return column != nullptr; }
};

// Installed in one assignment under the interface lock on invalidation.
// Only compiled label and geometry handles go into these slots.
class Extraction {
    std::map<std::pair<int64_t, unsigned>, Handle> cache_;
public:
    std::shared_ptr<std::vector<hierarchy::TypedSpan>> labels;
    int64_t count = 0;
    std::unordered_set<int64_t> torn;
    Handle cached(int64_t layer, unsigned kind) const;
    void remember(int64_t layer, unsigned kind, Handle value);
    std::vector<Handle> values() const;
};

hierarchy::TypedSpan label_slice(const hierarchy::CheckedView& column,
                                 const int64_t* start, size_t count);
hierarchy::TypedSpan geometry_column(Handle geometry, int64_t* data, size_t count);

} // namespace davinci::port::connectivity
