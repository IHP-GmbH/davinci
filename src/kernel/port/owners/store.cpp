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

#include "port/owners/store.hpp"
#include "port/owners/store_payload.hpp"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace davinci::port::owners {
namespace {

// Dict teardown visits live entries in insertion order. Intrusive links keep
// that order across hash rehashes without a second allocation per payload.
struct Held {
    Handle owner;
    Held* prev = nullptr;
    Held* next = nullptr;
};

struct Order {
    Held* first = nullptr;
    Held* last = nullptr;

    void append(Held& entry) {
        entry.prev = last;
        entry.next = nullptr;
        if (last) last->next = &entry;
        else first = &entry;
        last = &entry;
    }

    void unlink(Held& entry) {
        if (entry.prev) entry.prev->next = entry.next;
        else first = entry.next;
        if (entry.next) entry.next->prev = entry.prev;
        else last = entry.prev;
    }

    void release() const {
        for (auto* entry = first; entry; entry = entry->next) entry->owner.reset();
    }
};

struct Handles {
    std::unordered_map<int64_t, Held> table;
    Order order;

    Handle set(int64_t id, const Handle& owner) {
        auto [pos, inserted] = table.try_emplace(id);
        if (inserted) order.append(pos->second);
        return std::exchange(pos->second.owner, owner);
    }

    Handle take(int64_t id) {
        auto node = table.extract(id);
        if (node.empty()) return {};
        order.unlink(node.mapped());
        return std::move(node.mapped().owner);
    }

    void swap(Handles& other) {
        table.swap(other.table);
        std::swap(order, other.order);
    }
};

struct Record : Held {
    std::shared_ptr<StoredPayload> payload;
    size_t keys = 0;
};

struct ReadKey {
    int64_t id;
    Record* record;
    const std::string* kind;
    const std::string* coordinates;
    int64_t key_hash;
    Handle metadata;
};

// A key overwritten by a repeated read keeps its original insertion position.
using KeyOrder = std::map<uint64_t, ReadKey>;
using ReadGroup = std::unordered_map<std::string, KeyOrder::iterator>;

struct CandidateKey {
    std::string coordinates;
    int64_t hash;

    bool operator==(const CandidateKey&) const = default;
};

struct CandidateHash {
    size_t operator()(const CandidateKey& key) const noexcept {
        const size_t coords = std::hash<std::string>{}(key.coordinates);
        return coords ^ (std::hash<int64_t>{}(key.hash) + (coords << 6) + (coords >> 2));
    }
};

using Candidates = std::unordered_map<CandidateKey, std::vector<const ReadKey*>, CandidateHash>;

struct Detached {
    Handle owner;
    std::shared_ptr<StoredPayload> payload;
};

struct Retired {
    Detached record;
    Handle description;
    Handle builder;
};

struct Delta {
    int64_t id;
    int64_t step;
    std::string external;
};

template<class K>
bool adjust(std::unordered_map<K, int64_t>& counts, const K& key, int64_t step) {
    const auto pos = counts.find(key);
    const int64_t current = pos == counts.end() ? 0 : pos->second;
    if (step > std::numeric_limits<int64_t>::max() - current) {
        throw std::overflow_error("claim count out of range");
    }
    const int64_t left = current + step;
    if (left > 0) {
        counts.insert_or_assign(key, left);
        return true;
    }
    if (pos != counts.end()) counts.erase(pos);
    return false;
}

}  // namespace

// A foreign comparison runs outside the registry lock. Use the next iterator
// while keys are stable and reseek its insertion ordinal after a mutation.
struct ReadPosition {
    KeyOrder::const_iterator next;
    std::weak_ptr<void> owner;
    uint64_t revision = 0;
};

class LayerStore::State {
public:
    mutable std::mutex mutex;
    int64_t next = 0;
    size_t built = 0;
    std::unordered_map<int64_t, Record> records;
    Order live_order;
    std::unordered_map<std::string, ReadGroup> reads;
    KeyOrder key_order;
    mutable std::unique_ptr<Candidates> comparisons;
    uint64_t next_key = 0;
    uint64_t key_revision = 0;
    Handles pending;
    Handles descriptions;
    std::unordered_map<int64_t, int64_t> claims;
    std::unordered_map<std::string, int64_t> external_claims;
    std::deque<Delta> changes;
    size_t max_backlog = 0;
    std::condition_variable available;
    bool applying = false;
    void* context = nullptr;
    Handle (*pin)(void*) = nullptr;
    int (*truth)(const Handle&) = nullptr;
    void* (*leave)() noexcept = nullptr;
    void (*enter)(void*) noexcept = nullptr;

    int64_t issue() {
        if (next == std::numeric_limits<int64_t>::max()) {
            throw std::overflow_error("layer id out of range");
        }
        return next++;
    }

    const Record* live(int64_t id) const {
        const auto pos = records.find(id);
        return pos != records.end() && pos->second.owner ? &pos->second : nullptr;
    }

    const Record* resolve(const ReadKey& key) const {
        // During clear a finalizer can publish under a historical id before
        // the old keys go. Regular reads gather directly from stable slots.
        return key.record ? key.record : live(key.id);
    }

    // Numeric and string keys resolve directly. Build an index of potential
    // Python equality calls only when a foreign scalar first asks for one.
    const Candidates& candidate_index() const {
        if (!comparisons) {
            auto index = std::make_unique<Candidates>();
            std::for_each(key_order.begin(), key_order.end(), [&](const auto& entry) {
                const ReadKey& key = entry.second;
                (*index)[{*key.coordinates, key.key_hash}].push_back(&key);
            });
            comparisons = std::move(index);
        }
        return *comparisons;
    }

    void unindex(const ReadKey& key) {
        if (!comparisons) return;
        const auto pos = comparisons->find({*key.coordinates, key.key_hash});
        if (pos == comparisons->end()) return;
        std::erase(pos->second, &key);
        if (pos->second.empty()) comparisons->erase(pos);
    }

    void unkey(const ReadKey& key) {
        if (key.record && --key.record->keys == 0 && !key.record->owner) {
            records.erase(key.id);
        }
    }

    Detached retire(int64_t id) {
        auto pos = records.find(id);
        if (pos == records.end() || !pos->second.owner) return {};
        Record& record = pos->second;
        live_order.unlink(record);
        Detached old{std::move(record.owner), std::move(record.payload)};
        --built;
        if (!record.keys) records.erase(pos);
        return old;
    }

    bool truth_of(const Handle& record) const {
        if (!truth) throw std::logic_error("record has no truth adapter");
        const int value = truth(record);
        // The interface leaves the exception raised by the truth protocol set.
        if (value < 0) throw std::runtime_error("record truth conversion failed");
        return value != 0;
    }

    // The stored record stays alive across a foreign truth conversion, which
    // can clear or replace the record at that id. Pop the current id after it.
    void retire_generated(int64_t id) {
        Handle tested;
        Detached retired;
        {
            std::lock_guard lock(mutex);
            const Record* record = live(id);
            if (!record) return;
            if (!record->payload->original.dynamic) {
                if (!record->payload->original.value) retired = retire(id);
                return;
            }
            tested = record->owner;
        }
        if (!truth_of(tested)) {
            std::lock_guard lock(mutex);
            retired = retire(id);
        }
    }

    // Return true when releasing a builder or its description may reenter
    // before the generated-record check. Ordinary deltas finish under one lock.
    bool apply(const Delta& delta, Retired& retired) {
        if (!delta.external.empty()) {
            adjust(external_claims, delta.external, delta.step);
            return false;
        }
        if (adjust(claims, delta.id, delta.step)) return false;
        retired.builder = pending.take(delta.id);
        if (retired.builder) return true;
        retired.description = descriptions.take(delta.id);
        if (retired.description) return true;
        const Record* record = live(delta.id);
        if (!record) return false;
        if (record->payload->original.dynamic) return true;
        if (!record->payload->original.value) retired.record = retire(delta.id);
        return false;
    }

    void acquire_drain() {
        std::unique_lock lock(mutex);
        while (applying) {
            void* token = leave ? leave() : nullptr;
            available.wait(lock, [&] { return !applying; });
            if (enter) {
                lock.unlock();
                enter(token);
                lock.lock();
            }
        }
        applying = true;
    }

    void drain() {
        acquire_drain();
        struct Release {
            State& state;
            ~Release() {
                std::lock_guard lock(state.mutex);
                state.applying = false;
                state.available.notify_all();
            }
        } release{*this};
        for (;;) {
            Retired retired;
            int64_t id;
            {
                std::lock_guard lock(mutex);
                if (changes.empty()) return;
                const Delta change = std::move(changes.front());
                changes.pop_front();
                id = change.id;
                max_backlog = std::max(max_backlog, changes.size());
                if (!apply(change, retired)) continue;
            }
            if (retired.builder) {
                retired.builder.reset();
                std::lock_guard lock(mutex);
                retired.description = descriptions.take(id);
            }
            retired.description.reset();
            retire_generated(id);
        }
    }

    // A thread can run a finalizer during retirement, including one for
    // another store. Queue its change in that store's arrival order and keep
    // the state alive until the outermost drain revisits it.
    struct Drain {
        std::vector<std::pair<std::shared_ptr<State>, Handle>> stores;
        std::unordered_set<State*> owed;

        void defer(const std::shared_ptr<State>& state) {
            if (owed.insert(state.get()).second) {
                stores.emplace_back(state, state->pin ? state->pin(state->context) : Handle{});
            }
        }

        void finish() {
            while (!stores.empty()) {
                auto [state, owner] = std::move(stores.back());
                stores.pop_back();
                owed.erase(state.get());
                state->drain();
            }
        }
    };

    static thread_local Drain* active;
};

thread_local LayerStore::State::Drain* LayerStore::State::active = nullptr;

LayerStore::LayerStore() : state_(std::make_shared<State>()) {}

void LayerStore::set_keep_alive(void* context, Handle (*pin)(void*)) {
    std::lock_guard lock(state_->mutex);
    state_->context = context;
    state_->pin = pin;
}

void LayerStore::set_truth(int (*truth)(const Handle&)) {
    std::lock_guard lock(state_->mutex);
    state_->truth = truth;
}

void LayerStore::set_wait_hooks(void* (*leave)() noexcept, void (*enter)(void*) noexcept) {
    std::lock_guard lock(state_->mutex);
    state_->leave = leave;
    state_->enter = enter;
}

int64_t LayerStore::issue() {
    std::lock_guard lock(state_->mutex);
    return state_->issue();
}

bool LayerStore::admit(int64_t id, bool external) {
    auto state = state_;
    Handle old;
    {
        std::lock_guard lock(state->mutex);
        if ((!external && (id < 0 || id >= state->next)) || state->live(id)) return false;
        old = state->pending.take(id);
    }
    old.reset();
    std::lock_guard lock(state->mutex);
    old = state->descriptions.take(id);
    return true;
}

void LayerStore::publish(int64_t id, const Handle& record, const std::shared_ptr<StoredPayload>& payload) {
    Detached retired;
    std::lock_guard lock(state_->mutex);
    Record& slot = state_->records[id];
    if (!slot.owner) {
        ++state_->built;
        state_->live_order.append(slot);
    }
    retired.owner = std::exchange(slot.owner, record);
    retired.payload = std::exchange(slot.payload, payload);
}

void LayerStore::key(int64_t id, const std::string& coordinates, const std::string& kind,
                     const Handle& metadata, int64_t key_hash) {
    Handle retired;
    std::lock_guard lock(state_->mutex);
    // A conversion in the public key can reenter and remove the record.
    Record& slot = state_->records[id];
    const auto group = state_->reads.try_emplace(kind).first;
    auto [pos, inserted] = group->second.try_emplace(coordinates);
    if (inserted) {
        auto node = state_->key_order.end();
        try {
            node = state_->key_order.emplace_hint(state_->key_order.end(), state_->next_key++,
                        ReadKey{id, &slot, &group->first, &pos->first, key_hash, metadata});
            if (state_->comparisons) {
                (*state_->comparisons)[{coordinates, key_hash}].push_back(&node->second);
            }
            pos->second = node;
        } catch (...) {
            if (node != state_->key_order.end()) state_->key_order.erase(node);
            group->second.erase(pos);
            throw;
        }
        ++slot.keys;
        ++state_->key_revision;
    } else {
        auto& previous = pos->second->second;
        if (state_->comparisons && previous.key_hash != key_hash) {
            (*state_->comparisons)[{coordinates, key_hash}].push_back(&previous);
            state_->unindex(previous);
        }
        ++slot.keys;
        state_->unkey(previous);
        retired = std::move(previous.metadata);
        previous = {id, &slot, &group->first, &pos->first, key_hash, metadata};
    }
}

int64_t LayerStore::reserve(const Handle& builder) {
    std::lock_guard lock(state_->mutex);
    const int64_t id = state_->issue();
    state_->pending.set(id, builder);
    return id;
}

void LayerStore::describe(int64_t id, const std::shared_ptr<Description>& description) {
    Handle retired;
    std::lock_guard lock(state_->mutex);
    retired = state_->descriptions.set(id, description);
}

std::shared_ptr<Description> LayerStore::description(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    const auto pos = state_->descriptions.table.find(id);
    return pos == state_->descriptions.table.end() ? nullptr :
        std::static_pointer_cast<Description>(pos->second.owner);
}

Handle LayerStore::take_builder(int64_t id) {
    std::lock_guard lock(state_->mutex);
    return state_->pending.take(id);
}

Handle LayerStore::record(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    const Record* record = state_->live(id);
    return record ? record->owner : Handle{};
}

std::shared_ptr<StoredPayload> LayerStore::payload(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    const Record* record = state_->live(id);
    return record ? record->payload : nullptr;
}

Handle LayerStore::key_metadata(const std::string& coordinates, const std::string& kind) const {
    std::lock_guard lock(state_->mutex);
    const auto group = state_->reads.find(kind);
    if (group == state_->reads.end()) return {};
    const auto& keys = group->second;
    const auto pos = keys.find(coordinates);
    return pos == keys.end() ? Handle{} : pos->second->second.metadata;
}

std::vector<Handle> LayerStore::candidates(const std::string& coordinates, int64_t key_hash) const {
    std::lock_guard lock(state_->mutex);
    std::vector<Handle> out;
    const auto& index = state_->candidate_index();
    const auto pos = index.find({coordinates, key_hash});
    if (pos == index.end()) return out;
    const auto& matches = pos->second;
    out.reserve(matches.size());
    std::transform(matches.begin(), matches.end(), std::back_inserter(out),
                   [](const ReadKey* key) { return key->metadata; });
    return out;
}

std::vector<Handle> LayerStore::originals(const std::string& kind) const {
    std::lock_guard lock(state_->mutex);
    const auto group = state_->reads.find(kind);
    if (group == state_->reads.end()) return {};
    std::vector<Handle> out;
    out.reserve(group->second.size());
    const auto& order = state_->key_order;
    std::for_each(order.begin(), order.end(), [&](const auto& entry) {
        const ReadKey& key = entry.second;
        if (key.kind != &group->first) return;
        const Record* record = state_->resolve(key);
        if (record && record->owner) out.push_back(record->owner);
    });
    return out;
}

bool LayerStore::keys_empty() const {
    std::lock_guard lock(state_->mutex);
    return state_->key_order.empty();
}

Handle LayerStore::original_x(uintptr_t address, uintptr_t domain, bool wide,
                              int (*accessor)(const Handle&, uintptr_t)) const {
    const auto matches = [&](const std::shared_ptr<StoredPayload>& payload) -> int {
        if (!payload) return -1;
        const auto x = payload->stream(Stream::X);
        const auto origin = payload->x_width_domain.load();
        if (!x || !x->count || (origin && (origin != domain || wide || payload->original.dynamic))) return -1;
        return reinterpret_cast<uintptr_t>(x->data) == address;
    };
    std::unique_lock lock(state_->mutex);
    const auto group = state_->reads.find("spolygon");
    if (group == state_->reads.end()) return {};
    const auto& order = state_->key_order;
    const auto resolve = [&](const ReadKey& key) -> const Record* {
        return key.kind == &group->first ? state_->resolve(key) : nullptr;
    };
    int result = 0;
    const auto first = std::find_if(order.begin(), order.end(), [&](const auto& entry) {
        const auto* record = resolve(entry.second);
        return record && record->owner && (result = matches(record->payload)) != 0;
    });
    if (first == order.end()) return {};
    if (result == 1) return resolve(first->second)->owner;

    // Snapshot the remaining handles before an observable accessor can change
    // the registry. Ordinary reads compare addresses without calling the adapter.
    std::vector<Detached> remaining;
    std::for_each(first, order.end(), [&](const auto& entry) {
        const auto* record = resolve(entry.second);
        if (record && record->owner) remaining.push_back({record->owner, record->payload});
    });
    lock.unlock();
    const auto found = std::find_if(remaining.begin(), remaining.end(), [&](const Detached& record) {
        const int direct = matches(record.payload);
        if (direct >= 0) return direct != 0;
        // The accessor can open a promoting layer before the next comparison.
        wide = true;
        return accessor(record.owner, address) != 0;
    });
    return found == remaining.end() ? Handle{} : found->owner;
}

uint64_t LayerStore::key_revision() const {
    std::lock_guard lock(state_->mutex);
    return state_->key_revision;
}

ReadCursor LayerStore::cursor() const {
    std::lock_guard lock(state_->mutex);
    auto hint = std::make_shared<ReadPosition>();
    hint->next = state_->key_order.begin();
    hint->owner = state_;
    hint->revision = state_->key_revision;
    return {0, state_->key_order.size(), state_->key_order.size(), std::move(hint)};
}

Handle LayerStore::next_key(ReadCursor& cursor, int64_t& id) const {
    std::lock_guard lock(state_->mutex);
    if (cursor.size != state_->key_order.size()) {
        throw std::runtime_error("dictionary changed size during iteration");
    }
    auto& hint = *cursor.hint;
    if (hint.revision != state_->key_revision || hint.owner.lock() != state_) {
        hint.next = state_->key_order.lower_bound(cursor.position);
        hint.owner = state_;
        hint.revision = state_->key_revision;
    }
    if (hint.next == state_->key_order.end()) return {};
    const auto pos = hint.next++;
    if (!cursor.remaining) throw std::runtime_error("dictionary keys changed during iteration");
    --cursor.remaining;
    cursor.position = pos->first + 1;
    id = pos->second.id;
    return pos->second.metadata;
}

void LayerStore::drop(const std::string& coordinates, const std::string& kind) {
    auto state = state_;
    Handle metadata;
    int64_t id;
    {
        std::lock_guard lock(state->mutex);
        const auto group = state->reads.find(kind);
        if (group == state->reads.end()) return;
        auto& keys = group->second;
        auto pos = keys.find(coordinates);
        if (pos == keys.end()) return;
        state->unindex(pos->second->second);
        metadata = std::move(pos->second->second.metadata);
        const ReadKey key = pos->second->second;
        id = key.id;
        state->key_order.erase(pos->second);
        ++state->key_revision;
        keys.erase(pos);
        if (keys.empty()) state->reads.erase(group);
        state->unkey(key);
    }
    metadata.reset();
    Detached retired;
    std::lock_guard lock(state->mutex);
    retired = state->retire(id);
}

void LayerStore::drop_id(int64_t id) {
    Detached retired;
    std::lock_guard lock(state_->mutex);
    retired = state_->retire(id);
}

void LayerStore::drop_generated(int64_t id) {
    auto state = state_;
    state->retire_generated(id);
}

void LayerStore::count(int64_t id, int64_t step) {
    change(id, step, {});
}

void LayerStore::count_external(const std::string& numeric, int64_t step) {
    change(0, step, numeric);
}

int64_t LayerStore::claims_external(const std::string& numeric) const {
    std::lock_guard lock(state_->mutex);
    const auto pos = state_->external_claims.find(numeric);
    return pos == state_->external_claims.end() ? 0 : pos->second;
}

void LayerStore::change(int64_t id, int64_t step, const std::string& numeric) {
    // Keep the state pinned across callbacks, independently of the interface.
    auto state = state_;
    if (State::active) {
        State::active->defer(state);
        std::lock_guard lock(state->mutex);
        state->changes.push_back({id, step, numeric});
        return;
    }
    State::Drain drain;
    struct Reset {
        ~Reset() { State::active = nullptr; }
    } reset;
    State::active = &drain;
    {
        std::lock_guard lock(state->mutex);
        state->changes.push_back({id, step, numeric});
    }
    state->drain();
    drain.finish();
}

bool LayerStore::is_reserved(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    return state_->pending.table.contains(id);
}

bool LayerStore::is_live(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    return state_->live(id) != nullptr;
}

int64_t LayerStore::claims(int64_t id) const {
    std::lock_guard lock(state_->mutex);
    auto pos = state_->claims.find(id);
    return pos == state_->claims.end() ? 0 : pos->second;
}

size_t LayerStore::backlog() const {
    std::lock_guard lock(state_->mutex);
    return state_->max_backlog;
}

void LayerStore::clear() {
    // The public teardown drops records, then keys, builders, descriptions
    // and counts. Finalizers between stages may inspect or refill the store.
    auto state = state_;
    {
        decltype(state->records) retired;
        Order order;
        {
            std::lock_guard lock(state->mutex);
            std::for_each(state->key_order.begin(), state->key_order.end(),
                          [](auto& entry) { entry.second.record = nullptr; });
            retired.swap(state->records);
            order = std::exchange(state->live_order, {});
            state->built = 0;
        }
        for (auto* entry = order.first; entry; entry = entry->next) {
            static_cast<Record*>(entry)->payload.reset();
            entry->owner.reset();
        }
    }
    {
        decltype(state->key_order) retired;
        {
            std::lock_guard lock(state->mutex);
            state->comparisons.reset();
            state->reads.clear();
            retired.swap(state->key_order);
            state->next_key = 0;
            ++state->key_revision;
            // Keys created by a record's finalizer are cleared in this stage too.
            for (auto& [id, record] : state->records) record.keys = 0;
            std::erase_if(state->records, [](const auto& entry) { return !entry.second.owner; });
        }
        while (!retired.empty()) retired.erase(retired.begin());
    }
    {
        Handles retired;
        {
            std::lock_guard lock(state->mutex);
            retired.swap(state->pending);
        }
        retired.order.release();
    }
    {
        Handles retired;
        {
            std::lock_guard lock(state->mutex);
            retired.swap(state->descriptions);
        }
        retired.order.release();
    }
    std::lock_guard lock(state->mutex);
    state->claims.clear();
    state->external_claims.clear();
}

size_t LayerStore::size() const {
    std::lock_guard lock(state_->mutex);
    return state_->built + state_->pending.table.size();
}

size_t LayerStore::built_size() const {
    std::lock_guard lock(state_->mutex);
    return state_->built;
}

int64_t LayerStore::next_id() const {
    std::lock_guard lock(state_->mutex);
    return state_->next;
}

}  // namespace davinci::port::owners
