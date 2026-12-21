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
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace davinci::port::owners {

// The command interface owns the callback runtime while publishing, retiring
// and resolving these adapter handles. Native consumers pin geometry via payload().
// Last-release callbacks can enter this or another store, so retirement runs unlocked.
using Handle = std::shared_ptr<void>;

struct StoredPayload;

// Common reservations describe a flat owner entirely with native scalars.
// Foreign argument tuples retain their deferred conversion protocol.
struct Description {
    int64_t layer = 0;
    int64_t datatype = 0;
    int64_t count = 0;
    unsigned kind = 0;
    bool has_count = false;
    Handle arguments;
};

struct ReadPosition;
struct ReadCursor {
    uint64_t position = 0;
    size_t size = 0;
    size_t remaining = 0;
    std::shared_ptr<ReadPosition> hint;
};

class LayerStore {
public:
    LayerStore();
    LayerStore(const LayerStore&) = delete;
    LayerStore& operator=(const LayerStore&) = delete;

    void set_keep_alive(void* context, Handle (*pin)(void*));
    void set_truth(int (*truth)(const Handle&));
    void set_wait_hooks(void* (*leave)() noexcept, void (*enter)(void*) noexcept);
    int64_t issue();
    bool admit(int64_t id, bool external = false);
    void publish(int64_t id, const Handle& record, const std::shared_ptr<StoredPayload>& payload);
    void key(int64_t id, const std::string& coordinates, const std::string& kind,
             const Handle& metadata, int64_t key_hash);

    int64_t reserve(const Handle& builder);
    void describe(int64_t id, const std::shared_ptr<Description>& description);
    std::shared_ptr<Description> description(int64_t id) const;
    Handle take_builder(int64_t id);
    Handle record(int64_t id) const;
    std::shared_ptr<StoredPayload> payload(int64_t id) const;
    Handle key_metadata(const std::string& coordinates, const std::string& kind) const;
    std::vector<Handle> candidates(const std::string& coordinates, int64_t key_hash) const;
    std::vector<Handle> originals(const std::string& kind) const;
    bool keys_empty() const;
    Handle original_x(uintptr_t address, uintptr_t domain, bool wide, int (*accessor)(const Handle&, uintptr_t)) const;
    uint64_t key_revision() const;
    ReadCursor cursor() const;
    Handle next_key(ReadCursor& cursor, int64_t& id) const;
    void drop(const std::string& coordinates, const std::string& kind);
    void drop_generated(int64_t id);
    void drop_id(int64_t id);

    void count(int64_t id, int64_t step);
    void count_external(const std::string& numeric, int64_t step);
    int64_t claims_external(const std::string& numeric) const;
    bool is_reserved(int64_t id) const;
    bool is_live(int64_t id) const;
    int64_t claims(int64_t id) const;
    std::size_t backlog() const;
    void clear();
    std::size_t size() const;
    std::size_t built_size() const;
    int64_t next_id() const;

private:
    void change(int64_t id, int64_t step, const std::string& numeric);
    class State;
    std::shared_ptr<State> state_;
};

}  // namespace davinci::port::owners
