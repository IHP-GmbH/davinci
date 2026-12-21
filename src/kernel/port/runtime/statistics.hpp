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

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/types.h>

namespace davinci::port::region_build { class Region; }

namespace davinci::port::runtime {

// The binding pins the corresponding interpreter objects in these dense slots.
// Removing an admission moves the last pin into its slot.
struct ReasonSlot {
    std::size_t index;
    bool local;
};

class OperandReasons {
public:
    std::size_t find(std::uintptr_t key) const;
    std::size_t assign(std::uintptr_t key, std::uintptr_t weak_ref);
    std::size_t forget(std::uintptr_t key, std::uintptr_t weak_ref);
    ReasonSlot resolve(const OperandReasons* current, std::uintptr_t key) const;
private:
    struct Entry {
        std::size_t slot;
        std::uintptr_t weak_ref;
    };
    std::unordered_map<std::uintptr_t, Entry> slots_;
    std::vector<std::uintptr_t> keys_;
};

class CommandStatistics {
public:
    CommandStatistics();
    bool sync_process();
    void count_event() { ++events_; }
    bool add_bytes(std::int64_t amount);
    void add_seconds(double elapsed) { seconds_ += elapsed; }
    std::uint64_t events() const { return events_; }
    std::int64_t bytes() const { return bytes_; }
    double seconds() const { return seconds_; }

    // Forced reasons short-circuit the comparison with "unknown". Only a
    // missing or overridden reason inspects the truth of the supplied reason.
    template<class Object, class Test, class Equal>
    static Object* start_reason(Object* reason, Object* why, Object* force, Object* unknown,
                                Test truth, Equal equal) {
        int use_why = truth(force);
        if (use_why == 0) use_why = equal(reason, unknown);
        if (use_why < 0) return nullptr;
        if (!use_why) return reason;
        const int supplied = truth(why);
        return supplied < 0 ? nullptr : (supplied ? why : unknown);
    }
private:
    pid_t process_;
    std::uint64_t events_ = 0;
    std::int64_t bytes_ = 0;
    double seconds_ = 0;
};

// One instance per interpreter thread. String-keyed readings retain the
// callback's original result and key in the binding slot of the same index.
using DiagnosticSync = int (*)();

class CommandScope {
public:
    bool active() const { return depth_ != 0; }
    double enter(DiagnosticSync sync);
    bool leave();
    std::size_t find(const std::string& name) const;
    void append(const std::string& name);
    void drop_index() { decltype(readings_){}.swap(readings_); }
private:
    std::int64_t depth_ = 0;
    std::unordered_map<std::string, std::size_t> readings_;
};

struct FlatCost {
    std::uint64_t rows;
    std::uint64_t points;
    std::uint64_t bytes;
};

FlatCost diagnostic_region_cost(const region_build::Region& region);
bool diagnostic_host_bytes(std::int64_t x, std::int64_t y, std::int64_t sizes, std::int64_t& bytes);
bool diagnostic_region_bytes(std::int64_t rows, std::int64_t points, std::int64_t& bytes);
double diagnostic_clock();

}  // namespace davinci::port::runtime
