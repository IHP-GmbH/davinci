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

#include "port/runtime/statistics.hpp"

#include "machine/probe_detail.hpp"
#include "port/stream/region_build.hpp"

#include <unistd.h>

namespace davinci::port::runtime {

std::size_t OperandReasons::find(std::uintptr_t key) const {
    const auto it = slots_.find(key);
    return it == slots_.end() ? static_cast<std::size_t>(-1) : it->second.slot;
}

std::size_t OperandReasons::assign(std::uintptr_t key, std::uintptr_t weak_ref) {
    const auto [it, inserted] = slots_.try_emplace(key, Entry{keys_.size(), weak_ref});
    if (inserted) {
        try {
            keys_.push_back(key);
        } catch (...) {
            slots_.erase(it);
            throw;
        }
    } else {
        it->second.weak_ref = weak_ref;
    }
    return it->second.slot;
}

std::size_t OperandReasons::forget(std::uintptr_t key, std::uintptr_t weak_ref) {
    const auto it = slots_.find(key);
    if (it == slots_.end() || it->second.weak_ref != weak_ref) return static_cast<std::size_t>(-1);
    const auto slot = it->second.slot;
    const auto last = keys_.back();
    slots_.at(last).slot = slot;
    keys_[slot] = last;
    slots_.erase(it);
    keys_.pop_back();
    return slot;
}

ReasonSlot OperandReasons::resolve(const OperandReasons* current, std::uintptr_t key) const {
    if (current) {
        const auto local = current->find(key);
        if (local != static_cast<std::size_t>(-1)) return {local, true};
    }
    return {find(key), false};
}

CommandStatistics::CommandStatistics() : process_(::getpid()) {}

bool CommandStatistics::sync_process() {
    const auto pid = ::getpid();
    if (pid == process_) return false;
    process_ = pid;
    events_ = 0;
    bytes_ = 0;
    seconds_ = 0;
    return true;
}

bool CommandStatistics::add_bytes(std::int64_t amount) {
    std::int64_t result;
    if (__builtin_add_overflow(bytes_, amount, &result)) return false;
    bytes_ = result;
    return true;
}

double CommandScope::enter(DiagnosticSync sync) {
    if (!active() && sync() < 0) return -1.0;
    ++depth_;
    return diagnostic_clock();
}

bool CommandScope::leave() {
    if (--depth_ != 0) return false;
    if (!readings_.empty()) drop_index();
    return true;
}

std::size_t CommandScope::find(const std::string& name) const {
    const auto it = readings_.find(name);
    return it == readings_.end() ? static_cast<std::size_t>(-1) : it->second;
}

void CommandScope::append(const std::string& name) {
    readings_.emplace(name, readings_.size());
}

FlatCost diagnostic_region_cost(const region_build::Region& region) {
    const auto* built = region.build_counts();
    const auto rows = built ? built->polygons : bridge::polygon_count(*region);
    const auto points = built ? built->points : bridge::vertex_count(*region);
    return {rows, points, 16 * points + 64 * rows};
}

namespace {
bool narrow_bytes(__int128 value, std::int64_t& bytes) {
    if (value < INT64_MIN || value > INT64_MAX) return false;
    bytes = static_cast<std::int64_t>(value);
    return true;
}
}  // namespace

bool diagnostic_host_bytes(std::int64_t x, std::int64_t y, std::int64_t sizes, std::int64_t& bytes) {
    return narrow_bytes(static_cast<__int128>(x) + y + sizes, bytes);
}

bool diagnostic_region_bytes(std::int64_t rows, std::int64_t points, std::int64_t& bytes) {
    return narrow_bytes(16 * static_cast<__int128>(points) + 64 * static_cast<__int128>(rows), bytes);
}

double diagnostic_clock() {
    return machine::detail::now_seconds();
}

}  // namespace davinci::port::runtime
