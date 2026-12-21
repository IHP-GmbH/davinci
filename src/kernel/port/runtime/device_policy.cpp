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

#include "port/runtime/device_policy.hpp"

#include "bridge/rings.hpp"
#include "checks/distance_checks.hpp"
#include "checks/lane/lane.hpp"
#include "port/p5/run_context.hpp"
#include "port/runtime/resources.hpp"

#include <algorithm>
#include <iterator>
#include <ranges>
#include <string_view>
#include <utility>
#include <unistd.h>

namespace davinci::port::runtime {

namespace {

// Lane indices use Unicode decimal digits. A short listing index can also use
// characters such as superscript digits accepted by the setting's isdigit().
bool lane_decimal(const std::string& token, std::size_t begin, std::size_t end,
                  DecimalPredicate decimal) {
    if (begin == end) return false;
    while (begin < end) {
        const auto byte = static_cast<unsigned char>(token[begin]);
        if (byte < 128) {
            if (byte < '0' || byte > '9') return false;
            ++begin;
        } else {
            bool valid;
            const auto point = resource_codepoint(token, begin, valid);
            if (!valid || !decimal(point)) return false;
        }
    }
    return true;
}

bool lane_prefix(std::string_view token, std::string_view prefix) {
    return token.size() >= prefix.size() &&
           std::equal(prefix.begin(), prefix.end(), token.begin(), [](char expected, char actual) {
               if (actual >= 'A' && actual <= 'Z') actual = static_cast<char>(actual + ('a' - 'A'));
               return actual == expected;
           });
}

// Keep native budget order, including duplicates. Read only the selected keys.
auto lane_pci_keys(const machine::ResourceBudget& budget) {
    return budget.devices | std::views::filter([](const machine::DeviceBudget& device) {
        return device.usable && device.key.starts_with("pci:");
    }) | std::views::transform(&machine::DeviceBudget::key);
}

}  // namespace

LaneWord lane_selector_word(std::string token, bool short_index, DecimalPredicate decimal) {
    const auto colon = token.find(':');
    if (colon == token.npos) return {std::move(token), short_index};
    if (lane_prefix(token, "pci:") ||
        (lane_decimal(token, 0, colon, decimal) && lane_decimal(token, colon + 1, token.size(), decimal))) {
        return {std::move(token), false};
    }
    if (lane_prefix(token, "opencl:")) {
        const auto split = token.find_first_of(".:", colon + 1);
        if (split != token.npos && lane_decimal(token, colon + 1, split, decimal) &&
            lane_decimal(token, split + 1, token.size(), decimal)) {
            token[split] = ':';
            token.erase(0, colon + 1);
            return {std::move(token), false};
        }
    }
    return {std::move(token), true};
}

std::vector<std::string> lane_probe_keys(const machine::ResourceBudget& budget) {
    std::vector<std::string> keys;
    std::ranges::copy(lane_pci_keys(budget), std::back_inserter(keys));
    return keys;
}

std::string lane_probe_selector(const machine::ResourceBudget& budget) {
    std::string selector;
    std::ranges::for_each(lane_pci_keys(budget), [&](const auto& key) {
        if (!selector.empty()) selector += ',';
        selector += key;
    });
    return selector;
}

std::size_t CommandCounts::record(const std::string& word, bool occurred) {
    if (!occurred) return static_cast<std::size_t>(-1);
    auto [entry, inserted] = words_.try_emplace(word, totals_.size());
    const auto slot = entry->second;
    if (inserted) {
        try {
            totals_.push_back(1);
        } catch (...) {
            words_.erase(entry);
            throw;
        }
    } else {
        ++totals_[slot];
    }
    return slot;
}

void CommandCounts::undo_insert(const std::string& word) {
    words_.erase(word);
    totals_.pop_back();
}

RouteHostGuard::RouteHostGuard() noexcept
    : accelerated_(p5::run_context().accelerated), before_(accelerated_) {
    accelerated_ = false;
}

RouteHostGuard::~RouteHostGuard() {
    accelerated_ = before_;
}

bool LanePolicy::begin_setup() {
    const auto pid = getpid();
    if (asked_ == pid) return false;
    asked_ = pid;
    return true;
}

std::size_t LanePolicy::operand_edges(api::PolygonSet& mine, api::PolygonSet* theirs) {
    const auto edges = bridge::vertex_count(mine);
    return theirs ? edges + bridge::vertex_count(*theirs) : edges;
}

DistanceOffer LanePolicy::distance_offer(api::PolygonSet& mine, api::PolygonSet* theirs,
                                         std::int64_t threshold, int pool) {
    const auto edges = operand_edges(mine, theirs);
    if (threshold > 0 && edges < static_cast<std::uint64_t>(threshold))
        return DistanceOffer::BelowThreshold;
    // a two-layer check where the two-layer checks are taken, a self-pool one, an own-polygon
    // one (width, notch) where those are taken
    if (theirs) return two_layer_taken() ? DistanceOffer::CheckLane : DistanceOffer::HostFallback;
    if (pool == checks::POOL_INTRA) return own_polygon_taken() ? DistanceOffer::CheckLane : DistanceOffer::HostFallback;
    return pool == checks::POOL_SELF ? DistanceOffer::CheckLane : DistanceOffer::HostFallback;
}

bool LanePolicy::two_layer_taken() {
    return checks::lane::two_layer_taken();
}

bool LanePolicy::own_polygon_taken() {
    return checks::lane::own_polygon_taken();
}

std::int64_t LanePolicy::request_minimum(std::int64_t count, std::int64_t threshold, bool nets) {
    if (count < threshold || (nets && count == 0)) return 0;
    return std::max<std::int64_t>(threshold, 1);
}

std::int64_t LanePolicy::budget_bytes(std::int64_t available) {
    return std::max<std::int64_t>(1LL << 26, available / 2);
}

std::int64_t LanePolicy::lane_calls() {
    return checks::lane::counters().calls;
}

bool LanePolicy::answered_since(std::int64_t before) {
    return lane_calls() > before;
}

}  // namespace davinci::port::runtime
