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
#include <numeric>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <vector>

namespace davinci::api { class PolygonSet; }
namespace davinci::machine { struct ResourceBudget; }

namespace davinci::port::runtime {

struct LaneWord {
    std::string text;
    bool probe = false;
};

using DecimalPredicate = int (*)(unsigned);

LaneWord lane_selector_word(std::string token, bool short_index, DecimalPredicate decimal);
std::vector<std::string> lane_probe_keys(const machine::ResourceBudget& budget);
std::string lane_probe_selector(const machine::ResourceBudget& budget);

// Counts in insertion order. Ordinary command names have a native index.
class CommandCounts {
public:
    std::size_t record(const std::string& word, bool occurred);
    void undo_insert(const std::string& word);
    std::uint64_t get(std::size_t slot) const { return totals_[slot]; }
    void clear() { *this = CommandCounts{}; }
    std::uint64_t lookup(const std::string& word) const {
        const auto it = words_.find(word);
        return it == words_.end() ? 0 : get(it->second);
    }
    std::uint64_t total() const {
        return std::accumulate(totals_.begin(), totals_.end(), std::uint64_t{0});
    }
private:
    std::unordered_map<std::string, std::size_t> words_;
    std::vector<std::uint64_t> totals_;
};

enum class DistanceOffer { BelowThreshold, HostFallback, CheckLane };

// A nested route runs on the calling thread's host lane until its method returns.
class RouteHostGuard {
public:
    template<class Call, class Object>
    static auto call(Call invoke, Object* method, Object* args, Object* kwargs) {
        RouteHostGuard host;
        return invoke(method, args, kwargs);
    }
private:
    RouteHostGuard() noexcept;
    ~RouteHostGuard();
    RouteHostGuard(const RouteHostGuard&) = delete;
    RouteHostGuard& operator=(const RouteHostGuard&) = delete;
    bool& accelerated_;
    bool before_;
};

// The caller holds the interpreter lock while changing process and report state.
class LanePolicy {
public:
    bool begin_setup();
    static std::size_t operand_edges(api::PolygonSet& mine, api::PolygonSet* theirs);
    // `pool`: the check's pool as checks::CheckOptions names it (0 two-layer, 1 self, 2 own polygon).
    static DistanceOffer distance_offer(api::PolygonSet& mine, api::PolygonSet* theirs,
                                        std::int64_t threshold, int pool);
    static std::int64_t request_minimum(std::int64_t count, std::int64_t threshold, bool nets);
    static std::int64_t budget_bytes(std::int64_t available);
    static std::int64_t lane_calls();
    static bool answered_since(std::int64_t before);

    // Whether the two-layer (own-polygon) checks go to the lane in this process
    // (checks::lane::two_layer_taken, own_polygon_taken).
    static bool two_layer_taken();
    static bool own_polygon_taken();

    // Read the plan and the live lane only as far as admission requires: a two-layer check
    // (`other`) where the two-layer checks are taken, a self-pool one (`lane_pool` 1), an
    // own-polygon one (2) where those are taken, each on a ready lane; `lane_pool` 0 for a pool
    // the lane does not take. A negative predicate result propagates an interface exception.
    template<class Object, class Pool, class Ready>
    static int admit_pairs(bool other, Object* plan, Object* ready, Pool lane_pool, Ready space_ready) {
        if (other) return two_layer_taken() ? space_ready(ready) : 0;
        const int pool = lane_pool(plan);
        if (pool == 2 && !own_polygon_taken()) return 0;
        return pool > 0 ? space_ready(ready) : pool;
    }

    // The adapter applies the command's own argument conversions and invokes
    // its batched kernel. Only a successfully published answer can be counted.
    template<class Submit, class... Args>
    static auto submit(bool offered, bool& answered, Submit operation, Args... args) {
        const auto before = offered ? lane_calls() : 0;
        auto result = operation(args...);
        answered = result && offered && answered_since(before);
        return result;
    }

private:
    pid_t asked_ = 0;
};

}  // namespace davinci::port::runtime
