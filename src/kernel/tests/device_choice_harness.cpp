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

// Exercise the production chooser with bounded, deterministic engine substitutes. These
// substitutes test policy and cache behavior without claiming to validate GPU arithmetic.
#ifdef TEST_REAL_DRIVER
#include "checks/lane/driver.cpp"
#include "port/runtime/cuda_lane.cpp"  // the CUDA routes the driver reaches
#endif
#include "checks/lane/choice.hpp"
#include "checks/distance_checks.hpp"
#include "connectivity/net_components.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include "test_timing.hpp"

namespace {
int active = -1, activated = 0, cpu_calls = 0, device_calls = 0;
std::string scenario;
#ifdef TEST_REAL_DRIVER
auto& counts = davinci::checks::lane::state().counts;
#else
davinci::checks::lane::Counters counts;
#endif

// Supply the observation consumed by the chooser's scratch timing hook; O(1).
void wait_work(bool device) {
    const double milliseconds = device ? ((scenario == "slow" || scenario == "forced" || scenario == "laptop_forced") ? 40 : (active == 0 ? 1 : 25)) : 15;
    test_timing::seconds = milliseconds / 1000;
    if (device) ++device_calls;
    else ++cpu_calls;
}
}  // namespace

namespace davinci::checks::lane {
// Counter snapshot for the fake space entry point; O(1).
#ifndef TEST_REAL_DRIVER
Counters counters() { return counts; }
#endif
}
namespace davinci::checks {
// Fake engine answer: one row, optionally wrong or declined, with supplied timing observations.
// The selector's real synthetic inputs and options reach this entry point. O(rows).
void positive_check_pairs(CompareOp, const EdgeSpan& a, const EdgeSpan& b,
                          const CheckOptions& options, PositiveResult& result) {
    // the chooser's synthetic input, divided as the engine divides it for tests
    // (DAVINCI_LANE_CALIBRATION_DIVISOR, a power of two up to 256; 1 when unset)
    const char* divided = std::getenv("DAVINCI_LANE_CALIBRATION_DIVISOR");
    const long long divisor = divided ? std::atoll(divided) : 1;
    assert((a.n == 262144 / divisor || a.n == 65536 / divisor) && b.n == a.n && options.threads > 0);
    const bool device = options.lane_budget_bytes != 0;
    wait_work(device);
    if (device && scenario != "declined") {
        ++counts.calls;
        if (!std::getenv("DAVINCI_LANE_HAND_BACK") || std::atoi(std::getenv("DAVINCI_LANE_HAND_BACK")) != 1)
            ++counts.device_decided_calls;
        if (scenario == "handback") counts.host_subjects += a.n / 4;
        if (scenario == "partial") counts.host_subjects += a.n / 8;
    }
#ifdef TEST_REAL_DRIVER
    if (device && std::getenv("DAVINCI_LANE_FAIL_READ_BACK")) {
        lane::SelfAnswer answer;
        answer.row_count = 1;
        answer.hold = std::unique_lock<std::mutex>(lane::state().lock);
        std::int64_t rows[10]{};
        assert(!answer.widen_rows_into(rows, 1));
    }
#endif
    result.rows = options.rule_dbu > 50 ? 4 * a.n : 1;
    result.first.resize(4 * result.rows);
    result.second.resize(4 * result.rows);
    for (std::int64_t row = 0; row < result.rows; ++row) {
        const std::int64_t first[] = {row, 0, row + 10, 0}, second[] = {row, 1, row + 10, 1};
        std::copy_n(first, 4, result.first.data() + 4 * row);
        std::copy_n(second, 4, result.second.data() + 4 * row);
    }
    if (device && active == 0 && (scenario == "wrong" || scenario == "forced_wrong")) result.second[0] = 99;
#ifdef TEST_REAL_DRIVER
    // Real CPU fitting also finishes engine calls while configuration is locked.
    lane::finish_run_call(lane::Op::Space, {}, a.n, result.rows, 0.01, device);
#endif
}
}
namespace davinci::connectivity {
// Fake net labels exercise exact dense-label comparison and all-join participation. O(rings).
void net_components(const std::vector<RingSpan>& layers, const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                    int threads, int64_t* component, NetComponentStats& stats, const NetLaneOptions& lane) {
    assert(layers.size() == 2 && pairs.size() == 3 && threads > 0);
    const bool device = lane.min_rings != 0;
    wait_work(device);
    std::fill(component, component + layers[0].rings + layers[1].rings, 0);
    if (device && scenario != "declined") {
        stats.device_joins = 3;
        counts.net_joins += 3;
        if (!std::getenv("DAVINCI_LANE_NET_HAND_BACK") || std::atoi(std::getenv("DAVINCI_LANE_NET_HAND_BACK")) != 1)
            counts.net_decided_joins += 3;
        if (scenario == "handback") counts.net_host_queries += 3 * layers[0].rings;
    }
    if (device && active == 0 && (scenario == "wrong" || scenario == "forced_wrong")) component[0] = 99;
}
}

// Run one choice and print whether calibration actually invoked device activation. O(workloads).
int main(int argc, char** argv) {
    if (std::getenv("TEST_IMAGE_WAIT")) { std::cout << "loaded" << std::endl; std::cin.get(); }
    using namespace davinci::checks::lane;
    assert(argc == 4);
    scenario = argv[2];
    test_timing::force_lock_timeout = std::getenv("TEST_CHOICE_LOCK_TIMEOUT");
#ifdef TEST_WRONG_IMAGE
    if (scenario == "normal") scenario = "wrong";
#endif
    const Op op = std::string(argv[3]) == "space" ? Op::Space : Op::Nets;
    DeviceIdentity a, b;
    a.platform = b.platform = "Test platform";
    a.name = "Fast device";
    b.name = "Slow device";
    if (scenario == "laptop" || scenario == "laptop_forced") { a.name = "NVIDIA 5070"; b.name = "Intel"; }
    a.driver = b.driver = "1";
    a.pci = "0000:01:00.0";
    b.pci = "0000:02:00.0";
    a.gpu = b.gpu = a.fp64 = b.fp64 = a.int64 = b.int64 = true;
    auto activate = [](std::size_t index, std::string&) {
        active = static_cast<int>(index);
        ++activated;
        return true;
    };
    const bool forced = scenario == "forced" || scenario == "forced_wrong" || scenario == "forced_readback" || scenario == "laptop_forced";
    if (scenario == "laptop_forced") a = b;
    const std::vector<DeviceIdentity> candidates = forced ? std::vector<DeviceIdentity>{a} : std::vector<DeviceIdentity>{a, b};
    const auto choice = choose_operation(op, candidates, "synthetic program", argv[1], 2,
                                         forced, scenario == "test", activate, [](std::size_t) { return 0.002; });
    const bool calibrate = scenario != "test";
    if (calibrate) {
        assert(choice.costs.size() == candidates.size());
        for (const auto& cost : choice.costs) {
            assert(cost.cpu.fixed >= 0 && cost.cpu.per_element >= 0 && cost.cpu.per_marker >= 0 && cost.startup >= 0);
        }
        if (std::getenv("TEST_OFFLINE_CACHE")) {
            const auto cached = cached_operation(op, "synthetic program", argv[1], 2, "");
            assert(cached.costs.size() == choice.costs.size());
            for (size_t i = 0; i < cached.costs.size(); ++i) {
                assert(cached.costs[i].startup == choice.costs[i].startup);
                assert(cached.costs[i].cpu.fixed == choice.costs[i].cpu.fixed);
                assert(cached.costs[i].device.per_element == choice.costs[i].device.per_element);
                assert(cached.costs[i].cpu.per_marker == choice.costs[i].cpu.per_marker);
                assert(cached.costs[i].device.per_marker == choice.costs[i].device.per_marker);
                assert(cached.costs[i].few_marker_ratio == choice.costs[i].few_marker_ratio);
            }
            const auto restricted = cached_operation(op, "synthetic program", argv[1], 2, "Slow device");
            assert(restricted.rejected == std::vector<size_t>{0});
            assert(cached_operation(op, "changed source", argv[1], 2, "").costs.empty());
            const auto other_team = cached_operation(op, "synthetic program", argv[1], 3, "");
            assert(other_team.costs.size() == choice.costs.size());
            assert(cpu_calls == (activated ? (op == Op::Space ? 12 : 8) : 0));
        }
    }
    const int points = op == Op::Space ? 3 : 2;
    if (activated) assert(cpu_calls == points * (std::getenv("TEST_OFFLINE_CACHE") ? 4 : 3) &&
                          device_calls == 3 * points * int(candidates.size()) && activated == int(candidates.size()));
    else assert(cpu_calls == 0 && device_calls == 0);
    if ((scenario == "wrong" || scenario == "forced_wrong")) assert(choice.rejected == std::vector<std::size_t>{0});
    if (scenario == "declined") assert((choice.rejected == std::vector<std::size_t>{0, 1}));
    if (scenario == "forced_readback" || scenario == "readback") {
        std::cerr << "chosen=" << choice.chosen << " calls=" << counts.calls
                  << " decided=" << counts.device_decided_calls << " failures=" << counts.read_back_failures
                  << " " << choice.report << std::endl;
        assert(choice.chosen == -1 && !choice.rejected.empty());
        assert(counts.calls == 0 && counts.device_decided_calls == 0 && (!activated || counts.read_back_failures > 0));
    } else if (scenario == "slow" || scenario == "wrong" || scenario == "declined" || scenario == "forced_wrong" || scenario == "handback") assert(choice.chosen == -1);
    else assert(choice.chosen == 0);
    if (!calibrate) assert(activated == 0);
    std::cout << activated << '\n' << choice.report << '\n';
    return 0;
}
