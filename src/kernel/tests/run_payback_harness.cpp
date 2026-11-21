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

// Inject measured costs into the actual driver admission, with a stand-in runtime.
#define TEST_REAL_DRIVER
#define main choice_harness_main
#include "device_choice_harness.cpp"
#undef main
#include TEST_CHOICE_SOURCE

int main(int argc, char** argv) {
    using namespace davinci::checks::lane;
    assert(argc == 2);
    const std::string mode = argv[1];
    const auto line = CostLine::fit(100, 0.12, 400, 0.42);
    assert(std::abs(line.fixed - 0.02) < 1e-12 && std::abs(line.per_element - 0.001) < 1e-12);
    RunPayback exact;
    assert(!exact.consider(1, 1)); // strict exceed, no fixed work threshold
    assert(exact.consider(0.01, 1));
    assert(!exact.consider(-10, 1));
    // Exact synthetic timings recover all three terms, including output work.
    if (mode == "marker-fit" || mode == "marker-history" || mode == "feedback") {
        const auto fitted = CostLine::fit({{{100, 2, 0.124}, {400, 8, 0.436}, {100, 800, 1.72}}});
        assert(std::abs(fitted.fixed - 0.02) < 1e-10);
        assert(std::abs(fitted.per_element - 0.001) < 1e-10);
        assert(std::abs(fitted.per_marker - 0.002) < 1e-10);
        const auto constrained = CostLine::fit({{{100, 0, 1}, {400, 0, 0.5}, {100, 800, 0.1}}});
        assert(constrained.fixed >= 0 && constrained.per_element >= 0 && constrained.per_marker >= 0);
        if (mode == "marker-fit") { std::cout << "three-point marker fit passed\n"; return 0; }
        deferred_run = true;
        auto& choice = run_choices[0];
        choice.chosen = 0;
        choice.costs = {{{0, 0.01, 0.001}, {0, 0.001, 0.01}, 0, 0.01}};
        state(Op::Space).ok = true; // driver-free stand-in for an already opened eligible lane
        const RunKey dense{0, 11, 11}, sparse{0, 22, 22}, isolated{1, 11, 11};
        std::string why;
        assert(admit_run(Op::Space, 10000, why, dense));
        finish_run_call(Op::Space, dense, 1000, 8000, 1, false);
        assert(!admit_run(Op::Space, 10000, why, dense));
        assert(admit_run(Op::Space, 10000, why, sparse));
        assert(admit_run(Op::Space, 10000, why, isolated));
        finish_run_call(Op::Space, sparse, 1000, 0, 1, false);
        assert(admit_run(Op::Space, 10000, why, sparse));
        if (mode == "feedback") {
            CallPrediction opening;
            assert(admit_run(Op::Space, 10000, why, sparse, &opening));
            opening.startup_seconds = 200;
            finish_run_call(Op::Space, sparse, 10000, 0, 201, true, opening);
            assert(!run_feedback[0].stopped); // startup was already paid by the admission ledger
            CallPrediction snapshot;
            assert(admit_run(Op::Space, 10000, why, sparse, &snapshot));
            // A concurrent CPU completion must not inflate the earlier call's prediction.
            finish_run_call(Op::Space, sparse, 1000, 1000000, 1, false);
            finish_run_call(Op::Space, sparse, 10000, 0, 101, true, snapshot);
            assert(!admit_run(Op::Space, 10000, why, sparse));
            assert(!admit_run(Op::Space, 1000000, why, isolated));
            finish_run_call(Op::Space, sparse, 10000, 0, 0.1, false);
            assert(!admit_run(Op::Space, 10000, why, sparse));
            assert(why.find("remainder") != std::string::npos || why.find("stopped") != std::string::npos);
            assert(!run_feedback[1].stopped); // the other operation has its own feedback
            prepare_run("", 2, why);
            assert(!run_feedback[0].stopped && run_markers[0].empty());
        }
        state(Op::Space).ok = false;
        std::cout << mode << ": admission assertions passed\n";
        return 0;
    }
    // Supplied deterministic timing observations: ratios are model tests, not hardware measurements.
    if (mode == "marker-report") {
        const auto cpu = CostLine::fit({{{100, 2, 0.124}, {400, 8, 0.436}, {100, 800, 1.72}}});
        const auto device = CostLine::fit({{{100, 2, 0.04}, {400, 8, 0.13}, {100, 800, 8.02}}});
        const char* names[] = {"sram", "phot", "lumos@0.3"};
        const double edges[] = {2749783, 198870, 1172894}, markers[] = {0, 160, 1660253};
        for (int i = 0; i < 3; ++i) {
            const double observed_cpu = 0.02 + 0.001 * edges[i] + 0.002 * markers[i];
            const double observed_device = 0.01 + 0.0001 * edges[i] + 0.01 * markers[i];
            const double predicted = cpu.seconds(edges[i], markers[i]) / device.seconds(edges[i], markers[i]);
            const double observed = observed_cpu / observed_device;
            assert(std::abs(predicted - observed) < 1e-10);
            assert((predicted > 1) == (i != 2));
            std::cout << "{\"case\":\"" << names[i] << "\",\"label\":\"synthetic supplied timings; no hardware claim\",";
            std::cout << "\"predicted_cpu_over_device\":" << predicted
                      << ",\"supplied_cpu_over_device\":" << observed << "}\n";
        }
        return 0;
    }
    DeviceIdentity identity;
    identity.platform = "Test platform";
    identity.platform_version = "OpenCL 1.2";
    identity.name = "Full device";
    identity.driver = "1";
    identity.pci = "0000:01:00.0";
    identity.build_options = "-cl-std=CL1.2 -D LANE_COUNTER64=1";
    identity.gpu = identity.fp64 = identity.int64 = true;
    if (mode == "warnings") {
        auto slot = std::make_shared<DeviceSlot>();
        slot->facts.description = "stand-in device";
        state(Op::Space).slot = slot;
        state(Op::Nets).slot = slot;
        set_warning_handler([](const std::string& message) { std::cout << "WARNING: " << message << '\n'; });
        reject_answer(Op::Space, "space", 7, 1);
        assert(counters().rejected_answers == 1);
        reject_answer(Op::Nets, "isolated", 9, 2);
        assert(counters().rejected_answers == 2);
        assert(!driver_load_started.load());
        return 0;
    }
    // A separate writer calibrates at team 12. Readers run under a different team
    // and affinity in fresh processes; only their CPU points may need measurement.
    if (mode == "publish" || mode == "worker") {
        std::string why;
        if (mode == "publish") {
            for (Op op : {Op::Space, Op::Nets}) {
                const auto choice = choose_operation(op, {identity}, program_source(op), cache_directory(),
                    12, false, false, [](std::size_t, std::string&) { active = 0; return true; },
                    [](std::size_t) { return 0.001; });
                assert(choice.chosen == 0);
            }
            assert(!driver_load_started.load());
        } else {
            assert(prepare_run("", 2, why));
            const int measured = cpu_calls;
            assert(measured == 5 || measured == 0);
            assert(!driver_load_started.load());
            std::ifstream maps("/proc/self/maps");
            const std::string mapping(std::istreambuf_iterator<char>(maps), {});
            assert(mapping.find("libOpenCL") == std::string::npos);
            assert(why.find("CPU measurement") != std::string::npos);
            assert(prepare_run("", 2, why));
            assert(cpu_calls == measured); // cached within the process, even if writes fail
            std::cout << "cpu_calls=" << measured << "\n" << why;
            assert(admit_run(Op::Nets, 10000, why));
            assert(driver_load_started.load() && state(Op::Nets).ok);
        }
        std::cout << mode << ": cross-team device evidence passed\n";
        return 0;
    }
    // Six 1-second CPU calls save 0.1 seconds each: less than the measured 1s startup.
    std::string why;
    if (mode != "missing") {
        const auto directory = prepare_cache(cache_directory(), why);
        assert(directory);
        for (Op op : {Op::Space, Op::Nets}) {
            const double count = (op == Op::Space ? 262144.0 : 131072.0) / calibration_divisor();
            Measurements values;
            values.cpu = count * 0.01;
            values.small_cpu = count / 4 * 0.01;
            values.devices = {{0.2 + count * 0.007, 0.2 + count / 4 * 0.007, 1.0, true, "exact"}};
            values.dense_cpu = values.cpu / 4;
            values.devices[0].dense = 0.2 + count / 4 * 0.007;
            values.chosen = winner(values);
            const auto base = base_key_for(op, program_source(op), 2);
            const auto path = "lane-choice-" + std::string(op == Op::Space ? "space" : "nets") + "-" +
                              std::to_string(hash_text(base + "|" + identity.key())) + ".txt";
            write_choice(directory, path, {identity}, values);
            write_cpu(directory, base, {values.cpu, values.small_cpu, values.dense_cpu});
            const auto device_base = device_key_for(op, program_source(op));
            write_device(directory, device_base, identity, values.devices[0]);
            publish_manifest(directory, device_base, {identity});
        }
        assert(prepare_run("", 2, why));
        assert(!driver_load_started.load());
    }
    if (mode == "short") {
        for (int i = 0; i < 6; ++i) {
            SelfCheck job;
            job.edge_count = 100;
            SelfAnswer answer;
            assert(!run_self_check(job, answer, why));
        }
        assert(!driver_load_started.load());
        const auto c = counters();
        assert(c.calls == 0 && c.declined == 0 && c.net_joins == 0 && c.build_seconds == 0);
        assert(!runtime().library);
    } else if (mode == "large") {
        assert(admit_run(Op::Nets, 10000, why));
        assert(driver_load_started.load() && state(Op::Nets).ok);
        assert(!admit_run(Op::Nets, 1, why)); // below fitted crossover even after open
        assert(admit_run(Op::Nets, 100, why)); // positive saving no longer pays startup
    } else if (mode == "cumulative") {
        for (int i = 0; i < 4; ++i) assert(!admit_run(Op::Nets, 140, why));
        assert(admit_run(Op::Nets, 140, why));
        assert(state(Op::Nets).ok);
    } else if (mode == "mixed") {
        for (int i = 0; i < 4; ++i) assert(!admit_run(i % 2 ? Op::Space : Op::Nets, 140, why));
        assert(admit_run(Op::Nets, 140, why));
    } else if (mode == "missing") {
        std::string report;
        assert(!prepare_run("", 2, report));
        assert(!driver_load_started.load());
        assert(cpu_calls == 0);
        std::ifstream maps("/proc/self/maps");
        const std::string mapping(std::istreambuf_iterator<char>(maps), {});
        assert(mapping.find("libOpenCL") == std::string::npos);
    } else return 2;
    std::cout << mode << ": payback and driver assertions passed\n";
}
