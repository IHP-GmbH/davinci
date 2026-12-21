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
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <csignal>
#include <sys/prctl.h>
#endif

namespace {
using namespace davinci::checks::lane;

// A forked child of these tests dies with the process that forked it: an assertion that aborts
// the parent would otherwise leave the child blocked on its pipe, holding the test's output open
// until the caller's hang guard. Called first thing in the child. O(1).
void die_with_parent(pid_t parent) {
#ifdef __linux__
    ::prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
    if (::getppid() != parent) ::_exit(1);  // the parent died before the signal was armed
}

// THE RUN'S LEARNED CPU LINE (run_learning.hpp): exact synthetic host calls recover the line, too
// little or flat evidence leaves the calibration's prediction standing. O(1).
void learned_line_assertions() {
    HostCostLearning line;
    line.record(1, 2.5);
    line.record(2, 4.5);
    assert(!line.ready());  // two calls are no line
    line.record(0, 1);      // no work: teaches nothing
    line.record(3, std::nan(""));
    assert(line.calls == 2);
    line.record(5, 10.5);
    assert(line.ready());
    assert(std::abs(line.seconds(10) - 20.5) < 1e-9);  // 0.5 s fixed + 2 s per unit
    HostCostLearning flat;  // one size only: no spread to fit a slope on
    for (int i = 0; i < 5; ++i) flat.record(4, 1 + 0.1 * i);
    assert(!flat.ready());
    HostCostLearning shrinking;  // a cost that falls with the work is no line to extrapolate
    for (const double w : {1.0, 2.0, 4.0}) shrinking.record(w, 1 / w);
    assert(!shrinking.ready());
    HostCostLearning steep;  // a negative fixed term: the least-squares line through the origin
    for (const double w : {1.0, 2.0, 3.0}) steep.record(w, w - 1);
    assert(steep.ready() && std::abs(steep.seconds(7) - 4.0) < 1e-12);  // 8/14 per unit
    double cpu = 0;
    assert(device_call_lost(line, 10, 100, 21, cpu) && std::abs(cpu - 20.5) < 1e-9);  // learned, not predicted
    assert(!device_call_lost(flat, 10, 100, 21, cpu) && cpu == 100);                   // predicted stands
    assert(!device_call_lost(flat, 10, -1, 1e9, cpu));                                  // nothing to judge by
}

// THE RUN FEEDBACK ON THE REAL DRIVER: host calls teach each group's line, a device call is judged
// by it, a loss stops the group in this process and in a forked worker of the run, and the next run
// in the process that mapped the stops clears them. O(1) calls.
int learned_feedback() {
    learned_line_assertions();
    std::string why;
    deferred_run = true;
    const OperationCost cost{{0, 0.01, 0.001}, {0, 0.001, 0.01}, 0, 0.01};
    run_choices[0].chosen = 0;
    run_choices[0].costs = {cost};
    state(Op::Space).ok = true;  // driver-free stand-in for an already opened eligible lane
    // one-layer space: the run's CPU is ten times faster than the calibration's line
    const RunKey space{0, 33, 33};
    for (const double edges : {100.0, 200.0, 400.0}) finish_run_call(Op::Space, space, edges, 0, 0.001 * edges, false);
    assert(run_feedback[0].host[0].ready() && !run_feedback[0].host[1].ready());
    // a call made inside a parallel region (a deep-pass problem on one thread) learns apart
    bool nested = false;
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
            nested = omp_in_parallel() != 0;
            finish_run_call(Op::Space, RunKey{1, 66, 66}, 100, 0, 5, false);
        }
    }
    assert(run_feedback[0].host[nested ? 5 : 1].calls == 1 && run_feedback[0].host[nested ? 1 : 5].calls == 0);
    assert(run_feedback[0].host[0].calls == 3 && run_feedback[0].host[4].calls == 0);
    CallPrediction admitted;
    assert(admit_run(Op::Space, 10000, why, space, &admitted));
    assert(std::abs(admitted.cpu_seconds - 100) < 1e-9);
    // 20 s on the device: under the predicted 100 s, over the learned 10 s -- a loss
    finish_run_call(Op::Space, space, 10000, 0, 20, true, admitted);
    assert(run_feedback[0].stopped && shared_stops->is_stopped(FeedbackGroup::Space));
    assert(!admit_run(Op::Space, 10000, why, space) && why.find("stopped") != std::string::npos);
    assert(choice_report().find("run's learned CPU cost") != std::string::npos);
    assert(choice_report().find("learned_cpu_s=10") != std::string::npos);
    // two-layer: the run's CPU is ten times SLOWER, so a call over the prediction still wins
    const RunKey two_layer{2, 44, 55};
    for (const double edges : {100.0, 200.0, 400.0}) finish_widened_call(two_layer, edges, 0, 0.1 * edges, false, {});
    finish_widened_call(two_layer, 10000, 0, 150, true, CallPrediction{100, 0});
    assert(!two_layer_feedback.stopped && !shared_stops->is_stopped(FeedbackGroup::Widened));
    assert(!widened_stopped(why));
    finish_widened_call(two_layer, 10000, 0, 1001, true, CallPrediction{100, 0});
    assert(two_layer_feedback.stopped && shared_stops->is_stopped(FeedbackGroup::Widened) && widened_stopped(why));
    // relations: nothing is judged before the run has learned the CPU relation's line
    assert(run_learning_active() && relations_taken());
    finish_relation_call(100000, 1000, true);
    assert(relations_taken());
    for (const double edges : {1000.0, 2000.0, 4000.0}) finish_relation_call(edges, 1e-6 * edges, false);
    finish_relation_call(100000, 0.09, true);         // learned 0.1 s: a win
    finish_relation_call(100000, 0.5, true, 0.45);    // its start-up is not held against it
    assert(relations_taken());
    finish_relation_call(100000, 0.2, true);
    assert(!relations_taken() && shared_stops->is_stopped(FeedbackGroup::Relations));
    // A FORKED WORKER OF THE RUN: its own start keeps the run's stops, and a loss it measures
    // reaches the process that forked it
    const pid_t child = ::fork();
    assert(child >= 0);
    if (child == 0) {
        bool ok = !deferred_run;  // the fork handler reset the worker's own run state
        prepare_run("", 2, why);
        ok = ok && deferred_run && shared_stops->is_stopped(FeedbackGroup::Space);
        ok = ok && !admit_run(Op::Space, 10000, why, space) && !relations_taken();
        // the run's two-layer line, learned in the process that forked this one: a call over the
        // prediction but under that line is no loss, though this worker made no host call
        run_choices[0].chosen = 0;  // the worker's own start read an empty cache
        run_choices[0].costs = {cost};
        ok = ok && two_layer_feedback.host[2].calls == 0 && shared_stops->line(FeedbackGroup::Widened, 2).ready();
        finish_widened_call(two_layer, 10000, 0, 150, true, CallPrediction{100, 0});
        ok = ok && !two_layer_feedback.stopped &&
             two_layer_feedback.last_call.find("learned_cpu_s=1000 ") != std::string::npos;
        run_choices[1].chosen = 0;
        run_choices[1].costs = {cost};
        for (const double rings : {100.0, 200.0, 400.0}) finish_run_call(Op::Nets, {}, rings, 0, 0.001 * rings, false);
        finish_run_call(Op::Nets, {}, 10000, 0, 20, true, CallPrediction{100, 0});
        ok = ok && run_feedback[1].stopped && shared_stops->is_stopped(FeedbackGroup::Nets);
        ::_exit(ok ? 0 : 1);
    }
    int status = 0;
    assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(!run_feedback[1].stopped && shared_stops->is_stopped(FeedbackGroup::Nets));
    assert(!admit_run(Op::Nets, 10000, why) && why.find("stopped") != std::string::npos);
    // the next run of the process that mapped the stops starts clean
    prepare_run("", 2, why);
    for (int g = 0; g < kFeedbackGroups; ++g) assert(!shared_stops->is_stopped(static_cast<FeedbackGroup>(g)));
    assert(shared_stops->line(FeedbackGroup::Space, 0).calls == 0);
    assert(shared_stops->line(FeedbackGroup::Widened, 2).calls == 0);
    assert(!run_feedback[0].stopped && !two_layer_feedback.stopped && !relation_feedback.stopped);
    assert(run_feedback[0].host[0].calls == 0 && relation_feedback.host[0].calls == 0);
    // a word held past the bounded try (a process killed holding it): lines skipped, nothing waits
    run_choices[0].chosen = 0;  // the new run read an empty cache
    run_choices[0].costs = {cost};
    shared_stops->lines_lock.store(1);
    finish_run_call(Op::Space, space, 100, 0, 0.1, false);
    assert(run_feedback[0].host[0].calls == 1 && shared_stops->line(FeedbackGroup::Space, 0).calls == 0);
    shared_stops->lines_lock.store(0);
    assert(shared_stops->line(FeedbackGroup::Space, 0).calls == 0);
    // costs a test fixed (DAVINCI_LANE_RUN_COSTS): judged by them alone, nothing learned
    test_costs_fixed[0] = true;
    for (const double edges : {200.0, 400.0, 800.0}) finish_run_call(Op::Space, space, edges, 0, 0.001 * edges, false);
    assert(run_feedback[0].host[0].calls == 1 && shared_stops->line(FeedbackGroup::Space, 0).calls == 0);
    finish_run_call(Op::Space, space, 10000, 0, 20, true, CallPrediction{100, 0});
    assert(!run_feedback[0].stopped && !shared_stops->is_stopped(FeedbackGroup::Space));
    state(Op::Space).ok = false;
    std::cout << "learned-feedback: run learning assertions passed\n";
    return 0;
}

// THE NETS' ADMISSION ASKED EARLY (nets_lane_refuses_now): a card another process holds refuses
// every call before the caller builds anything; a free card is probed and released (a forked
// worker then takes it); a lane open here, or an explicit configuration, leaves the call's own
// admission to decide; a measured loss refuses. O(1) calls.
int early_decline() {
    ::setenv("DAVINCI_LANE_DEVICE_SLOTS", "1", 1);  // one slot on the card: one holder refuses the others
    std::string why;
    assert(!nets_lane_refuses_now(why));  // an explicit configuration: never refused early
    deferred_run = true;
    DeviceIdentity identity;
    identity.platform = "Test platform";
    identity.name = "Full device";
    identity.pci = "0000:01:00.0";
    run_choices[1].costs = {OperationCost{{0, 0.01, 0}, {0, 0.001, 0}, 0, 0}};
    run_choices[1].identities = {identity};
    assert(!nets_lane_refuses_now(why));  // the card is free
    int ready[2], done[2];
    assert(::pipe(ready) == 0 && ::pipe(done) == 0);
    const pid_t parent = ::getpid();
    const pid_t child = ::fork();
    assert(child >= 0);
    if (child == 0) {  // a worker of the run takes the card the probe released
        die_with_parent(parent);
        std::string mine;
        int holders = 0;
        char c = hold_device(identity, mine, &holders) && holders > 0 ? 'y' : 'n';
        const bool told = ::write(ready[1], &c, 1) == 1;
        const bool waited = ::read(done[0], &c, 1) == 1;
        ::_exit(told && waited ? 0 : 1);
    }
    char c = 0;
    assert(::read(ready[0], &c, 1) == 1 && c == 'y');
    assert(nets_lane_refuses_now(why) && why.find("in use by another process") != std::string::npos);
    state(Op::Nets).ok = true;  // a lane open here: the call's own admission decides
    assert(!nets_lane_refuses_now(why));
    state(Op::Nets).ok = false;
    c = 'x';
    assert(::write(done[1], &c, 1) == 1);
    int status = 0;
    assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(!nets_lane_refuses_now(why));  // released with the worker
    shared_stops->stop(FeedbackGroup::Nets);  // a loss measured in another process of the run
    assert(nets_lane_refuses_now(why) && why.find("stopped") != std::string::npos);
    shared_stops->start_run(::getpid());
    run_choices[1].rejected = {0};
    assert(nets_lane_refuses_now(why) && why.find("no device candidate") != std::string::npos);
    std::cout << "relation-early-decline: early admission assertions passed\n";
    return 0;
}

// A child that holds a slot of `identity`'s card (or finds none free) and reports it on `ready`,
// then waits on `done`. Returns the child's pid. O(1) calls.
pid_t holding_child(const DeviceIdentity& identity, int ready, int done) {
    const pid_t parent = ::getpid();
    const pid_t child = ::fork();
    assert(child >= 0);
    if (child == 0) {
        die_with_parent(parent);
        std::string mine;
        int holders = 0;
        const bool held = hold_device(identity, mine, &holders);
        char c = held && holders > 0 ? 'y' : held ? 'o' : 'n';
        if (!held && mine.find("one per slot of the card") == std::string::npos) c = 'x';
        const bool told = ::write(ready, &c, 1) == 1;
        const bool waited = ::read(done, &c, 1) == 1;
        ::_exit(told && waited ? 0 : 1);
    }
    return child;
}

// THE CARD'S SLOTS (hold_device, DAVINCI_LANE_DEVICE_SLOTS=2 set by the test): two processes hold
// one card at once, each with half of the card's room; a third finds every slot held; a holder
// that exits gives its share back; a holder keeps an eighth of its share between calls. O(1) calls.
int shared_slots() {
    assert(device_slots() == 2);
    std::string why;
    deferred_run = true;
    DeviceIdentity identity;
    identity.platform = "Test platform";
    identity.name = "Full device";
    identity.pci = "0000:01:00.0";
    auto slot = std::make_shared<DeviceSlot>();
    slot->facts.global_bytes = std::uint64_t{8} << 30;
    LaneState& lane = state(Op::Space);
    int holders = 0;
    assert(hold_device(identity, why, &holders) && holders == 1);
    lane.slot = slot;
    slot->held = true;
    slot->lock_key = device_lock_key(identity);
    const std::size_t whole = static_cast<std::size_t>(6) << 30;  // three quarters of 8 GiB
    assert(room_on_device(lane) == whole);
    assert(hold_device(identity, why, &holders) && holders == 1);  // held again: the same slot
    int ready[2], done[2], ready2[2], done2[2];
    assert(::pipe(ready) == 0 && ::pipe(done) == 0 && ::pipe(ready2) == 0 && ::pipe(done2) == 0);
    const pid_t first = holding_child(identity, ready[1], done[0]);
    char c = 0;
    assert(::read(ready[0], &c, 1) == 1 && c == 'y');  // the second slot
    slot->holders_read_ns.store(0);                    // read the slot files now, not once a second
    assert(holders_of(*slot) == 2 && room_on_device(lane) == whole / 2);
    assert(kept_device_bytes(lane) == whole / 2 / 8);
    const pid_t second = holding_child(identity, ready2[1], done2[0]);
    assert(::read(ready2[0], &c, 1) == 1 && c == 'n');  // every slot held
    c = 'x';
    assert(::write(done2[1], &c, 1) == 1);
    int status = 0;
    assert(::waitpid(second, &status, 0) == second && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    // the probe that lets a slot go is not counted as a holder, and takes the slot back next
    assert(::write(done[1], &c, 1) == 1);
    assert(::waitpid(first, &status, 0) == first && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    slot->holders_read_ns.store(0);
    assert(holders_of(*slot) == 1 && room_on_device(lane) == whole);
    assert(kept_device_bytes(lane) == whole / 8);
    // the cap bounds each share
    set_device_budget(std::uint64_t{1} << 30);
    assert(room_on_device(lane) == (static_cast<std::size_t>(1) << 30));
    set_device_budget(0);
    lane.slot.reset();
    deferred_run = false;
    std::cout << "shared-slots: slot assertions passed\n";
    return 0;
}

// A HOLDER CHILD LEFT BEHIND (die_with_parent): this process forks a holder of the card and exits
// without releasing it; the child must die with it, since only its death closes the output the
// caller waits for. O(1) calls.
int orphaned_holder() {
    ::setenv("DAVINCI_LANE_DEVICE_SLOTS", "1", 1);
    deferred_run = true;
    DeviceIdentity identity;
    identity.platform = "Test platform";
    identity.name = "Full device";
    identity.pci = "0000:01:00.0";
    int ready[2], done[2];
    assert(::pipe(ready) == 0 && ::pipe(done) == 0);
    const pid_t child = holding_child(identity, ready[1], done[0]);
    char c = 0;
    assert(::read(ready[0], &c, 1) == 1 && c == 'y');
    std::cout << "orphaned-holder: a holder child " << child << " is left behind\n" << std::flush;
    ::_exit(0);  // `done` never written: the child dies with this process, not with its pipe
}
}  // namespace

int main(int argc, char** argv) {
    using namespace davinci::checks::lane;
    assert(argc == 2);
    const std::string mode = argv[1];
    if (mode == "learned-feedback") return learned_feedback();
    if (mode == "relation-early-decline") return early_decline();
    if (mode == "shared-slots") return shared_slots();
    if (mode == "orphaned-holder") return orphaned_holder();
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
    } else if (mode == "forced") {
        // A RUN THAT ASKS FOR THE DEVICE (set_forced_device): the payback refuses a call saving 0.1 s
        // against a 1 s start-up; forced, it is taken, as is one below the fitted crossover, a stop
        // another process of the run measured stops nothing, nor does a measured loss here (its
        // observation is kept), and neither the widened checks nor the relations are stopped.
        assert(!admit_run(Op::Nets, 100, why) && why.find("not repaid") != std::string::npos);
        assert(!driver_load_started.load());
        assert(!forced_device());
        set_forced_device(true);
        assert(forced_device());
        shared_stops->stop(FeedbackGroup::Nets);
        assert(!nets_lane_refuses_now(why));
        assert(admit_run(Op::Nets, 100, why));
        assert(driver_load_started.load() && state(Op::Nets).ok);
        assert(state(Op::Nets).reason.find("forced by the run's device setting") != std::string::npos);
        assert(admit_run(Op::Nets, 1, why));
        CallPrediction predicted;
        assert(admit_run(Op::Nets, 10000, why, {}, &predicted));
        finish_run_call(Op::Nets, {}, 10000, 0, 1e6, true, predicted);
        assert(!run_feedback[1].stopped);
        assert(run_feedback[1].last_call.find("measured_device_s=1e+06") != std::string::npos);
        assert(admit_run(Op::Nets, 10000, why));
        two_layer_feedback.stopped = true;
        assert(!widened_stopped(why));
        relation_feedback.stopped = true;
        assert(relations_taken());
        // the measured payback back in charge: the stops hold again
        set_forced_device(false);
        assert(!admit_run(Op::Nets, 10000, why) && why.find("stopped") != std::string::npos);
        assert(widened_stopped(why) && !relations_taken());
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
