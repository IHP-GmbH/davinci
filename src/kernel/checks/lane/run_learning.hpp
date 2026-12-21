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

// THE RUN'S OWN CPU COST, AND ITS STOPS SHARED BY THE RUN'S PROCESSES (the run feedback).
//
// An automatic run judges each finished device call: slower than the CPU would have been, and
// that operation's device work stops for the rest of the run. The CPU time it is judged against
// was the calibration's prediction; on a whole chip that line can sit far above what the run's
// own host calls take (the calibration's shapes are not the chip's), and a device path that loses
// every call never stops. Here the run LEARNS the CPU's real per-call cost from its own
// host-answered calls of the same operation, and the stops reach every process of the run. Both
// decide admission only: the answers are the CPU's either way. No driver dependency.
#pragma once
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>

namespace davinci::checks::lane {

// THE CPU'S PER-CALL COST AS THIS RUN MEASURES IT: seconds = fixed + slope * work, fitted by least
// squares to the run's host-answered calls of one operation (one kind of check), both terms
// nonnegative. `work` is what the calibration's line scales with -- its predicted variable seconds
// (per element and per marker) for a distance check or a net join, the edges of both layers for a
// relation -- so the learned line keeps the prediction's shape and takes its scale and its fixed
// cost from the run. It is used (ready) once it holds kMinCalls calls whose work spans at least a
// factor kMinSpread and its slope is positive: fewer calls, calls of one size, or a cost that does
// not grow with the work make no line to extrapolate, and the calibration's prediction stands.
// Centered running sums (Welford), so a million-edge call beside tiny ones loses no precision.
// O(1) per call, 64 bytes.
struct HostCostLearning {
    static constexpr std::int64_t kMinCalls = 3;
    static constexpr double kMinSpread = 2.0;
    std::int64_t calls = 0;
    double mean_work = 0, mean_seconds = 0;
    double work_spread = 0;  // sum of (work - mean)^2
    double co_spread = 0;    // sum of (work - mean) * (seconds - mean)
    double least = std::numeric_limits<double>::infinity(), most = 0;

    // Adds one host call; a call of no work, or a time that is not a finite nonnegative number,
    // teaches nothing. O(1).
    void record(double work, double seconds) {
        if (!(work > 0) || !std::isfinite(work) || !(seconds >= 0) || !std::isfinite(seconds)) return;
        ++calls;
        const double before = work - mean_work;
        mean_work += before / static_cast<double>(calls);
        mean_seconds += (seconds - mean_seconds) / static_cast<double>(calls);
        work_spread += before * (work - mean_work);
        co_spread += before * (seconds - mean_seconds);
        least = std::min(least, work);
        most = std::max(most, work);
    }

    // The unconstrained least-squares slope (seconds per unit of work); 0 with no spread. O(1).
    double free_slope() const { return work_spread > 0 ? co_spread / work_spread : 0; }

    // Whether the line may stand in for the calibration's prediction. O(1).
    bool ready() const { return calls >= kMinCalls && most >= kMinSpread * least && free_slope() > 0; }

    // The learned seconds of a call of `work`: the least-squares line, or -- its fixed term
    // negative -- the least-squares line through the origin (the nonnegative fit). Meaningful
    // only when ready(). O(1).
    double seconds(double work) const {
        const double slope = free_slope();
        const double fixed = mean_seconds - slope * mean_work;
        if (fixed >= 0) return fixed + slope * work;
        const double n = static_cast<double>(calls);
        const double squares = work_spread + n * mean_work * mean_work;
        const double products = co_spread + n * mean_work * mean_seconds;
        return squares > 0 ? std::max(0.0, products / squares) * work : 0;
    }
};

// Whether a finished device call lost: its measured seconds (start-up excluded) above the CPU's
// for the same call -- the learned line's at the call's work where it is ready, else the
// calibration's `predicted` seconds (none: a negative value, and then nothing is judged). Writes
// the CPU seconds it judged against to `cpu`. Equality is no loss. O(1).
inline bool device_call_lost(const HostCostLearning& learned, double work, double predicted, double measured,
                             double& cpu) {
    cpu = learned.ready() && work > 0 ? learned.seconds(work) : predicted;
    return cpu >= 0 && std::isfinite(measured) && measured > cpu;
}

// THE GROUPS a measured loss stops: the space operation's one-layer checks, the net extraction's
// joins, the widened distance checks (two-layer, own-polygon, net-constrained) and the relations.
enum class FeedbackGroup : int { Space = 0, Nets = 1, Widened = 2, Relations = 3 };
constexpr int kFeedbackGroups = 4;
// A group's learned lines: one per kind of check (RunKey's first word, 0-3), and apart for the
// calls made inside a parallel region (kind + 4: the deep pass's problems, each on one thread).
constexpr int kLearningSlots = 8;

// THE RUN'S FEEDBACK, SHARED BY ITS PROCESSES. A deck forks its table workers from the process
// that read the layout, and one worker at a time holds the card; each worker that takes it pays
// the lane's start-up and, judging only by its own calls, makes its first device call before it
// has learned anything (a pass's largest problem goes first). One page mapped shared and
// anonymous when the engine is loaded: every process forked after that shares it, so a loss
// measured in one worker stops that group in all of them, and every worker's host calls teach one
// learned line per group and slot. The stops are lock-free atomic words (address-free, valid
// across processes); the lines sit behind a word taken by a BOUNDED try-lock -- a process killed
// while it holds it (a few arithmetic operations) leaves the shared lines unread and unfed, never
// a waiting process: each process keeps its own lines beside them (RunFeedback). The process that
// mapped the page (`owner`) clears it when it starts an automatic run; a forked worker's start
// leaves it, so the run's stops and lines persist across its tables. O(1) per call.
struct SharedStops {
    std::atomic<std::uint32_t> stopped[kFeedbackGroups];
    std::atomic<std::uint32_t> lines_lock;
    pid_t owner = 0;
    HostCostLearning lines[kFeedbackGroups][kLearningSlots];

    // Whether `group` is stopped for the run. O(1).
    bool is_stopped(FeedbackGroup group) const {
        return stopped[static_cast<int>(group)].load(std::memory_order_acquire) != 0;
    }
    // Stops `group` for every process of the run. O(1).
    void stop(FeedbackGroup group) { stopped[static_cast<int>(group)].store(1, std::memory_order_release); }

    // Takes the lines' word within a bounded number of attempts; false when another process holds
    // it that long (the caller then goes without the shared lines). O(1).
    bool try_lock_lines() {
        for (int attempt = 0; attempt < 4096; ++attempt) {
            std::uint32_t free_word = 0;
            if (lines_lock.compare_exchange_weak(free_word, 1, std::memory_order_acquire, std::memory_order_relaxed))
                return true;
        }
        return false;
    }
    void unlock_lines() { lines_lock.store(0, std::memory_order_release); }

    // Adds a host call to the run's line of `group` and `slot` (skipped if the word is not had). O(1).
    void learn(FeedbackGroup group, int slot, double work, double seconds) {
        if (slot < 0 || slot >= kLearningSlots || !try_lock_lines()) return;
        lines[static_cast<int>(group)][slot].record(work, seconds);
        unlock_lines();
    }
    // A copy of the run's line of `group` and `slot`; an empty line if the word is not had. O(1).
    HostCostLearning line(FeedbackGroup group, int slot) {
        HostCostLearning copy;
        if (slot < 0 || slot >= kLearningSlots || !try_lock_lines()) return copy;
        copy = lines[static_cast<int>(group)][slot];
        unlock_lines();
        return copy;
    }

    // Clears every stop and line when `pid` mapped the page (a new run in that process); a forked
    // worker's call leaves the run's. The word is cleared too: no other process of a new run
    // holds it. O(groups x slots).
    void start_run(pid_t pid) {
        if (pid != owner) return;
        for (auto& word : stopped) word.store(0, std::memory_order_release);
        for (auto& group : lines)
            for (auto& slot : group) slot = HostCostLearning{};
        lines_lock.store(0, std::memory_order_release);
    }
};
static_assert(std::atomic<std::uint32_t>::is_always_lock_free, "the shared feedback needs lock-free words");
static_assert(sizeof(SharedStops) <= 4096, "the shared feedback is one page");

// Maps the run's feedback page (shared, anonymous) and names the calling process its owner; a
// process-local page where the mapping fails (the stops and lines are then the process's own).
// Called once, at load. O(1); one page.
inline SharedStops* map_shared_stops() {
    void* page = ::mmap(nullptr, sizeof(SharedStops), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    static SharedStops local_page{};
    SharedStops* stops = page == MAP_FAILED ? &local_page : new (page) SharedStops{};
    for (auto& word : stops->stopped) word.store(0, std::memory_order_relaxed);
    stops->lines_lock.store(0, std::memory_order_relaxed);
    stops->owner = ::getpid();
    return stops;
}

}  // namespace davinci::checks::lane
