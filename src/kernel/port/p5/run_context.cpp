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
#include "run_context.hpp"

#include <cerrno>
#include <chrono>
#include <climits>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

namespace davinci::port::p5 {
namespace {
// Leave one third of the idle budget free for competing work and barriers.
constexpr int idle_reserve_divisor = 3;

int machine_cores() {
    return std::max(1u, std::thread::hardware_concurrency());
}

int affinity_cores(int fallback) {
#ifdef __linux__
    // Dynamic masks also cover hosts with CPU indices beyond CPU_SETSIZE.
    for (int count = 128; count <= 1048576; count *= 2) {
        cpu_set_t* mask = CPU_ALLOC(count);
        if (!mask) return fallback;
        const auto bytes = CPU_ALLOC_SIZE(count);
        const int status = sched_getaffinity(0, bytes, mask);
        const int cores = status == 0 ? CPU_COUNT_S(bytes, mask) : 0;
        const int error = errno;
        CPU_FREE(mask);
        if (cores > 0) return cores;
        if (status == 0 || error != EINVAL) return fallback;
    }
#endif
    return fallback;
}

int quota_cores(int fallback) {
    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        if (line.compare(0, 3, "0::") != 0) continue;
        std::ifstream quota("/sys/fs/cgroup" + line.substr(3) + "/cpu.max");
        std::string text;
        if (!std::getline(quota, text)) return fallback;
        try {
            return parse_cpu_quota(text);
        } catch (const std::invalid_argument&) {
            return fallback;
        }
    }
    return fallback;
}

struct CpuTicks {
    long double idle = 0;
    long double total = 0;
};

bool cpu_ticks(CpuTicks& out) {
    std::ifstream stat("/proc/stat");
    std::string line, label;
    if (!std::getline(stat, line)) return false;
    std::istringstream row(line);
    row >> label;
    if (label != "cpu") return false;
    long double value;
    int columns = 0;
    while (row >> value) {
        if (value < 0) return false;
        if (columns == 3 || columns == 4) out.idle += value;
        out.total += value;
        ++columns;
    }
    return columns >= 5 && row.eof();
}

long double observe_idle() {
    CpuTicks first, last;
    if (!cpu_ticks(first)) return 1;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!cpu_ticks(last) || last.total <= first.total || last.idle < first.idle)
        return 1;
    return std::clamp((last.idle - first.idle) / (last.total - first.total),
                      0.0L, 1.0L);
}

struct ThreadDecision {
    std::mutex mutex;
    bool initialized = false;
    int host_team = 0;
    int initial_usable = 0;
    long double idle_fraction = 1;
    ThreadResources resources{};
};
} // namespace

int parse_cpu_quota(const std::string& text) {
    std::istringstream row(text);
    std::string quota, period, extra;
    if (!(row >> quota >> period) || row >> extra)
        throw std::invalid_argument("invalid cpu.max");
    const auto positive = [](const std::string& word) -> unsigned long long {
        if (word.empty() || word.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("invalid cpu.max");
        try {
            const auto value = std::stoull(word);
            if (value) return value;
        } catch (const std::exception&) {
            throw std::invalid_argument("invalid cpu.max");
        }
        throw std::invalid_argument("invalid cpu.max");
    };
    const auto denominator = positive(period);
    if (quota == "max") return 0;
    const auto numerator = positive(quota);
    const auto cores = numerator / denominator + (numerator % denominator != 0);
    return static_cast<int>(std::min(cores, static_cast<unsigned long long>(INT_MAX)));
}

ThreadResources plan_threads(int machine, int usable, int idle, int host_team) {
    usable = std::max(1, usable);
    idle = std::clamp(idle, 1, usable);
    const int reserve = usable >= 48 ? 4 : 2;
    const int budget = std::min(std::max(1, usable - reserve), idle);
    const int automatic = std::max(1, budget - budget / idle_reserve_divisor);
    return {std::max(1, machine), usable, idle, reserve,
            host_team > 0 && host_team != usable ? host_team : automatic};
}

ThreadResources thread_resources() {
    static ThreadDecision decision;
    std::lock_guard<std::mutex> lock(decision.mutex);
    const int machine = machine_cores();
    int usable = affinity_cores(machine);
    const int quota = quota_cores(machine);
    if (quota > 0) usable = std::min(usable, quota);
    if (!decision.initialized) {
        decision.host_team = omp_get_max_threads();
        decision.initial_usable = usable;
        decision.idle_fraction = observe_idle();
    }
    if (!decision.initialized || decision.resources.usable_cores != usable ||
        decision.resources.machine_cores != machine) {
        const int idle = std::max(1, static_cast<int>(usable * decision.idle_fraction));
        // Only the original host team is a preference. Our own omp_set_num_threads
        // calls must never become a new automatic default after settings change.
        const int host = decision.host_team != decision.initial_usable
            ? decision.host_team : 0;
        decision.resources = plan_threads(machine, usable, idle, 0);
        if (host > 0) decision.resources.default_threads = host;
        decision.initialized = true;
    }
    return decision.resources;
}

} // namespace davinci::port::p5
