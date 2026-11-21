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

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <mutex>
#include <omp.h>

namespace davinci::port::p5 {

struct ThreadResources {
    int machine_cores;
    int usable_cores;
    int idle_cores;
    int reserve_cores;
    int default_threads;
};

// Zero means unlimited; malformed cpu.max text is rejected.
int parse_cpu_quota(const std::string& text);
ThreadResources plan_threads(int machine, int usable, int idle, int host_team);
ThreadResources thread_resources();

// One context per calling thread, shared by every native command on that
// thread. OpenMP workers receive its resolved team size as a kernel argument.
struct RunContext {
    int threads = 0;
    int coordinate_bits = 32;
    double memory_gb = -1;
    bool accelerated = false;
    bool native = true;
    bool gpu = false;

    void configure(int requested, int ceiling, const std::string& device,
                   bool cpp, double memory) {
        if (requested < 0 || ceiling < 0 || memory == 0 || memory < -1)
            throw std::invalid_argument("invalid native run context");
        // Capture the host's original team even when the first call is
        // explicit; after that an explicit team needs no resource reading
        // (this runs before every native command).
        static std::once_flag captured;
        std::call_once(captured, [] { thread_resources(); });
        int team = requested ? requested : thread_resources().default_threads;
        if (ceiling) team = std::min(team, ceiling);
        threads = std::max(1, team);
        gpu = device == "gpu";
        native = cpp;
        memory_gb = memory;
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
    }
    const char* device() const {
        return gpu && (!native || accelerated) ? "gpu" : "cpu";
    }
    int width(const std::string& name) {
        const auto dot = name.rfind('.');
        const auto word = name.substr(dot == std::string::npos ? 0 : dot + 1);
        if (word != "int32" && word != "int64")
            throw std::invalid_argument("coordinates must use int32 or int64");
        coordinate_bits = word == "int64" ? 64 : 32;
        return coordinate_bits;
    }
};

inline RunContext& run_context() {
    static thread_local RunContext context;
    return context;
}

} // namespace davinci::port::p5
