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

// THE RESOURCE BUDGET A RUN PLANS AGAINST: the machine profile (machine_profile.hpp) read
// through the run's switches.
//
// AUTO (no switch given) takes everything this process may use: the threads of its affinity
// mask within any cgroup cpu quota, the host memory it may still take (the tightest cgroup
// allowance included), and every usable accelerator. IMPOSE (any switch given) caps each
// resource by its switch -- but never above what the machine allows: a cap above a cgroup's
// limit is lowered to it, with a warning, because the servers this engine runs on have no
// swap and passing the limit is a kill, not a slowdown.
//
// THE GPU SWITCH covers every accelerator kind. "auto" (the default) turns the devices on
// whenever a usable one exists; "on" asks for them (a warning, and a CPU plan, when none is
// usable); "off" uses none -- and the caller then probes with accelerators off, so no device
// loader is even opened. A device is USABLE when the engine has an exact route to it today:
// an OpenCL view with 64-bit integers whose calibration (when one was measured) matched the
// host bit for bit. A device without such a route -- an NPU, a GPU only Vulkan or CUDA
// reaches -- is listed with the reason, never planned on.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "machine/machine_profile.hpp"

namespace davinci::machine {

// The run's switches. Zero / empty means "not given" (auto for that resource).
struct ResourceRequest {
    int max_threads = 0;               // --max_threads
    double max_memory_gb = 0.0;        // --max_memory_gb (GiB)
    std::string gpu = "auto";          // --gpu auto|on|off
    std::vector<std::string> gpu_devices;  // --gpu_devices: physical keys, view ids, list indices or name parts
    double max_gpu_memory_gb = 0.0;    // --max_gpu_memory_gb, per device (GiB)
};

// One accelerator the plan may use (or was refused).
struct DeviceBudget {
    std::string key;                   // the physical device's key (PhysicalDevice::key)
    DeviceKind kind = DeviceKind::Other;
    std::string name;
    bool usable = false;               // the scheduler may place nodes on it
    std::string reason;                // why it is not usable / not selected ("" when it is)
    std::string route;                 // the API view the engine's kernels reach it through ("opencl:<platform-name>:<device-name>")
    std::vector<std::string> views;    // every API view of the device
    std::int64_t memory_bytes = 0;     // what the device reports
    std::int64_t budget_bytes = 0;     // what the plan may hold on it (after the reserve and any cap)
    bool shares_host_memory = false;   // unified buffers consume the same host plan as CPU buffers
    int queues = 1;                    // concurrent kernel queues the plan uses on it
    DeviceCalibration calibration;     // the route view's calibration (measured == false: none yet)
};

// What the scheduler plans with.
struct ResourceBudget {
    std::string mode = "auto";         // "auto" or "impose"
    int threads = 1;                   // the CPU pool
    std::int64_t host_bytes = 0;       // C: host memory the run may hold
    std::int64_t reserve_bytes = 0;    // R = max(C / 16, 512 MiB), at most C / 2
    std::int64_t plan_bytes = 0;       // C - R: the ceiling the plan's live peak must stay under
    bool gpu_on = false;               // any accelerator is planned on
    std::string gpu_reason;            // why the GPU is on / off
    std::vector<DeviceBudget> devices; // every non-host physical device, usable or not
    std::vector<std::string> warnings; // switches lowered to the machine, devices asked for and missing
    // Independent capacity: host plus usable dedicated budgets; shared views add no bytes.
    std::int64_t capacity_bytes() const;
    // Check a live peak, charging shared buffers to the host plan; one entry per device.
    bool fits_memory(std::int64_t host_live, const std::vector<std::int64_t>& device_live) const;
};

// The budget for `profile` under `request`. Pure: reads nothing but its arguments.
ResourceBudget plan_resources(const MachineProfile& profile, const ResourceRequest& request);

// The budget as JSON (what the Python binding returns).
std::string to_json(const ResourceBudget& budget);

// THE RUN'S PLAN: a deck run plans itself from the machine. From what the run may use -- its
// usable threads (affinity, lowered to a cgroup cpu quota), the physical cores among them, the
// host memory its budget allows (measured free memory or the cgroup limit, the reserve kept), the
// GPU the budget places device work on, and any NPU -- the tables to run at once, the threads of
// each, the memory the tables' admission keeps their measured peaks under, and the GPU's share.
struct RunFacts {
    int threads = 1;                  // usable threads
    int cores = 1;                    // physical cores among them
    std::int64_t plan_bytes = 0;      // host memory the run's live peak must stay under
    std::string gpu;                  // the usable GPU ("" when none)
    std::string gpu_route;            // the API view the device lane reaches it through
    std::int64_t gpu_bytes = 0;       // device memory the plan may hold on it
    int gpu_compute_units = 0;        // its compute units (0 when its API reports none)
    std::vector<std::string> npus;    // NPUs found: reported; no compute path takes them
};

struct RunPlan {
    int tables = 1;                   // rule tables run at once
    int threads = 1;                  // the run's threads, which a table scheduler shares among the tables
    int threads_per_table = 1;        // threads each table worker runs on an even share
    std::int64_t memory_bytes = 0;    // the admission budget: a table starts while the measured peaks fit
    std::string gpu, gpu_route;
    std::int64_t gpu_bytes = 0;
    int gpu_compute_units = 0;
    int gpu_processes = 0;            // table workers that may hold the GPU at once (the lane's slots: every table)
    std::vector<std::string> npus;
    std::string line;                 // the run log's line naming the plan
};

// The fewest host bytes the plan gives each table run at once (a worker's interpreter and engine
// before any layer is read): more tables than the memory holds at that are never planned.
constexpr std::int64_t kTableFloorBytes = std::int64_t{256} << 20;

// The plan for `tables_wanted` rule tables (0: as many as the threads): as many tables at once
// as there are usable threads -- never more than wanted, nor than the memory holds at
// kTableFloorBytes each, at least one -- the threads shared evenly among them (at least one
// each), the whole plan memory for the admission (which starts a table only while the measured
// peaks fit: never an OOM), and the GPU shared by the table workers (the lane's slots). Pure. O(npus).
RunPlan plan_run(const RunFacts& facts, int tables_wanted);

// The plan of the machine `profile` describes under `request`: plan_resources read into
// RunFacts (the first usable GPU-kind device of the budget, the profile's NPUs). Pure.
RunPlan plan_run(const MachineProfile& profile, const ResourceRequest& request, int tables_wanted);

// The plan as JSON (what the Python binding returns).
std::string to_json(const RunPlan& plan);

// Export a single diagnostic collection using the full record's field formatting.
std::string profile_section_json(const MachineProfile& profile, const std::string& field);
std::string budget_section_json(const ResourceBudget& budget, const std::string& field);

// The run log's two lines:
//   [RES] discovered cpus=<usable>/<online> mem=<usable> GiB (cgroup <limit|none>) devices=[...]
//   [RES] used mode=<auto|impose> threads=<T> mem_ceiling=<C> GiB reserve=<R> GiB gpu=<on|off> (<reason>)
//         devices=[<name>:<budget> GiB via <route>, ...]
std::string resource_log_lines(const MachineProfile& profile, const ResourceBudget& budget);

}  // namespace davinci::machine
