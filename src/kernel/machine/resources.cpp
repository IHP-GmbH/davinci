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

// The resource budget (machine/resources.hpp): auto / impose over the machine profile.

#include "machine/resources.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace davinci::machine {

namespace {

constexpr std::int64_t kGiB = std::int64_t{1} << 30;
constexpr std::int64_t kMinimumReserve = std::int64_t{512} << 20;

// Clamp a finite positive GiB request before converting; negative values mean automatic.
std::int64_t capped_bytes(double gib, std::int64_t available) {
    if (!std::isfinite(gib)) throw std::invalid_argument("memory cap must be finite");
    available = std::max<std::int64_t>(0, available);
    if (gib <= 0 || static_cast<long double>(gib) * kGiB >= available) return available;
    return static_cast<std::int64_t>(static_cast<long double>(gib) * kGiB);
}

// Fold selector bytes to lowercase using unsigned character conversion.
std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// Format a byte count in GiB with one decimal place for resource logs.
std::string gib_text(std::int64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / static_cast<double>(kGiB));
    return text;
}

// The order devices are listed and indexed in (--gpu_devices=0 is the first): discrete GPUs,
// then integrated ones, then NPUs and the rest; the larger memory first within a kind.
int kind_rank(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::DiscreteGpu: return 0;
        case DeviceKind::IntegratedGpu: return 1;
        case DeviceKind::Npu: return 2;
        case DeviceKind::Other: return 3;
        case DeviceKind::CpuDevice: break;
    }
    return 4;
}

// Borrow the exact API view with this identifier, or return null.
const AcceleratorRecord* find_view(const MachineProfile& profile, const std::string& id) {
    for (const AcceleratorRecord& record : profile.accelerators) {
        if (record.id == id) {
            return &record;
        }
    }
    return nullptr;
}

// Borrow the calibration for this exact API view, or return null.
const DeviceCalibration* find_calibration(const MachineProfile& profile, const std::string& view) {
    for (const DeviceCalibration& calibration : profile.device_calibrations) {
        if (calibration.view == view) {
            return &calibration;
        }
    }
    return nullptr;
}

// Fills `device.route` with the view the engine's kernels reach the device through (an
// OpenCL view with 64-bit integers whose calibration, when measured, was exact), or sets the
// reason there is none.
void choose_route(const MachineProfile& profile, const PhysicalDevice& physical, DeviceBudget& device) {
    if (physical.key.compare(0, 11, "unresolved:") == 0) {
        device.reason = "physical identity unresolved; persistent selection disabled";
        return;
    }
    if (physical.kind == DeviceKind::Npu) {
        device.reason = "no exact route: an NPU runs low-precision tensor graphs, and the engine's exact integer "
                        "kernels have no NPU form";
        return;
    }
    std::string inexact;
    double best_rate = -1.0;
    for (const std::string& id : physical.views) {
        const AcceleratorRecord* view = find_view(profile, id);
        if (view == nullptr || view->api != "opencl") {
            continue;
        }
        if ((view->pci_address.empty() || physical.key != "pci:" + view->pci_address) &&
            (view->physical.compare(0,5,"uuid:") != 0 || physical.key != view->physical)) {
            inexact = id + ": no stable physical identity for this API view";
            continue;
        }
        if (!view->int64_ok) {
            inexact = id + " has no 64-bit integers";
            continue;
        }
        const DeviceCalibration* calibration = find_calibration(profile, id);
        if (calibration != nullptr && calibration->measured && !calibration->exact) {
            inexact = id + ": the int64 calibration differed from the host";
            continue;
        }
        const double rate = calibration && calibration->measured ? calibration->int64_gops : 0.0;
        if (!device.route.empty() && (rate < best_rate || (rate == best_rate && id >= device.route))) continue;
        best_rate = rate;
        device.route = id;
        device.calibration = calibration != nullptr ? *calibration : DeviceCalibration{};
        if (device.calibration.view.empty()) {
            device.calibration.view = id;
            device.calibration.reason = "not calibrated yet";
        }
    }
    if (!device.route.empty()) return;
    // A CARD REACHED ONLY THROUGH CUDA runs the lane's kernels on the CUDA routes (2 and 3,
    // port/runtime/cuda_lane.hpp), which the package build compiles for it; the lane itself
    // measures which route each operation takes
    for (const std::string& id : physical.views) {
        const AcceleratorRecord* view = find_view(profile, id);
        if (view == nullptr || view->api != "cuda" || view->pci_address.empty() ||
            physical.key != "pci:" + view->pci_address || !view->int64_ok)
            continue;
        device.route = id;
        device.calibration = DeviceCalibration{};
        device.calibration.view = id;
        device.calibration.reason = "a CUDA route: measured by the device lane per operation";
        return;
    }
    device.reason = !inexact.empty() ? inexact
                    : physical.views.empty()
                        ? "no runtime reaches it"
                        : "no OpenCL or CUDA view: the engine's device kernels run on those two, and the APIs that "
                          "reach it (" + physical.views.front().substr(0, physical.views.front().find(':')) +
                              ") have no engine kernels yet";
}

// Whether `selector` names `device` (its key, one of its views, its index in the listing, or
// a part of its name, any case).
bool selects(const std::string& selector, const DeviceBudget& device, std::size_t index) {
    if (selector == device.key || selector == std::to_string(index)) {
        return true;
    }
    if (std::find(device.views.begin(), device.views.end(), selector) != device.views.end()) {
        return true;
    }
    return !selector.empty() && lower(device.name).find(lower(selector)) != std::string::npos;
}

}  // namespace

// Derive nonnegative run allowances; reject non-finite imposed memory caps.
ResourceBudget plan_resources(const MachineProfile& profile, const ResourceRequest& request) {
    if (!std::isfinite(request.max_memory_gb) || !std::isfinite(request.max_gpu_memory_gb))
        throw std::invalid_argument("memory cap must be finite");
    ResourceBudget budget;
    std::string gpu = lower(request.gpu);
    if (gpu.empty()) {
        gpu = "auto";
    }
    if (gpu != "auto" && gpu != "on" && gpu != "off") {
        budget.warnings.push_back("--gpu=" + request.gpu + " is not auto, on or off; taken as auto");
        gpu = "auto";
    }
    const bool imposed = request.max_threads > 0 || request.max_memory_gb > 0.0 || !request.gpu_devices.empty() ||
                         request.max_gpu_memory_gb > 0.0 || gpu == "off";
    budget.mode = imposed ? "impose" : "auto";

    // Threads: the machine's, capped by the switch.
    const int machine_threads = std::max(1, profile.cpu.usable_threads);
    budget.threads = machine_threads;
    if (request.max_threads > 0) {
        if (request.max_threads > machine_threads) {
            budget.warnings.push_back("--max_threads=" + std::to_string(request.max_threads) +
                                      " is more than this process may use (" + std::to_string(machine_threads) +
                                      "); lowered to it");
        }
        budget.threads = std::min(request.max_threads, machine_threads);
    }

    // Host memory: what the process may hold, capped by the switch, never past a cgroup limit.
    const std::int64_t machine_bytes = std::max<std::int64_t>(profile.memory.usable_bytes, 0);
    budget.host_bytes = machine_bytes;
    if (request.max_memory_gb > 0.0) {
        const auto asked = capped_bytes(request.max_memory_gb, machine_bytes);
        if (static_cast<long double>(request.max_memory_gb) * kGiB > machine_bytes) {
            budget.warnings.push_back(
                "--max_memory_gb=" + std::to_string(request.max_memory_gb) + " is more than this process may take (" +
                gib_text(machine_bytes) + " GiB" +
                (profile.memory.cgroup_limit_bytes >= 0 ? ", within its cgroup's " +
                                                              gib_text(profile.memory.cgroup_limit_bytes) + " GiB"
                                                        : std::string(" available")) +
                "); lowered to it");
        }
        budget.host_bytes = std::min(asked, machine_bytes);
    }
    budget.reserve_bytes = std::min(std::max(budget.host_bytes / 16, kMinimumReserve), budget.host_bytes / 2);
    budget.plan_bytes = budget.host_bytes - budget.reserve_bytes;

    // Devices: every physical device but the host, in listing order.
    std::vector<const PhysicalDevice*> physical;
    for (const PhysicalDevice& device : profile.devices) {
        if (device.key != "host" && device.kind != DeviceKind::CpuDevice) {
            physical.push_back(&device);
        }
    }
    std::stable_sort(physical.begin(), physical.end(), [](const PhysicalDevice* a, const PhysicalDevice* b) {
        if (kind_rank(a->kind) != kind_rank(b->kind)) {
            return kind_rank(a->kind) < kind_rank(b->kind);
        }
        return a->memory_bytes > b->memory_bytes;
    });
    for (const PhysicalDevice* p : physical) {
        DeviceBudget device;
        device.key = p->key;
        device.kind = p->kind;
        device.name = p->name;
        device.views = p->views;
        device.memory_bytes = std::max<std::int64_t>(0, p->memory_bytes);
        device.shares_host_memory = p->kind == DeviceKind::IntegratedGpu || p->kind == DeviceKind::Npu;
        for (const auto& id : p->views) {
            const auto* view = find_view(profile, id);
            if (view && view->unified_memory) device.shares_host_memory = true;
        }
        choose_route(profile, *p, device);
        device.usable = !device.route.empty();
        if (device.usable) {
            // Shared allocations consume the host plan; reported global memory adds no capacity.
            // Dedicated memory keeps a quarter reserved for the driver, display and other users.
            device.budget_bytes = device.shares_host_memory ? budget.plan_bytes : device.memory_bytes / 4 * 3;
            if (request.max_gpu_memory_gb > 0.0) {
                device.budget_bytes = std::min(
                    device.budget_bytes, capped_bytes(request.max_gpu_memory_gb, device.budget_bytes));
            }
        }
        budget.devices.push_back(device);
    }

    // The device selection, then the switch.
    if (!request.gpu_devices.empty()) {
        for (const std::string& selector : request.gpu_devices) {
            bool found = false;
            bool found_usable = false;
            for (std::size_t i = 0; i < budget.devices.size(); ++i) {
                if (selects(selector, budget.devices[i], i)) {
                    found = true;
                    found_usable = found_usable || budget.devices[i].usable;
                }
            }
            if (!found) {
                budget.warnings.push_back("--gpu_devices names no device: " + selector);
            } else if (!found_usable) {
                budget.warnings.push_back("--gpu_devices=" + selector + " names only devices the engine cannot use "
                                          "(see [RES] discovered)");
            }
        }
        for (std::size_t i = 0; i < budget.devices.size(); ++i) {
            DeviceBudget& device = budget.devices[i];
            bool chosen = false;
            for (const std::string& selector : request.gpu_devices) {
                chosen = chosen || selects(selector, device, i);
            }
            if (!chosen && device.usable) {
                device.usable = false;
                device.reason = "not in --gpu_devices";
            }
        }
    }
    if (gpu == "off") {
        for (DeviceBudget& device : budget.devices) {
            if (device.usable) {
                device.usable = false;
                device.reason = "--gpu off";
            }
        }
        budget.gpu_on = false;
        budget.gpu_reason = "--gpu off";
        return budget;
    }
    const auto usable = std::count_if(budget.devices.begin(), budget.devices.end(),
                                      [](const DeviceBudget& d) { return d.usable; });
    budget.gpu_on = usable > 0;
    if (budget.gpu_on) {
        budget.gpu_reason = (gpu == "on" ? "--gpu on: " : "auto: ") + std::to_string(usable) + " usable device" +
                            (usable > 1 ? "s" : "");
    } else {
        budget.gpu_reason = !profile.accelerators_probed ? "accelerators not probed"
                            : budget.devices.empty()     ? "no accelerator found"
                                                         : "no usable accelerator";
        if (gpu == "on") {
            budget.warnings.push_back("--gpu on, but " + budget.gpu_reason + ": the plan uses the CPU only");
        }
    }
    return budget;
}

// Count shared memory once; only selected dedicated devices add independent capacity.
std::int64_t ResourceBudget::capacity_bytes() const {
    std::int64_t total = host_bytes;
    for (const auto& device : devices) {
        if (!device.usable || device.shares_host_memory) continue;
        if (device.budget_bytes > std::numeric_limits<std::int64_t>::max() - total)
            return std::numeric_limits<std::int64_t>::max();
        total += device.budget_bytes;
    }
    return total;
}

// Charge all shared-device live buffers against the same remaining bytes as CPU allocations.
bool ResourceBudget::fits_memory(std::int64_t host_live, const std::vector<std::int64_t>& device_live) const {
    if (host_live < 0 || host_live > plan_bytes || device_live.size() != devices.size()) return false;
    std::int64_t remaining = plan_bytes - host_live;
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto bytes = device_live[i];
        const auto& device = devices[i];
        if (bytes < 0 || bytes > device.budget_bytes || (bytes && !device.usable)) return false;
        if (device.shares_host_memory) {
            if (bytes > remaining) return false;
            remaining -= bytes;
        }
    }
    return true;
}

// Describe discovered capacity and the admitted resource budget for the run log.
std::string resource_log_lines(const MachineProfile& profile, const ResourceBudget& budget) {
    std::string discovered = "[RES] discovered cpus=" + std::to_string(profile.cpu.usable_threads) + "/" +
                             std::to_string(profile.cpu.online_cpus) + " mem=" + gib_text(profile.memory.usable_bytes) +
                             " GiB (cgroup " +
                             (profile.memory.cgroup_limit_bytes >= 0 ? gib_text(profile.memory.cgroup_limit_bytes) + " GiB"
                                                                     : std::string("none")) +
                             ") devices=[";
    std::string used = "[RES] used mode=" + budget.mode + " threads=" + std::to_string(budget.threads) +
                       " mem_ceiling=" + gib_text(budget.host_bytes) + " GiB reserve=" + gib_text(budget.reserve_bytes) +
                       " GiB gpu=" + (budget.gpu_on ? "on" : "off") + " (" + budget.gpu_reason + ") devices=[";
    bool first_discovered = true;
    bool first_used = true;
    for (const DeviceBudget& device : budget.devices) {
        discovered += (first_discovered ? "" : ", ") + std::string(kind_name(device.kind)) + ":" + device.name + ":" +
                      gib_text(device.memory_bytes) + (device.usable ? "" : " (" + device.reason + ")");
        first_discovered = false;
        if (device.usable) {
            used += (first_used ? "" : ", ") + device.name + ":" + gib_text(device.budget_bytes) + " GiB via " +
                    device.route;
            first_used = false;
        }
    }
    std::string lines = discovered + "]\n" + used + "]";
    for (const std::string& warning : budget.warnings) {
        lines += "\n[RES] warning: " + warning;
    }
    return lines;
}

RunPlan plan_run(const RunFacts& facts, int tables_wanted) {
    RunPlan plan;
    const int threads = std::max(facts.threads, 1);
    // as many tables at once as threads, never more than wanted, nor than the memory holds at
    // the floor each; at least one
    std::int64_t tables = tables_wanted > 0 ? std::min(tables_wanted, threads) : threads;
    if (facts.plan_bytes > 0) tables = std::min<std::int64_t>(tables, facts.plan_bytes / kTableFloorBytes);
    plan.tables = static_cast<int>(std::max<std::int64_t>(tables, 1));
    plan.threads = threads;
    plan.threads_per_table = std::max(threads / plan.tables, 1);
    plan.memory_bytes = std::max<std::int64_t>(facts.plan_bytes, 0);
    plan.gpu = facts.gpu;
    plan.gpu_route = facts.gpu_route;
    plan.gpu_bytes = facts.gpu.empty() ? 0 : std::max<std::int64_t>(facts.gpu_bytes, 0);
    plan.gpu_compute_units = facts.gpu.empty() ? 0 : std::max(facts.gpu_compute_units, 0);
    // every table worker may hold the card (the lane's slots), its room shared among the holders
    plan.gpu_processes = facts.gpu.empty() ? 0 : plan.tables;
    plan.npus = facts.npus;
    std::string line = "[PLAN] tables=" + std::to_string(plan.tables) + " threads_per_table=" +
                       std::to_string(plan.threads_per_table) + " (of " + std::to_string(threads) + " threads, " +
                       std::to_string(std::max(facts.cores, 1)) + " cores) memory=" + gib_text(plan.memory_bytes) +
                       " GiB gpu=";
    if (plan.gpu.empty()) {
        line += "none";
    } else {
        line += plan.gpu + " via " + plan.gpu_route + " (" + gib_text(plan.gpu_bytes) + " GiB" +
                (plan.gpu_compute_units > 0 ? ", " + std::to_string(plan.gpu_compute_units) + " compute units" : "") +
                "; shared by the table workers)";
    }
    line += " npu=";
    if (plan.npus.empty()) {
        line += "none";
    } else {
        for (std::size_t k = 0; k < plan.npus.size(); ++k) line += (k ? ", " : "") + plan.npus[k];
        line += " (reported; no compute path)";
    }
    plan.line = line;
    return plan;
}

RunPlan plan_run(const MachineProfile& profile, const ResourceRequest& request, int tables_wanted) {
    const ResourceBudget budget = plan_resources(profile, request);
    RunFacts facts;
    facts.threads = budget.threads;
    facts.cores = profile.cpu.usable_cores;
    facts.plan_bytes = budget.plan_bytes;
    // the budget's first usable device of a GPU kind, and its compute units as its route reports them
    for (const DeviceBudget& device : budget.devices) {
        if (!facts.gpu.empty() || !device.usable) continue;
        const auto physical = std::find_if(profile.devices.begin(), profile.devices.end(),
                                           [&](const PhysicalDevice& p) { return p.key == device.key; });
        if (physical == profile.devices.end() ||
            (physical->kind != DeviceKind::DiscreteGpu && physical->kind != DeviceKind::IntegratedGpu)) {
            continue;
        }
        facts.gpu = device.name;
        facts.gpu_route = device.route;
        facts.gpu_bytes = device.budget_bytes;
        for (const AcceleratorRecord& record : profile.accelerators) {
            if (std::find(device.views.begin(), device.views.end(), record.id) != device.views.end()) {
                facts.gpu_compute_units = std::max(facts.gpu_compute_units, record.compute_units);
            }
        }
    }
    for (const PhysicalDevice& device : profile.devices) {
        if (device.kind == DeviceKind::Npu) facts.npus.push_back(device.name);
    }
    return plan_run(facts, tables_wanted);
}

}  // namespace davinci::machine
