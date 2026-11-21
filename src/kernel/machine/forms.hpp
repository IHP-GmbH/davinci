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

// THE DEVICE-KERNEL REGISTRY THE PLANNER READS: for every operation, the exact FORMS it has on
// this machine -- on the host CPU and on each usable accelerator -- each with its calibrated
// cost, so the scheduler places a node on the device where it is measured to finish first and
// on no device by assumption.
//
// A form is offered per (operation, physical device, API view). Two families are registered:
//
// * the MATH FORMS (machine/math.hpp): "math.<op>" for every backend of the run's router whose
//   answers matched the CPU backend's bit for bit, with the router's two-point cost;
// * the KERNEL FORMS of the distance checks: only measurements bound to an exact physical
//   device and API view can be offered. The process-global lane currently lacks that selection
//   contract, so calibrate_lane returns an ineligible diagnostic.
//
// Only exact forms are ever offered. A form that was not measured is listed with its reason
// and never chosen.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "machine/machine_profile.hpp"
#include "machine/math.hpp"
#include "machine/resources.hpp"

namespace davinci::machine {

// One way to run one operation.
struct KernelForm {
    std::string op;            // a graph op ("space", "isolated") or a math op ("math.segmented_sum")
    std::string name;          // "cpu", "opencl.lane", "opencl.math", "blas"
    std::string api;           // "host", "opencl", "blas"
    std::string backend;       // the backend / view id ("cpu", "opencl:<platform-name>:<device-name>", "blas:libopenblas.so.0")
    std::string device_key;    // "host" or the physical device's key (ResourceBudget::devices[].key)
    int device_index = -1;     // index into ResourceBudget::devices; -1 = the host
    bool exact = false;        // matched the CPU answer on the calibration inputs
    bool measured = false;
    double fixed_s = 0.0;      // seconds = fixed_s + per_work_s * work (work: the op's unit, e.g. edges)
    double per_work_s = 0.0;
    std::int64_t min_work = 0;  // the measured crossover against the CPU form (offered from here up)
    double device_bytes_per_work = 0.0;  // device memory per unit of work (0 for the host)
    bool shape_memory_required = false; // call math::peak_device_bytes with actual shape before admission
    std::string work_unit;     // "items", "edges", ...
    std::string note;
};

// The forms of a run.
class FormRegistry {
public:
    // Copy a form into this registry; references returned earlier may be invalidated.
    void add(const KernelForm& form);
    // The forms of `op`: the CPU form first, then each device form, offered ones only when
    // `offered_only` (measured, exact).
    std::vector<const KernelForm*> forms(const std::string& op, bool offered_only = true) const;
    // Borrow all forms, including ineligible diagnostic entries.
    const std::vector<KernelForm>& all() const { return forms_; }
    // Serialize this registry and its memory/admission requirements.
    std::string to_json() const;

private:
    std::vector<KernelForm> forms_;
};

// Two-point lane measurements and their exact physical/API binding. Unbound measurements
// are diagnostics only and can never certify an accelerator form.
struct LaneCalibration {
    bool measured = false;
    bool exact = false;
    std::string device;        // human-readable description
    std::string device_key;    // stable physical key; empty cannot certify a form
    std::string view;          // exact API view selected for calibration
    std::string note;
    std::int64_t small_edges = 0, large_edges = 0;
    double cpu_small_s = 0.0, cpu_large_s = 0.0;
    double lane_small_s = 0.0, lane_large_s = 0.0;
    std::int64_t small_rows = 0, large_rows = 0;  // markers found (both sides agree when exact)
};

// Return an unmeasured diagnostic until the lane supports budget-bound exact-device selection.
LaneCalibration calibrate_lane(int threads, double scale, bool allow_cpu_device);

// The registry of a run: the router's math forms, and the lane's forms from `lane` (pass a
// default LaneCalibration when the lane was not calibrated: its forms are then listed, not
// offered).
FormRegistry build_forms(const ResourceBudget& budget, const math::Router& router, const LaneCalibration& lane);

// Serialize lane measurements and their identity binding.
std::string to_json(const LaneCalibration& lane);

}  // namespace davinci::machine
