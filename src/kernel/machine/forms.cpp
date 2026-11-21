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

// The device-kernel registry (machine/forms.hpp): the math forms from the router, and the
// distance checks' OpenCL lane calibrated against the CPU pipeline on a synthetic layout.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

#include "checks/distance_checks.hpp"
#include "checks/lane/lane.hpp"
#include "machine/forms.hpp"
#include "machine/probe_detail.hpp"

namespace davinci::machine {

// Append one form without changing its eligibility or measured coefficients.
void FormRegistry::add(const KernelForm& form) { forms_.push_back(form); }

// Return matching forms, optionally restricting eligibility, with host entries first.
std::vector<const KernelForm*> FormRegistry::forms(const std::string& op, bool offered_only) const {
    std::vector<const KernelForm*> out;
    for (const KernelForm& form : forms_) {
        if (form.op == op && (!offered_only || (form.measured && form.exact))) {
            out.push_back(&form);
        }
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const KernelForm* a, const KernelForm* b) { return (a->device_index < 0) > (b->device_index < 0); });
    return out;
}

namespace {

// Escape quotes and backslashes and omit control bytes in a JSON string.
std::string escaped(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        if (static_cast<unsigned char>(c) >= 0x20) out += c;
    }
    return out;
}

}  // namespace

// Serialize registered forms and their eligibility diagnostics as a JSON array.
std::string FormRegistry::to_json() const {
    std::string out = "[";
    char line[1024];
    for (std::size_t i = 0; i < forms_.size(); ++i) {
        const KernelForm& f = forms_[i];
        std::snprintf(line, sizeof(line),
                      "%s\n  {\"op\": \"%s\", \"name\": \"%s\", \"api\": \"%s\", \"backend\": \"%s\", "
                      "\"device_key\": \"%s\", \"device_index\": %d, \"exact\": %s, \"measured\": %s, "
                      "\"fixed_s\": %.6g, \"per_work_s\": %.6g, \"min_work\": %lld, \"device_bytes_per_work\": %.6g, "
                      "\"work_unit\": \"%s\", \"note\": \"%s\"}",
                      i == 0 ? "" : ",", f.op.c_str(), f.name.c_str(), f.api.c_str(), escaped(f.backend).c_str(),
                      escaped(f.device_key).c_str(), f.device_index, f.exact ? "true" : "false",
                      f.measured ? "true" : "false", f.fixed_s, f.per_work_s, static_cast<long long>(f.min_work),
                      f.device_bytes_per_work, f.work_unit.c_str(), escaped(f.note).c_str());
        out += line;
    }
    return out + "\n]\n";
}

// Serialize lane measurements without certifying an unmeasured result.
std::string to_json(const LaneCalibration& l) {
    char text[1024];
    std::snprintf(text, sizeof(text),
                  "{\"measured\": %s, \"exact\": %s, \"device\": \"%s\", \"note\": \"%s\", \"small_edges\": %lld, "
                  "\"large_edges\": %lld, \"cpu_small_s\": %.6g, \"cpu_large_s\": %.6g, \"lane_small_s\": %.6g, "
                  "\"lane_large_s\": %.6g, \"small_rows\": %lld, \"large_rows\": %lld}\n",
                  l.measured ? "true" : "false", l.exact ? "true" : "false", escaped(l.device).c_str(),
                  escaped(l.note).c_str(), static_cast<long long>(l.small_edges), static_cast<long long>(l.large_edges),
                  l.cpu_small_s, l.cpu_large_s, l.lane_small_s, l.lane_large_s, static_cast<long long>(l.small_rows),
                  static_cast<long long>(l.large_rows));
    return text;
}

// ------------------------------------------------------------------ the lane's calibration

// The process-global lane has no exact-device selection contract; do not certify an arbitrary device.
LaneCalibration calibrate_lane(int, double, bool) {
    LaneCalibration calibration;
    calibration.note = "lane calibration requires a budget-bound physical identity and API view";
    return calibration;
}

// ------------------------------------------------------------------ the registry

namespace {

// time = fixed + per * work through the two calibration points.
void fit(double small_s, double large_s, std::int64_t small, std::int64_t large, double& fixed, double& per) {
    const double span = static_cast<double>(large - small);
    per = span > 0 ? std::max(0.0, (large_s - small_s) / span) : 0.0;
    fixed = std::max(0.0, small_s - per * static_cast<double>(small));
}

// The work from which the device form is faster than the host's, or "never".
std::int64_t crossover(double host_fixed, double host_per, double device_fixed, double device_per) {
    if (device_fixed <= host_fixed && device_per <= host_per) {
        return 0;
    }
    if (device_per >= host_per) {
        return std::numeric_limits<std::int64_t>::max();
    }
    const double work = std::ceil((device_fixed - host_fixed) / (host_per - device_per));
    if (!std::isfinite(work) || work >= static_cast<double>(INT64_MAX)) return INT64_MAX;
    return work <= 0 ? 0 : static_cast<std::int64_t>(work);
}

}  // namespace

// Offer only calibrated forms bound to an enabled, uniquely selected physical device and API view.
FormRegistry build_forms(const ResourceBudget& budget, const math::Router& router, const LaneCalibration& lane) {
    FormRegistry registry;
    const auto device_index_of = [&](const std::string& key) {
        for (std::size_t i = 0; i < budget.devices.size(); ++i) {
            if (budget.devices[i].key == key) return static_cast<int>(i);
        }
        return -1;
    };
    // Math forms.
    for (const math::FormCost& cost : router.costs()) {
        if (cost.backend.empty() || cost.small_items == 0) {
            continue;  // a backend that could not be made (kept in the router's costs as a note)
        }
        KernelForm form;
        form.op = std::string("math.") + math::op_name(cost.op);
        form.backend = cost.backend;
        form.api = cost.backend == "cpu" ? "host" : cost.backend.substr(0, cost.backend.find(':'));
        form.name = cost.backend == "cpu" ? "cpu" : form.api + ".math";
        form.device_key = cost.device_key;
        form.device_index = cost.device_key == "host" ? -1 : device_index_of(cost.device_key);
        form.exact = cost.exact;
        form.measured = cost.measured;
        form.fixed_s = cost.fixed_s;
        form.per_work_s = cost.per_item_s;
        form.work_unit = "items";
        form.note = cost.note;
        if (cost.device_key != "host") {
            form.shape_memory_required = true;
            form.device_bytes_per_work = cost.op == math::Op::SegmentedSum ? 34359738432.0 : 64.0;
            const bool allowed = budget.gpu_on && form.device_index >= 0 &&
                budget.devices[static_cast<std::size_t>(form.device_index)].usable;
            if (!allowed || cost.op == math::Op::DenseGemm || cost.op == math::Op::SortKeys) {
                form.measured = form.exact = false;
                form.note = "device form unavailable under this budget or memory model";
            }
        }
        registry.add(form);
    }
    // Set each math device form's crossover against the CPU form of the same op.
    std::vector<KernelForm> forms = registry.all();
    FormRegistry finished;
    for (KernelForm& form : forms) {
        if (form.backend != "cpu") {
            for (const KernelForm& host : registry.all()) {
                if (host.op == form.op && host.backend == "cpu") {
                    form.min_work = crossover(host.fixed_s, host.per_work_s, form.fixed_s, form.per_work_s);
                }
            }
        }
        finished.add(form);
    }
    // The distance checks' lane: a CPU form and the lane's form for each op it answers.
    int lane_index = -1;
    std::string lane_key = lane.device_key;
    int matches = 0;
    for (std::size_t i = 0; i < budget.devices.size(); ++i) {
        const DeviceBudget& device = budget.devices[i];
        if (budget.gpu_on && device.usable && !lane.device_key.empty() &&
            device.key == lane.device_key && device.route == lane.view && !lane.view.empty()) {
            ++matches;
            lane_index = static_cast<int>(i);
            lane_key = device.key;
        }
    }
    if (matches != 1) lane_index = -1;
    double cpu_fixed = 0.0, cpu_per = 0.0, lane_fixed = 0.0, lane_per = 0.0;
    fit(lane.cpu_small_s, lane.cpu_large_s, lane.small_edges, lane.large_edges, cpu_fixed, cpu_per);
    fit(lane.lane_small_s, lane.lane_large_s, lane.small_edges, lane.large_edges, lane_fixed, lane_per);
    for (const char* op : {"space", "isolated"}) {
        KernelForm host;
        host.op = op;
        host.name = "cpu";
        host.api = "host";
        host.backend = "cpu";
        host.device_key = "host";
        host.exact = true;
        host.measured = lane.measured;
        host.fixed_s = cpu_fixed;
        host.per_work_s = cpu_per;
        host.work_unit = "edges";
        host.note = lane.measured ? "" : "not calibrated (the lane's calibration did not run)";
        finished.add(host);
        KernelForm device;
        device.op = op;
        device.name = "opencl.lane";
        device.api = "opencl";
        device.backend = lane.device;
        device.device_key = lane_key;
        device.device_index = lane_index;
        device.exact = lane.exact && lane_index >= 0;
        device.measured = lane.measured && lane_index >= 0;
        device.fixed_s = lane_fixed;
        device.per_work_s = lane_per;
        device.min_work = lane.measured ? crossover(cpu_fixed, cpu_per, lane_fixed, lane_per) : 0;
        // checks/lane/lane.hpp: 20 B per edge, about 48 B of grid per edge, 82 B of marker slots.
        device.device_bytes_per_work = 150.0;
        device.work_unit = "edges";
        device.note = lane.note;
        if (lane_index < 0 && lane.measured) {
            device.note += (device.note.empty() ? "" : "; ") + std::string("the lane's device is not a usable device of "
                                                                           "this budget (a host OpenCL device)");
        }
        finished.add(device);
    }
    return finished;
}

}  // namespace davinci::machine
