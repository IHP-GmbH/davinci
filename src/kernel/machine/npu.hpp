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

// THE ENGINE'S ONE NPU INTERFACE.
//
// GPUs share a vendor-neutral route (OpenCL); NPUs do not: each vendor ships its own runtime,
// and each runs COMPILED TENSOR GRAPHS in low precision (INT8 / FP16, wider accumulators
// inside) rather than general kernels. So the engine puts one interface in front of them:
//
//   runtime          reaches                         detected by (library file, never loaded)
//   OpenVINO         Intel NPUs (also Intel CPU/GPU)  libopenvino_c.so[.N]
//   Level Zero graph Intel NPUs                      libze_intel_npu.so / libze_intel_vpu.so (+ libze_loader)
//   XRT              AMD XDNA NPUs (Ryzen AI)        libxrt_coreutil.so[.2] (+ the amdxdna kernel driver)
//   QNN              Qualcomm Hexagon NPUs           libQnnHtp.so
//   Core ML          Apple Neural Engine             macOS only (never on Linux)
//
// MODEL EXECUTION: the supported route is the OpenVINO NPU plugin, loaded only when present.
// Raw Level Zero enumerates devices by ZE_DEVICE_TYPE_VPU, across all drivers; it does not
// provide graph execution without the graph extension (ze_graph_ext.h is absent from the
// system headers). No raw graph execution path is implemented here. Until the NPU driver
// library is installed, an accel-class NPU remains present with state no_runtime.
//
// DETECTION (detect()) pairs accel-class devices with runtime library files and tests node
// access with an immediate open/close. No runtime code runs during detection; the profile
// supplies a physical identity where available.
//
// EXACTNESS IS THE ENGINE'S RULE, NOT THE DEVICE'S: an NPU form answers a node only where a
// proof, checked per call on the actual input, shows the low-precision arithmetic cannot round
// (the *_exact_on_npu functions below); anything else on an NPU may only PREFILTER -- produce a
// superset of candidates that the exact CPU / GPU kernel re-checks. The NPU backend is a
// math::Backend like the others: it offers only what is proven, declines everything else, and
// is placed by the router only where its calibrated cost wins.
//
// THE DRC WORK THAT FITS (the analysis; see the device-layer report):
// * window sums of small non-negative integers (density over 0/1 coverage rasters, per-tile
//   counts): a box-filter convolution. Exact on an FP16 output while every window sum is at
//   most 2048 (FP16's exact-integer limit); exact on an INT8-input / INT32-output convolution
//   while every input fits 0..127 and the window's largest sum stays below 2^31.
// * candidate prefilters for distance checks and interactions: box-to-box distances in FP16,
//   widened by a proven rounding margin, as a superset of the pairs the exact kernel decides.
// * NOT the geometry itself (booleans, merges, sizing, exact distances, nets): data-dependent,
//   exact-integer work with no fixed tensor shape.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "machine/machine_profile.hpp"
#include "machine/math.hpp"

namespace davinci::machine::npu {

enum class State { Absent, NoRuntime, NoPermission, Usable };
// Return a static diagnostic name for a runtime state.
const char* state_name(State state);

enum class Runtime : int { OpenVino = 0, LevelZeroGraph = 1, Xrt = 2, Qnn = 3, CoreMl = 4 };
// Return a static diagnostic name for a runtime API.
const char* runtime_name(Runtime runtime);

// One runtime paired with one matching accel device, or an absent-device entry.
struct RuntimeStatus {
    Runtime runtime = Runtime::OpenVino;
    State state = State::Absent;
    bool present = false;       // compatibility: its library file was found
    std::string node;           // accel node paired through sysfs
    std::string node_errno;     // errno name when opening the node failed
    std::string library;        // the file found ("" when absent)
    std::string device_key;     // the physical NPU it would drive ("" when the machine has none it fits)
    std::string reason;         // explanation of the device/runtime/access state
};

// One entry per matching accel device/runtime pair; absent entries retain missing runtimes.
// Roots default to the real filesystem. Tests can also disable the system library search.
std::vector<RuntimeStatus> detect(const MachineProfile& profile, const std::vector<std::string>& search_path = {},
                                const std::string& sys_root = "/sys", const std::string& dev_root = "/dev",
                                bool system_library_search = true);

// ------------------------------------------------------------------ exactness proofs (per call)

// Whether a window sum over `grid` is exact with an FP16 output: every value a non-negative
// integer and every window's sum at most 2048. O(rows x cols) through the CPU's summed-area
// bound (the largest window sum is computed exactly once on the host).
bool window_sum_exact_fp16(const std::int64_t* grid, const math::WindowSpec& spec);
// Whether it is exact as an INT8-input / INT32-accumulator / INT32-output convolution: every
// value in 0..127 and window_rows x window_cols x 127 < 2^31. O(rows x cols).
bool window_sum_exact_int8(const std::int64_t* grid, const math::WindowSpec& spec);

// ------------------------------------------------------------------ the backend

// The NPU backend for one usable runtime: a math::Backend that offers WindowSum2D (only on
// inputs a proof above accepts) once the runtime's graph is built. nullptr with `why` when
// the state is not usable or the engine has no form for it yet.
std::unique_ptr<math::Backend> make_npu_backend(const RuntimeStatus& runtime, std::string& why);

// Serialize runtime identity, access state and diagnostic text.
std::string to_json(const std::vector<RuntimeStatus>& runtimes);

}  // namespace davinci::machine::npu
