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

// THE CUDA ROUTES OF THE DEVICE LANE: the OpenCL 1.2 entry points the lane calls
// (checks/lane/opencl_api.hpp), answered by the CUDA driver API and the CUDA runtime
// compiler, so the lane's host code and its kernels run unchanged on a CUDA card.
//
//   route 2, CUDA WITHOUT UNIFIED MEMORY: buffers in the card's memory, the transfers through
//            pinned host memory, asynchronous on one stream;
//   route 3, CUDA WITH UNIFIED MEMORY: one address space for the host and the card, in memory
//            forms (cuda_lane.cpp "route 3's memory forms"), each a device of route 3's
//            platform that the lane measures like any route: managed memory with placement
//            hints and prefetches (staged; advised, which also fills and reads the buffers in
//            place, no pinned staging), or the host's own pageable memory read by the card
//            (system, HMM zero-copy); DAVINCI_CUDA_UVM_FORM names one (managed: no hints, the
//            first form). Offered only where the package build built it, on a card that reads
//            pageable host memory (HMM) and lets the host touch managed memory while kernels
//            run, with a driver that exports the entry points the form needs (unified_reason).
//
// Each route is a platform of its own in the lane's enumeration (kDevicePlatform,
// kUnifiedPlatform), listing the cards it can run on, so the lane measures and chooses
// between the routes and the OpenCL devices by the same rules.
//
// THE KERNELS are the lane's OpenCL C source compiled as CUDA C++ by the PACKAGE BUILD
// (python/_cudabuild.py: the builder probes for the CUDA toolkit and the machine's cards, then
// nvcc compiles for each card's exact architecture, floating-point contraction off as the
// source's FP_CONTRACT OFF asks; a prelude, lane/cuda_prelude.cuh, maps OpenCL C's qualifiers
// and the few builtins the kernels use onto CUDA's). The fatbins ship beside the extension,
// named by the hash of the OpenCL source they come from; a program is loaded from them.
//
// The driver (libcuda.so.1) is opened with dlopen at run time; nothing links against it, and a
// machine without it, or a build without the toolkit or a card, simply has no CUDA route.

#pragma once

#include "checks/lane/opencl_api.hpp"

#include <string>

namespace davinci::checks::lane::cuda {

// The platform indices the two routes take in the lane's enumeration (after OpenCL's own,
// which are numbered from 0), so an index selector names a route's card stably.
constexpr int kDevicePlatform = 100;
constexpr int kUnifiedPlatform = 101;

// The route numbers (of the six compute routes) the two platforms carry.
constexpr int kDeviceRoute = 2;
constexpr int kUnifiedRoute = 3;

// Opens the CUDA driver (once per process) and fills `api` with the routes' entry points.
// False with `why` when there is no driver, it does not start, or it has no device. Calls
// cuInit: a process that forks afterwards hands its children no working device (the lane's
// fork rule applies, as for the OpenCL library). O(devices).
bool load(cl::Api& api, std::string& why);

// Whether load() has opened the driver in this process. O(1).
bool loaded();

// The route (kDeviceRoute or kUnifiedRoute) of one of the routes' platforms; 0 for any other
// handle. O(1).
int route_of(cl::PlatformId platform);

// The build facts of a device of the routes, for the lane's identity of it: the architecture
// its kernels were built for by the package build, and for route 3 its memory form. O(1).
std::string build_options(cl::DeviceId device);

// Why route 3, or one of its forms, is not offered on a card of this machine ("" where every
// form is offered on every card the routes list): the package build did not build it, the card
// lacks managed memory, concurrent managed access or pageable memory access (HMM), or the
// driver lacks an entry point the form needs. Opens nothing. O(cards).
std::string unified_reason();

// Whether the lane fills and reads `device`'s buffers in place rather than through pinned
// halves and copies: a device of route 3 in a direct form (advised, system). False for any
// other device, whatever provider's handle it is. O(devices).
bool direct_transfers(cl::DeviceId device);


}  // namespace davinci::checks::lane::cuda
