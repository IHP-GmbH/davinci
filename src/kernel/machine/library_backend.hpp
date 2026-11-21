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

// OPTIONAL HOST LIBRARIES AS MATH BACKENDS (machine/math.hpp).
//
// A sparse-graph or dense-matrix library the engine may use when it is installed -- never a
// build or link dependency: it is opened with dlopen, its few entry points declared here by the
// library's published C interface. Every call runs in an ORDINARY isolated helper (a fresh image,
// threads only, an address-space ceiling, a deadline; machine/isolated_call.hpp), which is what
// makes such a library usable at all:
//   * its PRIVATE STORAGE is bounded by the helper's address-space ceiling (the library cannot
//     grow the calling process, and an allocation past the grant fails inside the helper);
//   * its WORKER COUNT is set inside the helper to the dispatch's thread grant before the first
//     call (a process-wide library setting is per dispatch when the process is per dispatch);
//   * a crash, a hang or an abort in it is a declined call, answered by the CPU backend.
// The caller process holds only strings; no library handle crosses the boundary. Results are
// copied into the caller's arrays only after the helper exited cleanly.
//
// The library forms are calibrated and checked bit for bit against the CPU backend like every
// other form, so the router uses one only where it is measured exact and cheaper.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "machine/math.hpp"

namespace davinci::machine::math {

// The helper's ceiling for one library call: the dispatch's host allowance, at most 512 MiB
// (the isolated helper's own maximum). Below `kLibraryMinimumGrant` a call declines.
constexpr std::int64_t kLibraryMinimumGrant = 96ll << 20;

// A SuiteSparse:GraphBLAS backend (api "graphblas", id "graphblas:<library>"), offering
// SegmentedSum and ConnectedComponents; `libraries` are tried in order and the first that opens
// with every entry point is bound. nullptr with `why` when none opens. The probe itself runs in
// an isolated helper, so a broken installation cannot affect the caller.
std::unique_ptr<Backend> make_graphblas_backend(const std::vector<std::string>& libraries, std::string& why);

// Re-create a library backend inside a helper from its identity (the calibration helper builds
// the run's backends again from their BackendInfo): api "graphblas" or "blas". nullptr with
// `why` for an unknown api.
std::unique_ptr<Backend> make_library_backend(const std::string& api, const std::string& library,
                                              std::string& why);

// ---------------------------------------------------------------- shared by the library backends

// The dense-matrix proxy for a library already probed (math_blas.cpp). O(1).
std::unique_ptr<Backend> make_blas_proxy(const std::string& library);

}  // namespace davinci::machine::math

namespace davinci::machine::detail {
class TaskWriter;
}  // namespace davinci::machine::detail

namespace davinci::machine::math {

// Run one library request (`task` is the library's helper entry) in an ordinary isolated
// helper bounded by the calling thread's DispatchScope host allowance, at most 512 MiB; `bytes`
// is the answer's exact size (its transport bound). False with `why` when the allowance is
// below kLibraryMinimumGrant, the answer cannot fit a third of it, or the helper fails.
bool run_library_task(std::string (*task)(const std::string&), const detail::TaskWriter& request,
                      std::size_t bytes, std::string& answer, std::string& why);

}  // namespace davinci::machine::math
