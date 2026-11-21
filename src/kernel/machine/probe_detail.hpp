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

// Helpers shared by the machine probe's sources (src/kernel/machine/): small file reads below
// a root, number parsing, hashing, and opening an API's loader library. Internal to the
// probe; nothing outside src/kernel/machine/ includes this.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "machine/machine_profile.hpp"

namespace davinci::machine::detail {

// The whole content of `root + path`, or nothing when it cannot be read. Reads at most
// `limit` bytes (the files read here are small; /proc files report size 0, so this reads
// until end of file rather than trusting stat).
std::optional<std::string> read_file(const std::string& root, const std::string& path,
                                     std::size_t limit = 1u << 20);

// The first line of a file, trimmed of surrounding white space; "" when unreadable.
std::string read_line(const std::string& root, const std::string& path);

// `text` without leading and trailing white space.
std::string trim(const std::string& text);

// A decimal or 0x-prefixed hexadecimal integer; nothing for anything else (an empty string,
// trailing characters other than white space).
std::optional<std::int64_t> parse_integer(const std::string& text);

// A size as /sys prints cache sizes ("48K", "2048K", "36M", "1G", or plain bytes).
std::int64_t parse_size(const std::string& text);

// The CPUs of a kernel CPU list ("0-3,8,10-11") in increasing order; empty on a malformed list.
std::vector<int> parse_cpu_list(const std::string& text);

// Names of the entries of a directory (not "." / ".."), sorted; empty when it cannot be read.
std::vector<std::string> list_directory(const std::string& root, const std::string& path);

// The target of a symbolic link, or "" when it is not one.
std::string read_link(const std::string& root, const std::string& path);

// FNV-1a, 64 bits, continued from `hash`.
std::uint64_t fnv1a(const std::string& text, std::uint64_t hash = 1469598103934665603ULL);

// `value` as 16 lower-case hexadecimal digits.
std::string hex16(std::uint64_t value);

// Seconds on a monotonic clock.
double now_seconds();

// An API's loader, opened for the probe.
struct Library {
    void* handle = nullptr;
    std::string path;   // the name opened or tried
};

// Opens the loader of `api`: the override `<api>=<path>` from `options` when one is given
// (an empty path disables the API: Skipped), else each of `names` in turn with dlopen
// (RTLD_NOW | RTLD_LOCAL). On failure `status` says Absent (no such library) or Skipped
// (disabled), with the reason. On success the caller owns `library.handle` (dlclose it).
bool open_library(const std::string& api, const std::vector<std::string>& names, const ProbeOptions& options,
                  Library& library, ApiStatus& status);

// Whether `api` is in options.disabled_apis.
bool api_disabled(const std::string& api, const ProbeOptions& options);

// Takes `name` from `handle` into `slot`; false when the library lacks it.
bool take_symbol(void* handle, const char* name, void*& slot);

// ------------------------------------------------------------------ the APIs (accelerator_probe.cpp)
//
// Each enumerates the devices of one API: appends one ApiStatus (always) and one
// AcceleratorRecord per device it finds. None throws; a missing loader is Absent, a missing
// entry point or a failed initialisation is Failed.
void enumerate_opencl(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                      std::vector<AcceleratorRecord>& records);
void enumerate_level_zero(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                          std::vector<AcceleratorRecord>& records);
void enumerate_cuda(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                    std::vector<AcceleratorRecord>& records);
void enumerate_vulkan(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                      std::vector<AcceleratorRecord>& records);
void enumerate_openvino(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                        std::vector<AcceleratorRecord>& records);

// Encode a platform/device/optional PCI tuple without delimiter collisions; O(text length).
std::string opencl_identity(const std::string& platform, const std::string& device, const std::string& pci);
// Resolve a unique stable identity to today's indices; false for missing or ambiguous identities.
bool resolve_opencl_view(const std::string& view, const ProbeOptions& options,
                         unsigned& platform, unsigned& device, std::string& why);
// Compare the current OpenCL identities and drivers with a cached set before reusing measurements.
bool opencl_cache_matches(const std::vector<AcceleratorRecord>& cached, const ProbeOptions& options);

// ------------------------------------------------------------------ calibration (calibration.cpp)

// The CPU shapes' rates on `threads` threads (see CpuCalibration); `bytes` sizes the copy.
CpuCalibration calibrate_cpu(int threads, std::int64_t bytes);
// Transfers, launch cost and int64 throughput of one OpenCL device view (stable OpenCL identity).
DeviceCalibration calibrate_opencl_view(const AcceleratorRecord& record, const ProbeOptions& options);

}  // namespace davinci::machine::detail
