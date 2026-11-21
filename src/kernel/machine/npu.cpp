#include "machine/checked_shape.hpp"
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

// The engine's NPU interface (machine/npu.hpp): runtime detection by library file, the
// per-call exactness proofs, and the backend factory.

#include "machine/npu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>

#include "machine/probe_detail.hpp"

namespace davinci::machine::npu {

namespace {

// The symbolic name of an errno value a device-node open can return ("EACCES"),
// or "errno_<n>" for any other value. Written out rather than taken from
// strerrorname_np, which glibc provides only from 2.32: the engine builds on
// glibc 2.28 (the manylinux_2_28 wheels, RHEL / Alma / Rocky 8).
std::string errno_name(int value) {
    switch (value) {
        case EACCES: return "EACCES";
        case EPERM: return "EPERM";
        case ENOENT: return "ENOENT";
        case ENODEV: return "ENODEV";
        case ENXIO: return "ENXIO";
        case EBUSY: return "EBUSY";
        case EIO: return "EIO";
        case EINVAL: return "EINVAL";
        case EROFS: return "EROFS";
        case EMFILE: return "EMFILE";
        case ENFILE: return "ENFILE";
        case ENOMEM: return "ENOMEM";
        case EAGAIN: return "EAGAIN";
        case EINTR: return "EINTR";
        default: return "errno_" + std::to_string(value);
    }
}

}  // namespace

// Return the stable text label used for a runtime selection.
const char* runtime_name(Runtime runtime) {
    switch (runtime) {
        case Runtime::OpenVino: return "openvino";
        case Runtime::LevelZeroGraph: return "level_zero_graph";
        case Runtime::Xrt: return "xrt";
        case Runtime::Qnn: return "qnn";
        case Runtime::CoreMl: return "coreml";
    }
    return "unknown";
}

namespace {

// The folders a runtime's library is looked for in: the loader's environment path, the
// distributions' library folders, the runtimes' own install prefixes, and `extra`.
std::vector<std::string> library_folders(const std::vector<std::string>& extra) {
    std::vector<std::string> folders = extra;
    if (const char* path = std::getenv("LD_LIBRARY_PATH")) {
        std::string text = path;
        std::size_t at = 0;
        while (at <= text.size()) {
            const std::size_t colon = std::min(text.find(':', at), text.size());
            if (colon > at) folders.push_back(text.substr(at, colon - at));
            at = colon + 1;
        }
    }
    for (const char* folder : {"/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu",
                               "/lib/aarch64-linux-gnu", "/usr/lib64", "/lib64", "/usr/lib", "/lib", "/usr/local/lib",
                               "/opt/intel/openvino/runtime/lib/intel64", "/opt/xilinx/xrt/lib"}) {
        folders.emplace_back(folder);
    }
    return folders;
}

// The first file in `folders` whose name starts with one of `prefixes` ("libxrt_coreutil.so"
// matches "libxrt_coreutil.so.2.19"), or "".
std::string find_library(const std::vector<std::string>& folders, const std::vector<std::string>& prefixes) {
    for (const std::string& folder : folders) {
        for (const std::string& name : detail::list_directory("", folder)) {
            for (const std::string& prefix : prefixes) {
                std::error_code error;
                if ((name == prefix || name.compare(0, prefix.size() + 1, prefix + ".") == 0) &&
                    std::filesystem::is_regular_file(folder + "/" + name, error)) {
                    return folder + "/" + name;
                }
            }
        }
    }
    return "";
}

}  // namespace

// Return the stable text label for runtime and device availability.
const char* state_name(State state) {
    switch (state) {
        case State::Absent: return "absent";
        case State::NoRuntime: return "no_runtime";
        case State::NoPermission: return "no_permission";
        case State::Usable: return "usable";
    }
    return "absent";
}

std::vector<RuntimeStatus> detect(const MachineProfile& profile, const std::vector<std::string>& search_path,
                                const std::string& sys_root, const std::string& dev_root,
                                bool system_library_search) {
    const auto folders = system_library_search ? library_folders(search_path) : search_path;
    struct Candidate {
        Runtime runtime;
        std::vector<std::string> files;
        std::uint32_t vendor;
    };
    const Candidate candidates[] = {
        {Runtime::OpenVino, {"libopenvino_c.so"}, 0x8086},
        {Runtime::LevelZeroGraph, {"libze_intel_npu.so", "libze_intel_vpu.so"}, 0x8086},
        {Runtime::Xrt, {"libxrt_coreutil.so"}, 0x1022},
        {Runtime::Qnn, {"libQnnHtp.so"}, 0x17cb},
        {Runtime::CoreMl, {}, 0},
    };
    std::vector<RuntimeStatus> found;
    const auto nodes = detail::list_directory("", sys_root + "/class/accel");
    for (const Candidate& candidate : candidates) {
        RuntimeStatus base;
        base.runtime = candidate.runtime;
        base.library = find_library(folders, candidate.files);
        base.present = !base.library.empty();
        bool paired = false;
        for (const auto& name : nodes) {
            // Only accelN entries identify nodes; class directories may contain other files.
            if (name.size() <= 5 || name.compare(0, 5, "accel") != 0 ||
                name.find_first_not_of("0123456789", 5) != std::string::npos) continue;
            const std::string device_path = sys_root + "/class/accel/" + name + "/device";
            std::uint32_t vendor = 0;
            std::ifstream vendor_file(device_path + "/vendor");
            vendor_file >> std::hex >> vendor;
            if (!candidate.vendor || vendor != candidate.vendor) continue;
            RuntimeStatus status = base;
            status.node = dev_root + "/accel/" + name;
            std::error_code error;
            const auto physical = std::filesystem::canonical(device_path, error);
            status.device_key = "accel:" + name;
            if (!error) {
                const std::string address = physical.filename().string();
                for (const auto& device : profile.devices) {
                    if (device.kind == DeviceKind::Npu && device.key.find(address) != std::string::npos) {
                        status.device_key = device.key;
                        break;
                    }
                }
            }
            // Probe actual process access, including ACLs; access() cannot substitute for open().
            const int fd = ::open(status.node.c_str(), O_RDWR | O_CLOEXEC);
            if (fd >= 0) {
                ::close(fd);
            } else {
                status.node_errno = errno_name(errno);
            }
            if (!status.present) {
                status.state = State::NoRuntime;
                status.reason = "runtime not installed (" + candidate.files.front() + ")";
                if (!status.node_errno.empty()) status.reason += "; node open: " + status.node_errno;
            } else if (fd < 0) {
                status.state = State::NoPermission;
                status.reason = "node open: " + status.node_errno;
            } else {
                status.state = State::Usable;
                status.reason = "runtime library found and node opens read-write";
            }
            found.push_back(status);
            paired = true;
        }
        if (!paired) {
            base.state = State::Absent;
            base.reason = "no matching NPU in accel class";
            found.push_back(base);
        }
    }
    return found;
}

// Check representable dimensions before inspecting any proof input.
bool window_sum_exact_fp16(const std::int64_t* grid, const math::WindowSpec& spec) {
    std::int64_t cells = 0, outputs = 0;
    if (!math::window_shape(spec, cells, outputs)) return false;
    for (std::int64_t i = 0; i < cells; ++i) {
        if (grid[i] < 0 || grid[i] > 2048) {
            return false;
        }
    }
    if (static_cast<long double>(spec.window_rows) * spec.window_cols * 2048 > INT64_MAX) return false;
    if (outputs == 0) {
        return true;
    }
    // The largest window sum, exactly, by the CPU backend (non-negative inputs: no wrap-around).
    std::vector<std::int64_t> sums(static_cast<std::size_t>(outputs));
    std::string why;
    if (!math::make_cpu_backend(1)->window_sum_2d(grid, spec, sums.data(), why)) return false;
    return *std::max_element(sums.begin(), sums.end()) <= 2048;
}

// Check representable dimensions before inspecting any proof input.
bool window_sum_exact_int8(const std::int64_t* grid, const math::WindowSpec& spec) {
    std::int64_t cells = 0, outputs = 0;
    if (!math::window_shape(spec, cells, outputs)) return false;
    for (std::int64_t i = 0; i < cells; ++i) {
        if (grid[i] < 0 || grid[i] > 127) {
            return false;
        }
    }
    const long double largest = static_cast<long double>(spec.window_rows) * spec.window_cols * 127.0L;
    return largest < static_cast<long double>(std::numeric_limits<std::int32_t>::max());
}

// Decline unavailable runtimes and report when no exact computation form is built.
std::unique_ptr<math::Backend> make_npu_backend(const RuntimeStatus& runtime, std::string& why) {
    if (runtime.state != State::Usable) {
        why = std::string(state_name(runtime.state)) + ": " + runtime.reason;
        return nullptr;
    }
    // The window-sum graph (a box-filter convolution under the proofs above) is designed but
    // not built: building and measuring it needs the runtime installed on a machine with the
    // NPU, which has not been approved yet.
    why = std::string(runtime_name(runtime.runtime)) + ": the engine has no NPU form built yet";
    return nullptr;
}

// Serialize each runtime and device availability record with its diagnostic.
std::string to_json(const std::vector<RuntimeStatus>& runtimes) {
    std::string out = "[";
    // Escape paths and diagnostics without truncating or producing invalid JSON.
    const auto quote = [](const std::string& value) {
        std::string escaped = "\"";
        for (unsigned char c : value) {
            if (c == '"' || c == '\\') escaped += '\\';
            if (c < 32) {
                char hex[7];
                std::snprintf(hex, sizeof(hex), "\\u%04x", c);
                escaped += hex;
            } else {
                escaped += c;
            }
        }
        return escaped + "\"";
    };
    for (std::size_t i = 0; i < runtimes.size(); ++i) {
        const auto& r = runtimes[i];
        out += (i ? ",\n  {" : "\n  {") + std::string("\"runtime\": ") + quote(runtime_name(r.runtime)) +
               ", \"state\": " + quote(state_name(r.state)) + ", \"present\": " + (r.present ? "true" : "false") +
               ", \"library\": " + quote(r.library) + ", \"device_key\": " + quote(r.device_key) +
               ", \"node\": " + quote(r.node) + ", \"node_errno\": " + quote(r.node_errno) +
               ", \"reason\": " + quote(r.reason) + "}";
    }
    return out + "\n]\n";
}

}  // namespace davinci::machine::npu
