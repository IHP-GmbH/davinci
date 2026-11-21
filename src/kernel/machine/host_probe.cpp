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

// THE HOST HALF OF THE MACHINE PROBE: CPUs, memory, cgroup limits, the PCI compute devices
// the kernel knows, the hardware fingerprint and a quick file-read rate. Everything is read
// from /proc and /sys (below ProbeOptions::fs_root, so the tests can fabricate a machine);
// nothing here opens a device driver.

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

#include "machine/machine_profile.hpp"
#include "machine/probe_detail.hpp"

namespace davinci::machine {

using detail::list_directory;
using detail::parse_integer;
using detail::read_file;
using detail::read_line;
using detail::trim;

// ------------------------------------------------------------------ names

// Return the stable text label for a recognized vector capability.
const char* simd_name(SimdLevel level) {
    switch (level) {
        case SimdLevel::Sse2: return "sse2";
        case SimdLevel::Sse42: return "sse4.2";
        case SimdLevel::Avx: return "avx";
        case SimdLevel::Avx2: return "avx2";
        case SimdLevel::Avx512: return "avx512";
        case SimdLevel::Neon: return "neon";
        case SimdLevel::Sve: return "sve";
        case SimdLevel::Scalar: break;
    }
    return "scalar";
}

// Decode a vector capability label, defaulting unknown labels to scalar.
SimdLevel simd_from_name(const std::string& name) {
    for (const SimdLevel level : {SimdLevel::Sse2, SimdLevel::Sse42, SimdLevel::Avx, SimdLevel::Avx2,
                                  SimdLevel::Avx512, SimdLevel::Neon, SimdLevel::Sve}) {
        if (name == simd_name(level)) {
            return level;
        }
    }
    return SimdLevel::Scalar;
}

// Return the stable text label for a device kind.
const char* kind_name(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::DiscreteGpu: return "dgpu";
        case DeviceKind::IntegratedGpu: return "igpu";
        case DeviceKind::Npu: return "npu";
        case DeviceKind::CpuDevice: return "cpu";
        case DeviceKind::Other: break;
    }
    return "other";
}

// Decode a device-kind label, defaulting unknown labels to Other.
DeviceKind kind_from_name(const std::string& name) {
    for (const DeviceKind kind : {DeviceKind::DiscreteGpu, DeviceKind::IntegratedGpu, DeviceKind::Npu,
                                  DeviceKind::CpuDevice}) {
        if (name == kind_name(kind)) {
            return kind;
        }
    }
    return DeviceKind::Other;
}

// Return the stable text label for an API discovery state.
const char* api_state_name(ApiState state) {
    switch (state) {
        case ApiState::Absent: return "absent";
        case ApiState::Failed: return "failed";
        case ApiState::Ok: return "ok";
        case ApiState::Skipped: break;
    }
    return "skipped";
}

// Decode an API state label, conservatively handling unknown labels.
ApiState api_state_from_name(const std::string& name) {
    for (const ApiState state : {ApiState::Absent, ApiState::Failed, ApiState::Ok}) {
        if (name == api_state_name(state)) {
            return state;
        }
    }
    return ApiState::Skipped;
}

namespace {

// ------------------------------------------------------------------ cgroups

// One level of the cgroup tree that encloses this process (cgroup v2), from the process's own
// cgroup up to the root, as directories below `root`. Empty when the process is not in a
// unified (v2) hierarchy.
std::vector<std::string> cgroup_v2_levels(const std::string& root) {
    std::vector<std::string> levels;
    const auto table = read_file(root, "/proc/self/cgroup");
    if (!table) {
        return levels;
    }
    std::istringstream lines(*table);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.compare(0, 3, "0::") != 0) {
            continue;
        }
        std::string path = trim(line.substr(3));
        // A path below a namespace boundary may print as "/../..": the mount then shows our own
        // cgroup at its root, so only the root level is readable.
        if (path.find("..") != std::string::npos) {
            path = "/";
        }
        while (true) {
            levels.push_back("/sys/fs/cgroup" + (path == "/" ? std::string() : path));
            if (path == "/" || path.empty()) {
                break;
            }
            const std::size_t slash = path.rfind('/');
            path = slash == 0 || slash == std::string::npos ? "/" : path.substr(0, slash);
        }
        break;
    }
    return levels;
}

// The path of this process's cgroup in the v1 hierarchy of `controller` ("memory", "cpu"), or
// nothing when there is none.
std::optional<std::string> cgroup_v1_path(const std::string& root, const std::string& controller) {
    const auto table = read_file(root, "/proc/self/cgroup");
    if (!table) {
        return std::nullopt;
    }
    std::istringstream lines(*table);
    std::string line;
    while (std::getline(lines, line)) {
        const std::size_t first = line.find(':');
        const std::size_t second = first == std::string::npos ? first : line.find(':', first + 1);
        if (second == std::string::npos) {
            continue;
        }
        const std::string controllers = "," + line.substr(first + 1, second - first - 1) + ",";
        if (controllers.find("," + controller + ",") != std::string::npos) {
            return trim(line.substr(second + 1));
        }
    }
    return std::nullopt;
}

// Resolve a legacy controller mount and visit every visible ancestor, leaf first.
std::vector<std::string> cgroup_v1_levels(const std::string& root, const std::string& controller) {
    const auto path = cgroup_v1_path(root, controller);
    if (!path || path->empty() || path->find("..") != std::string::npos) return {};
    std::vector<std::string> levels;
    std::vector<std::pair<std::string, std::string>> mounts;
    if (const auto text = read_file(root, "/proc/self/mountinfo")) {
        std::istringstream lines(*text);
        std::string line;
        while (std::getline(lines, line)) {
            const auto split = line.find(" - ");
            if (split == std::string::npos) continue;
            std::istringstream left(line.substr(0, split)), right(line.substr(split + 3));
            std::string id, parent, device, mount_root, mount, type, source, flags;
            left >> id >> parent >> device >> mount_root >> mount;
            right >> type >> source >> flags;
            if (type == "cgroup" && ("," + flags + ",").find("," + controller + ",") != std::string::npos)
                mounts.emplace_back(mount_root, mount);
        }
    }
    if (mounts.empty()) {
        mounts.emplace_back("/", "/sys/fs/cgroup/" + controller);
        if (controller == "cpu") mounts.emplace_back("/", "/sys/fs/cgroup/cpu,cpuacct");
    }
    for (const auto& entry : mounts) {
        const std::string base = entry.second;
        const std::string prefix = entry.first == "/" ? "" : entry.first;
        if (path->compare(0, prefix.size(), prefix) != 0 ||
            (path->size() > prefix.size() && (*path)[prefix.size()] != '/')) continue;
        std::string relative = path->substr(prefix.size());
        if (relative == "/") relative.clear();
        for (;;) {
            levels.push_back(base + relative);
            if (relative.empty()) break;
            relative.resize(relative.rfind('/'));
        }
    }
    return levels;
}

// A value of a "key value" stat file (memory.stat), or -1.
std::int64_t stat_value(const std::string& root, const std::string& path, const std::string& key) {
    const auto text = read_file(root, path);
    if (!text) {
        return -1;
    }
    std::istringstream lines(*text);
    std::string name;
    std::string value;
    while (lines >> name >> value) {
        if (name == key) {
            const auto parsed = parse_integer(value);
            return parsed ? *parsed : -1;
        }
    }
    return -1;
}

// v1 reports "no limit" as a huge page-aligned number.
constexpr std::int64_t kV1Unlimited = std::int64_t{1} << 60;

// The tightest memory allowance on this process's cgroup path: sets `limit` and `used` (the
// cgroup's charge less its inactive file pages) of the level with the least headroom. Leaves
// both at -1 when no level has a limit.
void cgroup_memory(const std::string& root, std::int64_t& limit, std::int64_t& used) {
    limit = -1;
    used = -1;
    std::int64_t best_headroom = 0;
    for (const std::string& level : cgroup_v2_levels(root)) {
        const auto max = parse_integer(read_line(root, level + "/memory.max"));
        if (!max) {
            continue;  // "max", or the root level that has no such file
        }
        const auto current = parse_integer(read_line(root, level + "/memory.current"));
        std::int64_t charged = current ? *current : 0;
        const std::int64_t inactive_file = stat_value(root, level + "/memory.stat", "inactive_file");
        if (inactive_file > 0) {
            charged = std::max<std::int64_t>(0, charged - inactive_file);
        }
        const std::int64_t headroom = *max - charged;
        if (limit < 0 || headroom < best_headroom) {
            limit = *max;
            used = charged;
            best_headroom = headroom;
        }
    }
    if (limit >= 0) {
        return;
    }
    for (const std::string& base : cgroup_v1_levels(root, "memory")) {
        const auto max = parse_integer(read_line(root, base + "/memory.limit_in_bytes"));
        if (!max) {
            continue;
        }
        if (*max < 0 || *max >= kV1Unlimited) {
            continue;
        }
        const auto usage = parse_integer(read_line(root, base + "/memory.usage_in_bytes"));
        std::int64_t charged = usage ? *usage : 0;
        const std::int64_t inactive_file = stat_value(root, base + "/memory.stat", "total_inactive_file");
        if (inactive_file > 0) {
            charged = std::max<std::int64_t>(0, charged - inactive_file);
        }
        const std::int64_t headroom = *max - charged;
        if (limit < 0 || headroom < best_headroom) {
            limit = *max;
            used = charged;
            best_headroom = headroom;
        }
    }
}

// The CPUs a cgroup cpu quota allows on this process's path (the tightest level), or 0 when no
// level has a quota.
double cgroup_cpu_limit(const std::string& root) {
    double tightest = 0.0;
    for (const std::string& level : cgroup_v2_levels(root)) {
        std::istringstream fields(read_line(root, level + "/cpu.max"));
        std::string quota;
        std::string period;
        fields >> quota >> period;
        const auto q = parse_integer(quota);
        const auto p = parse_integer(period);
        if (q && p && *q > 0 && *p > 0) {
            const double cpus = static_cast<double>(*q) / static_cast<double>(*p);
            tightest = tightest == 0.0 ? cpus : std::min(tightest, cpus);
        }
    }
    if (tightest > 0.0) {
        return tightest;
    }
    for (const std::string& base : cgroup_v1_levels(root, "cpu")) {
        const auto q = parse_integer(read_line(root, base + "/cpu.cfs_quota_us"));
        const auto p = parse_integer(read_line(root, base + "/cpu.cfs_period_us"));
        if (q && p && *q > 0 && *p > 0) {
            const double cpus = static_cast<double>(*q) / static_cast<double>(*p);
            tightest = tightest == 0.0 ? cpus : std::min(tightest, cpus);
        }
    }
    return tightest;
}

// ------------------------------------------------------------------ CPU

// The logical CPUs this process may run on (its affinity mask), sorted.
std::vector<int> affinity_cpus() {
    std::vector<int> cpus;
    for (int capacity = 1024; capacity <= (1 << 16); capacity *= 4) {
        cpu_set_t* set = CPU_ALLOC(capacity);
        if (set == nullptr) {
            break;
        }
        const std::size_t bytes = CPU_ALLOC_SIZE(capacity);
        CPU_ZERO_S(bytes, set);
        if (::sched_getaffinity(0, bytes, set) == 0) {
            for (int cpu = 0; cpu < capacity; ++cpu) {
                if (CPU_ISSET_S(cpu, bytes, set)) {
                    cpus.push_back(cpu);
                }
            }
            CPU_FREE(set);
            return cpus;
        }
        CPU_FREE(set);
        if (errno != EINVAL) {
            break;  // EINVAL: the mask is larger than `capacity`; try a larger one
        }
    }
    return cpus;
}

// The "key : value" fields of the first processor block of /proc/cpuinfo (plus the global
// fields AArch64 kernels print after the blocks).
std::vector<std::pair<std::string, std::string>> cpuinfo_fields(const std::string& root) {
    std::vector<std::pair<std::string, std::string>> fields;
    const auto text = read_file(root, "/proc/cpuinfo", 4u << 20);
    if (!text) {
        return fields;
    }
    std::istringstream lines(*text);
    std::string line;
    int processors = 0;
    while (std::getline(lines, line)) {
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key = trim(line.substr(0, colon));
        if (key == "processor") {
            ++processors;
        }
        if (processors <= 1 || key == "Hardware" || key == "Model") {
            fields.emplace_back(key, trim(line.substr(colon + 1)));
        }
    }
    return fields;
}

// Return the first matching processor-information field, or an empty string.
std::string field(const std::vector<std::pair<std::string, std::string>>& fields, const std::string& key) {
    for (const auto& [name, value] : fields) {
        if (name == key) {
            return value;
        }
    }
    return "";
}

// The SIMD level and the flags of interest, from the kernel's view of the CPU (it hides the
// wide vector flags when the operating system does not save their registers).
void read_simd(const std::vector<std::pair<std::string, std::string>>& fields, const std::string& architecture,
               CpuProfile& cpu) {
    std::string flags = field(fields, "flags");
    if (flags.empty()) {
        flags = field(fields, "Features");
    }
    std::set<std::string> present;
    std::istringstream words(flags);
    std::string word;
    while (words >> word) {
        present.insert(word);
    }
    const auto has = [&](const char* name) { return present.count(name) != 0; };
    for (const char* name : {"popcnt", "bmi2", "fma", "avx2", "avx512f", "avx512bw", "avx512dq", "avx512vl",
                             "avx512_vnni", "avx_vnni", "asimd", "sve", "sve2"}) {
        if (has(name)) {
            cpu.features.emplace_back(name);
        }
    }
    if (architecture == "aarch64" || architecture == "arm64") {
        cpu.simd = has("sve") ? SimdLevel::Sve : SimdLevel::Neon;  // Advanced SIMD is mandatory on AArch64
        return;
    }
    if (has("avx512f") && has("avx512bw") && has("avx512dq") && has("avx512vl")) {
        cpu.simd = SimdLevel::Avx512;
    } else if (has("avx2") && has("fma") && has("bmi2")) {
        cpu.simd = SimdLevel::Avx2;
    } else if (has("avx")) {
        cpu.simd = SimdLevel::Avx;
    } else if (has("sse4_2")) {
        cpu.simd = SimdLevel::Sse42;
    } else if (has("sse2")) {
        cpu.simd = SimdLevel::Sse2;
    } else {
        cpu.simd = SimdLevel::Scalar;
    }
}

// Cache sizes of CPU 0 (per level: the data or unified cache).
void read_caches(const std::string& root, CpuProfile& cpu) {
    const std::string base = "/sys/devices/system/cpu/cpu0/cache";
    for (const std::string& index : list_directory(root, base)) {
        if (index.compare(0, 5, "index") != 0) {
            continue;
        }
        const std::string type = read_line(root, base + "/" + index + "/type");
        if (type == "Instruction") {
            continue;
        }
        const auto level = parse_integer(read_line(root, base + "/" + index + "/level"));
        const std::int64_t size = detail::parse_size(read_line(root, base + "/" + index + "/size"));
        if (!level) {
            continue;
        }
        if (*level == 1) {
            cpu.l1d_bytes = size;
        } else if (*level == 2) {
            cpu.l2_bytes = size;
        } else if (*level >= 3) {
            cpu.l3_bytes = std::max(cpu.l3_bytes, size);
        }
    }
}

}  // namespace

// Read processor capabilities and intersect affinity with enclosing CPU quotas.
CpuProfile read_cpu(const std::string& fs_root, int affinity_override) {
    CpuProfile cpu;
    struct utsname names {};
    cpu.architecture = ::uname(&names) == 0 ? names.machine : "";
    const auto fields = cpuinfo_fields(fs_root);
    cpu.model = field(fields, "model name");
    if (cpu.model.empty()) {
        cpu.model = field(fields, "Model");
    }
    if (cpu.model.empty()) {
        cpu.model = field(fields, "Hardware");
    }
    if (cpu.model.empty()) {
        cpu.model = trim(read_line(fs_root, "/sys/firmware/devicetree/base/model"));
    }
    read_simd(fields, cpu.architecture, cpu);

    const std::vector<int> online = detail::parse_cpu_list(read_line(fs_root, "/sys/devices/system/cpu/online"));
    cpu.online_cpus = static_cast<int>(online.size());
    if (cpu.online_cpus == 0) {
        const long configured = ::sysconf(_SC_NPROCESSORS_ONLN);
        cpu.online_cpus = configured > 0 ? static_cast<int>(configured) : 1;
    }
    std::vector<int> mine;
    if (affinity_override > 0) {
        for (int c = 0; c < affinity_override; ++c) {
            mine.push_back(c);
        }
    } else {
        mine = affinity_cpus();
    }
    if (mine.empty()) {
        for (int c = 0; c < cpu.online_cpus; ++c) {
            mine.push_back(c);
        }
    }
    cpu.affinity_cpus = static_cast<int>(mine.size());
    cpu.cgroup_cpu_limit = cgroup_cpu_limit(fs_root);
    cpu.usable_threads = cpu.affinity_cpus;
    if (cpu.cgroup_cpu_limit > 0.0) {
        cpu.usable_threads = std::min(cpu.usable_threads, static_cast<int>(std::ceil(cpu.cgroup_cpu_limit - 1e-9)));
    }
    cpu.usable_threads = std::max(1, cpu.usable_threads);

    // Physical cores among our CPUs: distinct (package, core) pairs.
    std::set<std::pair<std::int64_t, std::int64_t>> cores;
    bool topology = true;
    for (const int c : mine) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        const auto package = parse_integer(read_line(fs_root, base + "physical_package_id"));
        const auto core = parse_integer(read_line(fs_root, base + "core_id"));
        if (!package || !core) {
            topology = false;
            break;
        }
        cores.emplace(*package, *core);
    }
    std::string siblings = read_line(fs_root, "/sys/devices/system/cpu/cpu0/topology/core_cpus_list");
    if (siblings.empty()) {
        siblings = read_line(fs_root, "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list");
    }
    cpu.threads_per_core = std::max<int>(1, static_cast<int>(detail::parse_cpu_list(siblings).size()));
    cpu.usable_cores = topology && !cores.empty()
                           ? static_cast<int>(cores.size())
                           : std::max(1, cpu.affinity_cpus / cpu.threads_per_core);

    read_caches(fs_root, cpu);
    const std::vector<int> nodes = detail::parse_cpu_list(read_line(fs_root, "/sys/devices/system/node/has_cpu"));
    cpu.numa_nodes = std::max<int>(1, static_cast<int>(nodes.size()));
    return cpu;
}

// Read host and enclosing group memory limits together with current process residency.
MemoryProfile read_memory(const std::string& fs_root) {
    MemoryProfile memory;
    if (const auto text = read_file(fs_root, "/proc/meminfo")) {
        std::istringstream lines(*text);
        std::string key;
        std::int64_t kib = 0;
        std::string unit;
        std::string line;
        while (std::getline(lines, line)) {
            std::istringstream fields(line);
            if (!(fields >> key >> kib)) {
                continue;
            }
            const std::int64_t bytes = kib * 1024;
            if (key == "MemTotal:") {
                memory.total_bytes = bytes;
            } else if (key == "MemAvailable:") {
                memory.available_bytes = bytes;
            } else if (key == "SwapTotal:") {
                memory.swap_total_bytes = bytes;
            } else if (key == "SwapFree:") {
                memory.swap_free_bytes = bytes;
            }
        }
    }
    if (const auto status = read_file(fs_root, "/proc/self/status")) {
        const std::size_t at = status->find("VmRSS:");
        if (at != std::string::npos) {
            std::istringstream fields(status->substr(at + 6));
            std::int64_t kib = 0;
            if (fields >> kib) {
                memory.process_resident_bytes = kib * 1024;
            }
        }
    }
    cgroup_memory(fs_root, memory.cgroup_limit_bytes, memory.cgroup_used_bytes);
    memory.usable_bytes = memory.available_bytes + memory.process_resident_bytes;
    if (memory.cgroup_limit_bytes >= 0) {
        const std::int64_t in_cgroup =
            memory.cgroup_limit_bytes - memory.cgroup_used_bytes + memory.process_resident_bytes;
        memory.usable_bytes = std::min(memory.usable_bytes, std::max<std::int64_t>(0, in_cgroup));
    }
    memory.usable_bytes = std::min(memory.usable_bytes, memory.total_bytes > 0 ? memory.total_bytes
                                                                               : memory.usable_bytes);
    const std::string thp = read_line(fs_root, "/sys/kernel/mm/transparent_hugepage/enabled");
    const std::size_t open = thp.find('[');
    const std::size_t close = thp.find(']');
    if (open != std::string::npos && close != std::string::npos && close > open) {
        memory.transparent_huge_pages = thp.substr(open + 1, close - open - 1);
    }
    return memory;
}

// Enumerate visible display, compute and accelerator-class device records.
std::vector<SysfsDevice> read_sysfs_devices(const std::string& fs_root) {
    std::vector<SysfsDevice> devices;
    const std::string bus = "/sys/bus/pci/devices";
    for (const std::string& address : list_directory(fs_root, bus)) {
        const std::string base = bus + "/" + address;
        const auto class_code = parse_integer(read_line(fs_root, base + "/class"));
        if (!class_code) {
            continue;
        }
        const std::uint32_t code = static_cast<std::uint32_t>(*class_code);
        const bool display = (code >> 16) == 0x03;
        const bool accelerator = (code >> 16) == 0x12;
        const bool coprocessor = (code >> 8) == 0x0b40;
        if (!display && !accelerator && !coprocessor) {
            continue;
        }
        SysfsDevice device;
        device.pci_address = address;
        device.class_code = code;
        device.vendor_id = static_cast<std::uint32_t>(parse_integer(read_line(fs_root, base + "/vendor")).value_or(0));
        device.device_id = static_cast<std::uint32_t>(parse_integer(read_line(fs_root, base + "/device")).value_or(0));
        const std::string driver = detail::read_link(fs_root, base + "/driver");
        device.driver = driver.substr(driver.rfind('/') + 1);
        if (!device.driver.empty()) {
            device.driver_version = read_line(fs_root, "/sys/module/" + device.driver + "/version");
        }
        devices.push_back(device);
    }
    // Compute accelerator nodes (/dev/accel/accelN): attach to their PCI device, or list a
    // platform device on its own.
    for (const std::string& node : list_directory(fs_root, "/sys/class/accel")) {
        const std::string target = detail::read_link(fs_root, "/sys/class/accel/" + node + "/device");
        const std::string address = target.substr(target.rfind('/') + 1);
        bool attached = false;
        for (SysfsDevice& device : devices) {
            if (!address.empty() && device.pci_address == address) {
                device.accel_node = node;
                attached = true;
            }
        }
        if (!attached) {
            // An accelerator node whose PCI device has another class (AMD's XDNA NPU is a "signal
            // processing controller"), or a platform device with no PCI address at all.
            SysfsDevice device;
            device.class_code = 0x120000;
            device.accel_node = node;
            const std::string pci = "/sys/bus/pci/devices/" + address;
            if (!address.empty() && parse_integer(read_line(fs_root, pci + "/vendor"))) {
                device.pci_address = address;
                device.vendor_id = static_cast<std::uint32_t>(parse_integer(read_line(fs_root, pci + "/vendor")).value_or(0));
                device.device_id = static_cast<std::uint32_t>(parse_integer(read_line(fs_root, pci + "/device")).value_or(0));
            }
            const std::string driver = detail::read_link(fs_root, "/sys/class/accel/" + node + "/device/driver");
            device.driver = driver.substr(driver.rfind('/') + 1);
            if (!device.driver.empty()) {
                device.driver_version = read_line(fs_root, "/sys/module/" + device.driver + "/version");
            }
            devices.push_back(device);
        }
    }
    return devices;
}

// Hash stable host/device data and the identity policy so older guessed mappings are never reused.
std::string hardware_fingerprint(const CpuProfile& cpu, const MemoryProfile& memory,
                                 const std::vector<SysfsDevice>& devices, const ProbeOptions& options) {
    const std::string& root = options.fs_root;
    std::uint64_t hash = detail::fnv1a("davinci machine profile, identity policy 2");
    hash = detail::fnv1a(cpu.architecture + "|" + cpu.model + "|" + std::to_string(cpu.online_cpus) + "|" +
                             simd_name(cpu.simd),
                         hash);
    // MemTotal moves by a few MiB across kernel updates; 256 MiB steps keep the key stable.
    hash = detail::fnv1a("|mem" + std::to_string(memory.total_bytes >> 28), hash);
    for (const SysfsDevice& device : devices) {
        hash = detail::fnv1a("|" + device.pci_address + ":" + std::to_string(device.vendor_id) + ":" +
                                 std::to_string(device.device_id) + ":" + device.driver + ":" + device.driver_version +
                                 ":" + device.accel_node,
                             hash);
    }
    std::string release = read_line(root, "/proc/sys/kernel/osrelease");
    hash = detail::fnv1a("|kernel " + release, hash);
    // Any library installed or removed rewrites the dynamic linker's cache: the loaders and
    // drivers of every API are libraries, so this is the catch-all for a user-space change.
    struct stat info {};
    const std::string ld_cache = root + "/etc/ld.so.cache";
    if (::stat(ld_cache.c_str(), &info) == 0) {
        hash = detail::fnv1a("|ld " + std::to_string(static_cast<long long>(info.st_mtime)) + ":" +
                                 std::to_string(static_cast<long long>(info.st_size)),
                             hash);
    }
    for (const char* dir : {"/etc/OpenCL/vendors", "/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"}) {
        for (const std::string& name : list_directory(root, dir)) {
            hash = detail::fnv1a(std::string("|") + dir + "/" + name, hash);
        }
    }
    // The environment the loaders read to pick or hide devices.
    for (const char* name : {"OCL_ICD_VENDORS", "OCL_ICD_FILENAMES", "OPENCL_VENDOR_PATH", "VK_ICD_FILENAMES",
                             "VK_DRIVER_FILES", "CUDA_VISIBLE_DEVICES", "ZE_AFFINITY_MASK", "ZE_ENABLE_PCI_ID_DEVICE_ORDER",
                             "ONEAPI_DEVICE_SELECTOR", "POCL_DEVICES", "LD_LIBRARY_PATH"}) {
        const char* value = std::getenv(name);
        hash = detail::fnv1a(std::string("|") + name + "=" + (value != nullptr ? value : "-"), hash);
    }
    for (const std::string& api : options.disabled_apis) {
        hash = detail::fnv1a("|off " + api, hash);
    }
    for (const std::string& entry : options.library_overrides) {
        hash = detail::fnv1a("|lib " + entry, hash);
    }
    hash = detail::fnv1a("|engine " + options.engine_version, hash);
    return detail::hex16(hash);
}

// Measure a bounded file read and report failure without publishing an invalid rate.
bool measure_file_read(const std::string& path, std::int64_t bytes, FileReadRate& rate, std::string& error) {
    rate = FileReadRate{};
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = "cannot open " + path;
        return false;
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
        ::close(fd);
        error = path + " is not a regular file";
        return false;
    }
    rate.file_bytes = static_cast<std::int64_t>(info.st_size);
    if (rate.file_bytes == 0) {
        ::close(fd);
        rate.cached = true;
        return true;
    }
    const long page = ::sysconf(_SC_PAGESIZE);
    const std::size_t length = static_cast<std::size_t>(rate.file_bytes);
    void* map = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        ::close(fd);
        error = "cannot map " + path;
        return false;
    }
    const std::size_t pages = (length + static_cast<std::size_t>(page) - 1) / static_cast<std::size_t>(page);
    std::vector<unsigned char> resident(pages);
    std::size_t in_cache = 0;
    if (::mincore(map, length, resident.data()) == 0) {
        for (const unsigned char flag : resident) {
            in_cache += flag & 1u;
        }
    }
    rate.resident_fraction = static_cast<double>(in_cache) / static_cast<double>(pages);

    // The measured range: `bytes` from the middle of the file, page aligned.
    const std::int64_t want = std::max<std::int64_t>(page, std::min<std::int64_t>(bytes, rate.file_bytes));
    std::int64_t start = (rate.file_bytes - want) / 2;
    start -= start % page;
    const std::size_t first_page = static_cast<std::size_t>(start / page);
    const std::size_t range_pages =
        std::min(pages - first_page, static_cast<std::size_t>((want + page - 1) / page));
    std::size_t range_cached = 0;
    for (std::size_t p = first_page; p < first_page + range_pages; ++p) {
        range_cached += resident[p] & 1u;
    }
    ::munmap(map, length);
    if (range_pages == 0 || static_cast<double>(range_cached) >= 0.9 * static_cast<double>(range_pages)) {
        ::close(fd);
        rate.cached = true;
        return true;
    }
    ::posix_fadvise(fd, start, want, POSIX_FADV_SEQUENTIAL);
    std::vector<char> buffer(4u << 20);
    const double began = detail::now_seconds();
    std::int64_t done = 0;
    while (done < want) {
        const std::size_t chunk = static_cast<std::size_t>(std::min<std::int64_t>(buffer.size(), want - done));
        const ssize_t got = ::pread(fd, buffer.data(), chunk, start + done);
        if (got <= 0) {
            break;
        }
        done += got;
    }
    rate.seconds = detail::now_seconds() - began;
    ::close(fd);
    rate.bytes_read = done;
    rate.mb_per_s = rate.seconds > 0.0 ? static_cast<double>(done) / 1e6 / rate.seconds : 0.0;
    return true;
}

}  // namespace davinci::machine
