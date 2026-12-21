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

// THE MACHINE-CAPABILITY PROBE: what this process may compute with.
//
// One record, MachineProfile, built at the start of a run and read by every decision that
// depends on the machine -- how many threads, how much host memory, which accelerators and
// what they cost. It has two kinds of content:
//
// * the LIVE part, read on every call because it changes between runs: the CPUs this
//   process may run on (its affinity mask, lowered by a cgroup cpu.max quota), the memory
//   it may still take (MemAvailable, lowered by every enclosing cgroup's memory.max), the
//   swap. Reading it costs well under a millisecond (a few small files of /proc and /sys).
//
// * the STABLE part, kept in a per-machine cache file because finding it costs time: the
//   accelerators every installed API enumerates (OpenCL, Level Zero, CUDA, Vulkan, OpenVINO
//   -- each loader opened with dlopen at run time, never linked; a missing one is skipped
//   and recorded, never an error) and the calibration (memory bandwidth and the throughput
//   of the engine's kernel shapes on the CPU; transfers and launch cost on each OpenCL
//   device). The cache is keyed by a HARDWARE FINGERPRINT built from cheap sources only
//   (the CPU model and count, the installed memory, the PCI display / accelerator devices
//   and their kernel drivers, the kernel release, the installed-library cache's timestamp,
//   the engine's version), so a hit costs a few milliseconds and any hardware, driver or
//   library change is measured again.
//
// Nothing here allocates device memory or creates a device context unless calibration is
// asked for; with accelerators off (ProbeOptions::accelerators == false) no device loader
// is even opened.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace davinci::machine {

// The widest vector instruction set the CPU offers AND the operating system enabled.
enum class SimdLevel : int {
    Scalar = 0,
    Sse2 = 1,
    Sse42 = 2,
    Avx = 3,
    Avx2 = 4,      // with FMA and BMI2
    Avx512 = 5,    // F + BW + DQ + VL
    Neon = 10,     // 128-bit Advanced SIMD (every AArch64 CPU)
    Sve = 11,      // scalable vectors
};

// The name a SimdLevel is printed and cached as ("avx2", "neon", ...).
const char* simd_name(SimdLevel level);
// The level of a printed name; Scalar for an unknown name.
SimdLevel simd_from_name(const std::string& name);

// What kind of compute device a record describes.
enum class DeviceKind : int {
    DiscreteGpu = 0,
    IntegratedGpu = 1,
    Npu = 2,        // a neural / tensor processor (low-precision dense arithmetic)
    CpuDevice = 3,  // an implementation running on the host's own cores (POCL, lavapipe, ...)
    Other = 4,      // an FPGA, a virtual GPU, or anything an API does not classify
};

const char* kind_name(DeviceKind kind);
DeviceKind kind_from_name(const std::string& name);

// THE CPU this process may use.
struct CpuProfile {
    std::string model;             // "/proc/cpuinfo" model name (or the device-tree model)
    std::string architecture;      // "x86_64", "aarch64", ...
    int online_cpus = 0;           // logical CPUs the kernel runs, the whole machine
    int affinity_cpus = 0;         // logical CPUs in this process's affinity mask
    double cgroup_cpu_limit = 0.0; // CPUs a cgroup cpu.max quota allows (0 = no quota)
    int usable_threads = 0;        // affinity, lowered to the quota (rounded up), at least 1
    int usable_cores = 0;          // distinct physical cores among the affinity CPUs
    int threads_per_core = 1;      // SMT width of the machine
    SimdLevel simd = SimdLevel::Scalar;
    std::vector<std::string> features;  // the flags the engine may care about (popcnt, bmi2, fma, ...)
    std::int64_t l1d_bytes = 0;    // per core
    std::int64_t l2_bytes = 0;     // per core (or per cluster)
    std::int64_t l3_bytes = 0;     // per package (the last-level cache)
    int numa_nodes = 1;            // nodes with CPUs online
};

// THE HOST MEMORY this process may use.
struct MemoryProfile {
    std::int64_t total_bytes = 0;      // MemTotal
    std::int64_t available_bytes = 0;  // MemAvailable
    std::int64_t swap_total_bytes = 0;
    std::int64_t swap_free_bytes = 0;
    // The tightest enclosing cgroup: its memory.max (-1 = none on the whole path) and what
    // that cgroup holds now, less its inactive file pages (which the kernel reclaims before
    // it kills anything).
    std::int64_t cgroup_limit_bytes = -1;
    std::int64_t cgroup_used_bytes = -1;
    std::int64_t process_resident_bytes = 0;  // this process, now (VmRSS)
    // What this process may hold in all (its resident size included):
    //   min(available + resident, cgroup limit - cgroup used + resident)
    std::int64_t usable_bytes = 0;
    std::string transparent_huge_pages;  // "always", "madvise", "never" or ""
};

// ONE API's view of one compute device.
struct AcceleratorRecord {
    std::string api;        // "opencl", "level_zero", "cuda", "vulkan", "openvino"
    std::string id;         // OpenCL: encoded platform + device names, plus PCI address when available
    std::string platform_name;    // OpenCL platform identity, independent of enumeration order
    unsigned runtime_platform = 0, runtime_device = 0;  // live positions only; never cached
    DeviceKind kind = DeviceKind::Other;
    std::string vendor;     // as the API names it
    std::uint32_t vendor_id = 0;  // PCI vendor id where the API gives one (0x10de, 0x8086, 0x1002, ...)
    std::uint32_t device_id = 0;  // PCI device id where the API gives one
    std::string name;
    std::string driver_version;
    std::string api_version;      // the device's API version ("OpenCL 3.0", "1.3.275", "cc 12.0", ...)
    std::int64_t memory_bytes = 0;     // device memory (for an integrated device: what the API reports)
    std::int64_t max_alloc_bytes = 0;  // the largest single buffer
    int compute_units = 0;
    int clock_mhz = 0;
    bool int64_ok = false;   // 64-bit integer arithmetic in kernels
    bool fp64_ok = false;    // 64-bit floating point in kernels
    bool unified_memory = false;  // shares the host's memory
    std::string pci_address;      // "dddd:bb:dd.f" where the API gives it, else ""
    std::string physical;         // the physical device this view belongs to (see PhysicalDevice)
    // THE LAUNCH FACTS an OpenCL view reports (0 or "" where it reports none), which the device
    // lane shapes its launches by: the largest work-group, the local memory of one work-group,
    // the preferred and native vector widths of int and long (1: scalar kernels are the native
    // form), and on NVIDIA (cl_nv_device_attribute_query) the compute capability and warp size.
    std::int64_t max_work_group = 0;
    std::int64_t local_memory_bytes = 0;
    int preferred_int_width = 0, native_int_width = 0;
    int preferred_long_width = 0, native_long_width = 0;
    std::string compute_capability;  // "9.0"
    int warp_size = 0;
    // THE UNIFIED MEMORY of a CUDA view (0 where the driver reports none): whether its kernels
    // read pageable host memory directly (HMM; the driver API's pageable-memory-access
    // attribute), and managed memory with concurrent access. Pageable access decides between
    // the CUDA route with UVM (kernels on host memory, no copies) and the one without.
    int pageable_memory_access = 0;
    int managed_memory = 0;
    int concurrent_managed_access = 0;
};

// What became of one API's enumeration.
enum class ApiState : int {
    Skipped = 0,  // not asked (accelerators off, or the API disabled by name)
    Absent = 1,   // its loader library is not installed
    Failed = 2,   // the loader is there but an entry point is missing or initialisation failed
    Ok = 3,       // enumerated (possibly zero devices)
};
const char* api_state_name(ApiState state);
ApiState api_state_from_name(const std::string& name);

struct ApiStatus {
    std::string api;
    std::string library;    // the library file opened (or tried)
    ApiState state = ApiState::Skipped;
    std::string reason;     // why Skipped / Absent / Failed; the runtime version when Ok
    int devices = 0;
    double seconds = 0.0;   // what the enumeration cost
};

// A PCI display or accelerator device the kernel knows, read from /sys (no driver call).
struct SysfsDevice {
    std::string pci_address;   // "0000:01:00.0"
    std::uint32_t vendor_id = 0;
    std::uint32_t device_id = 0;
    std::uint32_t class_code = 0;  // 0x03xxxx display, 0x12xxxx processing accelerator, 0x0b40xx co-processor
    std::string driver;            // the bound kernel driver ("i915", "xe", "nvidia", "amdgpu", "intel_vpu", ...)
    std::string driver_version;    // /sys/module/<driver>/version where the module has one
    std::string accel_node;        // "accel0" for a compute accelerator node, else ""
};

// ONE physical device, however many APIs reach it. The scheduler budgets a physical device
// once (its memory is not counted per API) and offers a kernel on it through any API in
// `views` that has a calibrated form of that kernel.
struct PhysicalDevice {
    std::string key;           // "pci:<address>", "host", or "<api-record id>" when nothing else is known
    DeviceKind kind = DeviceKind::Other;
    std::string name;
    std::uint32_t vendor_id = 0;
    std::int64_t memory_bytes = 0;  // the largest any view reports
    std::vector<std::string> views; // AcceleratorRecord ids
};

// THE CALIBRATION of the host CPU: rates on the engine's kernel SHAPES, measured on synthetic
// data with this process's threads. They are coefficients for the cost model, not benchmarks
// to compare across machines.
struct CpuCalibration {
    bool measured = false;
    double copy_gbps_one = 0.0;    // memory copy, one thread (GB/s, read + write counted once)
    double copy_gbps_all = 0.0;    // memory copy, every usable thread
    double sort_mkeys_one = 0.0;   // int64 key sort (the sweeps' sort), million keys / s, one thread
    double pair_test_mpairs_one = 0.0;  // int64 edge-pair orientation tests, million pairs / s, one thread
    double union_find_mops_one = 0.0;   // union-find unions (the nets' joins), million / s, one thread
    double seconds = 0.0;          // what the calibration cost
};

// THE CALIBRATION of one device view (OpenCL today: the engine's device kernels are OpenCL C).
struct DeviceCalibration {
    std::string view;              // AcceleratorRecord id
    bool measured = false;
    std::string reason;            // why not measured / what failed
    double setup_seconds = 0.0;    // context + queue + a trivial program build
    double launch_us = 0.0;        // one small kernel launch, enqueue to completion
    double h2d_gbps = 0.0;         // host -> device, 64 MiB (or less on a small device)
    double d2h_gbps = 0.0;         // device -> host
    double int64_gops = 0.0;       // int64 multiply-add throughput (the exact pair decisions)
    bool exact = false;            // the int64 test kernel's answer matched the host's bit for bit
    double seconds = 0.0;
};

// The whole profile.
struct MachineProfile {
    int schema = 2;                // bumped when the record changes shape (old caches are then remeasured)
    std::string fingerprint;       // 16 hex digits
    std::string hostname;
    std::string kernel_release;
    std::string engine_version;
    CpuProfile cpu;
    MemoryProfile memory;
    std::vector<SysfsDevice> sysfs_devices;
    bool accelerators_probed = false;        // false: the APIs were not asked (accelerators off)
    std::vector<ApiStatus> apis;
    std::vector<AcceleratorRecord> accelerators;
    std::vector<PhysicalDevice> devices;     // grouped from `accelerators` (+ "host")
    CpuCalibration cpu_calibration;
    std::vector<DeviceCalibration> device_calibrations;
    // how this profile was obtained in this call
    std::string source;            // "measured", "cached", "probed" (enumerated, not calibrated)
    double probe_seconds = 0.0;    // this call's cost, all of it
    std::string cache_path;        // the cache file read or written ("" when none)
    std::string cache_note;        // why the cache was not used / not written ("" when it was)
};

// What a probe call does.
struct ProbeOptions {
    // Enumerate accelerators at all. False: no device loader is opened (the run's "--gpu off").
    bool accelerators = true;
    // Run the calibration (CPU shapes; transfers and launches on each OpenCL GPU / NPU view).
    bool calibrate = true;
    // Calibrate CPU-kind OpenCL devices (POCL) too; the tests use it on machines without a GPU.
    bool calibrate_cpu_devices = false;
    // The cache: "cached" reads a matching profile and writes a measured one; "measure"
    // ignores what is there and writes; "skip" neither reads nor writes (and does not
    // calibrate -- the cost model then uses its built-in coefficients).
    std::string cache_mode = "cached";
    std::string cache_dir;         // "" = $DAVINCI_MACHINE_CACHE, else $XDG_CACHE_HOME/davinci/machine,
                                   // else $HOME/.cache/davinci/machine; DAVINCI_MACHINE_CACHE="" disables
    std::string engine_version;    // part of the fingerprint
    // APIs not to touch at all ("opencl", "level_zero", "cuda", "vulkan", "openvino").
    std::vector<std::string> disabled_apis;
    // Library overrides, "<api>=<path>" (tests point an API at a fake loader, or at a missing
    // file to see it absent). An empty path disables that API.
    std::vector<std::string> library_overrides;
    // Where /proc and /sys are read from ("" = the real ones). Tests point it at a fabricated
    // tree. The live CPU affinity is still the process's own unless `affinity_override` > 0.
    std::string fs_root;
    int affinity_override = 0;
    // Calibration sizes (the tests shrink them).
    std::int64_t calibration_bytes = 128ll << 20;
};

// Builds the profile: the live part always, the stable part from the cache when the
// fingerprint matches (cache_mode "cached"), else by enumerating (and calibrating). Never
// throws for a missing API, an unreadable file or an unwritable cache -- those are recorded
// in the profile (apis[].reason, cache_note). Thread-safe; it takes no global lock of the
// engine's, but enumerating an API initialises that API's runtime in this process.
MachineProfile probe_machine(const ProbeOptions& options);

// Reads only the live part (CPU affinity / quota, memory, cgroup) into `profile`, leaving
// the rest as it is. Microseconds; the scheduler may call it while a run goes on.
void refresh_live(MachineProfile& profile, const ProbeOptions& options);

// The profile as JSON (the cache file's text, and what the Python binding returns).
std::string to_json(const MachineProfile& profile);
// The profile from JSON written by to_json. False (with `error`) on text it cannot read or a
// schema it does not know; the profile is then left default.
bool from_json(const std::string& text, MachineProfile& profile, std::string& error);

// The run log's line: "[MACHINE] cpu=<model> threads=<n>/<online> cores=<c> simd=<level>
// mem=<usable>/<total> GiB cgroup=<limit|none> devices=[<kind>:<name>:<GiB>:<apis>, ...]
// (<source> in <s> s)".
std::string log_line(const MachineProfile& profile);

// ------------------------------------------------------------------ pieces, for the tests
//
// Every piece reads below `fs_root` ("" = the real /proc and /sys).

// The live CPU record (affinity, quota, topology, SIMD, caches, NUMA).
CpuProfile read_cpu(const std::string& fs_root, int affinity_override);
// The live memory record.
MemoryProfile read_memory(const std::string& fs_root);
// The PCI display / accelerator devices and compute accelerator nodes.
std::vector<SysfsDevice> read_sysfs_devices(const std::string& fs_root);
// The fingerprint of the stable part (16 hex digits) from the cheap sources, plus the
// options that change what enumeration finds (disabled APIs, library overrides, the
// environment variables the APIs' loaders read).
std::string hardware_fingerprint(const CpuProfile& cpu, const MemoryProfile& memory,
                                 const std::vector<SysfsDevice>& devices, const ProbeOptions& options);
// Groups API views into physical devices (see PhysicalDevice); sets each record's `physical`.
std::vector<PhysicalDevice> group_devices(std::vector<AcceleratorRecord>& records,
                                          const std::vector<SysfsDevice>& sysfs);

// A quick sequential-read measurement of one file (the layout's filesystem): reads up to
// `bytes` from the file's middle and reports the rate, unless at least 90 % of that range is
// already in the page cache (the read would measure memory, not the disk) -- then `cached`
// is true and the rate is 0. `resident_fraction` is the share of the WHOLE file in the page
// cache (mincore). False with `error` when the file cannot be opened or mapped.
struct FileReadRate {
    std::int64_t file_bytes = 0;
    double resident_fraction = 0.0;
    bool cached = false;
    std::int64_t bytes_read = 0;
    double mb_per_s = 0.0;
    double seconds = 0.0;
};
bool measure_file_read(const std::string& path, std::int64_t bytes, FileReadRate& rate, std::string& error);

}  // namespace davinci::machine
