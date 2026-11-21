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

// THE DEVICE LANE'S HOST SIDE (checks/lane/lane.hpp): the OpenCL library loaded at run
// time, devices chosen per operation, programs built once (or loaded from the binary cache), and
// one check's buffers, launches and answer.
//
// The OpenCL entry points are reached through function pointers taken with dlsym from the
// installable-client loader; their types and the constants are declared in
// lane/opencl_api.hpp, so no OpenCL header or library is needed to build.

#include "checks/lane/lane.hpp"

#include "checks/lane/opencl_api.hpp"
#include "checks/lane/choice.hpp"
#include "checks/lane/cache.hpp"
#include <sstream>
#include <atomic>
#include <pthread.h>
#include <new>
#include <omp.h>
#include <memory>
#include <map>
#include <set>
#include <array>

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace davinci::checks::lane {

extern const char kSharedKernelSource[];
extern const char kLaneKernelSource[];
extern const char kNetKernelSource[];

namespace {

using cl::Int;

// The launch parameters, field for field the kernels' `LaneParams` (every field 8 bytes).
struct LaneParams {
    std::int64_t n_edges, n_polys, capacity, n_records;
    std::int64_t gx0, gy0, cs, nx, ny;
    std::int64_t distance;
    std::int64_t first_faces, second_faces, metric, zero_distance, angle_test;
    std::int64_t min_projection, max_projection, whole_edges, different_polygons, with_shielding;
    std::int64_t rule_reach;
    double cosine_limit;
};
static_assert(sizeof(LaneParams) == 22 * 8, "the launch parameters are 8-byte fields only");

// The chosen device's facts the lane plans with.
struct DeviceFacts {
    std::string description;
    bool is_cpu = false;
    std::uint64_t global_bytes = 0;
    std::uint64_t max_alloc_bytes = 0;
    bool counter64 = false;
};

// One kernel and the work-group size it is launched with.
struct LaunchShape {
    cl::Kernel kernel = nullptr;
    std::size_t local = 0;  // 0: the implementation chooses
    std::size_t limit = 1;  // the kernel's largest work-group on the device
};

// A device buffer kept between calls and only ever grown.
struct DeviceArray {
    cl::Mem mem = nullptr;
    std::size_t bytes = 0;
};

// A pinned host buffer (allocated by the OpenCL implementation, mapped once and kept
// mapped): the source and destination of every transfer, so the device copies from and to
// it at full bus speed. Kept between calls and only ever grown.
struct PinnedArray {
    cl::Mem mem = nullptr;
    void* host = nullptr;
    std::size_t bytes = 0;
};

// One loader and API table for the process, independent of devices and operations.
struct Runtime {
    void* library = nullptr;
    cl::Api api;
};

// The loader outlives every slot; no per-operation copy of the API table. O(1).
Runtime& runtime() {
    static Runtime r;
    return r;
}

// One physical device's context and in-order queue, shared by both operations.
struct DeviceSlot {
    cl::PlatformId platform = nullptr;
    cl::DeviceId device = nullptr;
    cl::Context context = nullptr;
    cl::CommandQueue queue = nullptr;
    DeviceFacts facts;
    double context_seconds = 0;

    // Release driver allocations after the last operation/trial releases this slot. O(driver).
    ~DeviceSlot() {
        if (queue != nullptr) runtime().api.ReleaseCommandQueue(queue);
        if (context != nullptr) runtime().api.ReleaseContext(context);
    }
};

// Each operation owns its kernels, scratch arrays, pinned halves, lock and counters.
struct LaneState {
    std::mutex lock;
    bool ok = false;
    Op op = Op::Space;
    std::string reason = "the lane is not configured";
    std::string cache_reason;
    cl::Api& api = runtime().api;
    std::shared_ptr<DeviceSlot> slot;
    cl::Program program = nullptr;
    LaunchShape owners, pairs, shields, compact, hand_back, grid_count, scan_blocks, scan_sums, scan_add, grid_fill;
    LaunchShape net_count, net_fill, net_candidates, net_decide;
    Counters counts;
    // the device's copies of one check's inputs, its edge grid and its results
    DeviceArray edges, owner, offsets, boxes, cell_counts, cell_items, cell_fill, block_sums, flags, records,
        record_count, keep, rows, row_count, ordered;
    // the nets' stack (vertices, ring starts, counts, boxes) and one join's candidates and pairs
    DeviceArray net_vertices, net_first, net_counts, net_boxes, net_candidates_out, net_pairs_out, net_back,
        net_counters, net_wide, net_band_slot, net_band_meta, net_band_height, net_band_starts, net_band_edges;
    // the transfers' host side
    PinnedArray upload, download;
};

// Trial calls run through the real engine entry points on this configuring thread only.
thread_local LaneState* trial_lane = nullptr;
thread_local bool calibrating = false;
std::mutex configuration_lock;
std::string report;
bool configured = false, configured_with_cpu = false;
std::array<std::set<std::string>, 2> rejected_identities;
std::array<OperationChoice, 2> run_choices;
std::map<std::string, RunPayback> run_payback;
std::array<std::map<RunKey, MarkerHistory>, 2> run_markers;
struct RunFeedback { bool stopped = false; std::string last_call; };
std::array<RunFeedback, 2> run_feedback;
bool deferred_run = false;

std::array<std::atomic<LaneState*>, 2> persistent_lanes{};
// Faults persist even when a failed calibration trial is discarded.
std::array<std::atomic<std::int64_t>, 2> rejected_answers{};
// Mark before dlopen too: a fork during driver constructors is equally unsafe.
std::atomic<bool> driver_load_started{false};
bool inherited_driver = false;
// Published names are immutable and live for the process lifetime, so a fork scan never
// takes a lane lock or observes a half-built string while another thread enumerates.
struct DriverObject { std::string name; DriverObject* next; };
std::atomic<DriverObject*> driver_objects{nullptr};
thread_local bool mapped_driver_at_fork = false;

// Record mapped ICD implementations after enumeration, without entering their code.
// A library qualifies when it owns an exported OpenCL enumeration entry; O(loaded objects).
// Called under configuration_lock; immutable publication permits concurrent fork scans.
void record_driver_objects() {
    std::vector<std::string> objects;
    ::dl_iterate_phdr(+[](dl_phdr_info* image, std::size_t, void* opaque) {
        if (image->dlpi_name && *image->dlpi_name)
            static_cast<std::vector<std::string>*>(opaque)->emplace_back(image->dlpi_name);
        return 0;
    }, &objects);
    // Resolve symbols outside the mapping walk: dlopen and iteration take different
    // loader locks, so nesting them can deadlock another thread loading a library.
    for (const auto& name : objects) {
        bool recorded = false;
        for (auto* known = driver_objects.load(std::memory_order_acquire); known; known = known->next)
            recorded |= known->name == name;
        if (recorded) continue;
        void* handle = ::dlopen(name.c_str(), RTLD_LAZY | RTLD_NOLOAD | RTLD_LOCAL);
        if (!handle) continue;
        bool owns_entry = false;
        for (const auto* symbol : {"clIcdGetPlatformIDsKHR", "clGetPlatformIDs"}) {
            Dl_info owner{};
            void* address = ::dlsym(handle, symbol);
            if (address && ::dladdr(address, &owner) && owner.dli_fname && name == owner.dli_fname)
                owns_entry = true;
        }
        ::dlclose(handle);
        if (owns_entry) {
            auto* entry = new DriverObject{name, driver_objects.load(std::memory_order_relaxed)};
            driver_objects.store(entry, std::memory_order_release);
        }
    }
}

// Inspect the parent's mappings before fork, while loader locks still have their owners.
// Match libOpenCL.so* basenames and exact ICD object names recorded during enumeration,
// whoever loaded them. No allocation or driver entry; O(mapped objects times known ICDs).
void inspect_driver_before_fork() {
    mapped_driver_at_fork = ::dl_iterate_phdr(+[](dl_phdr_info* image, std::size_t, void*) {
        const char* path = image->dlpi_name;
        if (!path) return 0;
        const char* slash = std::strrchr(path, '/');
        const char* name = slash ? slash + 1 : path;
        if (std::strncmp(name, "libOpenCL.so", 12) == 0) return 1;
        for (auto* known = driver_objects.load(std::memory_order_acquire); known; known = known->next)
            if (std::strcmp(path, known->name.c_str()) == 0) return 1;
        return 0;
    }, nullptr) != 0;
}
constexpr const char* kForkReason = "the OpenCL driver was loaded before this process was forked; a forked child does not reopen it";

// The child owns none of the parent's driver allocations. Abandon handles and containers
// without invoking destructors or the inherited runtime. No allocation/driver call; O(1).
void reset_after_fork() {
    inherited_driver = inherited_driver || mapped_driver_at_fork || driver_load_started.load(std::memory_order_relaxed);
    for (auto& lane : persistent_lanes) lane.store(nullptr, std::memory_order_relaxed);
    for (auto& count : rejected_answers) count.store(0, std::memory_order_relaxed);
    reset_cpu_cache_after_fork();
    trial_lane = nullptr;
    calibrating = false;
    configured = configured_with_cpu = false;
    deferred_run = false;
    new (&run_choices) std::array<OperationChoice, 2>;
    new (&run_payback) std::map<std::string, RunPayback>;
    new (&run_markers) std::array<std::map<RunKey, MarkerHistory>, 2>;
    new (&run_feedback) std::array<RunFeedback, 2>;
    new (&configuration_lock) std::mutex;
    new (&report) std::string;
    new (&rejected_identities) std::array<std::set<std::string>, 2>;
}
const int fork_registration = ::pthread_atfork(inspect_driver_before_fork, nullptr, reset_after_fork);

// Lazily replace abandoned state after fork; concurrent first callers publish one owner.
// Trial lookup remains local to the calibration thread. O(1), at most one allocation per caller.
LaneState& state(Op op = Op::Space) {
    if (trial_lane != nullptr && trial_lane->op == op) return *trial_lane;
    auto& entry = persistent_lanes[static_cast<int>(op)];
    LaneState* lane = entry.load(std::memory_order_acquire);
    if (!lane) {
        auto fresh = std::make_unique<LaneState>();
        fresh->op = op;
        if (inherited_driver) fresh->reason = kForkReason;
        if (entry.compare_exchange_strong(lane, fresh.get(), std::memory_order_release, std::memory_order_acquire))
            lane = fresh.release();
    }
    return *lane;
}

// Binds `slot` to the symbol `name` of `library`; false when it is missing.
template <class F>
bool bind(void* library, const char* name, F& slot) {
    void* symbol = dlsym(library, name);
    if (symbol == nullptr) {
        return false;
    }
    slot = reinterpret_cast<F>(symbol);
    return true;
}

// Loads the OpenCL library and binds every entry point; false with `why` otherwise.
bool load_library(std::string& why) {
    Runtime& s = runtime();
    if (s.library == nullptr) {
        driver_load_started.store(true, std::memory_order_relaxed);
        s.library = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (s.library == nullptr) {
            s.library = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (s.library == nullptr) {
        driver_load_started.store(false, std::memory_order_relaxed);
        why = "no OpenCL library (libOpenCL.so.1)";
        return false;
    }
    void* l = s.library;
    cl::Api& a = s.api;
    const bool bound =
        bind(l, "clGetPlatformIDs", a.GetPlatformIDs) && bind(l, "clGetPlatformInfo", a.GetPlatformInfo) &&
        bind(l, "clGetDeviceIDs", a.GetDeviceIDs) && bind(l, "clGetDeviceInfo", a.GetDeviceInfo) &&
        bind(l, "clCreateContext", a.CreateContext) && bind(l, "clCreateCommandQueue", a.CreateCommandQueue) &&
        bind(l, "clCreateProgramWithSource", a.CreateProgramWithSource) &&
        bind(l, "clCreateProgramWithBinary", a.CreateProgramWithBinary) &&
        bind(l, "clBuildProgram", a.BuildProgram) && bind(l, "clGetProgramBuildInfo", a.GetProgramBuildInfo) &&
        bind(l, "clGetProgramInfo", a.GetProgramInfo) && bind(l, "clCreateKernel", a.CreateKernel) &&
        bind(l, "clSetKernelArg", a.SetKernelArg) && bind(l, "clGetKernelWorkGroupInfo", a.GetKernelWorkGroupInfo) &&
        bind(l, "clCreateBuffer", a.CreateBuffer) && bind(l, "clReleaseMemObject", a.ReleaseMemObject) &&
        bind(l, "clEnqueueWriteBuffer", a.EnqueueWriteBuffer) && bind(l, "clEnqueueReadBuffer", a.EnqueueReadBuffer) &&
        bind(l, "clEnqueueFillBuffer", a.EnqueueFillBuffer) &&
        bind(l, "clEnqueueNDRangeKernel", a.EnqueueNDRangeKernel) &&
        bind(l, "clEnqueueMapBuffer", a.EnqueueMapBuffer) &&
        bind(l, "clEnqueueUnmapMemObject", a.EnqueueUnmapMemObject) && bind(l, "clWaitForEvents", a.WaitForEvents) &&
        bind(l, "clReleaseEvent", a.ReleaseEvent) && bind(l, "clFlush", a.Flush) &&
        bind(l, "clFinish", a.Finish) && bind(l, "clReleaseKernel", a.ReleaseKernel) &&
        bind(l, "clReleaseProgram", a.ReleaseProgram) && bind(l, "clReleaseCommandQueue", a.ReleaseCommandQueue) &&
        bind(l, "clReleaseContext", a.ReleaseContext);
    if (!bound) {
        why = "the OpenCL library lacks an entry point the lane needs";
        return false;
    }
    return true;
}

// A string-valued platform or device query ("" on failure).
std::string platform_text(const LaneState& s, cl::PlatformId p, cl::Uint what) {
    std::size_t size = 0;
    if (s.api.GetPlatformInfo(p, what, 0, nullptr, &size) != cl::kSuccess || size == 0) {
        return std::string();
    }
    std::string text(size, '\0');
    s.api.GetPlatformInfo(p, what, size, text.data(), nullptr);
    return std::string(text.c_str());
}

// String-valued device query, empty on failure. O(returned text).
std::string device_text(const LaneState& s, cl::DeviceId d, cl::Uint what) {
    std::size_t size = 0;
    if (s.api.GetDeviceInfo(d, what, 0, nullptr, &size) != cl::kSuccess || size == 0) {
        return std::string();
    }
    std::string text(size, '\0');
    s.api.GetDeviceInfo(d, what, size, text.data(), nullptr);
    return std::string(text.c_str());
}

// Scalar device query; zero initialized on failure. O(1).
template <class T>
T device_value(const LaneState& s, cl::DeviceId d, cl::Uint what) {
    T value{};
    s.api.GetDeviceInfo(d, what, sizeof(T), &value, nullptr);
    return value;
}

// Whether the space-separated extension list names `extension`.
bool has_extension(const std::string& list, const char* extension) {
    const std::string padded = " " + list + " ";
    return padded.find(std::string(" ") + extension + " ") != std::string::npos;
}

// One candidate device.
struct Candidate {
    cl::PlatformId platform;
    cl::DeviceId device;
    cl::Bitfield type;
    int platform_index, device_index;
};

// Every device of every platform.
std::vector<Candidate> every_device(const LaneState& s) {
    std::vector<Candidate> all;
    cl::Uint n_platforms = 0;
    const auto status = s.api.GetPlatformIDs(0, nullptr, &n_platforms);
    record_driver_objects();
    if (status != cl::kSuccess || n_platforms == 0) {
        return all;
    }
    std::vector<cl::PlatformId> platforms(n_platforms);
    s.api.GetPlatformIDs(n_platforms, platforms.data(), nullptr);
    for (cl::Uint p = 0; p < n_platforms; ++p) {
        cl::Uint n_devices = 0;
        if (s.api.GetDeviceIDs(platforms[p], cl::kDeviceTypeAll, 0, nullptr, &n_devices) != cl::kSuccess) {
            continue;
        }
        std::vector<cl::DeviceId> devices(n_devices);
        s.api.GetDeviceIDs(platforms[p], cl::kDeviceTypeAll, n_devices, devices.data(), nullptr);
        for (cl::Uint d = 0; d < n_devices; ++d) {
            all.push_back({platforms[p], devices[d], device_value<cl::Bitfield>(s, devices[d], cl::kDeviceType),
                           static_cast<int>(p), static_cast<int>(d)});
        }
    }
    return all;
}

// The operation's minimal source: shared integer helpers plus only its kernels. O(source).
std::string program_source(Op op) {
    if (const char* path = std::getenv("DAVINCI_LANE_KERNEL_FILE"); path && *path) {
        std::ifstream input(path, std::ios::binary);
        std::string source((std::istreambuf_iterator<char>(input)), {});
        if (source.empty()) throw std::runtime_error("DAVINCI_LANE_KERNEL_FILE is empty or unreadable");
        return source;
    }
    return std::string(kSharedKernelSource) + (op == Op::Space ? kLaneKernelSource : kNetKernelSource);
}

// FNV-1a over a string, continuing from `hash`.
std::uint64_t fnv1a(const std::string& text, std::uint64_t hash = 1469598103934665603ULL) {
    for (const unsigned char c : text) {
        hash = (hash ^ c) * 1099511628211ULL;
    }
    return hash;
}

// FNV-1a over `size` bytes, continuing from `hash`. O(size).
std::uint64_t fnv1a_bytes(const unsigned char* bytes, std::size_t size,
                          std::uint64_t hash = 1469598103934665603ULL) {
    for (std::size_t k = 0; k < size; ++k) {
        hash = (hash ^ bytes[k]) * 1099511628211ULL;
    }
    return hash;
}

// Where built programs are kept: DAVINCI_OPENCL_CACHE ("" turns the cache off), else
// $XDG_CACHE_HOME/davinci/opencl, else ~/.cache/davinci/opencl. The default is the user's own
// cache folder, as for other compiled-code caches: the files are code the driver loads, so they
// belong in a folder only this user can write (a shared temporary folder is not one).
std::string cache_directory() {
    if (const char* named = std::getenv("DAVINCI_OPENCL_CACHE")) {
        return named;
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "/davinci/opencl";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::string(home) + "/.cache/davinci/opencl";
    }
    return std::string();
}

// Builds `program` for the device; the build log on failure.
bool build(LaneState& s, cl::Program program, const std::string& options, std::string& log) {
    if (s.api.BuildProgram(program, 1, &s.slot->device, options.c_str(), nullptr, nullptr) == cl::kSuccess) {
        return true;
    }
    std::size_t size = 0;
    s.api.GetProgramBuildInfo(program, s.slot->device, cl::kProgramBuildLog, 0, nullptr, &size);
    log.assign(size, '\0');
    if (size > 0) {
        s.api.GetProgramBuildInfo(program, s.slot->device, cl::kProgramBuildLog, size, log.data(), nullptr);
    }
    return false;
}

// THE CACHED PROGRAM FILE: this header, then the driver's binary (the payload). The header is
// checked before any byte reaches the driver: a file cut short (a full disk while it was
// written) or damaged would otherwise go to clCreateProgramWithBinary, and a driver may crash
// on it rather than refuse it. Native byte order: the cache belongs to one machine.
struct CacheHeader {
    char magic[8];                // kCacheMagic
    std::uint64_t payload_bytes;  // the binary's length
    std::uint64_t payload_hash;   // FNV-1a of the binary
};
constexpr char kCacheMagic[8] = {'D', 'V', 'L', 'A', 'N', 'E', '0', '1'};

// The binary a cache file holds, or empty when the file is missing, short, too long or its
// checksum differs. O(file size).
std::vector<unsigned char> read_cached_binary(const CacheDirectory& directory, const std::string& path, std::string& reason) {
    const auto bytes = read_private_cache(directory, path, 256u << 20, reason);
    std::vector<unsigned char> file(bytes.begin(), bytes.end());
    CacheHeader header{};
    if (file.size() <= sizeof(header)) {
        return {};
    }
    std::memcpy(&header, file.data(), sizeof(header));
    const std::size_t payload = file.size() - sizeof(header);
    if (std::memcmp(header.magic, kCacheMagic, sizeof(kCacheMagic)) != 0 || header.payload_bytes != payload ||
        header.payload_hash != fnv1a_bytes(file.data() + sizeof(header), payload)) {
        return {};
    }
    file.erase(file.begin(), file.begin() + static_cast<std::ptrdiff_t>(sizeof(header)));
    return file;
}

// Writes `binary` with its header to `path`: whole into a file of this process, flushed to
// the disk, then renamed into place, so a reader sees the old file or the complete new one.
// On any failure (a full disk, an unwritable folder) the partial file is removed and nothing
// is cached. True when the file is in place.
bool write_cached_binary(const CacheDirectory& directory, const std::string& path, const std::vector<unsigned char>& binary) {
    CacheHeader header{};
    std::memcpy(header.magic, kCacheMagic, sizeof(kCacheMagic));
    header.payload_bytes = binary.size();
    header.payload_hash = fnv1a_bytes(binary.data(), binary.size());
    std::string data(reinterpret_cast<const char*>(&header), sizeof(header));
    data.append(reinterpret_cast<const char*>(binary.data()), binary.size());
    return write_private_cache(directory, path, data);
}

// The program for the device: the cached binary when one matches the source, the device,
// its driver and the build options (and its file is whole); else built from source (and its
// binary cached).
bool build_program(LaneState& s, const std::string& source_text, const std::string& options, std::string& why) {
    const std::uint64_t key =
        fnv1a(device_text(s, s.slot->device, cl::kDriverVersion) + "|" + platform_text(s, s.slot->platform, cl::kPlatformVersion),
              fnv1a(s.slot->facts.description + "|" + options, fnv1a(source_text)));
    char name[40];
    std::snprintf(name, sizeof(name), "lane-%016llx.bin", static_cast<unsigned long long>(key));
    const auto directory = prepare_cache(cache_directory(), s.cache_reason);
    std::string cached;
    if (directory && cache_trusted(directory, name, s.cache_reason))
        cached = name;
    if (!cached.empty()) {
        const std::vector<unsigned char> binary = read_cached_binary(directory, cached, s.cache_reason);
        if (!binary.empty()) {
            const std::size_t size = binary.size();
            const unsigned char* bytes = binary.data();
            Int status = 0, rc = 0;
            cl::Program program =
                s.api.CreateProgramWithBinary(s.slot->context, 1, &s.slot->device, &size, &bytes, &status, &rc);
            std::string ignored;
            if (rc == cl::kSuccess && status == cl::kSuccess && build(s, program, options, ignored)) {
                s.program = program;
                return true;
            }
            if (program != nullptr) {
                s.api.ReleaseProgram(program);
            }
        }
    }
    const char* source = source_text.c_str();
    Int rc = 0;
    cl::Program program = s.api.CreateProgramWithSource(s.slot->context, 1, &source, nullptr, &rc);
    if (rc != cl::kSuccess) {
        why = "the OpenCL implementation refused the kernel source";
        return false;
    }
    std::string log;
    if (!build(s, program, options, log)) {
        s.api.ReleaseProgram(program);
        why = "the kernels did not build: " + log.substr(0, 800);
        return false;
    }
    s.program = program;
    // the binary for the next process (a failed write only means the next process builds too)
    std::size_t size = 0;
    if (!cached.empty() && s.api.GetProgramInfo(program, cl::kProgramBinarySizes, sizeof(size), &size, nullptr) ==
                               cl::kSuccess && size > 0 && s.cache_reason.empty()) {
        std::vector<unsigned char> binary(size);
        unsigned char* bytes = binary.data();
        if (s.api.GetProgramInfo(program, cl::kProgramBinaries, sizeof(bytes), &bytes, nullptr) == cl::kSuccess) {
            write_cached_binary(directory, cached, binary);
        }
    }
    return true;
}

// The work-group size of a kernel: a multiple of the device's preferred size near `wanted`,
// within the kernel's limit (stored in `shape`); 0 lets the implementation choose (a CPU
// device, whose implementation sizes groups to its cores).
void shape_work_groups(const LaneState& s, LaunchShape& shape, std::size_t wanted) {
    std::size_t limit = 0, multiple = 0;
    s.api.GetKernelWorkGroupInfo(shape.kernel, s.slot->device, cl::kKernelWorkGroupSize, sizeof(limit), &limit, nullptr);
    s.api.GetKernelWorkGroupInfo(shape.kernel, s.slot->device, cl::kKernelPreferredWorkGroupSizeMultiple,
                                 sizeof(multiple), &multiple, nullptr);
    shape.limit = std::max<std::size_t>(limit, 1);
    if (s.slot->facts.is_cpu || limit == 0) {
        shape.local = 0;
        return;
    }
    multiple = std::max<std::size_t>(multiple, 1);
    std::size_t size = std::max<std::size_t>(multiple, (wanted / multiple) * multiple);
    while (size > limit && size > multiple) {
        size -= multiple;
    }
    shape.local = std::min(size, limit);
}

// Build one operation's program and kernels on an already opened shared slot. O(driver build).
bool set_up_device(LaneState& s, const std::string& source, const std::string& options, std::string& why) {
    Int rc = 0;
    if (!build_program(s, source, options, why)) {
        return false;
    }
    const std::pair<LaunchShape*, std::pair<const char*, std::size_t>> kernels[] = {
        {&s.owners, {"lane_owners", 256}},          {&s.pairs, {"lane_pairs", 128}},
        {&s.shields, {"lane_shields", 128}},        {&s.compact, {"lane_compact", 256}},
        {&s.hand_back, {"lane_hand_back_every", 256}}, {&s.grid_count, {"lane_grid_count", 256}},
        {&s.scan_blocks, {"lane_scan_blocks", 256}},  {&s.scan_sums, {"lane_scan_sums", 256}},
        {&s.scan_add, {"lane_scan_add", 256}},        {&s.grid_fill, {"lane_grid_fill", 256}},
        {&s.net_count, {"net_grid_count", 256}},      {&s.net_fill, {"net_grid_fill", 256}},
        {&s.net_candidates, {"net_candidates", 128}}, {&s.net_decide, {"net_decide", 128}}};
    for (const auto& [shape, named] : kernels) {
        const bool scan = shape == &s.scan_blocks || shape == &s.scan_sums || shape == &s.scan_add;
        const bool nets = std::strncmp(named.first, "net_", 4) == 0;
        if (!scan && nets != (s.op == Op::Nets)) continue;
        shape->kernel = s.api.CreateKernel(s.program, named.first, &rc);
        if (rc != cl::kSuccess) {
            why = std::string("the kernel ") + named.first + " is missing from the program";
            return false;
        }
        shape_work_groups(s, *shape, named.second);
    }
    return true;
}

// Release operation kernels and program, then its reference to the shared device slot.
// Buffers must already be released; another operation may still own the context. O(kernels).
void release_device(LaneState& s) {
    LaunchShape* shapes[] = {&s.owners,      &s.pairs,     &s.shields,     &s.compact,       &s.hand_back,
                             &s.grid_count,  &s.scan_blocks, &s.scan_sums, &s.scan_add,      &s.grid_fill,
                             &s.net_count,   &s.net_fill,  &s.net_candidates, &s.net_decide};
    for (LaunchShape* shape : shapes) {
        if (shape->kernel != nullptr) {
            s.api.ReleaseKernel(shape->kernel);
        }
        *shape = LaunchShape();
    }
    if (s.program != nullptr) {
        s.api.ReleaseProgram(s.program);
        s.program = nullptr;
    }
    s.slot.reset();
}

// ------------------------------------------------------------------ one check

// Room for `bytes` in `array` (device memory, read-write): the buffer kept from earlier
// calls when it is large enough, else a new one an eighth larger than asked (so a run of
// growing checks reallocates rarely). False when the device refuses the allocation.
bool ensure_device(LaneState& s, DeviceArray& array, std::size_t bytes) {
    bytes = std::max<std::size_t>(bytes, 64);
    if (array.mem != nullptr && array.bytes >= bytes) {
        return true;
    }
    if (array.mem != nullptr) {
        s.api.ReleaseMemObject(array.mem);
        array = DeviceArray();
    }
    const std::size_t grown = std::min<std::size_t>(bytes + bytes / 8, std::max<std::size_t>(bytes, s.slot->facts.max_alloc_bytes));
    Int rc = 0;
    array.mem = s.api.CreateBuffer(s.slot->context, cl::kMemReadWrite, grown, nullptr, &rc);
    if (rc != cl::kSuccess) {
        array = DeviceArray();
        return false;
    }
    array.bytes = grown;
    return true;
}

// The device buffers a process keeps between calls, at most: a larger set (a large check's)
// is released once its answer is taken, so the processes of a run that share one device do
// not each sit on their largest check's memory between checks.
constexpr std::size_t kKeptDeviceBytes = static_cast<std::size_t>(256) << 20;

// Releases every device buffer of the lane when together they hold more than
// kKeptDeviceBytes. Called with the lane held, after a call's rows are taken.
void trim_device_buffers(LaneState& s, bool all = false) {
    DeviceArray* arrays[] = {&s.edges,      &s.owner,      &s.offsets, &s.boxes,        &s.cell_counts,
                             &s.cell_items, &s.cell_fill,  &s.block_sums, &s.flags,     &s.records,
                             &s.record_count, &s.keep,     &s.rows,    &s.row_count,    &s.ordered,
                             &s.net_vertices, &s.net_first, &s.net_counts, &s.net_boxes, &s.net_candidates_out,
                             &s.net_pairs_out, &s.net_back, &s.net_counters, &s.net_wide, &s.net_band_slot,
                             &s.net_band_meta, &s.net_band_height, &s.net_band_starts, &s.net_band_edges};
    std::size_t held = 0;
    for (const DeviceArray* a : arrays) {
        held += a->bytes;
    }
    if (!all && held <= kKeptDeviceBytes) {
        return;
    }
    for (DeviceArray* a : arrays) {
        if (a->mem != nullptr) {
            s.api.ReleaseMemObject(a->mem);
        }
        *a = DeviceArray();
    }
}

// Room for `bytes` in `array` (pinned host memory, mapped): kept when large enough, else
// unmapped, released and made anew an eighth larger. False when it cannot be made.
bool ensure_pinned(LaneState& s, PinnedArray& array, std::size_t bytes) {
    bytes = std::max<std::size_t>(bytes, 64);
    if (array.mem != nullptr && array.bytes >= bytes) {
        return true;
    }
    if (array.mem != nullptr) {
        s.api.EnqueueUnmapMemObject(s.slot->queue, array.mem, array.host, 0, nullptr, nullptr);
        s.api.Finish(s.slot->queue);
        s.api.ReleaseMemObject(array.mem);
        array = PinnedArray();
    }
    const std::size_t grown = bytes + bytes / 8;
    Int rc = 0;
    array.mem = s.api.CreateBuffer(s.slot->context, cl::kMemReadWrite | cl::kMemAllocHostPtr, grown, nullptr, &rc);
    if (rc != cl::kSuccess) {
        array = PinnedArray();
        return false;
    }
    array.host = s.api.EnqueueMapBuffer(s.slot->queue, array.mem, 1, cl::kMapRead | cl::kMapWrite, 0, grown, 0, nullptr,
                                        nullptr, &rc);
    if (rc != cl::kSuccess || array.host == nullptr) {
        s.api.ReleaseMemObject(array.mem);
        array = PinnedArray();
        return false;
    }
    array.bytes = grown;
    return true;
}

// THE TRANSFERS STREAM THROUGH TWO HALVES OF ONE SMALL PINNED BUFFER, each way: while the
// device copies one half, the host fills (or drains) the other, so the host's work and the
// bus overlap and the pinned memory stays this size whatever the check's.
constexpr std::size_t kStageBytes = static_cast<std::size_t>(8) << 20;  // each half

// Writes `count` items of `item_bytes` to `target` (from item 0), each chunk produced by
// fill(begin, end, destination) into a pinned half while the other half is in flight.
// Waits for every copy before returning (the halves are free again). The device's result.
template <class Fill>
Int stream_to_device(LaneState& s, cl::Mem target, std::int64_t count, std::size_t item_bytes, Fill fill) {
    const std::int64_t per_chunk = static_cast<std::int64_t>(kStageBytes / item_bytes);
    cl::Event in_flight[2] = {nullptr, nullptr};
    Int rc = cl::kSuccess;
    for (std::int64_t begin = 0, chunk = 0; begin < count && rc == cl::kSuccess; begin += per_chunk, ++chunk) {
        const int half = static_cast<int>(chunk % 2);
        if (in_flight[half] != nullptr) {
            rc = s.api.WaitForEvents(1, &in_flight[half]);
            s.api.ReleaseEvent(in_flight[half]);
            in_flight[half] = nullptr;
        }
        const std::int64_t end = std::min(count, begin + per_chunk);
        char* staging = static_cast<char*>(s.upload.host) + half * kStageBytes;
        fill(begin, end, staging);
        if (rc == cl::kSuccess)
            rc = s.api.EnqueueWriteBuffer(s.slot->queue, target, 0, static_cast<std::size_t>(begin) * item_bytes,
                                          static_cast<std::size_t>(end - begin) * item_bytes, staging, 0, nullptr,
                                          &in_flight[half]);
    }
    for (cl::Event& event : in_flight) {
        if (event != nullptr) {
            const Int waited = s.api.WaitForEvents(1, &event);
            rc = rc == cl::kSuccess ? waited : rc;
            s.api.ReleaseEvent(event);
        }
    }
    return rc;
}

// Reads `count` items of `item_bytes` from `source` (from item 0), handing each chunk to
// drain(begin, end, pinned_chunk) while the next chunk is in flight into the other half.
template <class Drain>
Int stream_from_device(LaneState& s, cl::Mem source, std::int64_t count, std::size_t item_bytes, Drain drain) {
    const std::int64_t per_chunk = static_cast<std::int64_t>(kStageBytes / item_bytes);
    cl::Event in_flight[2] = {nullptr, nullptr};
    auto start = [&](std::int64_t chunk) {
        const std::int64_t begin = chunk * per_chunk;
        const std::int64_t end = std::min(count, begin + per_chunk);
        char* staging = static_cast<char*>(s.download.host) + (chunk % 2) * kStageBytes;
        return s.api.EnqueueReadBuffer(s.slot->queue, source, 0, static_cast<std::size_t>(begin) * item_bytes,
                                       static_cast<std::size_t>(end - begin) * item_bytes, staging, 0, nullptr,
                                       &in_flight[chunk % 2]);
    };
    const std::int64_t chunks = (count + per_chunk - 1) / per_chunk;
    Int rc = chunks > 0 ? start(0) : cl::kSuccess;
    for (std::int64_t chunk = 0; chunk < chunks && rc == cl::kSuccess; ++chunk) {
        const int half = static_cast<int>(chunk % 2);
        rc = s.api.WaitForEvents(1, &in_flight[half]);
        s.api.ReleaseEvent(in_flight[half]);
        in_flight[half] = nullptr;
        if (rc == cl::kSuccess && chunk + 1 < chunks) rc = start(chunk + 1);
        if (rc == cl::kSuccess) {
            const std::int64_t begin = chunk * per_chunk;
            drain(begin, std::min(count, begin + per_chunk), static_cast<const char*>(s.download.host) + half * kStageBytes);
        }
    }
    for (cl::Event& event : in_flight) {
        if (event != nullptr) {
            s.api.WaitForEvents(1, &event);
            s.api.ReleaseEvent(event);
        }
    }
    return rc;
}

// The coordinate window the device rules are exact inside (lane/kernel_source.cpp).
constexpr std::int64_t kWindow = static_cast<std::int64_t>(1) << 29;

// THE LARGEST PROJECTION-WINDOW BOUND the device is given. The kernels test a bound l against
// an edge e as (2 * covered)^2 >= (2l - 1)^2 * |e|^2 (lane/kernel_source.cpp,
// rounded_at_least), forming (2l - 1)^2 in 64 bits, so a larger bound would overflow and
// decide wrongly. No edge reaches this length: a check's coordinates lie strictly inside
// +-2^29, so an edge spans at most 2^30 - 2 per axis and is at most 1,518,500,248 long (the
// second assertion). A bound clamped to it therefore keeps every pair the bound itself keeps:
// a lower bound this long admits no pair, an upper bound this long excludes none.
constexpr std::int64_t kProjectionCeiling = 1518500249;
static_assert(static_cast<__int128>(2 * kProjectionCeiling - 1) * (2 * kProjectionCeiling - 1) <= INT64_MAX,
              "(2l - 1)^2 of the ceiling fits 64 bits");
static_assert(static_cast<__int128>(2 * kProjectionCeiling - 1) * (2 * kProjectionCeiling - 1) >
                  static_cast<__int128>(8) * (2 * kWindow - 2) * (2 * kWindow - 2),
              "the ceiling is longer than every edge inside the window: (2l - 1)^2 > 4 |e|^2");

// The pair rules' angle test of a limit (the cases where an integer pair can sit exactly
// on the limit are tested exactly; every other limit by its cosine).
int angle_test_of(double degrees, double& cosine) {
    cosine = 0.0;
    if (degrees == 0.0) return 0;
    if (degrees == 45.0) return 1;
    if (degrees == 90.0) return 2;
    if (degrees == 135.0) return 3;
    if (degrees == 180.0) return 4;
    cosine = static_cast<double>(
        std::cos(static_cast<long double>(degrees) * 3.14159265358979323846264338327950288L / 180));
    return 5;
}

// Sets the kernel's arguments in order: the buffers, then the parameters by value (a
// LaneParams or a NetParams).
template <class Params>
Int set_arguments(LaneState& s, cl::Kernel kernel, std::initializer_list<cl::Mem> buffers, const Params& params) {
    cl::Uint index = 0;
    for (cl::Mem m : buffers) {
        const Int rc = s.api.SetKernelArg(kernel, index++, sizeof(cl::Mem), &m);
        if (rc != cl::kSuccess) {
            return rc;
        }
    }
    return s.api.SetKernelArg(kernel, index, sizeof(Params), &params);
}

// The work-items per group a kernel is launched with: DAVINCI_LANE_WORK_GROUP=n (tests
// only: groups of one and large groups) within the kernel's limit, else the shape's own
// size; 0 lets the implementation choose, unless `must_be_known` (a kernel with local
// memory sized per group), then up to 256.
std::size_t group_of(const LaunchShape& shape, bool must_be_known) {
    std::size_t group = shape.local;
    if (const char* forced = std::getenv("DAVINCI_LANE_WORK_GROUP")) {
        const long long n = std::atoll(forced);
        if (n > 0) {
            group = std::min<std::size_t>(static_cast<std::size_t>(n), shape.limit);
        }
    }
    if (group == 0 && must_be_known) {
        group = std::min<std::size_t>(256, shape.limit);
    }
    return group;
}

// Enqueues `shape` over `items` work-items in groups of `group` (rounded up to whole
// groups; 0 lets the implementation group them).
Int launch_over(LaneState& s, const LaunchShape& shape, std::int64_t items, std::size_t group) {
    if (items <= 0) {
        return cl::kSuccess;
    }
    std::size_t global = static_cast<std::size_t>(items);
    const std::size_t* local = nullptr;
    if (group > 0) {
        global = (global + group - 1) / group * group;
        local = &group;
    }
    return s.api.EnqueueNDRangeKernel(s.slot->queue, shape.kernel, 1, nullptr, &global, local, 0, nullptr, nullptr);
}

Int launch_over(LaneState& s, const LaunchShape& shape, std::int64_t items) {
    return launch_over(s, shape, items, group_of(shape, false));
}

// The work-group blocks lane_scan_blocks splits `n_values` values into (the size of the
// block-sum buffer prefix_sum needs).
std::int64_t scan_block_count(const LaneState& s, std::int64_t n_values) {
    const auto group = static_cast<std::int64_t>(group_of(s.scan_blocks, true));
    return (n_values + group - 1) / group;
}

// An inclusive prefix sum of `n_values` int32 values in `values`, in place, on the device:
// per work-group block, then over the block sums (one group, which walks them a group at a
// time with a carry, so any number of blocks), then each block's offset added.
// `block_sums` holds scan_block_count(n_values) ints.
Int prefix_sum(LaneState& s, cl::Mem values, cl::Mem block_sums, std::int64_t n_values) {
    const cl::Api& api = s.api;
    const std::size_t scan_group = group_of(s.scan_blocks, true);
    const cl::Ulong n = static_cast<cl::Ulong>(n_values);
    const cl::Ulong blocks = static_cast<cl::Ulong>(scan_block_count(s, n_values));
    Int rc = api.SetKernelArg(s.scan_blocks.kernel, 0, sizeof(cl::Mem), &values);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_blocks.kernel, 1, sizeof(cl::Mem), &block_sums);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_blocks.kernel, 2, sizeof(n), &n);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_blocks.kernel, 3, scan_group * sizeof(cl::Int), nullptr);
    if (rc == cl::kSuccess) rc = launch_over(s, s.scan_blocks, n_values, scan_group);
    const std::size_t sums_group = group_of(s.scan_sums, true);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_sums.kernel, 0, sizeof(cl::Mem), &block_sums);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_sums.kernel, 1, sizeof(blocks), &blocks);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_sums.kernel, 2, sums_group * sizeof(cl::Int), nullptr);
    if (rc == cl::kSuccess) rc = launch_over(s, s.scan_sums, static_cast<std::int64_t>(sums_group), sums_group);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_add.kernel, 0, sizeof(cl::Mem), &values);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_add.kernel, 1, sizeof(cl::Mem), &block_sums);
    if (rc == cl::kSuccess) rc = api.SetKernelArg(s.scan_add.kernel, 2, sizeof(n), &n);
    if (rc == cl::kSuccess) rc = launch_over(s, s.scan_add, n_values, scan_group);
    return rc;
}

// The check on the device; false with `why` on any failure. On success the kept rows are on
// the device (s.rows), `answer.row_count` of them, for SelfAnswer::widen_rows_into.
bool run_on_device(LaneState& s, const SelfCheck& job, SelfAnswer& answer, std::string& why) {
    const std::int64_t n_edges = job.edge_count;
    const std::int64_t n_polys = job.polygons;
    using Clock = std::chrono::steady_clock;
    auto seconds_since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    Clock::time_point step = Clock::now();

    // THE GRID'S SHAPE, from the polygon boxes (they hold every edge): cells at least d wide,
    // doubled until there are at most about four cells per edge (and 2^22 cells)
    std::int64_t xlo = job.boxes[0].xlo, ylo = job.boxes[0].ylo, xhi = job.boxes[0].xhi, yhi = job.boxes[0].yhi;
#pragma omp parallel for schedule(static) reduction(min : xlo, ylo) reduction(max : xhi, yhi) if (n_polys > 65536)
    for (std::int64_t p = 0; p < n_polys; ++p) {
        const Box& b = job.boxes[p];
        xlo = std::min(xlo, b.xlo);
        ylo = std::min(ylo, b.ylo);
        xhi = std::max(xhi, b.xhi);
        yhi = std::max(yhi, b.yhi);
    }
    const std::int64_t max_cells = std::min<std::int64_t>(4 * n_edges + 64, static_cast<std::int64_t>(1) << 22);
    std::int64_t cs = std::max<std::int64_t>(job.distance, 1), nx = 1, ny = 1;
    while (true) {
        nx = (xhi - xlo) / cs + 1;
        ny = (yhi - ylo) / cs + 1;
        if (nx * ny <= max_cells) {
            break;
        }
        cs *= 2;
    }
    const std::int64_t n_cells = nx * ny;

    // THE BUDGETS, the cheap test first (before anything is prepared or allocated): the
    // device's own memory (three quarters of it) for the inputs, the grid and the marker
    // slots; the host pins only the two transfer buffers (four halves of kStageBytes), which
    // the caller's host budget must hold
    const std::size_t edges_bytes = static_cast<std::size_t>(n_edges) * 16;
    const std::size_t boxes_bytes = static_cast<std::size_t>(n_polys) * 16;
    const std::size_t offsets_bytes = static_cast<std::size_t>(n_polys + 1) * 4;
    const std::size_t counts_bytes = static_cast<std::size_t>(n_cells + 1) * 4;
    const std::size_t device_room = static_cast<std::size_t>(s.slot->facts.global_bytes / 4 * 3);
    // a record slot on the device: 48 B, its verdict byte, and room for it as a kept row
    constexpr std::size_t kSlotBytes = 97;
    constexpr std::size_t kFirstSlots = 65536;
    const std::size_t device_without_grid = static_cast<std::size_t>(n_edges) * 20 + counts_bytes * 2 +
                                            static_cast<std::size_t>(n_polys) * 21 + 64;
    if (4 * kStageBytes > static_cast<std::size_t>(job.budget_bytes)) {
        why = "the host budget (" + std::to_string(job.budget_bytes >> 20) + " MiB) cannot pin the transfer buffers";
        return false;
    }
    if (device_without_grid + kSlotBytes * kFirstSlots > device_room) {
        why = "the check does not fit the device's memory (" + std::to_string(device_room >> 20) + " MiB)";
        return false;
    }
    // THE GRID'S ENTRIES the device will make (every cell an edge's box meets), counted in
    // 64 bits: the device counts in 32, so a grid past 2^31 - 1 entries is declined here
    auto cell_along = [](std::int64_t v, std::int64_t origin, std::int64_t size, std::int64_t cells) {
        return std::min(std::max((v - origin) / size, static_cast<std::int64_t>(0)), cells - 1);
    };
    std::int64_t entries = 0;
#pragma omp parallel for schedule(static) reduction(+ : entries) if (n_edges > 65536)
    for (std::int64_t i = 0; i < n_edges; ++i) {
        const EdgeRow& e = job.edges[i];
        const std::int64_t columns = cell_along(std::max(e.x1, e.x2), xlo, cs, nx) -
                                     cell_along(std::min(e.x1, e.x2), xlo, cs, nx) + 1;
        const std::int64_t rows = cell_along(std::max(e.y1, e.y2), ylo, cs, ny) -
                                  cell_along(std::min(e.y1, e.y2), ylo, cs, ny) + 1;
        entries += columns * rows;
    }
    answer.prepare_s = seconds_since(step);
    step = Clock::now();
    if (entries > INT_MAX) {
        why = "the edge grid would hold more than 2^31 - 1 entries";
        return false;
    }

    // THE DEVICE BUDGET with the grid, before anything is allocated
    const std::size_t fixed = device_without_grid + static_cast<std::size_t>(entries) * 4;
    if (fixed + kSlotBytes * kFirstSlots > device_room) {
        why = "the check and its grid do not fit the device's memory (" + std::to_string(device_room >> 20) +
              " MiB)";
        return false;
    }

    const std::int64_t scan_blocks = scan_block_count(s, n_cells + 1);
    bool allocated =
        ensure_device(s, s.edges, edges_bytes) && ensure_device(s, s.owner, static_cast<std::size_t>(n_edges) * 4) &&
        ensure_device(s, s.offsets, offsets_bytes) && ensure_device(s, s.boxes, boxes_bytes) &&
        ensure_device(s, s.cell_counts, counts_bytes) && ensure_device(s, s.cell_fill, counts_bytes) &&
        ensure_device(s, s.block_sums, static_cast<std::size_t>(scan_blocks) * 4) &&
        ensure_device(s, s.flags, static_cast<std::size_t>(n_polys)) && ensure_device(s, s.record_count, 8) &&
        ensure_device(s, s.row_count, 8) && ensure_device(s, s.ordered, 8);
    if (!allocated || !ensure_pinned(s, s.upload, 2 * kStageBytes) || !ensure_pinned(s, s.download, 2 * kStageBytes)) {
        why = "device or pinned host memory exhausted";
        return false;
    }
    const cl::CommandQueue q = s.slot->queue;
    const cl::Api& api = s.api;
    const std::uint8_t zero8 = 0;
    const cl::Int zero32 = 0;
    // THE INPUTS, narrowed to int32 (every value lies inside the window) a chunk at a time
    // into a pinned half while the other half is on its way: edges, boxes, polygon offsets
    const EdgeRow* edge_rows = job.edges;
    Int rc = stream_to_device(s, s.edges.mem, n_edges, 16, [&](std::int64_t begin, std::int64_t end, char* to) {
        std::int32_t* out = reinterpret_cast<std::int32_t*>(to);
#pragma omp parallel for schedule(static) if (end - begin > 65536)
        for (std::int64_t i = begin; i < end; ++i) {
            const EdgeRow& e = edge_rows[i];
            std::int32_t* r = out + 4 * (i - begin);
            r[0] = static_cast<std::int32_t>(e.x1);
            r[1] = static_cast<std::int32_t>(e.y1);
            r[2] = static_cast<std::int32_t>(e.x2);
            r[3] = static_cast<std::int32_t>(e.y2);
        }
    });
    const std::int64_t* box_values = &job.boxes[0].xlo;
    if (rc == cl::kSuccess)
        rc = stream_to_device(s, s.boxes.mem, n_polys, 16, [&](std::int64_t begin, std::int64_t end, char* to) {
            std::int32_t* out = reinterpret_cast<std::int32_t*>(to);
#pragma omp parallel for schedule(static) if (end - begin > 65536)
            for (std::int64_t k = 4 * begin; k < 4 * end; ++k) {
                out[k - 4 * begin] = static_cast<std::int32_t>(box_values[k]);
            }
        });
    if (rc == cl::kSuccess)
        rc = stream_to_device(s, s.offsets.mem, n_polys + 1, 4, [&](std::int64_t begin, std::int64_t end, char* to) {
            std::int32_t* out = reinterpret_cast<std::int32_t*>(to);
            for (std::int64_t p = begin; p < end; ++p) {
                out[p - begin] = static_cast<std::int32_t>(job.offsets[p]);
            }
        });
    if (rc == cl::kSuccess)
        rc = api.EnqueueFillBuffer(q, s.flags.mem, &zero8, 1, 0, static_cast<std::size_t>(n_polys), 0, nullptr,
                                   nullptr);
    if (rc == cl::kSuccess) rc = api.EnqueueFillBuffer(q, s.cell_counts.mem, &zero32, 4, 0, counts_bytes, 0, nullptr, nullptr);
    if (rc == cl::kSuccess) rc = api.EnqueueFillBuffer(q, s.cell_fill.mem, &zero32, 4, 0, counts_bytes, 0, nullptr, nullptr);
    if (rc != cl::kSuccess) {
        why = "copy to the device failed (" + std::to_string(rc) + ")";
        return false;
    }
    answer.upload_s = seconds_since(step);
    step = Clock::now();

    LaneParams params{};
    params.n_edges = n_edges;
    params.n_polys = n_polys;
    params.gx0 = xlo;
    params.gy0 = ylo;
    params.cs = cs;
    params.nx = nx;
    params.ny = ny;
    params.distance = job.distance;
    params.first_faces = job.first_faces;
    params.second_faces = job.second_faces;
    params.metric = job.metric;
    params.zero_distance = job.zero_distance;
    params.angle_test = angle_test_of(job.angle_limit_deg, params.cosine_limit);
    params.min_projection = std::min(job.min_projection, kProjectionCeiling);
    params.max_projection = std::min(job.max_projection, kProjectionCeiling);
    params.whole_edges = job.whole_edges ? 1 : 0;
    params.different_polygons = job.different_polygons ? 1 : 0;
    params.with_shielding = job.with_shielding ? 1 : 0;
    params.rule_reach = job.rule_reach;

    // THE EDGE GRID on the device: count, scan, fill (kernel_source.cpp, "the edge grid")
    rc = set_arguments(s, s.grid_count.kernel, {s.edges.mem, s.cell_counts.mem}, params);
    if (rc == cl::kSuccess) rc = launch_over(s, s.grid_count, n_edges);
    if (rc == cl::kSuccess) rc = prefix_sum(s, s.cell_counts.mem, s.block_sums.mem, n_cells + 1);
    cl::Int n_items = 0;
    if (rc == cl::kSuccess)
        rc = api.EnqueueReadBuffer(q, s.cell_counts.mem, 1, static_cast<std::size_t>(n_cells) * 4, 4, &n_items, 0,
                                   nullptr, nullptr);
    if (rc != cl::kSuccess || n_items != entries) {
        why = rc != cl::kSuccess ? "the grid kernels failed (" + std::to_string(rc) + ")"
                                 : "the device's grid count differs from the host's";
        return false;
    }
    if (!ensure_device(s, s.cell_items, static_cast<std::size_t>(n_items) * 4)) {
        why = "device memory exhausted";
        return false;
    }
    rc = set_arguments(s, s.grid_fill.kernel, {s.edges.mem, s.cell_counts.mem, s.cell_fill.mem, s.cell_items.mem},
                       params);
    if (rc == cl::kSuccess) rc = launch_over(s, s.grid_fill, n_edges);
    answer.grid_s = seconds_since(step);
    step = Clock::now();

    // THE RECORD BUFFER, within the device's memory (the rows come back through the pinned
    // halves, so the host does not bound it)
    const std::size_t max_records =
        std::min(static_cast<std::size_t>(s.slot->facts.max_alloc_bytes / 48), (device_room - fixed) / kSlotBytes);
    // room for two markers per edge at first (the densest space check measured finds 1.4 per
    // edge), or what the buffer kept from an earlier call holds, within the budget; a check
    // that finds more runs pass 0 again with room for all
    std::int64_t capacity = static_cast<std::int64_t>(std::min<std::size_t>(
        max_records, std::max<std::size_t>(static_cast<std::size_t>(std::max<std::int64_t>(2 * n_edges, 65536)),
                                           s.records.bytes / 48)));
    if (rc == cl::kSuccess && !ensure_device(s, s.records, static_cast<std::size_t>(capacity) * 48)) {
        why = "device memory exhausted";
        return false;
    }

    if (rc == cl::kSuccess) rc = set_arguments(s, s.owners.kernel, {s.offsets.mem, s.owner.mem}, params);
    if (rc == cl::kSuccess) rc = launch_over(s, s.owners, n_edges);
    // pass 0; run again with room for every record when the first capacity was short
    const std::uint64_t saturated = s.slot->facts.counter64 ? ~0ULL : 0xFFFFFFFFULL;
    const std::size_t counter_bytes = s.slot->facts.counter64 ? 8 : 4;
    std::uint64_t found = 0;
    for (int round = 0; round < 2 && rc == cl::kSuccess; ++round) {
        params.capacity = capacity;
        ++answer.pass0_rounds;
        const std::uint64_t zero64 = 0;
        found = 0;
        rc = api.EnqueueFillBuffer(q, s.record_count.mem, &zero64, 8, 0, 8, 0, nullptr, nullptr);
        if (rc == cl::kSuccess)
            rc = set_arguments(s, s.pairs.kernel,
                               {s.edges.mem, s.owner.mem, s.cell_counts.mem, s.cell_items.mem, s.flags.mem,
                                s.records.mem, s.record_count.mem},
                               params);
        if (rc == cl::kSuccess) rc = launch_over(s, s.pairs, n_edges);
        if (rc == cl::kSuccess)
            rc = api.EnqueueReadBuffer(q, s.record_count.mem, 1, 0, counter_bytes, &found, 0, nullptr, nullptr);
        if (rc != cl::kSuccess || static_cast<std::int64_t>(found) <= capacity) {
            break;
        }
        if (found == saturated || found > max_records ||
            !ensure_device(s, s.records, static_cast<std::size_t>(found) * 48)) {
            why = "the markers (" + std::to_string(found) + ") do not fit the budgets";
            return false;
        }
        capacity = static_cast<std::int64_t>(found);
    }
    if (rc != cl::kSuccess) {
        why = "the pair kernel failed (" + std::to_string(rc) + ")";
        return false;
    }
    if (static_cast<std::int64_t>(found) > capacity) {
        why = "the pair kernel's record count did not settle";
        return false;
    }
    answer.pairs_s = seconds_since(step);
    step = Clock::now();
    const auto n_records = static_cast<std::int64_t>(found);
    params.n_records = n_records;
    if (!ensure_device(s, s.keep, static_cast<std::size_t>(n_records)) ||
        !ensure_device(s, s.rows, static_cast<std::size_t>(n_records) * 48)) {
        why = "device memory exhausted";
        return false;
    }
    const std::uint64_t zero_count = 0;
    rc = api.EnqueueFillBuffer(q, s.ordered.mem, &zero_count, 8, 0, 8, 0, nullptr, nullptr);
    if (rc == cl::kSuccess)
        rc = set_arguments(s, s.shields.kernel,
                           {s.edges.mem, s.owner.mem, s.offsets.mem, s.boxes.mem, s.cell_counts.mem,
                            s.cell_items.mem, s.flags.mem, s.records.mem, s.keep.mem, s.ordered.mem},
                           params);
    if (rc == cl::kSuccess) rc = launch_over(s, s.shields, n_records);
    // DAVINCI_LANE_HAND_BACK=n (tests only): hand back every n-th subject as well, so the tests
    // reach the CPU pipeline's half of a lane call on scenes where the device decides every
    // subject
    if (const char* every = std::getenv("DAVINCI_LANE_HAND_BACK"); every != nullptr && std::atoll(every) > 0) {
        const cl::Ulong n = static_cast<cl::Ulong>(std::atoll(every));
        cl::Mem flags = s.flags.mem;
        if (rc == cl::kSuccess) rc = api.SetKernelArg(s.hand_back.kernel, 0, sizeof(cl::Mem), &flags);
        if (rc == cl::kSuccess) rc = api.SetKernelArg(s.hand_back.kernel, 1, sizeof(n), &n);
        if (rc == cl::kSuccess) rc = api.SetKernelArg(s.hand_back.kernel, 2, sizeof(LaneParams), &params);
        if (rc == cl::kSuccess) rc = launch_over(s, s.hand_back, (n_polys + static_cast<std::int64_t>(n) - 1) /
                                                                   static_cast<std::int64_t>(n));
    }
    if (rc == cl::kSuccess) rc = api.Finish(q);
    answer.shields_s = seconds_since(step);
    step = Clock::now();

    // THE KEPT ROWS, packed on the device (lane_compact), then one read into pinned memory
    const std::size_t compact_group = group_of(s.compact, true);
    const std::uint64_t zero64 = 0;
    std::uint64_t kept = 0;
    if (rc == cl::kSuccess) rc = api.EnqueueFillBuffer(q, s.row_count.mem, &zero64, 8, 0, 8, 0, nullptr, nullptr);
    if (rc == cl::kSuccess && n_records > 0) {
        const cl::Mem buffers[] = {s.records.mem, s.keep.mem, s.flags.mem, s.rows.mem, s.row_count.mem};
        for (cl::Uint k = 0; k < 5 && rc == cl::kSuccess; ++k) {
            rc = api.SetKernelArg(s.compact.kernel, k, sizeof(cl::Mem), &buffers[k]);
        }
        if (rc == cl::kSuccess) rc = api.SetKernelArg(s.compact.kernel, 5, compact_group * sizeof(cl::Int), nullptr);
        if (rc == cl::kSuccess) rc = api.SetKernelArg(s.compact.kernel, 6, sizeof(LaneParams), &params);
        if (rc == cl::kSuccess) rc = launch_over(s, s.compact, n_records, compact_group);
    }
    answer.host_subjects.assign(static_cast<std::size_t>(n_polys), 0);
    if (rc == cl::kSuccess && n_polys > 0)
        rc = api.EnqueueReadBuffer(q, s.flags.mem, 0, 0, static_cast<std::size_t>(n_polys),
                                   answer.host_subjects.data(), 0, nullptr, nullptr);
    std::uint32_t ordered = 0;
    if (rc == cl::kSuccess) rc = api.EnqueueReadBuffer(q, s.ordered.mem, 0, 0, 4, &ordered, 0, nullptr, nullptr);
    if (rc == cl::kSuccess) rc = api.EnqueueReadBuffer(q, s.row_count.mem, 1, 0, counter_bytes, &kept, 0, nullptr, nullptr);
    answer.ordered_records = ordered;
    if (rc != cl::kSuccess) {
        // the reads above that were enqueued may still be writing into host_subjects and
        // `ordered`: wait for the queue before either goes away
        api.Finish(q);
        why = "the shield or row kernels failed (" + std::to_string(rc) + ")";
        answer.host_subjects.clear();
        return false;
    }
    // the kept rows stay on the device: SelfAnswer::widen_rows_into streams them out
    answer.download_s = seconds_since(step);
    answer.row_count = static_cast<std::int64_t>(kept);
    answer.host_subject_count = 0;
    for (const std::uint8_t f : answer.host_subjects) {
        answer.host_subject_count += f;
    }
    return true;
}

// Device facts for selector matching and cache identity; queries allocate only strings. O(text).
DeviceIdentity identify(const LaneState& s, const Candidate& c) {
    DeviceIdentity out;
    out.platform_index = c.platform_index;
    out.device_index = c.device_index;
    out.platform = platform_text(s, c.platform, cl::kPlatformName);
    out.name = device_text(s, c.device, cl::kDeviceName);
    out.platform_version = platform_text(s, c.platform, cl::kPlatformVersion);
    out.driver = device_text(s, c.device, cl::kDriverVersion);
    const auto extensions = device_text(s, c.device, cl::kDeviceExtensions);
    out.build_options = std::string("-cl-std=CL1.2 -D LANE_COUNTER64=") +
                        (has_extension(extensions, "cl_khr_int64_base_atomics") ? "1" : "0");
    out.gpu = (c.type & (cl::kDeviceTypeGpu | cl::kDeviceTypeAccelerator)) != 0;
    out.cpu = (c.type & cl::kDeviceTypeCpu) != 0;
    out.fp64 = has_extension(extensions, "cl_khr_fp64");
    out.int64 = device_text(s, c.device, 0x102E) == "FULL_PROFILE" || has_extension(extensions, "cles_khr_int64");
    cl::Uint pci[4] = {};
    bool found = false;
    if (has_extension(extensions, "cl_khr_pci_bus_info")) {
        found = s.api.GetDeviceInfo(c.device, 0x410F, sizeof(pci), pci, nullptr) == cl::kSuccess;
    } else if (has_extension(extensions, "cl_nv_device_attribute_query")) {
        cl::Uint slot = 0;
        found = s.api.GetDeviceInfo(c.device, 0x400A, 4, &pci[0], nullptr) == cl::kSuccess &&
                s.api.GetDeviceInfo(c.device, 0x4008, 4, &pci[1], nullptr) == cl::kSuccess &&
                s.api.GetDeviceInfo(c.device, 0x4009, 4, &slot, nullptr) == cl::kSuccess;
        pci[2] = slot >> 3;
        pci[3] = slot & 7;
    }
    if (found) {
        char address[32];
        std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", pci[0], pci[1], pci[2], pci[3]);
        out.pci = address;
    }
    return out;
}

// Open a slot once per physical device during selection; both operation winners retain it.
// Existing slots are reused; failed opens release allocations. O(driver context creation).
std::shared_ptr<DeviceSlot> open_slot(const Candidate& c, const DeviceIdentity& identity,
                                    std::map<cl::DeviceId, std::shared_ptr<DeviceSlot>>& slots, std::string& why) {
    const auto found = slots.find(c.device);
    if (found != slots.end()) return found->second;
    const auto began = std::chrono::steady_clock::now();
    auto slot = std::make_shared<DeviceSlot>();
    slot->platform = c.platform;
    slot->device = c.device;
    LaneState query;
    auto& f = slot->facts;
    f.is_cpu = !identity.gpu;
    f.global_bytes = device_value<cl::Ulong>(query, c.device, cl::kDeviceGlobalMemSize);
    f.max_alloc_bytes = device_value<cl::Ulong>(query, c.device, cl::kDeviceMaxMemAllocSize);
    f.counter64 = has_extension(device_text(query, c.device, cl::kDeviceExtensions), "cl_khr_int64_base_atomics");
    f.description = identity.platform + " / " + identity.name + " (" + (f.is_cpu ? "cpu" : "gpu") + ", " +
                    std::to_string(device_value<cl::Uint>(query, c.device, cl::kDeviceMaxComputeUnits)) + " units)";
    const cl::ContextProperty properties[] = {cl::kContextPlatform, reinterpret_cast<cl::ContextProperty>(c.platform), 0};
    Int rc = 0;
    slot->context = query.api.CreateContext(properties, 1, &slot->device, nullptr, nullptr, &rc);
    if (rc != cl::kSuccess || slot->context == nullptr) {
        why = "no OpenCL context for the device (" + std::to_string(rc) + ")";
        return {};
    }
    slot->queue = query.api.CreateCommandQueue(slot->context, slot->device, 0, &rc);
    if (rc != cl::kSuccess || slot->queue == nullptr) {
        why = "no OpenCL queue for the device (" + std::to_string(rc) + ")";
        return {};
    }
    slot->context_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    slots[c.device] = slot;
    return slot;
}

// Release a trial's buffers before its kernels and shared context. No live answer may remain.
// O(allocated buffers); also used on failed program builds.
void clear_lane(LaneState& s) {
    trim_device_buffers(s, true);
    for (PinnedArray* a : {&s.upload, &s.download}) {
        if (a->mem != nullptr) {
            if (a->host != nullptr) {
                s.api.EnqueueUnmapMemObject(s.slot->queue, a->mem, a->host, 0, nullptr, nullptr);
                s.api.Finish(s.slot->queue);
            }
            s.api.ReleaseMemObject(a->mem);
            *a = PinnedArray();
        }
    }
    release_device(s);
    s.ok = false;
}

// Trials release all allocations, including on exceptions; TLS is scoped to configuration.
struct Trials {
    std::vector<std::unique_ptr<LaneState>> lanes;
    // No trial answer escapes a measurement. O(trials * allocated buffers).
    ~Trials() {
        trial_lane = nullptr;
        for (auto& lane : lanes) if (lane) clear_lane(*lane);
    }
};

// Transfer the winning program and reusable buffers without opening its context again.
// The destination lock is held and no answer outlives calibration. O(number of fields).
void adopt_lane(LaneState& destination, LaneState& source) {
    std::swap(destination.slot, source.slot);
    std::swap(destination.program, source.program);
    std::swap(destination.counts, source.counts);
    std::swap(destination.owners, source.owners);
    std::swap(destination.pairs, source.pairs);
    std::swap(destination.shields, source.shields);
    std::swap(destination.compact, source.compact);
    std::swap(destination.hand_back, source.hand_back);
    std::swap(destination.grid_count, source.grid_count);
    std::swap(destination.scan_blocks, source.scan_blocks);
    std::swap(destination.scan_sums, source.scan_sums);
    std::swap(destination.scan_add, source.scan_add);
    std::swap(destination.grid_fill, source.grid_fill);
    std::swap(destination.net_count, source.net_count);
    std::swap(destination.net_fill, source.net_fill);
    std::swap(destination.net_candidates, source.net_candidates);
    std::swap(destination.net_decide, source.net_decide);
    std::swap(destination.edges, source.edges);
    std::swap(destination.owner, source.owner);
    std::swap(destination.offsets, source.offsets);
    std::swap(destination.boxes, source.boxes);
    std::swap(destination.cell_counts, source.cell_counts);
    std::swap(destination.cell_items, source.cell_items);
    std::swap(destination.cell_fill, source.cell_fill);
    std::swap(destination.block_sums, source.block_sums);
    std::swap(destination.flags, source.flags);
    std::swap(destination.records, source.records);
    std::swap(destination.record_count, source.record_count);
    std::swap(destination.keep, source.keep);
    std::swap(destination.rows, source.rows);
    std::swap(destination.row_count, source.row_count);
    std::swap(destination.ordered, source.ordered);
    std::swap(destination.net_vertices, source.net_vertices);
    std::swap(destination.net_first, source.net_first);
    std::swap(destination.net_counts, source.net_counts);
    std::swap(destination.net_boxes, source.net_boxes);
    std::swap(destination.net_candidates_out, source.net_candidates_out);
    std::swap(destination.net_pairs_out, source.net_pairs_out);
    std::swap(destination.net_back, source.net_back);
    std::swap(destination.net_counters, source.net_counters);
    std::swap(destination.net_wide, source.net_wide);
    std::swap(destination.net_band_slot, source.net_band_slot);
    std::swap(destination.net_band_meta, source.net_band_meta);
    std::swap(destination.net_band_height, source.net_band_height);
    std::swap(destination.net_band_starts, source.net_band_starts);
    std::swap(destination.net_band_edges, source.net_band_edges);
    std::swap(destination.upload, source.upload);
    std::swap(destination.download, source.download);
    const double build_seconds = destination.counts.build_seconds;
    destination.counts = Counters();
    destination.counts.build_seconds = build_seconds;
    destination.ok = true;
}

// Configure one operation from already enumerated selector matches. Trial setup is private
// to this thread; only the verified winner is published under the operation lock. O(calibration).
void configure_operation(Op op, const std::vector<Candidate>& all, const std::vector<DeviceIdentity>& identities,
                         const std::vector<std::size_t>& matches, bool forced, bool allow_cpu, int threads,
                         std::map<cl::DeviceId, std::shared_ptr<DeviceSlot>>& slots) {
    std::vector<std::size_t> indices;
    std::vector<DeviceIdentity> candidates;
    for (const auto i : matches) {
        const auto& d = identities[i];
        if (rejected_identities[static_cast<int>(op)].count(d.key()) != 0) continue;
        if ((!d.gpu && !(allow_cpu && d.cpu) && !forced) || !d.int64 || (op == Op::Space && !d.fp64)) continue;
        indices.push_back(i);
        candidates.push_back(d);
    }
    const std::string source = program_source(op);
    Trials trials;
    trials.lanes.resize(candidates.size());
    auto activate = [&](std::size_t index, std::string& why) {
        auto& lane = trials.lanes[index];
        if (!lane) {
            lane = std::make_unique<LaneState>();
            lane->op = op;
            const auto began = std::chrono::steady_clock::now();
            const bool reused = slots.count(all[indices[index]].device) != 0;
            lane->slot = open_slot(all[indices[index]], candidates[index], slots, why);
            lane->ok = lane->slot && set_up_device(*lane, source, candidates[index].build_options, why);
            lane->reason = why;
            lane->counts.build_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() +
                (reused && lane->slot ? lane->slot->context_seconds : 0);
        }
        trial_lane = lane.get();
        why = lane->reason;
        return lane->ok;
    };
    const auto choice = choose_operation(op, candidates, source, cache_directory(), threads,
                                         forced, allow_cpu, activate,
                                         [&](size_t i) { return trials.lanes[i]->counts.build_seconds; });
    for (const auto index : choice.rejected)
        rejected_identities[static_cast<int>(op)].insert(candidates[index].key());
    std::string why;
    const bool ok = choice.chosen >= 0 && activate(static_cast<std::size_t>(choice.chosen), why);
    trial_lane = nullptr;
    LaneState& selected = state(op);
    std::lock_guard<std::mutex> guard(selected.lock);
    selected.op = op;
    selected.reason = choice.report;
    if (ok) adopt_lane(selected, *trials.lanes[choice.chosen]);
    else if (!why.empty()) selected.reason += "; " + why;
    for (const auto& lane : trials.lanes)
        if (lane && !lane->cache_reason.empty()) { selected.reason += "; " + lane->cache_reason; break; }
    report += selected.reason + "\n";
}

// Called before taking an operation lock or incrementing lane counters. No runtime
// call happens until the measured ledger pays for start-up. O(candidates).
bool admit_run(Op op, double count, std::string& why, const RunKey& key = {}, CallPrediction* prediction = nullptr) {
    if (prediction) *prediction = {};
    if (calibrating) return true;
    std::lock_guard<std::mutex> config(configuration_lock);
    if (!deferred_run) return true; // explicitly configured tests/calibration
    if (inherited_driver) { why = kForkReason; return false; }
    const auto index = static_cast<int>(op);
    if (run_feedback[index].stopped) { why = "cpu; measured device loss stopped this operation for this run"; return false; }
    auto& choice = run_choices[index];
    const auto found = run_markers[index].find(key);
    const MarkerHistory empty;
    const auto& history = found == run_markers[index].end() ? empty : found->second;
    auto saving_for = [&](const OperationCost& cost) {
        return cost.saving(count, history.estimate(count, cost.few_marker_ratio));
    };
    if (state(op).ok && choice.chosen >= 0) {
        const auto& cost = choice.costs[static_cast<size_t>(choice.chosen)];
        if (prediction) prediction->cpu_seconds = cost.cpu.seconds(count, history.estimate(count, cost.few_marker_ratio));
        return saving_for(cost) > 0;
    }
    int best = -1;
    double saving = 0;
    for (size_t i = 0; i < choice.costs.size(); ++i) {
        if (std::find(choice.rejected.begin(), choice.rejected.end(), i) != choice.rejected.end()) continue;
        const auto& cost = choice.costs[i];
        auto& ledger = run_payback[choice.identities[i].key()];
        const double gain = saving_for(cost);
        if (ledger.consider(gain, cost.startup) && gain > saving) {
            best = static_cast<int>(i);
            saving = gain;
        }
    }
    if (best < 0) { why = "cpu; measured savings have not repaid device start-up"; return false; }
    LaneState& lane = state(op);
    std::lock_guard<std::mutex> guard(lane.lock);
    const auto& identity = choice.identities[best];
    auto reject = [&] { choice.rejected.push_back(static_cast<size_t>(best)); return false; };
    if (!load_library(why)) return reject();
    const auto devices = every_device(lane);
    for (const auto& candidate : devices) {
        const auto actual = identify(lane, candidate);
        if (actual.key() != identity.key()) continue;
        std::map<cl::DeviceId, std::shared_ptr<DeviceSlot>> slots;
        for (Op other : {Op::Space, Op::Nets}) {
            const auto& current = state(other);
            if (current.slot) slots[current.slot->device] = current.slot;
        }
        const auto began = std::chrono::steady_clock::now();
        lane.slot = open_slot(candidate, actual, slots, why);
        lane.ok = lane.slot && set_up_device(lane, program_source(op), actual.build_options, why);
        if (!lane.ok) { clear_lane(lane); return reject(); }
        lane.counts.build_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        if (prediction) {
            const auto& cost = choice.costs[best];
            prediction->cpu_seconds = cost.cpu.seconds(count, history.estimate(count, cost.few_marker_ratio));
            prediction->startup_seconds = lane.counts.build_seconds;
        }
        choice.chosen = best;
        run_payback[identity.key()].opened = true;
        lane.reason = "measured run savings repaid start-up; " + identity.name;
        report += lane.reason + "\n";
        return true;
    }
    why = "cached device identity changed; explicit recalibration required";
    return reject();
}

}  // namespace

// Called after releasing delivery buffers. Configuration serializes ledger updates;
// a single completed losing call is the recent window, with ratio one as break-even.
void finish_run_call(Op op, const RunKey& key, double edges, double markers, double seconds, bool device, CallPrediction prediction) {
    if (calibrating || edges <= 0 || markers < 0 || !std::isfinite(seconds)) return;
    std::lock_guard<std::mutex> config(configuration_lock);
    if (!deferred_run || inherited_driver) return;
    const auto index = static_cast<int>(op);
    auto& histories = run_markers[index];
    const auto found = histories.find(key);
    const MarkerHistory empty;
    const auto& history = found == histories.end() ? empty : found->second;
    auto& feedback = run_feedback[index];
    const auto& choice = run_choices[index];
    if (device && choice.chosen >= 0) {
        const auto& cost = choice.costs[static_cast<size_t>(choice.chosen)];
        const double predicted = prediction.cpu_seconds >= 0 ? prediction.cpu_seconds :
            cost.cpu.seconds(edges, history.estimate(edges, cost.few_marker_ratio));
        const double measured = std::max(0.0, seconds - prediction.startup_seconds);
        std::ostringstream observed;
        observed << (op == Op::Space ? "space" : "nets") << ": last call predicted_cpu_s=" << predicted
                 << " measured_device_s=" << measured << " predicted_cpu_over_measured_device="
                 << (measured > 0 ? predicted / measured : 0) << " markers=" << markers << "\n";
        feedback.last_call = observed.str();
        if (measured > predicted) {
            feedback.stopped = true;
            report += std::string(op == Op::Space ? "space" : "nets") +
                ": cpu for remainder of run; last device call exceeded predicted CPU cost\n";
        }
    }
    if (key[1] && key[2]) histories[key].record(edges, markers);
}

// Automatic setup reads device evidence, then fits missing CPU costs in-process. No driver.
bool prepare_run(const std::string& selector, int threads, std::string& reason) {
    std::lock_guard<std::mutex> config(configuration_lock);
    if (inherited_driver) { reason = kForkReason; return false; }
    // Preserve explicit test/calibration setup and its deliberate override.
    if (configured && !deferred_run) { reason = report; return state().ok || state(Op::Nets).ok; }
    threads = threads > 0 ? threads : omp_get_max_threads();
    run_payback.clear();
    for (auto& history : run_markers) history.clear();
    run_feedback = {};
    deferred_run = true;
    report.clear();
    // CPU fitting runs while configuration is locked. Suppress call feedback and
    // permit counter snapshots here, exactly as for explicit calibration.
    struct CpuCalibrationScope {
        // Only this configuring thread runs the CPU reference calls. O(1).
        CpuCalibrationScope() { calibrating = true; }
        // Restore ordinary admission on every exit, including an exception. O(1).
        ~CpuCalibrationScope() { calibrating = false; }
    } scope;
    bool available = false;
    for (Op op : {Op::Space, Op::Nets}) {
        auto& choice = run_choices[static_cast<int>(op)];
        choice = cached_operation(op, program_source(op), cache_directory(), threads, selector);
        available |= choice.rejected.size() < choice.costs.size();
        report += choice.report + "\n";
    }
    reason = report;
    return available;
}

// Serialize configuration; trial work cannot be observed by other callers. An explicit
// selector overrides AUTO; only a failed GPU attempt may be retried with test CPU support.
// Cost: enumeration plus builds/calibration, or O(1) after configuration.
bool configure_ops(bool allow_cpu_device, const std::string& selector, int threads, std::string& reason) {
    std::lock_guard<std::mutex> config(configuration_lock);
    deferred_run = false;
    if (fork_registration != 0) { reason = "lane fork handler registration failed"; return false; }
    if (inherited_driver) {
        report = std::string("space: cpu; ") + kForkReason + "\nnets: cpu; " + kForkReason + "\n";
        reason = report;
        return false;
    }
    const char* any = std::getenv("DAVINCI_OPENCL_ANY_DEVICE");
    allow_cpu_device = allow_cpu_device || (any != nullptr && std::strcmp(any, "1") == 0);
    if (configured && (state(Op::Space).ok || state(Op::Nets).ok || configured_with_cpu || !allow_cpu_device)) {
        reason = report;
        return state(Op::Space).ok || state(Op::Nets).ok;
    }
    configured = true;
    configured_with_cpu = allow_cpu_device;
    report.clear();
    if (!load_library(reason)) {
        report = "space: cpu; " + reason + "\nnets: cpu; " + reason + "\n";
        reason = report;
        return false;
    }
    const auto all = every_device(state());
    std::vector<DeviceIdentity> identities;
    std::vector<std::size_t> matches;
    for (std::size_t i = 0; i < all.size(); ++i) {
        identities.push_back(identify(state(), all[i]));
        if (selector_matches(selector, identities.back())) matches.push_back(i);
    }
    if (matches.empty()) {
        reason = selector.empty() ? "no OpenCL device" : "selector '" + selector + "' names no OpenCL device";
        report = "space: cpu; " + reason + "\nnets: cpu; " + reason + "\n";
        reason = report;
        return false;
    }
    std::stable_sort(matches.begin(), matches.end(), [&](std::size_t a, std::size_t b) {
        return identities[a].gpu > identities[b].gpu;
    });
    struct CalibrationScope {
        // Mark only this thread as allowed to inspect private trial lanes. O(1).
        CalibrationScope() { calibrating = true; }
        // Restore public lookup even when calibration throws. O(1).
        ~CalibrationScope() { trial_lane = nullptr; calibrating = false; }
    } scope;
    std::map<cl::DeviceId, std::shared_ptr<DeviceSlot>> slots;
    threads = threads > 0 ? threads : omp_get_max_threads();
    for (Op op : {Op::Space, Op::Nets}) {
        try {
            configure_operation(op, all, identities, matches, !selector.empty() && matches.size() == 1,
                                allow_cpu_device, threads, slots);
        } catch (const std::exception& error) {
            trial_lane = nullptr;
            report += std::string(op == Op::Space ? "space" : "nets") + ": cpu; calibration failed: " + error.what() + "\n";
        }
    }
    reason = report;
    return state(Op::Space).ok || state(Op::Nets).ok;
}

// Configure with legacy defaults; forwards once to the per-operation chooser. O(configuration).
bool configure(bool allow_cpu_device, std::string& reason) {
    const char* selector = std::getenv("DAVINCI_OPENCL_DEVICE");
    return configure_ops(allow_cpu_device, selector == nullptr ? "" : selector, 0, reason);
}

// Read one operation's readiness. During calibration the trial is private to this thread. O(1).
bool ready(Op op) {
    std::unique_lock<std::mutex> config(configuration_lock, std::defer_lock);
    if (!calibrating) config.lock();
    if (deferred_run && !calibrating) {
        const auto& choice = run_choices[static_cast<int>(op)];
        for (size_t i = 0; i < choice.costs.size(); ++i)
            if (std::find(choice.rejected.begin(), choice.rejected.end(), i) == choice.rejected.end()) return true;
        return false;
    }
    LaneState& s = state(op);
    std::lock_guard<std::mutex> guard(s.lock);
    return s.ok;
}

// True when either operation has a device. O(1).
bool ready() { return ready(Op::Space) || ready(Op::Nets); }

// The operation's selected device, or cpu. O(description length).
std::string device_description(Op op) {
    std::lock_guard<std::mutex> config(configuration_lock);
    const LaneState& s = state(op);
    return s.ok ? s.slot->facts.description : "cpu";
}

// Preserve the single-device description when both operations share it. O(description length).
std::string device_description() {
    std::lock_guard<std::mutex> config(configuration_lock);
    const LaneState& a = state(Op::Space);
    const LaneState& b = state(Op::Nets);
    if (!a.ok && !b.ok) return {};
    if (a.ok && b.ok && a.slot == b.slot) return a.slot->facts.description;
    return "space: " + (a.ok ? a.slot->facts.description : "cpu") +
           "; nets: " + (b.ok ? b.slot->facts.description : "cpu");
}

// A consistent snapshot of both choice explanations. O(report length).
std::string choice_report() {
    std::lock_guard<std::mutex> guard(configuration_lock);
    if (inherited_driver) return std::string("space: cpu; ") + kForkReason + "\nnets: cpu; " + kForkReason + "\n";
    return report + run_feedback[0].last_call + run_feedback[1].last_call;
}

bool SelfAnswer::widen_rows_into(std::int64_t* destination, int threads) {
    const auto start = std::chrono::steady_clock::now();
    if (!hold.owns_lock() || row_count <= 0) {
        return row_count <= 0;
    }
    // the rows stream out of the device through the pinned halves, each chunk widened while
    // the next is on its way (the answer holds the lane, so its buffers are this call's)
    LaneState& s = state();
    const int team = std::max(threads, 1);
    // DAVINCI_LANE_FAIL_READ_BACK=1 (tests only): the read-back reports a device failure, so
    // the tests reach the caller's fall-back to the CPU pipeline (read at every call, as the
    // tests set it part-way through a process)
    const char* forced = std::getenv("DAVINCI_LANE_FAIL_READ_BACK");
    const bool fail_read_back = forced != nullptr && std::strcmp(forced, "1") == 0;
    source_edges.resize(static_cast<std::size_t>(row_count));
    auto widen_chunk = [&](std::int64_t begin, std::int64_t end, const char* from) {
        const auto* source = reinterpret_cast<const std::int32_t*>(from);
#pragma omp parallel for num_threads(team) schedule(static) if (end - begin > (1 << 14))
        for (std::int64_t row = begin; row < end; ++row) {
            const auto* in = source + 12 * (row - begin);
            std::copy_n(in, 10, destination + 10 * row);
            source_edges[static_cast<std::size_t>(row)] = {in[10], in[11]};
        }
    };
    const Int rc = fail_read_back ? cl::kOutOfResources : stream_from_device(s, s.rows.mem, row_count, 48, widen_chunk);
    widen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (rc != cl::kSuccess) {
        // the call was counted as answered when the device finished; it is the CPU's now
        --s.counts.calls;
        // A nonempty row stream necessarily contains device-decided subjects. Delivery
        // failure hands the entire call back, so it cannot certify device participation.
        --s.counts.device_decided_calls;
        ++s.counts.declined;
        ++s.counts.read_back_failures;
        s.counts.host_subjects -= host_subject_count;
        s.counts.device_markers -= row_count;
        s.counts.ordered_records -= ordered_records;
        return false;
    }
    return true;
}

void SelfAnswer::release() {
    if (hold.owns_lock()) {
        trim_device_buffers(state());
        hold.unlock();
    }
}

bool run_self_check(const SelfCheck& job, SelfAnswer& answer, std::string& reason) {
    answer.release();
    answer = SelfAnswer();
    if (!admit_run(Op::Space, static_cast<double>(job.edge_count), reason, job.run_key, &answer.prediction)) return false;
    LaneState& s = state();
    std::unique_lock<std::mutex> guard(s.lock);
    auto decline = [&](const std::string& why) {
        reason = why;
        ++s.counts.declined;
        answer = SelfAnswer();
        trim_device_buffers(s);  // a call declined part-way may have grown them
        return false;
    };
    if (!s.ok) {
        return decline(s.reason);
    }
    if (job.budget_bytes <= 0 || job.edge_count <= 0 || job.polygons <= 0) {
        return decline("nothing asked of the lane");
    }
    if (job.edge_count >= static_cast<std::int64_t>(1) << 31 || job.distance <= 0 || job.distance >= kWindow) {
        return decline("the check is outside the lane's sizes");
    }
    if (job.whole_edges) {
        // a whole-edge marker reaches past the strip near the subject's edges that a hollow
        // subject's CPU pool is gathered from, so its shields are the CPU pipeline's to choose
        return decline("whole-edge markers are shielded by the CPU pipeline");
    }
    for (std::int64_t p = 0; p < job.polygons; ++p) {
        const Box& b = job.boxes[p];
        if (b.xlo <= -kWindow || b.ylo <= -kWindow || b.xhi >= kWindow || b.yhi >= kWindow) {
            return decline("a coordinate lies outside the lane's +-2^29 window");
        }
    }
    std::string why;
    if (!run_on_device(s, job, answer, why)) {
        return decline(why);
    }
    ++s.counts.calls;
    if (job.polygons > answer.host_subject_count) ++s.counts.device_decided_calls;
    s.counts.host_subjects += answer.host_subject_count;
    s.counts.device_markers += answer.row_count;
    s.counts.ordered_records += answer.ordered_records;
    answer.hold = std::move(guard);  // the pinned rows stay the answer's until it lets go
    return true;
}

// Sum every public counter over both operation lanes. O(1); no active answer held by caller.
Counters counters() {
    LaneState& a = state(Op::Space);
    LaneState& b = state(Op::Nets);
    std::scoped_lock guard(a.lock, b.lock);
    Counters out;
    out.device_decided_calls = a.counts.device_decided_calls + b.counts.device_decided_calls;
    out.net_decided_joins = a.counts.net_decided_joins + b.counts.net_decided_joins;
    out.calls = a.counts.calls + b.counts.calls;
    out.declined = a.counts.declined + b.counts.declined;
    out.rejected_answers = rejected_answers[0].load() + rejected_answers[1].load();
    out.read_back_failures = a.counts.read_back_failures + b.counts.read_back_failures;
    out.host_subjects = a.counts.host_subjects + b.counts.host_subjects;
    out.device_markers = a.counts.device_markers + b.counts.device_markers;
    out.ordered_records = a.counts.ordered_records + b.counts.ordered_records;
    out.build_seconds = a.counts.build_seconds + b.counts.build_seconds;
    out.net_joins = a.counts.net_joins + b.counts.net_joins;
    out.net_undecided = a.counts.net_undecided + b.counts.net_undecided;
    out.net_host_queries = a.counts.net_host_queries + b.counts.net_host_queries;
    return out;
}

namespace {
std::atomic<WarningHandler> warning_handler{nullptr};
}

// Register the interface logger; the pointer remains valid for the loaded engine image. O(1).
void set_warning_handler(WarningHandler handler) { warning_handler.store(handler); }

// A rejected delivery is an engine defect, even though recomputation recovers its answer.
// Update only this lane's counter, release its lock, then enter the logger. O(message).
void reject_answer(Op op, const std::string& operation, std::int64_t rows, std::int64_t unmatched) {
    std::string device;
    {
        auto& lane = state(op);
        std::lock_guard<std::mutex> guard(lane.lock);
        ++rejected_answers[static_cast<int>(op)];
        device = lane.slot ? lane.slot->facts.description : "cpu";
    }
    const std::string message = "device answer rejected: " + operation + " on " + device + ": " +
        std::to_string(rows) + " device rows, " + std::to_string(unmatched) +
        " not produced by the CPU traversal -- recomputed on the CPU; please report this";
    if (const auto handler = warning_handler.load()) handler(message);
    else std::fprintf(stderr, "[davinci] WARNING: %s\n", message.c_str());
}

// ------------------------------------------------------------------ the nets' join

namespace {

// The launch parameters of one nets' join, field for field the kernels' `NetParams`.
struct NetParams {
    std::int64_t query_base, n_query, tree_base, n_tree, same;
    std::int64_t gx0, gy0, cs, nx, ny;
    std::int64_t pair_capacity, back_capacity, max_walk, max_product;
    std::int64_t wide_cells, n_wide;
};
static_assert(sizeof(NetParams) == 16 * 8, "the nets' launch parameters are 8-byte fields only");

// A tree ring whose box meets more cells than this is WIDE: kept out of the grid and tested by
// every query ring directly -- as long as there are at most kNetMaxWide of them (else none is).
constexpr std::int64_t kNetWideCells = 256;
constexpr std::size_t kNetMaxWide = 1024;

// A query ring whose box meets more cells of the tree's grid than this is searched by the
// host (its box tree), so no work-item walks a large part of the grid.
constexpr std::int64_t kNetMaxWalkCells = 4096;
// A ring pair whose exact test walks more edge pairs than this (m x n) is decided by the
// host, which indexes a large ring's edges; the device walks every edge of both rings.
constexpr std::int64_t kNetMaxEdgePairs = static_cast<std::int64_t>(1) << 14;

// The grid of one join's tree rings: its origin, cell size and shape, the cells listed over
// all rings, and the wide rings kept out of it (`wide`, local numbers; p.wide_cells and
// p.n_wide set). False when the tree side holds no ring with vertices.
// Cell size: twice the median box side of a sample of the rings (so most rings meet at most
// four cells), doubled until the grid has at most about four cells per ring (and 2^22).
// O(n_tree) on the OpenMP team; the sample sort is O(4096 log 4096).
bool plan_net_grid(const NetStack& stack, std::uint32_t tree_base, std::uint32_t n_tree, NetParams& p,
                   std::int64_t& entries, std::vector<std::int32_t>& wide) {
    const std::int32_t* b = stack.boxes + 4 * static_cast<std::size_t>(tree_base);
    std::int64_t xlo = INT64_MAX, ylo = INT64_MAX, xhi = INT64_MIN, yhi = INT64_MIN;
#pragma omp parallel for schedule(static) reduction(min : xlo, ylo) reduction(max : xhi, yhi) if (n_tree > 65536)
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(n_tree); ++r) {
        const std::int32_t* box = b + 4 * r;
        if (box[0] > box[2]) {
            continue;
        }
        xlo = std::min<std::int64_t>(xlo, box[0]);
        ylo = std::min<std::int64_t>(ylo, box[1]);
        xhi = std::max<std::int64_t>(xhi, box[2]);
        yhi = std::max<std::int64_t>(yhi, box[3]);
    }
    if (xlo > xhi) {
        return false;
    }
    std::vector<std::int64_t> sides;
    const std::int64_t step = std::max<std::int64_t>(1, static_cast<std::int64_t>(n_tree) / 4096);
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(n_tree); r += step) {
        const std::int32_t* box = b + 4 * r;
        if (box[0] <= box[2]) {
            sides.push_back(std::max<std::int64_t>(box[2] - box[0], box[3] - box[1]) + 1);
        }
    }
    std::int64_t cs = 1;
    if (!sides.empty()) {
        std::nth_element(sides.begin(), sides.begin() + sides.size() / 2, sides.end());
        cs = std::max<std::int64_t>(1, 2 * sides[sides.size() / 2]);
    }
    const std::int64_t max_cells = std::min<std::int64_t>(4 * static_cast<std::int64_t>(n_tree) + 64,
                                                          static_cast<std::int64_t>(1) << 22);
    std::int64_t nx = 1, ny = 1;
    while (true) {
        nx = (xhi - xlo) / cs + 1;
        ny = (yhi - ylo) / cs + 1;
        if (nx * ny <= max_cells) {
            break;
        }
        cs *= 2;
    }
    p.gx0 = xlo;
    p.gy0 = ylo;
    p.cs = cs;
    p.nx = nx;
    p.ny = ny;
    // the cells each ring meets, as the device's cell_of clamps them
    auto cells_of = [&](const std::int32_t* box) {
        const std::int64_t columns = std::min((box[2] - xlo) / cs, nx - 1) - std::min((box[0] - xlo) / cs, nx - 1) + 1;
        const std::int64_t rows = std::min((box[3] - ylo) / cs, ny - 1) - std::min((box[1] - ylo) / cs, ny - 1) + 1;
        return columns * rows;
    };
    // the wide rings, while they are few enough to be tested by every query ring
    wide.clear();
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(n_tree) && wide.size() <= kNetMaxWide; ++r) {
        const std::int32_t* box = b + 4 * r;
        if (box[0] <= box[2] && cells_of(box) > kNetWideCells) {
            wide.push_back(static_cast<std::int32_t>(r));
        }
    }
    if (wide.size() > kNetMaxWide) {
        wide.clear();
    }
    p.wide_cells = wide.empty() ? 0 : kNetWideCells;
    p.n_wide = static_cast<std::int64_t>(wide.size());
    // the entries the device will make, counted in 64 bits (the device counts in 32)
    std::int64_t total = 0;
    const std::int64_t limit = p.wide_cells;
#pragma omp parallel for schedule(static) reduction(+ : total) if (n_tree > 65536)
    for (std::int64_t r = 0; r < static_cast<std::int64_t>(n_tree); ++r) {
        const std::int32_t* box = b + 4 * r;
        if (box[0] > box[2]) {
            continue;
        }
        const std::int64_t cells = cells_of(box);
        total += limit != 0 && cells > limit ? 0 : cells;
    }
    entries = total;
    return true;
}

}  // namespace

bool NetSession::open(const NetStack& stack, std::string& reason) {
    close();
    if (!admit_run(Op::Nets, static_cast<double>(stack.rings), reason, {}, &prediction)) return false;
    LaneState& s = state(Op::Nets);
    std::unique_lock<std::mutex> guard(s.lock);
    auto decline = [&](const std::string& why) {
        reason = why;
        trim_device_buffers(s);
        return false;
    };
    if (!s.ok) {
        return decline(s.reason);
    }
    if (stack.vertices >= (static_cast<std::uint64_t>(1) << 31) || stack.rings >= (static_cast<std::uint64_t>(1) << 31)) {
        return decline("the stack is past the device join's 2^31 vertices or rings");
    }
    if (4 * kStageBytes > static_cast<std::size_t>(std::max<std::int64_t>(stack.budget_bytes, 0))) {
        return decline("the host budget cannot pin the transfer buffers");
    }
    const std::size_t device_room = static_cast<std::size_t>(s.slot->facts.global_bytes / 4 * 3);
    const std::size_t band_bytes = static_cast<std::size_t>(stack.banded) * 20 +
                                   static_cast<std::size_t>(stack.band_start_count + stack.band_edge_count) * 4;
    const std::size_t stack_bytes =
        static_cast<std::size_t>(stack.vertices) * 8 + static_cast<std::size_t>(stack.rings) * 28 + band_bytes;
    if (stack_bytes > device_room / 2) {
        return decline("the stack does not fit half the device's memory");
    }
    if (stack.band_start_count >= (static_cast<std::uint64_t>(1) << 31) ||
        stack.band_edge_count >= (static_cast<std::uint64_t>(1) << 31)) {
        return decline("the stack's edge bands are past 2^31 entries");
    }
    const std::size_t n_rings = static_cast<std::size_t>(std::max<std::uint64_t>(stack.rings, 1));
    if (!ensure_device(s, s.net_vertices, static_cast<std::size_t>(std::max<std::uint64_t>(stack.vertices, 1)) * 8) ||
        !ensure_device(s, s.net_first, n_rings * 4) || !ensure_device(s, s.net_counts, n_rings * 4) ||
        !ensure_device(s, s.net_boxes, n_rings * 16) || !ensure_device(s, s.net_counters, 3 * 8) ||
        !ensure_device(s, s.net_band_slot, n_rings * 4) ||
        !ensure_device(s, s.net_band_meta, static_cast<std::size_t>(stack.banded + 1) * 16) ||
        !ensure_device(s, s.net_band_height, static_cast<std::size_t>(stack.banded + 1) * 4) ||
        !ensure_device(s, s.net_band_starts, static_cast<std::size_t>(stack.band_start_count + 1) * 4) ||
        !ensure_device(s, s.net_band_edges, static_cast<std::size_t>(stack.band_edge_count + 1) * 4) ||
        !ensure_pinned(s, s.upload, 2 * kStageBytes) || !ensure_pinned(s, s.download, 2 * kStageBytes)) {
        return decline("device or pinned host memory exhausted");
    }
    // the stack, a chunk at a time through the pinned halves: vertices narrowed by the caller,
    // the ring columns copied
    Int rc = stream_to_device(s, s.net_vertices.mem, static_cast<std::int64_t>(stack.vertices), 8,
                              [&](std::int64_t begin, std::int64_t end, char* to) {
                                  stack.fill_vertices(static_cast<std::uint64_t>(begin), static_cast<std::uint64_t>(end),
                                                      reinterpret_cast<std::int32_t*>(to));
                              });
    auto copy_items = [&](cl::Mem target, const void* from, std::uint64_t items, std::size_t item_bytes) {
        return stream_to_device(s, target, static_cast<std::int64_t>(items), item_bytes,
                                [&](std::int64_t begin, std::int64_t end, char* to) {
                                    std::memcpy(to, static_cast<const char*>(from) + begin * item_bytes,
                                                static_cast<std::size_t>(end - begin) * item_bytes);
                                });
    };
    if (rc == cl::kSuccess) rc = copy_items(s.net_first.mem, stack.first, stack.rings, 4);
    if (rc == cl::kSuccess) rc = copy_items(s.net_counts.mem, stack.count, stack.rings, 4);
    if (rc == cl::kSuccess) rc = copy_items(s.net_boxes.mem, stack.boxes, stack.rings, 16);
    if (rc == cl::kSuccess) rc = copy_items(s.net_band_slot.mem, stack.band_slot, stack.rings, 4);
    if (rc == cl::kSuccess) rc = copy_items(s.net_band_meta.mem, stack.band_meta, stack.banded, 16);
    if (rc == cl::kSuccess) rc = copy_items(s.net_band_height.mem, stack.band_height, stack.banded, 4);
    if (rc == cl::kSuccess) rc = copy_items(s.net_band_starts.mem, stack.band_starts, stack.band_start_count, 4);
    if (rc == cl::kSuccess) rc = copy_items(s.net_band_edges.mem, stack.band_edges, stack.band_edge_count, 4);
    if (rc != cl::kSuccess) {
        return decline("copying the stack to the device failed (" + std::to_string(rc) + ")");
    }
    stack_ = &stack;
    hold_ = std::move(guard);
    return true;
}

bool NetSession::join(std::uint32_t query_base, std::uint32_t n_query, std::uint32_t tree_base, std::uint32_t n_tree,
                      bool same, NetJoinAnswer& answer, std::string& reason) {
    answer = NetJoinAnswer();
    if (!hold_.owns_lock() || stack_ == nullptr) {
        reason = "the session is not open";
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    LaneState& s = state(Op::Nets);
    const cl::Api& api = s.api;
    const cl::CommandQueue q = s.slot->queue;
    NetParams p{};
    p.query_base = query_base;
    p.n_query = n_query;
    p.tree_base = tree_base;
    p.n_tree = n_tree;
    p.same = same ? 1 : 0;
    p.max_walk = kNetMaxWalkCells;
    p.max_product = kNetMaxEdgePairs;
    std::int64_t entries = 0;
    std::vector<std::int32_t> wide;
    if (n_query == 0 || n_tree == 0 || !plan_net_grid(*stack_, tree_base, n_tree, p, entries, wide)) {
        return true;  // nothing on one side: no pair
    }
    const std::int64_t n_cells = p.nx * p.ny;
    const std::size_t device_room = static_cast<std::size_t>(s.slot->facts.global_bytes / 4 * 3);
    const std::size_t held = s.net_vertices.bytes + s.net_first.bytes + s.net_counts.bytes + s.net_boxes.bytes;
    const std::size_t grid_bytes = static_cast<std::size_t>(n_cells + 1) * 8 + static_cast<std::size_t>(entries) * 4;
    if (entries > INT_MAX || held + grid_bytes > device_room) {
        reason = "the join's grid does not fit the device's budgets";
        return false;
    }
    const std::size_t counts_bytes = static_cast<std::size_t>(n_cells + 1) * 4;
    if (!ensure_device(s, s.cell_counts, counts_bytes) || !ensure_device(s, s.cell_fill, counts_bytes) ||
        !ensure_device(s, s.block_sums, static_cast<std::size_t>(scan_block_count(s, n_cells + 1)) * 4) ||
        !ensure_device(s, s.cell_items, static_cast<std::size_t>(std::max<std::int64_t>(entries, 1)) * 4) ||
        !ensure_device(s, s.net_wide, (wide.size() + 1) * 4) || !ensure_device(s, s.net_counters, 3 * 8)) {
        reason = "device memory exhausted";
        return false;
    }
    // THE GRID: count, prefix sum, fill; the wide rings listed apart
    const cl::Int zero32 = 0;
    Int rc = cl::kSuccess;
    if (!wide.empty())
        rc = api.EnqueueWriteBuffer(q, s.net_wide.mem, 1, 0, wide.size() * 4, wide.data(), 0, nullptr, nullptr);
    if (rc == cl::kSuccess) rc = api.EnqueueFillBuffer(q, s.cell_counts.mem, &zero32, 4, 0, counts_bytes, 0, nullptr, nullptr);
    if (rc == cl::kSuccess) rc = api.EnqueueFillBuffer(q, s.cell_fill.mem, &zero32, 4, 0, counts_bytes, 0, nullptr, nullptr);
    if (rc == cl::kSuccess) rc = set_arguments(s, s.net_count.kernel, {s.net_boxes.mem, s.cell_counts.mem}, p);
    if (rc == cl::kSuccess) rc = launch_over(s, s.net_count, n_tree);
    if (rc == cl::kSuccess) rc = prefix_sum(s, s.cell_counts.mem, s.block_sums.mem, n_cells + 1);
    if (rc == cl::kSuccess)
        rc = set_arguments(s, s.net_fill.kernel, {s.net_boxes.mem, s.cell_counts.mem, s.cell_fill.mem, s.cell_items.mem},
                           p);
    if (rc == cl::kSuccess) rc = launch_over(s, s.net_fill, n_tree);
    // DAVINCI_NETS_LANE_TRACE (development only): the grid is waited for, so its time is its own
    static const bool traced = std::getenv("DAVINCI_NETS_LANE_TRACE") != nullptr;
    auto seconds_since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    };
    if (traced && rc == cl::kSuccess) rc = api.Finish(q);
    answer.grid_s = seconds_since(start);
    auto step = std::chrono::steady_clock::now();
    // THE CANDIDATES (pass 3) AND THEIR EXACT TESTS (pass 4) back to back, with ONE read of the
    // three counters after both (candidates, host rows, touching pairs): room for four
    // candidates per query ring at first (or what earlier joins grew the buffers to); a join
    // that finds more runs both passes again with room for all
    const std::size_t counter_bytes = s.slot->facts.counter64 ? 8 : 4;
    const std::uint64_t saturated = s.slot->facts.counter64 ? ~0ULL : 0xFFFFFFFFULL;
    const std::uint64_t zero64 = 0;
    std::int64_t candidate_capacity = std::max<std::int64_t>(
        {4 * static_cast<std::int64_t>(n_query), 65536, static_cast<std::int64_t>(s.net_candidates_out.bytes / 8)});
    std::int64_t back_capacity =
        std::max<std::int64_t>({static_cast<std::int64_t>(n_query) / 16, 4096, static_cast<std::int64_t>(s.net_back.bytes / 8)});
    std::uint64_t counted[3] = {0, 0, 0};  // candidates, host rows, touching pairs (counter_t each)
    std::uint64_t candidates = 0, back_found = 0, found = 0;
    for (int round = 0; round < 2 && rc == cl::kSuccess; ++round) {
        // the candidates, then as many pair slots (pass 4 keeps at most every candidate)
        if (held + grid_bytes + static_cast<std::size_t>(2 * candidate_capacity + back_capacity) * 8 > device_room ||
            !ensure_device(s, s.net_candidates_out, static_cast<std::size_t>(candidate_capacity) * 8) ||
            !ensure_device(s, s.net_pairs_out, static_cast<std::size_t>(candidate_capacity) * 8) ||
            !ensure_device(s, s.net_back, static_cast<std::size_t>(back_capacity) * 8)) {
            reason = "the join's candidates do not fit the device's memory";
            return false;
        }
        p.pair_capacity = candidate_capacity;
        p.back_capacity = back_capacity;
        rc = api.EnqueueFillBuffer(q, s.net_counters.mem, &zero64, 8, 0, 3 * 8, 0, nullptr, nullptr);
        if (rc == cl::kSuccess)
            rc = set_arguments(s, s.net_candidates.kernel,
                               {s.net_counts.mem, s.net_boxes.mem, s.net_band_slot.mem, s.cell_counts.mem,
                                s.cell_items.mem, s.net_wide.mem, s.net_candidates_out.mem, s.net_back.mem,
                                s.net_counters.mem},
                               p);
        if (rc == cl::kSuccess) rc = launch_over(s, s.net_candidates, n_query);
        if (rc == cl::kSuccess)
            rc = set_arguments(s, s.net_decide.kernel,
                               {s.net_vertices.mem, s.net_first.mem, s.net_counts.mem, s.net_boxes.mem,
                                s.net_band_slot.mem, s.net_band_meta.mem, s.net_band_height.mem, s.net_band_starts.mem,
                                s.net_band_edges.mem, s.net_candidates_out.mem, s.net_pairs_out.mem,
                                s.net_counters.mem},
                               p);
        if (rc == cl::kSuccess) rc = launch_over(s, s.net_decide, candidate_capacity);
        if (rc == cl::kSuccess)
            rc = api.EnqueueReadBuffer(q, s.net_counters.mem, 1, 0, 3 * counter_bytes, counted, 0, nullptr, nullptr);
        if (rc != cl::kSuccess) {
            break;
        }
        // the counters are counter_t wide: three 64-bit values, or three 32-bit ones packed
        if (counter_bytes == 8) {
            candidates = counted[0], back_found = counted[1], found = counted[2];
        } else {
            const auto* narrow = reinterpret_cast<const std::uint32_t*>(counted);
            candidates = narrow[0], back_found = narrow[1], found = narrow[2];
        }
        if (static_cast<std::int64_t>(candidates) <= candidate_capacity &&
            static_cast<std::int64_t>(back_found) <= back_capacity) {
            break;
        }
        if (candidates == saturated || back_found == saturated) {
            reason = "the join's candidate count passed the device's counter";
            return false;
        }
        candidate_capacity = std::max(candidate_capacity, static_cast<std::int64_t>(candidates));
        back_capacity = std::max(back_capacity, static_cast<std::int64_t>(back_found));
    }
    if (rc != cl::kSuccess) {
        reason = "the nets' kernels failed (" + std::to_string(rc) + ")";
        return false;
    }
    if (static_cast<std::int64_t>(candidates) > candidate_capacity ||
        static_cast<std::int64_t>(back_found) > back_capacity || found > candidates) {
        reason = "the join's counts did not settle";
        return false;
    }
    answer.candidates_s = seconds_since(step);  // both passes
    answer.candidates = candidates;
    step = std::chrono::steady_clock::now();
    // THE ANSWER: two uint32 ring numbers per row, read straight into the answer's vectors
    static_assert(sizeof(std::pair<std::uint32_t, std::uint32_t>) == 8, "a pair row is two uint32");
    answer.touching.resize(static_cast<std::size_t>(found));
    std::vector<std::pair<std::uint32_t, std::uint32_t>> back(static_cast<std::size_t>(back_found));
    if (found > 0)
        rc = api.EnqueueReadBuffer(q, s.net_pairs_out.mem, 1, 0, static_cast<std::size_t>(found) * 8, answer.touching.data(),
                                   0, nullptr, nullptr);
    if (rc == cl::kSuccess && back_found > 0)
        rc = api.EnqueueReadBuffer(q, s.net_back.mem, 1, 0, static_cast<std::size_t>(back_found) * 8, back.data(), 0, nullptr,
                                   nullptr);
    if (rc != cl::kSuccess) {
        answer = NetJoinAnswer();
        reason = "reading the join's pairs back failed (" + std::to_string(rc) + ")";
        return false;
    }
    for (const auto& row : back) {
        if (row.second == 0xFFFFFFFFu) {
            answer.host_queries.push_back(row.first);
        } else {
            answer.undecided.push_back(row);
        }
    }
    // Tests may force every n-th query back; remove its device rows to preserve exact merging.
    if (const char* every = std::getenv("DAVINCI_LANE_NET_HAND_BACK"); every && std::atoll(every) > 0) {
        const auto stride = static_cast<std::uint64_t>(std::atoll(every));
        std::set<std::uint32_t> host(answer.host_queries.begin(), answer.host_queries.end());
        for (std::uint64_t i = 0; i < n_query; i += stride) host.insert(query_base + static_cast<std::uint32_t>(i));
        answer.host_queries.assign(host.begin(), host.end());
        const auto handed_back = [&](const auto& pair) { return host.count(pair.first) != 0; };
        answer.touching.erase(std::remove_if(answer.touching.begin(), answer.touching.end(), handed_back), answer.touching.end());
        answer.undecided.erase(std::remove_if(answer.undecided.begin(), answer.undecided.end(), handed_back), answer.undecided.end());
    }
    std::set<std::uint32_t> unresolved(answer.host_queries.begin(), answer.host_queries.end());
    for (const auto& pair : answer.undecided) unresolved.insert(pair.first);
    // A fully decided query also proves a negative answer (no candidates/pairs).
    if (answer.host_queries.size() < n_query && (unresolved.size() < n_query || !answer.touching.empty()))
        ++s.counts.net_decided_joins;
    ++s.counts.net_joins;
    s.counts.net_undecided += static_cast<std::int64_t>(answer.undecided.size());
    s.counts.net_host_queries += static_cast<std::int64_t>(answer.host_queries.size());
    answer.read_s = seconds_since(step);
    answer.seconds = seconds_since(start);
    return true;
}

void NetSession::close() {
    if (hold_.owns_lock()) {
        trim_device_buffers(state(Op::Nets));
        hold_.unlock();
    }
    stack_ = nullptr;
}

}  // namespace davinci::checks::lane
