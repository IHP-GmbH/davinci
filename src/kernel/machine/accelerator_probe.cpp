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

// THE ACCELERATOR HALF OF THE MACHINE PROBE: every device each installed compute API
// enumerates.
//
// Each API is reached through its loader library, opened with dlopen and read with dlsym, so
// the engine neither builds nor links against any vendor SDK, and a machine without an API
// simply records it as absent. Only the enumeration and property queries of each API are
// declared here, with the C types and constant values the APIs' published specifications
// give them; a structure a driver fills is handed over inside a larger zeroed buffer, so a
// driver that writes a newer, longer layout cannot write past it. What each API reports:
//
//   OpenCL      the platforms' devices: type, memory, compute units, clock, fp64 / int64,
//               unified memory, PCI address where an extension gives it
//   Level Zero  GPUs AND NPUs (Intel's oneAPI runtime; the NPU's driver is reached only here
//               or through OpenVINO): type, PCI device id, memory, EU count
//   CUDA        the driver API's devices: memory, multiprocessors, clock, compute capability,
//               PCI address
//   Vulkan      the physical devices: type, PCI ids, device-local memory, shaderInt64 /
//               shaderFloat64
//   OpenVINO    the inference runtime's devices ("CPU", "GPU.n", "NPU"), by its C API

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <limits>

#include "checks/lane/opencl_api.hpp"
#include "machine/machine_profile.hpp"
#include "machine/probe_detail.hpp"
#include "machine/isolated_call.hpp"
#include "machine/helper_protocol.hpp"

namespace davinci::machine::detail {

namespace {

// Bound optional discovery before allocating or consuming any driver result.
void require_probe(bool valid) {
    if (!valid) throw std::runtime_error("invalid or failed enumeration result");
}
// The maximum number of platforms, drivers or devices accepted in one enumeration.
constexpr std::uint32_t kProbeCount = 256;

// A zeroed, 16-byte-aligned scratch buffer a driver may fill.
struct alignas(16) Scratch {
    unsigned char bytes[4096];
    // Zero every property byte before passing the buffer to an optional runtime.
    Scratch() { std::memset(bytes, 0, sizeof(bytes)); }
};

// Copy a typed property from aligned scratch storage without aliasing its bytes.
template <typename T>
T read_at(const Scratch& scratch, std::size_t offset) {
    T value{};
    std::memcpy(&value, scratch.bytes + offset, sizeof(T));
    return value;
}

// Extract at most the supplied number of bytes, stopping at the first terminator.
std::string text_at(const Scratch& scratch, std::size_t offset, std::size_t limit) {
    const char* start = reinterpret_cast<const char*>(scratch.bytes + offset);
    return std::string(start, ::strnlen(start, limit));
}

// Loads every symbol in `names` into the matching `slots`; false (status Failed) when one is
// missing.
bool take_all(void* handle, std::initializer_list<std::pair<const char*, void**>> wanted, ApiStatus& status) {
    for (const auto& [name, slot] : wanted) {
        if (!take_symbol(handle, name, *slot)) {
            status.state = ApiState::Failed;
            status.reason = std::string("the loader lacks ") + name;
            return false;
        }
    }
    return true;
}

// Runs `body` with the loader of `api` open, timing it into one ApiStatus appended to `apis`.
template <typename Body>
void with_library(const std::string& api, const std::vector<std::string>& names, const ProbeOptions& options,
                  std::vector<ApiStatus>& apis, std::vector<AcceleratorRecord>& records, Body body) {
    ApiStatus status;
    status.api = api;
    const double began = now_seconds();
    Library library;
    const auto begin = records.size();
    try {
    if (open_library(api, names, options, library, status)) {
        body(library.handle, status);
        // The libraries stay loaded: closing a GPU runtime's loader while its driver threads
        // live is unsafe on several drivers, and a later user (the OpenCL lane) loads the
        // same library anyway.
    }
    } catch (const std::exception& e) {
        records.resize(begin);
        status.state = ApiState::Failed;
        status.devices = 0;
        status.reason = e.what();
    } catch (...) {
        records.resize(begin);
        status.state = ApiState::Failed;
        status.devices = 0;
        status.reason = "optional enumeration failed";
    }
    if (status.state == ApiState::Failed) { records.resize(begin); status.devices = 0; }
    status.seconds = now_seconds() - began;
    apis.push_back(status);
}

// ------------------------------------------------------------------ OpenCL

namespace ocl {
using namespace davinci::checks::lane::cl;
constexpr Uint kDeviceVendorId = 0x1001;
constexpr Uint kDeviceMaxClockFrequency = 0x100C;
constexpr Uint kDeviceDoubleFpConfig = 0x1032;
constexpr Uint kDeviceProfile = 0x102E;
constexpr Uint kPlatformVendor = 0x0903;
constexpr Uint kDevicePciBusInfoKhr = 0x410F;  // cl_khr_pci_bus_info: four cl_uint
constexpr Uint kDevicePciBusIdNv = 0x4008;      // cl_nv_device_attribute_query
constexpr Uint kDevicePciSlotIdNv = 0x4009;
constexpr Uint kDevicePciDomainIdNv = 0x400A;
constexpr Uint kDeviceComputeCapabilityMajorNv = 0x4000;
constexpr Uint kDeviceComputeCapabilityMinorNv = 0x4001;
constexpr Uint kDeviceWarpSizeNv = 0x4003;
// the launch facts (OpenCL 1.2): size_t, cl_ulong, then cl_uint widths
constexpr Uint kDevicePreferredVectorWidthInt = 0x1008;
constexpr Uint kDevicePreferredVectorWidthLong = 0x1009;
constexpr Uint kDeviceNativeVectorWidthInt = 0x1038;
constexpr Uint kDeviceNativeVectorWidthLong = 0x1039;
}  // namespace ocl

}  // namespace

// Enumerate a bounded set; failed statuses discard every partial record from this API.
void local_enumerate_opencl(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                      std::vector<AcceleratorRecord>& records) {
    with_library("opencl", {"libOpenCL.so.1", "libOpenCL.so"}, options, apis, records, [&](void* handle, ApiStatus& status) {
        ocl::Int (*get_platforms)(ocl::Uint, ocl::PlatformId*, ocl::Uint*) = nullptr;
        ocl::Int (*platform_info)(ocl::PlatformId, ocl::Uint, std::size_t, void*, std::size_t*) = nullptr;
        ocl::Int (*get_devices)(ocl::PlatformId, ocl::Bitfield, ocl::Uint, ocl::DeviceId*, ocl::Uint*) = nullptr;
        ocl::Int (*device_info)(ocl::DeviceId, ocl::Uint, std::size_t, void*, std::size_t*) = nullptr;
        if (!take_all(handle,
                      {{"clGetPlatformIDs", reinterpret_cast<void**>(&get_platforms)},
                       {"clGetPlatformInfo", reinterpret_cast<void**>(&platform_info)},
                       {"clGetDeviceIDs", reinterpret_cast<void**>(&get_devices)},
                       {"clGetDeviceInfo", reinterpret_cast<void**>(&device_info)}},
                      status)) {
            return;
        }
        ocl::Uint platform_count = 0;
        const ocl::Int listed = get_platforms(0, nullptr, &platform_count);
        require_probe(listed == ocl::kSuccess || listed == -1001);
        require_probe(platform_count <= kProbeCount);
        // -1001 (no ICD found) means a loader without any installed implementation.
        if (listed != ocl::kSuccess || platform_count == 0) {
            status.state = ApiState::Ok;
            status.reason = listed == ocl::kSuccess ? "no platform" : "no platform (error " + std::to_string(listed) + ")";
            return;
        }
        std::vector<ocl::PlatformId> platforms(platform_count);
        ocl::Uint returned_platforms = platform_count;
        require_probe(get_platforms(platform_count, platforms.data(), &returned_platforms) == ocl::kSuccess &&
                      returned_platforms <= platform_count);
        platform_count = returned_platforms;
        const auto platform_text = [&](ocl::PlatformId p, ocl::Uint what) {
            Scratch s;
            require_probe(p && platform_info(p, what, sizeof(s.bytes) - 1, s.bytes, nullptr) == ocl::kSuccess);
            return text_at(s, 0, sizeof(s.bytes) - 1);
        };
        const auto device_text = [&](ocl::DeviceId d, ocl::Uint what) {
            Scratch s;
            require_probe(d && device_info(d, what, sizeof(s.bytes) - 1, s.bytes, nullptr) == ocl::kSuccess);
            return text_at(s, 0, sizeof(s.bytes) - 1);
        };
        const auto device_number = [&](ocl::DeviceId d, ocl::Uint what, std::size_t width) -> std::uint64_t {
            Scratch s;
            if (device_info(d, what, width, s.bytes, nullptr) != ocl::kSuccess) {
                if (what == ocl::kDeviceDoubleFpConfig) return 0;
                throw std::runtime_error("required device property failed");
            }
            return width == 8 ? read_at<std::uint64_t>(s, 0) : read_at<std::uint32_t>(s, 0);
        };
        // a property an implementation may not answer (an older or partial one): 0 then
        const auto optional_number = [&](ocl::DeviceId d, ocl::Uint what, std::size_t width) -> std::uint64_t {
            Scratch s;
            if (device_info(d, what, width, s.bytes, nullptr) != ocl::kSuccess) return 0;
            return width == 8 ? read_at<std::uint64_t>(s, 0) : read_at<std::uint32_t>(s, 0);
        };
        std::vector<std::string> versions;
        for (ocl::Uint p = 0; p < platform_count; ++p) {
            versions.push_back(platform_text(platforms[p], ocl::kPlatformVersion));
            ocl::Uint device_count = 0;
            const auto device_status = get_devices(platforms[p], ocl::kDeviceTypeAll, 0, nullptr, &device_count);
            if (device_status == -1) continue;
            require_probe(device_status == ocl::kSuccess && device_count <= kProbeCount);
            if (!device_count) continue;
            std::vector<ocl::DeviceId> devices(device_count);
            ocl::Uint returned_devices = device_count;
            require_probe(get_devices(platforms[p], ocl::kDeviceTypeAll, device_count, devices.data(), &returned_devices) == ocl::kSuccess && returned_devices <= device_count);
            device_count = returned_devices;
            for (ocl::Uint d = 0; d < device_count; ++d) {
                const ocl::DeviceId device = devices[d];
                AcceleratorRecord record;
                record.api = "opencl";
                record.platform_name = platform_text(platforms[p], 0x0902);  // CL_PLATFORM_NAME
                record.runtime_platform = p;
                record.runtime_device = d;
                record.name = device_text(device, ocl::kDeviceName);
                record.vendor = device_text(device, ocl::kDeviceVendor);
                if (record.vendor.empty()) {
                    record.vendor = platform_text(platforms[p], ocl::kPlatformVendor);
                }
                record.vendor_id = static_cast<std::uint32_t>(device_number(device, ocl::kDeviceVendorId, 4));
                record.driver_version = device_text(device, ocl::kDriverVersion);
                record.api_version = device_text(device, ocl::kDeviceVersion);
                record.memory_bytes = static_cast<std::int64_t>(device_number(device, ocl::kDeviceGlobalMemSize, 8));
                record.max_alloc_bytes =
                    static_cast<std::int64_t>(device_number(device, ocl::kDeviceMaxMemAllocSize, 8));
                record.compute_units = static_cast<int>(device_number(device, ocl::kDeviceMaxComputeUnits, 4));
                record.clock_mhz = static_cast<int>(device_number(device, ocl::kDeviceMaxClockFrequency, 4));
                record.unified_memory = device_number(device, ocl::kDeviceHostUnifiedMemory, 4) != 0;
                const std::string extensions = " " + device_text(device, ocl::kDeviceExtensions) + " ";
                record.fp64_ok = extensions.find(" cl_khr_fp64 ") != std::string::npos ||
                                 device_number(device, ocl::kDeviceDoubleFpConfig, 8) != 0;
                // 64-bit integers are part of the full profile; the embedded one needs an extension.
                record.int64_ok = device_text(device, ocl::kDeviceProfile) == "FULL_PROFILE" ||
                                  extensions.find(" cles_khr_int64 ") != std::string::npos;
                const std::uint64_t type = device_number(device, ocl::kDeviceType, 8);
                if (type & ocl::kDeviceTypeGpu) {
                    record.kind = record.unified_memory ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
                } else if (type & ocl::kDeviceTypeCpu) {
                    record.kind = DeviceKind::CpuDevice;
                } else {
                    record.kind = DeviceKind::Other;
                }
                char address[32] = {0};
                if (extensions.find(" cl_khr_pci_bus_info ") != std::string::npos) {
                    Scratch s;
                    if (device_info(device, ocl::kDevicePciBusInfoKhr, 16, s.bytes, nullptr) == ocl::kSuccess) {
                        std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", read_at<std::uint32_t>(s, 0),
                                      read_at<std::uint32_t>(s, 4), read_at<std::uint32_t>(s, 8),
                                      read_at<std::uint32_t>(s, 12));
                    }
                } else if (extensions.find(" cl_nv_device_attribute_query ") != std::string::npos) {
                    const auto bus = device_number(device, ocl::kDevicePciBusIdNv, 4);
                    const auto slot = device_number(device, ocl::kDevicePciSlotIdNv, 4);
                    const auto domain = device_number(device, ocl::kDevicePciDomainIdNv, 4);
                    // The slot id packs device << 3 | function.
                    std::snprintf(address, sizeof(address), "%04x:%02x:%02x.%x", static_cast<unsigned>(domain),
                                  static_cast<unsigned>(bus), static_cast<unsigned>(slot >> 3),
                                  static_cast<unsigned>(slot & 7u));
                }
                record.pci_address = address;
                // the launch facts the device lane shapes its work-groups by
                static_assert(sizeof(std::size_t) == 8, "CL_DEVICE_MAX_WORK_GROUP_SIZE is read as 64 bits");
                record.max_work_group =
                    static_cast<std::int64_t>(optional_number(device, ocl::kDeviceMaxWorkGroupSize, 8));
                record.local_memory_bytes =
                    static_cast<std::int64_t>(optional_number(device, ocl::kDeviceLocalMemSize, 8));
                record.preferred_int_width =
                    static_cast<int>(optional_number(device, ocl::kDevicePreferredVectorWidthInt, 4));
                record.native_int_width = static_cast<int>(optional_number(device, ocl::kDeviceNativeVectorWidthInt, 4));
                record.preferred_long_width =
                    static_cast<int>(optional_number(device, ocl::kDevicePreferredVectorWidthLong, 4));
                record.native_long_width =
                    static_cast<int>(optional_number(device, ocl::kDeviceNativeVectorWidthLong, 4));
                if (extensions.find(" cl_nv_device_attribute_query ") != std::string::npos) {
                    const auto major = optional_number(device, ocl::kDeviceComputeCapabilityMajorNv, 4);
                    const auto minor = optional_number(device, ocl::kDeviceComputeCapabilityMinorNv, 4);
                    if (major > 0) record.compute_capability = std::to_string(major) + "." + std::to_string(minor);
                    record.warp_size = static_cast<int>(optional_number(device, ocl::kDeviceWarpSizeNv, 4));
                }
                record.id = opencl_identity(record.platform_name, record.name, record.pci_address);
                records.push_back(record);
                ++status.devices;
            }
        }
        status.state = ApiState::Ok;
        std::string joined;
        for (const std::string& version : versions) {
            joined += (joined.empty() ? "" : "; ") + version;
        }
        status.reason = joined;
    });
}

// Encode every non-alphanumeric byte so separators, quotes and control bytes remain unambiguous.
std::string opencl_identity(const std::string& platform, const std::string& device, const std::string& pci) {
    // Encode one component of the identity, preserving its exact bytes.
    const auto encode = [](const std::string& text) {
        const char* hex = "0123456789abcdef";
        std::string out;
        for (unsigned char c : text) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) out += c;
            else { out += '%'; out += hex[c >> 4]; out += hex[c & 15]; }
        }
        return out;
    };
    return "opencl:" + encode(platform) + ":" + encode(device) + (pci.empty() ? "" : ":" + encode(pci));
}

// Enumerate anew and require a unique name/PCI match; never reinterpret an old positional id.
bool resolve_opencl_view(const std::string& view, const ProbeOptions& options,
                         unsigned& platform, unsigned& device, std::string& why) {
    std::vector<ApiStatus> apis;
    std::vector<AcceleratorRecord> records;
    enumerate_opencl(options, apis, records);
    const AcceleratorRecord* match = nullptr;
    for (const auto& record : records) {
        if (record.id != view) continue;
        if (match) { why = "ambiguous OpenCL identity"; return false; }
        match = &record;
    }
    if (!match) { why = "OpenCL device identity no longer found"; return false; }
    platform = match->runtime_platform;
    device = match->runtime_device;
    return true;
}

// Revalidate cached identities and driver versions even when the cheap fingerprint is unchanged.
bool opencl_cache_matches(const std::vector<AcceleratorRecord>& cached, const ProbeOptions& options) {
    std::vector<ApiStatus> apis;
    std::vector<AcceleratorRecord> live;
    enumerate_opencl(options, apis, live);
    std::vector<std::string> before, after;
    for (const auto& r : cached) if (r.api == "opencl") {
        if (r.physical.compare(0, 11, "unresolved:") == 0 ||
            (r.kind != DeviceKind::CpuDevice && r.pci_address.empty() && r.physical.compare(0,5,"uuid:") != 0)) return false;
        before.push_back(r.id + "\n" + r.driver_version);
    }
    for (const auto& r : live) after.push_back(r.id + "\n" + r.driver_version);
    std::sort(before.begin(), before.end());
    std::sort(after.begin(), after.end());
    return before == after && std::adjacent_find(after.begin(), after.end()) == after.end();
}

// ------------------------------------------------------------------ Level Zero

namespace {
namespace ze {
using Result = std::uint32_t;
using Handle = void*;
constexpr Result kSuccess = 0;
// structure types (ze_structure_type_t)
constexpr std::uint32_t kDriverProperties = 0x1;
constexpr std::uint32_t kDeviceProperties = 0x3;
constexpr std::uint32_t kDeviceMemoryProperties = 0x7;
// device types (ze_device_type_t)
constexpr std::uint32_t kTypeGpu = 1, kTypeCpu = 2, kTypeVpu = 5;
constexpr std::uint32_t kFlagIntegrated = 1u << 0;
constexpr std::uint32_t kFlagSubdevice = 1u << 1;
// ze_device_properties_t field offsets (64-bit): stype 0, pNext 8, type 16, vendorId 20,
// deviceId 24, flags 28, subdeviceId 32, coreClockRate 36, maxMemAllocSize 40,
// maxHardwareContexts 48, maxCommandQueuePriority 52, numThreadsPerEU 56,
// physicalEUSimdWidth 60, numEUsPerSubslice 64, numSubslicesPerSlice 68, numSlices 72,
// timerResolution 80, timestampValidBits 88, kernelTimestampValidBits 92, uuid 96, name 112.
constexpr std::size_t kPropType = 16, kPropVendor = 20, kPropDevice = 24, kPropFlags = 28, kPropClock = 36,
                      kPropMaxAlloc = 40, kPropEusPerSubslice = 64, kPropSubslicesPerSlice = 68, kPropSlices = 72,
                      kPropName = 112;
// ze_device_memory_properties_t: stype 0, pNext 8, flags 16, maxClockRate 20, maxBusWidth 24,
// totalSize 32, name 40 (256): 296 bytes.
constexpr std::size_t kMemoryStride = 296, kMemoryTotal = 32;
// ze_driver_properties_t: stype 0, pNext 8, uuid 16 (16 bytes), driverVersion 32.
constexpr std::size_t kDriverVersion = 32;
}  // namespace ze
}  // namespace

// Enumerate a bounded set; failed statuses discard every partial record from this API.
void local_enumerate_level_zero(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                          std::vector<AcceleratorRecord>& records) {
    with_library("level_zero", {"libze_loader.so.1", "libze_loader.so"}, options, apis, records,
                 [&](void* handle, ApiStatus& status) {
        ze::Result (*init)(std::uint32_t) = nullptr;
        ze::Result (*driver_get)(std::uint32_t*, ze::Handle*) = nullptr;
        ze::Result (*driver_properties)(ze::Handle, void*) = nullptr;
        ze::Result (*driver_api_version)(ze::Handle, std::uint32_t*) = nullptr;
        ze::Result (*device_get)(ze::Handle, std::uint32_t*, ze::Handle*) = nullptr;
        ze::Result (*device_properties)(ze::Handle, void*) = nullptr;
        ze::Result (*device_memory)(ze::Handle, std::uint32_t*, void*) = nullptr;
        if (!take_all(handle,
                      {{"zeInit", reinterpret_cast<void**>(&init)},
                       {"zeDriverGet", reinterpret_cast<void**>(&driver_get)},
                       {"zeDriverGetProperties", reinterpret_cast<void**>(&driver_properties)},
                       {"zeDriverGetApiVersion", reinterpret_cast<void**>(&driver_api_version)},
                       {"zeDeviceGet", reinterpret_cast<void**>(&device_get)},
                       {"zeDeviceGetProperties", reinterpret_cast<void**>(&device_properties)},
                       {"zeDeviceGetMemoryProperties", reinterpret_cast<void**>(&device_memory)}},
                      status)) {
            return;
        }
        const ze::Result started = init(0);
        if (started != ze::kSuccess) {
            // ZE_RESULT_ERROR_UNINITIALIZED (0x78000001) with no driver installed: the loader is
            // there, nothing behind it.
            status.state = ApiState::Ok;
            char code[32];
            std::snprintf(code, sizeof(code), "0x%x", started);
            status.reason = std::string("no driver (zeInit ") + code + ")";
            return;
        }
        std::uint32_t driver_count = 0;
        require_probe(driver_get(&driver_count, nullptr) == ze::kSuccess);
        if (driver_count == 0) {
            status.state = ApiState::Ok;
            status.reason = "no driver";
            return;
        }
        require_probe(driver_count <= kProbeCount);
        std::vector<ze::Handle> drivers(driver_count);
        require_probe(driver_get(&driver_count, drivers.data()) == ze::kSuccess && driver_count <= drivers.size());
            for (std::uint32_t r = 0; r < driver_count; ++r) {
            Scratch driver_props;
            std::uint32_t stype = ze::kDriverProperties;
            std::memcpy(driver_props.bytes, &stype, sizeof(stype));
            std::string driver_version;
            if (driver_properties(drivers[r], driver_props.bytes) == ze::kSuccess) {
                driver_version = std::to_string(read_at<std::uint32_t>(driver_props, ze::kDriverVersion));
            }
            std::uint32_t api = 0;
            require_probe(drivers[r] && driver_api_version(drivers[r], &api) == ze::kSuccess);
            const std::string api_text = std::to_string(api >> 16) + "." + std::to_string(api & 0xffffu);
            std::uint32_t device_count = 0;
            require_probe(device_get(drivers[r], &device_count, nullptr) == ze::kSuccess);
            if (device_count == 0) {
                continue;
            }
            require_probe(device_count <= kProbeCount);
            std::vector<ze::Handle> devices(device_count);
            require_probe(device_get(drivers[r], &device_count, devices.data()) == ze::kSuccess && device_count <= devices.size());
            for (std::uint32_t d = 0; d < device_count; ++d) {
                Scratch props;
                stype = ze::kDeviceProperties;
                std::memcpy(props.bytes, &stype, sizeof(stype));
                require_probe(devices[d] && device_properties(devices[d], props.bytes) == ze::kSuccess);
                AcceleratorRecord record;
                record.api = "level_zero";
                std::string uuid;
                bool nonzero = false;
                for (std::size_t i = 96; i < 112; ++i) {
                    char byte[3]; std::snprintf(byte, sizeof(byte), "%02x", props.bytes[i]);
                    uuid += byte; nonzero = nonzero || props.bytes[i] != 0;
                }
                if (nonzero) record.physical = "uuid:level_zero:" + uuid;
                record.id = nonzero ? "level_zero:" + uuid : "level_zero:unresolved";
                const std::uint32_t type = read_at<std::uint32_t>(props, ze::kPropType);
                const std::uint32_t flags = read_at<std::uint32_t>(props, ze::kPropFlags);
                if (flags & ze::kFlagSubdevice) {
                    continue;  // a tile of a device listed whole
                }
                record.vendor_id = read_at<std::uint32_t>(props, ze::kPropVendor);
                record.device_id = read_at<std::uint32_t>(props, ze::kPropDevice);
                record.vendor = record.vendor_id == 0x8086 ? "Intel" : "";
                record.name = text_at(props, ze::kPropName, 256);
                record.clock_mhz = static_cast<int>(read_at<std::uint32_t>(props, ze::kPropClock));
                record.max_alloc_bytes = static_cast<std::int64_t>(read_at<std::uint64_t>(props, ze::kPropMaxAlloc));
                record.compute_units = static_cast<int>(read_at<std::uint32_t>(props, ze::kPropEusPerSubslice) *
                                                        read_at<std::uint32_t>(props, ze::kPropSubslicesPerSlice) *
                                                        read_at<std::uint32_t>(props, ze::kPropSlices));
                record.driver_version = driver_version;
                record.api_version = api_text;
                if (type == ze::kTypeGpu) {
                    record.kind = (flags & ze::kFlagIntegrated) ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
                    record.int64_ok = true;  // SPIR-V Int64 is required of Level Zero GPU devices
                } else if (type == ze::kTypeVpu) {
                    record.kind = DeviceKind::Npu;  // graph-compiled tensor work only: no integer kernels
                } else if (type == ze::kTypeCpu) {
                    record.kind = DeviceKind::CpuDevice;
                    record.int64_ok = true;
                } else {
                    record.kind = DeviceKind::Other;
                }
                record.unified_memory = (flags & ze::kFlagIntegrated) != 0 || type == ze::kTypeVpu;
                std::uint32_t memory_count = 0;
                require_probe(device_memory(devices[d], &memory_count, nullptr) == ze::kSuccess);
                if (memory_count > 0) {
                    require_probe(memory_count <= sizeof(Scratch::bytes) / ze::kMemoryStride);
                    const auto capacity = memory_count;
                    Scratch memory;
                    for (std::uint32_t m = 0; m < memory_count; ++m) {
                        stype = ze::kDeviceMemoryProperties;
                        std::memcpy(memory.bytes + m * ze::kMemoryStride, &stype, sizeof(stype));
                    }
                    require_probe(device_memory(devices[d], &memory_count, memory.bytes) == ze::kSuccess && memory_count <= capacity);
                    {
                        for (std::uint32_t m = 0; m < memory_count; ++m) {
                            const auto bytes = read_at<std::uint64_t>(memory, m * ze::kMemoryStride + ze::kMemoryTotal);
                            require_probe(bytes <= static_cast<std::uint64_t>(INT64_MAX - record.memory_bytes));
                            record.memory_bytes += static_cast<std::int64_t>(bytes);
                        }
                    }
                }
                records.push_back(record);
                ++status.devices;
            }
        }
        status.state = ApiState::Ok;
    });
}

// ------------------------------------------------------------------ CUDA

namespace {
namespace cu {
using Result = int;
using Device = int;
// CUdevice_attribute values
constexpr int kAttrMaxThreadsPerBlock = 1;
constexpr int kAttrSharedMemoryPerBlock = 8;     // bytes
constexpr int kAttrWarpSize = 10;
constexpr int kAttrClockRate = 13;               // kHz
constexpr int kAttrMultiprocessorCount = 16;
constexpr int kAttrIntegrated = 18;
constexpr int kAttrUnifiedAddressing = 41;
constexpr int kAttrComputeCapabilityMajor = 75;
constexpr int kAttrComputeCapabilityMinor = 76;
constexpr int kAttrManagedMemory = 83;
constexpr int kAttrPageableMemoryAccess = 88;    // HMM: kernels read pageable host memory
constexpr int kAttrConcurrentManagedAccess = 89;
}  // namespace cu
}  // namespace

// Enumerate a bounded set; failed statuses discard every partial record from this API.
void local_enumerate_cuda(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                    std::vector<AcceleratorRecord>& records) {
    with_library("cuda", {"libcuda.so.1", "libcuda.so"}, options, apis, records, [&](void* handle, ApiStatus& status) {
        cu::Result (*init)(unsigned) = nullptr;
        cu::Result (*driver_version)(int*) = nullptr;
        cu::Result (*device_count)(int*) = nullptr;
        cu::Result (*device_get)(cu::Device*, int) = nullptr;
        cu::Result (*device_name)(char*, int, cu::Device) = nullptr;
        cu::Result (*device_memory)(std::size_t*, cu::Device) = nullptr;
        cu::Result (*device_attribute)(int*, int, cu::Device) = nullptr;
        cu::Result (*device_bus_id)(char*, int, cu::Device) = nullptr;
        if (!take_all(handle,
                      {{"cuInit", reinterpret_cast<void**>(&init)},
                       {"cuDriverGetVersion", reinterpret_cast<void**>(&driver_version)},
                       {"cuDeviceGetCount", reinterpret_cast<void**>(&device_count)},
                       {"cuDeviceGet", reinterpret_cast<void**>(&device_get)},
                       {"cuDeviceGetName", reinterpret_cast<void**>(&device_name)},
                       {"cuDeviceTotalMem_v2", reinterpret_cast<void**>(&device_memory)},
                       {"cuDeviceGetAttribute", reinterpret_cast<void**>(&device_attribute)},
                       {"cuDeviceGetPCIBusId", reinterpret_cast<void**>(&device_bus_id)}},
                      status)) {
            return;
        }
        const cu::Result started = init(0);
        if (started != 0) {
            // 100 = CUDA_ERROR_NO_DEVICE; other codes: a driver / kernel-module mismatch.
            status.state = started == 100 ? ApiState::Ok : ApiState::Failed;
            status.reason = "cuInit returned " + std::to_string(started);
            return;
        }
        int version = 0;
        require_probe(driver_version(&version) == 0);
        const std::string version_text = std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
        int count = 0;
        require_probe(device_count(&count) == 0 && count >= 0 && count <= static_cast<int>(kProbeCount));
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            cu::Device device = 0;
            require_probe(device_get(&device, ordinal) == 0);
            AcceleratorRecord record;
            record.api = "cuda";
            record.id = "cuda:unresolved";
            record.vendor = "NVIDIA";
            record.vendor_id = 0x10de;
            char name[256] = {0};
            require_probe(device_name(name, sizeof(name) - 1, device) == 0);
            record.name = name;
            std::size_t bytes = 0;
            require_probe(device_memory(&bytes, device) == 0 && bytes <= INT64_MAX);
            record.memory_bytes = static_cast<std::int64_t>(bytes);
            record.max_alloc_bytes = record.memory_bytes;
            const auto attribute = [&](int which) {
                int value = 0;
                require_probe(device_attribute(&value, which, device) == 0);
                return value;
            };
            record.compute_units = attribute(cu::kAttrMultiprocessorCount);
            record.clock_mhz = attribute(cu::kAttrClockRate) / 1000;
            record.kind = attribute(cu::kAttrIntegrated) ? DeviceKind::IntegratedGpu : DeviceKind::DiscreteGpu;
            record.unified_memory = attribute(cu::kAttrIntegrated) != 0;
            record.compute_capability = std::to_string(attribute(cu::kAttrComputeCapabilityMajor)) + "." +
                                        std::to_string(attribute(cu::kAttrComputeCapabilityMinor));
            record.api_version = "cc " + record.compute_capability;
            record.driver_version = version_text;
            record.int64_ok = true;
            record.fp64_ok = true;
            (void)attribute(cu::kAttrUnifiedAddressing);
            // THE LAUNCH FACTS and THE UNIFIED MEMORY, read leniently: a driver older than an
            // attribute refuses it, which leaves that fact 0 rather than failing the probe
            const auto lenient = [&](int which) {
                int value = 0;
                return device_attribute(&value, which, device) == 0 ? value : 0;
            };
            record.max_work_group = lenient(cu::kAttrMaxThreadsPerBlock);
            record.local_memory_bytes = lenient(cu::kAttrSharedMemoryPerBlock);
            record.warp_size = lenient(cu::kAttrWarpSize);
            record.managed_memory = lenient(cu::kAttrManagedMemory) != 0;
            record.pageable_memory_access = lenient(cu::kAttrPageableMemoryAccess) != 0;
            record.concurrent_managed_access = lenient(cu::kAttrConcurrentManagedAccess) != 0;
            char bus[64] = {0};
            if (device_bus_id(bus, sizeof(bus) - 1, device) == 0) {
                std::string address = bus;  // "0000:01:00.0", upper case
                std::transform(address.begin(), address.end(), address.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                // The driver prints an 8-digit domain; sysfs prints 4.
                if (address.size() > 12 && address.compare(0, 4, "0000") == 0 && address[8] == ':') {
                    address = address.substr(4);
                }
                record.pci_address = address;
                record.id = "cuda:pci:" + address;
            }
            records.push_back(record);
            ++status.devices;
        }
        status.state = ApiState::Ok;
        status.reason = "driver " + version_text;
    });
}

// ------------------------------------------------------------------ Vulkan

namespace {
namespace vk {
using Result = std::int32_t;
using Instance = struct OpaqueVkInstance*;
using PhysicalDevice = struct OpaqueVkPhysicalDevice*;
using Function = void (*)();
constexpr std::uint32_t kStructureTypeInstanceCreateInfo = 1;
// VkInstanceCreateInfo (no application info, no layers, no extensions).
struct InstanceCreateInfo {
    std::uint32_t sType;
    const void* pNext;
    std::uint32_t flags;
    const void* pApplicationInfo;
    std::uint32_t enabledLayerCount;
    const char* const* ppEnabledLayerNames;
    std::uint32_t enabledExtensionCount;
    const char* const* ppEnabledExtensionNames;
};
// VkPhysicalDeviceProperties: apiVersion 0, driverVersion 4, vendorID 8, deviceID 12,
// deviceType 16, deviceName 20 (256).
constexpr std::size_t kPropApi = 0, kPropDriver = 4, kPropVendor = 8, kPropDevice = 12, kPropType = 16,
                      kPropName = 20;
// VkPhysicalDeviceType
constexpr std::uint32_t kIntegrated = 1, kDiscrete = 2, kCpu = 4;
// VkPhysicalDeviceMemoryProperties: memoryTypeCount 0, memoryTypes 4 (32 x 8), memoryHeapCount 260,
// memoryHeaps 264 (16 x {size 8, flags 4, padding 4}).
constexpr std::size_t kHeapCount = 260, kHeaps = 264, kHeapStride = 16;
constexpr std::uint32_t kHeapDeviceLocal = 1;
// VkPhysicalDeviceFeatures: 55 VkBool32 in order; shaderFloat64 is the 40th, shaderInt64 the 41st.
constexpr std::size_t kFeatureFloat64 = 39 * 4, kFeatureInt64 = 40 * 4;
}  // namespace vk

// The driver version as the vendor encodes it (NVIDIA packs 10.8.8.6 bits; the others the
// standard 10.10.12).
std::string vulkan_driver_text(std::uint32_t vendor, std::uint32_t version) {
    char text[48];
    if (vendor == 0x10de) {
        std::snprintf(text, sizeof(text), "%u.%u", version >> 22, (version >> 14) & 0xffu);
    } else {
        std::snprintf(text, sizeof(text), "%u.%u.%u", version >> 22, (version >> 12) & 0x3ffu, version & 0xfffu);
    }
    return text;
}
}  // namespace

// Enumerate a bounded set; failed statuses discard every partial record from this API.
void local_enumerate_vulkan(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                      std::vector<AcceleratorRecord>& records) {
    with_library("vulkan", {"libvulkan.so.1", "libvulkan.so"}, options, apis, records, [&](void* handle, ApiStatus& status) {
        vk::Function (*get_proc)(vk::Instance, const char*) = nullptr;
        if (!take_all(handle, {{"vkGetInstanceProcAddr", reinterpret_cast<void**>(&get_proc)}}, status)) {
            return;
        }
        auto create = reinterpret_cast<vk::Result (*)(const vk::InstanceCreateInfo*, const void*, vk::Instance*)>(
            get_proc(nullptr, "vkCreateInstance"));
        if (create == nullptr) {
            status.state = ApiState::Failed;
            status.reason = "no vkCreateInstance";
            return;
        }
        vk::InstanceCreateInfo info{};
        info.sType = vk::kStructureTypeInstanceCreateInfo;
        vk::Instance instance = nullptr;
        const vk::Result made = create(&info, nullptr, &instance);
        if (made != 0 || instance == nullptr) {
            // -9 = VK_ERROR_INCOMPATIBLE_DRIVER: a loader with no driver behind it.
            status.state = made == -9 ? ApiState::Ok : ApiState::Failed;
            status.reason = "vkCreateInstance returned " + std::to_string(made);
            return;
        }
        auto destroy = reinterpret_cast<void (*)(vk::Instance, const void*)>(get_proc(instance, "vkDestroyInstance"));
        auto enumerate = reinterpret_cast<vk::Result (*)(vk::Instance, std::uint32_t*, vk::PhysicalDevice*)>(
            get_proc(instance, "vkEnumeratePhysicalDevices"));
        auto properties = reinterpret_cast<void (*)(vk::PhysicalDevice, void*)>(
            get_proc(instance, "vkGetPhysicalDeviceProperties"));
        auto memory = reinterpret_cast<void (*)(vk::PhysicalDevice, void*)>(
            get_proc(instance, "vkGetPhysicalDeviceMemoryProperties"));
        auto features = reinterpret_cast<void (*)(vk::PhysicalDevice, void*)>(
            get_proc(instance, "vkGetPhysicalDeviceFeatures"));
        if (destroy == nullptr || enumerate == nullptr || properties == nullptr || memory == nullptr ||
            features == nullptr) {
            status.state = ApiState::Failed;
            status.reason = "an instance function is missing";
            if (destroy != nullptr) {
                destroy(instance, nullptr);
            }
            return;
        }
        std::uint32_t count = 0;
        require_probe(enumerate(instance, &count, nullptr) == 0 && count <= kProbeCount);
        std::vector<vk::PhysicalDevice> devices(count);
        if (count > 0) {
            require_probe(enumerate(instance, &count, devices.data()) == 0 && count <= devices.size());
        }
        for (std::uint32_t d = 0; d < count; ++d) {
            Scratch props;
            require_probe(devices[d] != nullptr);
            properties(devices[d], props.bytes);
            Scratch heaps;
            memory(devices[d], heaps.bytes);
            Scratch feats;
            features(devices[d], feats.bytes);
            AcceleratorRecord record;
            record.api = "vulkan";
            record.id = "vulkan:unresolved";
            const std::uint32_t api = read_at<std::uint32_t>(props, vk::kPropApi);
            record.api_version = std::to_string(api >> 22 & 0x7fu) + "." + std::to_string((api >> 12) & 0x3ffu) + "." +
                                 std::to_string(api & 0xfffu);
            record.vendor_id = read_at<std::uint32_t>(props, vk::kPropVendor);
            record.device_id = read_at<std::uint32_t>(props, vk::kPropDevice);
            record.driver_version = vulkan_driver_text(record.vendor_id, read_at<std::uint32_t>(props, vk::kPropDriver));
            record.name = text_at(props, vk::kPropName, 256);
            const std::uint32_t type = read_at<std::uint32_t>(props, vk::kPropType);
            record.kind = type == vk::kDiscrete     ? DeviceKind::DiscreteGpu
                          : type == vk::kIntegrated ? DeviceKind::IntegratedGpu
                          : type == vk::kCpu        ? DeviceKind::CpuDevice
                                                    : DeviceKind::Other;
            record.unified_memory = type == vk::kIntegrated || type == vk::kCpu;
            const std::uint32_t heap_count = read_at<std::uint32_t>(heaps, vk::kHeapCount);
            require_probe(heap_count <= 16);
            for (std::uint32_t h = 0; h < heap_count; ++h) {
                const std::uint64_t size = read_at<std::uint64_t>(heaps, vk::kHeaps + h * vk::kHeapStride);
                const std::uint32_t flags = read_at<std::uint32_t>(heaps, vk::kHeaps + h * vk::kHeapStride + 8);
                if (flags & vk::kHeapDeviceLocal) {
                    record.memory_bytes = std::max<std::int64_t>(record.memory_bytes, static_cast<std::int64_t>(size));
                }
            }
            record.fp64_ok = read_at<std::uint32_t>(feats, vk::kFeatureFloat64) != 0;
            record.int64_ok = read_at<std::uint32_t>(feats, vk::kFeatureInt64) != 0;
            records.push_back(record);
            ++status.devices;
        }
        destroy(instance, nullptr);
        status.state = ApiState::Ok;
    });
}

// ------------------------------------------------------------------ OpenVINO

namespace {
namespace ov {
using Status = int;
struct AvailableDevices {
    char** devices;
    std::size_t size;
};
}  // namespace ov
}  // namespace

// Enumerate a bounded set; failed statuses discard every partial record from this API.
void local_enumerate_openvino(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                        std::vector<AcceleratorRecord>& records) {
    with_library("openvino", {"libopenvino_c.so"}, options, apis, records, [&](void* handle, ApiStatus& status) {
        ov::Status (*core_create)(void**) = nullptr;
        void (*core_free)(void*) = nullptr;
        ov::Status (*available)(const void*, ov::AvailableDevices*) = nullptr;
        void (*available_free)(ov::AvailableDevices*) = nullptr;
        ov::Status (*get_property)(const void*, const char*, const char*, ...) = nullptr;
        void (*free_text)(const char*) = nullptr;
        if (!take_all(handle,
                      {{"ov_core_create", reinterpret_cast<void**>(&core_create)},
                       {"ov_core_free", reinterpret_cast<void**>(&core_free)},
                       {"ov_core_get_available_devices", reinterpret_cast<void**>(&available)},
                       {"ov_available_devices_free", reinterpret_cast<void**>(&available_free)},
                       {"ov_core_get_property", reinterpret_cast<void**>(&get_property)},
                       {"ov_free", reinterpret_cast<void**>(&free_text)}},
                      status)) {
            return;
        }
        void* core = nullptr;
        if (core_create(&core) != 0 || core == nullptr) {
            status.state = ApiState::Failed;
            status.reason = "ov_core_create failed";
            return;
        }
        ov::AvailableDevices list{nullptr, 0};
        require_probe(available(core, &list) == 0 && list.size <= kProbeCount && (!list.size || list.devices));
        {
            for (std::size_t i = 0; i < list.size; ++i) {
                require_probe(list.devices[i] && ::strnlen(list.devices[i], 4096) < 4096);
                const std::string device = list.devices[i];
                const auto property = [&](const char* key) {
                    char* value = nullptr;
                    std::string text;
                    if (get_property(core, device.c_str(), key, &value) == 0 && value != nullptr) {
                        require_probe(::strnlen(value, 4096) < 4096);
                        text = value;
                        free_text(value);
                    }
                    return text;
                };
                AcceleratorRecord record;
                record.api = "openvino";
                record.id = "openvino:" + device;
                record.name = property("FULL_DEVICE_NAME");
                if (record.name.empty()) {
                    record.name = device;
                }
                const std::string type = property("DEVICE_TYPE");  // "integrated" / "discrete" (GPU only)
                if (device.compare(0, 3, "NPU") == 0) {
                    record.kind = DeviceKind::Npu;
                } else if (device.compare(0, 3, "GPU") == 0) {
                    record.kind = type == "discrete" ? DeviceKind::DiscreteGpu : DeviceKind::IntegratedGpu;
                } else if (device.compare(0, 3, "CPU") == 0) {
                    record.kind = DeviceKind::CpuDevice;
                } else {
                    record.kind = DeviceKind::Other;
                }
                record.unified_memory = record.kind != DeviceKind::DiscreteGpu;
                records.push_back(record);
                ++status.devices;
            }
            available_free(&list);
        }
        core_free(core);
        status.state = ApiState::Ok;
    });
}

// Dispatch a bounded enumeration request in a fresh runtime image.
std::string enumeration_task(const std::string& input) {
    TaskReader reader(input);const auto api=reader.text();const auto options=read_probe_options(reader);reader.finish();
    MachineProfile p;
    if(api=="opencl") local_enumerate_opencl(options,p.apis,p.accelerators);
    else if(api=="level_zero") local_enumerate_level_zero(options,p.apis,p.accelerators);
    else if(api=="cuda") local_enumerate_cuda(options,p.apis,p.accelerators);
    else if(api=="vulkan") local_enumerate_vulkan(options,p.apis,p.accelerators);
    else if(api=="openvino") local_enumerate_openvino(options,p.apis,p.accelerators);
    else throw std::invalid_argument("unknown enumeration task");
    return to_json(p);
}

// Transport one API transaction; faults, timeouts and malformed records never enter the caller's profile.
template<class F>
void isolated_enumeration(const char* api, const ProbeOptions& options, F body, std::vector<ApiStatus>& apis,
                          std::vector<AcceleratorRecord>& records) try {
    if (in_helper) { body(apis, records); return; }
    std::string text, why;
    MachineProfile result;
    const auto memory=read_memory(options.fs_root);
    const auto allowance=std::max<std::int64_t>(0,std::min<std::int64_t>(256ll<<20,
        (memory.usable_bytes-memory.process_resident_bytes)/2));
    if(allowance<(1<<20)) {
        ApiStatus failed; failed.api=api; failed.state=ApiState::Failed;
        failed.reason="insufficient live headroom for optional discovery"; apis.push_back(failed); return;
    }
    TaskWriter request;request.text(api);write_probe_options(request,options);
    const bool completed = isolated_request(enumeration_task,request.data,text,why,8u<<20,5000,
                                            static_cast<std::uint64_t>(allowance),false,true);
    if (completed && from_json(text,result,why) && result.apis.size()==1 && result.apis[0].api==api &&
        result.accelerators.size()<=65536) {
        apis.push_back(result.apis[0]);
        if (result.apis[0].state==ApiState::Ok)
            records.insert(records.end(),result.accelerators.begin(),result.accelerators.end());
    } else {
        ApiStatus failed; failed.api=api; failed.state=ApiState::Failed;
        failed.reason=why.empty() ? "invalid helper profile" : why;
        apis.push_back(failed);
    }
} catch(const std::exception& error) {
    ApiStatus failed;failed.api=api;failed.state=ApiState::Failed;failed.reason=error.what();apis.push_back(failed);
}

// Isolate this optional API's loader, enumeration and property queries.
void enumerate_opencl(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                  std::vector<AcceleratorRecord>& records) {
    isolated_enumeration("opencl", options, [&](auto& statuses, auto& views) {
        local_enumerate_opencl(options,statuses,views);
    },apis,records);
}

// Isolate this optional API's loader, enumeration and property queries.
void enumerate_level_zero(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                  std::vector<AcceleratorRecord>& records) {
    isolated_enumeration("level_zero", options, [&](auto& statuses, auto& views) {
        local_enumerate_level_zero(options,statuses,views);
    },apis,records);
}

// Isolate this optional API's loader, enumeration and property queries.
void enumerate_cuda(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                  std::vector<AcceleratorRecord>& records) {
    isolated_enumeration("cuda", options, [&](auto& statuses, auto& views) {
        local_enumerate_cuda(options,statuses,views);
    },apis,records);
}

// Isolate this optional API's loader, enumeration and property queries.
void enumerate_vulkan(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                  std::vector<AcceleratorRecord>& records) {
    isolated_enumeration("vulkan", options, [&](auto& statuses, auto& views) {
        local_enumerate_vulkan(options,statuses,views);
    },apis,records);
}

// Isolate this optional API's loader, enumeration and property queries.
void enumerate_openvino(const ProbeOptions& options, std::vector<ApiStatus>& apis,
                  std::vector<AcceleratorRecord>& records) {
    isolated_enumeration("openvino", options, [&](auto& statuses, auto& views) {
        local_enumerate_openvino(options,statuses,views);
    },apis,records);
}

}  // namespace davinci::machine::detail
