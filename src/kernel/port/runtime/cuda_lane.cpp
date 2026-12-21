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

// THE CUDA ROUTES OF THE DEVICE LANE (port/runtime/cuda_lane.hpp): the lane's OpenCL 1.2
// entry points over the CUDA driver API.
//
// PROGRAMS. The build compiled the lane's programs for this machine's cards with nvcc
// (python/_cudabuild.py) into lane-cuda-<hash>.fatbin beside the extension, <hash> the FNV-1a
// of the program's OpenCL source. Building a program from source here loads the fatbin of that
// source; a program the build did not compile (another source, a build without the CUDA
// toolkit or without a card) fails to build, and the lane leaves the route out.
//
// HANDLES. A platform, device, context, queue, program or kernel handle is a pointer to one of
// this file's objects. A buffer handle is the buffer's own address (a device pointer, or the
// host pointer of pinned memory, in the unified address space), so a buffer passed to a kernel
// reaches it as the pointer the kernel reads, with no translation; a registry keyed by that
// address keeps each buffer's kind and size. An event handle is the CUDA event itself.
//
// Every entry point that works on a card makes the card's primary context current on the
// calling thread first (the lane calls from whichever thread runs the check).
//
// ERRORS. The entry points answer OpenCL's codes where one fits (an allocation the card
// refuses: -4; an unknown handle or query: -30 / -38 / -59); a failed CUDA call answers
// -(1000 + its CUDA code), so the lane's reasons name the CUDA error.

#include "port/runtime/cuda_lane.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace davinci::checks::lane::cuda {
namespace {

// ------------------------------------------------------------------ the CUDA driver API

namespace cu {
using Result = int;
using Device = int;
using Context = struct OpaqueCuContext*;
using Stream = struct OpaqueCuStream*;
using Event = struct OpaqueCuEvent*;
using Module = struct OpaqueCuModule*;
using Function = struct OpaqueCuFunction*;
using DevicePtr = unsigned long long;

constexpr Result kSuccess = 0;
constexpr Result kOutOfMemory = 2;
// CUdevice_attribute values
constexpr int kAttrMaxThreadsPerBlock = 1;
constexpr int kAttrSharedMemoryPerBlock = 8;
constexpr int kAttrWarpSize = 10;
constexpr int kAttrMultiprocessorCount = 16;
constexpr int kAttrPciBusId = 33;
constexpr int kAttrPciDeviceId = 34;
constexpr int kAttrUnifiedAddressing = 41;
constexpr int kAttrPciDomainId = 50;
constexpr int kAttrComputeCapabilityMajor = 75;
constexpr int kAttrComputeCapabilityMinor = 76;
constexpr int kAttrManagedMemory = 83;
constexpr int kAttrPageableMemoryAccess = 88;
constexpr int kAttrConcurrentManagedAccess = 89;
constexpr int kAttrPageableMemoryAccessUsesHostPageTables = 100;
// CUfunction_attribute values
constexpr int kFuncMaxThreadsPerBlock = 0;
constexpr int kFuncLocalSizeBytes = 3;
// flags
constexpr unsigned kStreamNonBlocking = 1;
constexpr unsigned kEventDisableTiming = 2;
constexpr unsigned kMemAttachGlobal = 1;
// UNIFIED MEMORY's placement (CUmem_advise, CUmemLocationType, CU_DEVICE_CPU)
constexpr int kAdviseSetPreferredLocation = 3;
constexpr int kAdviseSetAccessedBy = 5;
constexpr int kLocationDevice = 1;
constexpr int kLocationHost = 2;
constexpr Device kDeviceCpu = -1;
constexpr Result kNotSupported = 801;
// CUmemLocation, passed by value to the CUDA 12.2+ forms of advise and prefetch
struct Location {
    int type;
    int id;
};

// The entry points used, under their exported (versioned) names in bind_driver().
struct Driver {
    Result (*Init)(unsigned) = nullptr;
    Result (*DriverGetVersion)(int*) = nullptr;
    Result (*DeviceGetCount)(int*) = nullptr;
    Result (*DeviceGet)(Device*, int) = nullptr;
    Result (*DeviceGetName)(char*, int, Device) = nullptr;
    Result (*DeviceTotalMem)(std::size_t*, Device) = nullptr;
    Result (*DeviceGetAttribute)(int*, int, Device) = nullptr;
    Result (*DevicePrimaryCtxRetain)(Context*, Device) = nullptr;
    Result (*DevicePrimaryCtxRelease)(Device) = nullptr;
    Result (*CtxSetCurrent)(Context) = nullptr;
    Result (*StreamCreate)(Stream*, unsigned) = nullptr;
    Result (*StreamDestroy)(Stream) = nullptr;
    Result (*StreamSynchronize)(Stream) = nullptr;
    Result (*EventCreate)(Event*, unsigned) = nullptr;
    Result (*EventRecord)(Event, Stream) = nullptr;
    Result (*EventSynchronize)(Event) = nullptr;
    Result (*EventDestroy)(Event) = nullptr;
    Result (*MemAlloc)(DevicePtr*, std::size_t) = nullptr;
    Result (*MemAllocManaged)(DevicePtr*, std::size_t, unsigned) = nullptr;
    Result (*MemFree)(DevicePtr) = nullptr;
    Result (*MemHostAlloc)(void**, std::size_t, unsigned) = nullptr;
    Result (*MemFreeHost)(void*) = nullptr;
    Result (*MemcpyAsync)(DevicePtr, DevicePtr, std::size_t, Stream) = nullptr;
    Result (*MemsetD8Async)(DevicePtr, unsigned char, std::size_t, Stream) = nullptr;
    Result (*MemsetD16Async)(DevicePtr, unsigned short, std::size_t, Stream) = nullptr;
    Result (*MemsetD32Async)(DevicePtr, unsigned, std::size_t, Stream) = nullptr;
    Result (*ModuleLoadData)(Module*, const void*) = nullptr;
    Result (*ModuleUnload)(Module) = nullptr;
    Result (*ModuleGetFunction)(Function*, Module, const char*) = nullptr;
    Result (*FuncGetAttribute)(int*, int, Function) = nullptr;
    Result (*LaunchKernel)(Function, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Stream,
                           void**, void**) = nullptr;
    // OPTIONAL: route 3's placement hints and prefetches, and the wait before host memory a
    // kernel may read is freed. A driver older than an entry point leaves it null; route 3 then
    // is not offered and says why (unified_refusal). The CUDA 12.2+ forms take a CUmemLocation
    // (cuMemAdvise_v2, cuMemPrefetchAsync_v2; CUDA 13's headers name them without the suffix);
    // an older driver exports only the forms that take a device ordinal (CU_DEVICE_CPU: host).
    Result (*MemAdviseLocation)(DevicePtr, std::size_t, int, Location) = nullptr;
    Result (*MemAdviseOrdinal)(DevicePtr, std::size_t, int, Device) = nullptr;
    Result (*MemPrefetchLocation)(DevicePtr, std::size_t, Location, unsigned, Stream) = nullptr;
    Result (*MemPrefetchOrdinal)(DevicePtr, std::size_t, Device, Stream) = nullptr;
    Result (*CtxSynchronize)() = nullptr;
};
}  // namespace cu

// OpenCL's codes this file answers.
constexpr cl::Int kDeviceNotFound = -1;
constexpr cl::Int kAllocationFailure = -4;
constexpr cl::Int kBuildFailure = -11;
constexpr cl::Int kInvalidValue = -30;
constexpr cl::Int kInvalidPlatform = -32;
constexpr cl::Int kInvalidDevice = -33;
constexpr cl::Int kInvalidMemObject = -38;
constexpr cl::Int kInvalidBinary = -42;
constexpr cl::Int kInvalidKernelName = -46;
constexpr cl::Int kInvalidArgIndex = -49;
constexpr cl::Int kInvalidWorkGroupSize = -54;
constexpr cl::Int kInvalidOperation = -59;
// OpenCL queries answered beyond opencl_api.hpp's constants
constexpr cl::Uint kDeviceProfile = 0x102E;
constexpr cl::Uint kDevicePciBusInfo = 0x410F;

// A failed CUDA call's code, as this file answers it.
cl::Int failed(cu::Result result) {
    return result == cu::kOutOfMemory ? kAllocationFailure : -(1000 + result);
}

// ------------------------------------------------------------------ the routes' objects

// How route 3 places its memory (below, "route 3's memory forms").
enum class Form;

// One card as the driver describes it.
struct Card {
    cu::Device ordinal = 0;
    std::string name;
    unsigned pci_domain = 0, pci_bus = 0, pci_device = 0;
    int major = 0, minor = 0, units = 0, max_threads = 0, shared_bytes = 0, warp = 32;
    std::size_t memory = 0;
    bool unified = false;     // route 3 runs on it, in at least one form
    std::vector<Form> forms;  // route 3's forms on it (offered_forms, less any refused)
};

// ------------------------------------------------------------------ route 3's memory forms

// HOW ROUTE 3 PLACES ITS MEMORY (DAVINCI_CUDA_UVM_FORM; the kernels are the same in every form,
// only where their buffers live and how the host fills and reads them changes):
//   managed  every buffer managed memory, no hints, the lane's staged copies (route 3 as first
//            built: the measurement's "before");
//   staged   managed memory WITH placement: the lane's working buffers preferred on the card and
//            prefetched there before a copy, a fill or a kernel touches them; the host-side
//            halves preferred on the host and mapped for the card; the lane's staged copies;
//   advised  managed memory with placement and DIRECT transfers: the range the host maps is
//            prefetched to the host first (one bulk migration, no page faults on the host), the
//            host writes a check's inputs in place and the unmap prefetches them to the card on
//            the lane's stream before the kernel that reads them; the outputs are prefetched
//            back to the host before the host reads them in place; only the range a map took
//            from the card goes back to it -- no pinned halves, no staging copy;
//   mapped   managed memory with placement and in-place transfers as advised, except that a
//            buffer the host writes (an input) stays in host memory, preferred there and mapped
//            for the card (SetAccessedBy), which reads it over the bus where it lies: neither
//            side migrates it (zero-copy on managed memory); outputs as advised;
//   system   HMM ZERO-COPY: every buffer the host's own pageable memory, which the card reads
//            and writes through the host's page tables (pageable memory access) -- no managed
//            allocation, no staging, no copy; the host fills and reads it in place.
// EACH FORM IS A DEVICE of route 3's platform (one per card and form), so the lane measures
// the forms as it measures the routes and "auto" takes the one its measurement favours.
enum class Form { Managed, Staged, Advised, Mapped, System };

// Whether DAVINCI_CUDA_UVM_FORM names a form (anything but unset or "auto").
bool form_named() {
    const char* given = std::getenv("DAVINCI_CUDA_UVM_FORM");
    const std::string name = given != nullptr ? given : "";
    return !name.empty() && name != "auto";
}

// The forms route 3 offers, read once per process from DAVINCI_CUDA_UVM_FORM: the one it
// names, else (unset or "auto") the four placed forms -- managed memory without hints is the
// measurement's "before", offered only when named. An unknown name offers advised alone.
// Unnamed, mapped and system are offered only on ATS hardware (ats_only_form, open_driver).
const std::vector<Form>& offered_forms() {
    static const std::vector<Form> forms = [] {
        const char* given = std::getenv("DAVINCI_CUDA_UVM_FORM");
        const std::string name = given != nullptr ? given : "";
        if (!form_named())
            return std::vector<Form>{Form::Advised, Form::Staged, Form::Mapped, Form::System};
        if (name == "managed") return std::vector<Form>{Form::Managed};
        if (name == "staged") return std::vector<Form>{Form::Staged};
        if (name == "mapped") return std::vector<Form>{Form::Mapped};
        if (name == "system") return std::vector<Form>{Form::System};
        return std::vector<Form>{Form::Advised};
    }();
    return forms;
}

const char* form_name(Form form) {
    switch (form) {
        case Form::Managed: return "managed";
        case Form::Staged: return "staged";
        case Form::Mapped: return "mapped";
        case Form::System: return "system";
        default: return "advised";
    }
}

// Whether the form is offered by default only on ATS hardware: mapped and system leave the
// inputs (mapped) or every buffer (system) in host memory for the card to read over the bus,
// which pays only where the card reads host memory through the host's own page tables (ATS:
// NVLink-C2C, the attribute "pageable memory access uses host page tables"); elsewhere (HMM
// on PCIe) they only cost a calibration. Named in
// DAVINCI_CUDA_UVM_FORM (gpu_checks routes --uvm-forms), they run on any card that has them.
bool ats_only_form(Form form) { return form == Form::Mapped || form == Form::System; }

// Whether the form fills and reads the lane's buffers in place (direct_transfers).
bool direct_form(Form form) { return form == Form::Advised || form == Form::Mapped || form == Form::System; }

// Whether the form places managed memory with hints and prefetches (staged, advised, mapped).
bool placed_form(Form form) { return form == Form::Staged || form == Form::Advised || form == Form::Mapped; }

// The line of the package's cuda-routes.txt (python/_cudabuild.py, UNIFIED_PREFIX) that says
// the build built route 3; any other line about route 3 says why it did not.
constexpr const char* kUnifiedBuilt = "route 3 (cuda-uvm, unified memory): built";
constexpr const char* kUnifiedLine = "route 3 (cuda-uvm, unified memory):";

struct DeviceObject {
    int route = kDeviceRoute;
    const Card* card = nullptr;
    Form form = Form::Advised;  // route 3: how its buffers are placed
};

struct PlatformObject {
    int route = kDeviceRoute;
    std::vector<DeviceObject*> devices;
};

struct ContextObject {
    cu::Context context = nullptr;
    const DeviceObject* device = nullptr;
};

struct QueueObject {
    ContextObject* context = nullptr;
    cu::Stream stream = nullptr;
};

struct ProgramObject {
    ContextObject* context = nullptr;
    std::string source;
    std::vector<unsigned char> binary;
    cu::Module module = nullptr;
    std::string log;
};

struct KernelObject {
    ProgramObject* program = nullptr;
    cu::Function function = nullptr;
    int max_threads = 0, local_bytes = 0;
    std::vector<std::vector<unsigned char>> arguments;
    std::vector<std::size_t> shared;  // per argument: the bytes of a local-memory argument
};

// A buffer: device memory, pinned host memory, managed memory or (route 3's system form) the
// host's pageable memory.
enum class Kind { Device, Pinned, Managed, System };
struct Buffer {
    Kind kind = Kind::Device;
    std::size_t bytes = 0;
    ContextObject* context = nullptr;
    bool staging = false;      // made for the host side of transfers (CL_MEM_ALLOC_HOST_PTR)
    // managed with placement (forms staged, advised): whether the whole buffer was sent to the
    // card once, and the range a host map took back from it since (empty: all on the card)
    bool populated = false;
    std::size_t away_begin = 0, away_end = 0;
    bool host_side = false;  // mapped form: an input kept in host memory, mapped for the card
    bool mapped_write = false;  // the open map writes (its unmap sends the range to the card)
    std::size_t mapped_offset = 0, mapped_bytes = 0;
};

// The process's routes: the driver, the cards and the platforms, and the buffer registry.
// Never destroyed (the lane's handles may outlive any static destructor order).
struct Routes {
    std::mutex lock;
    bool attempted = false, ready = false;
    std::string why;
    void* library = nullptr;
    cu::Driver driver;
    std::string driver_version;  // "13.5"
    std::vector<Card> cards;
    std::vector<DeviceObject> devices;  // route 2 for every card, then route 3 for each unified card
    std::vector<PlatformObject> platforms;
    std::map<std::uintptr_t, Buffer> buffers;
    std::string unified_why;  // why route 3 is not offered on a card ("" where it is on all)
};

Routes& routes() {
    static Routes* r = new Routes();
    return *r;
}

std::atomic<bool> driver_opened{false};

// Makes the context's card current on this thread. The driver's result.
cu::Result use(const ContextObject* context) {
    return routes().driver.CtxSetCurrent(context->context);
}

// The CUmemLocation of `where`: a card's ordinal, or cu::kDeviceCpu for the host.
cu::Location location_of(cu::Device where) {
    return where == cu::kDeviceCpu ? cu::Location{cu::kLocationHost, 0} : cu::Location{cu::kLocationDevice, where};
}

// One placement hint on a managed range, by whichever form the driver exports. The driver's
// result (cu::kNotSupported where it exports neither).
cu::Result advise(std::uintptr_t address, std::size_t bytes, int advice, cu::Device where) {
    const cu::Driver& d = routes().driver;
    const auto p = static_cast<cu::DevicePtr>(address);
    if (d.MemAdviseLocation != nullptr) return d.MemAdviseLocation(p, bytes, advice, location_of(where));
    if (d.MemAdviseOrdinal != nullptr) return d.MemAdviseOrdinal(p, bytes, advice, where);
    return cu::kNotSupported;
}

// One prefetch of a managed range to `where`, on `stream`, asynchronous to the host. The
// driver's result.
cu::Result prefetch(std::uintptr_t address, std::size_t bytes, cu::Device where, cu::Stream stream) {
    if (bytes == 0) return cu::kSuccess;
    const cu::Driver& d = routes().driver;
    const auto p = static_cast<cu::DevicePtr>(address);
    if (d.MemPrefetchLocation != nullptr) return d.MemPrefetchLocation(p, bytes, location_of(where), 0, stream);
    if (d.MemPrefetchOrdinal != nullptr) return d.MemPrefetchOrdinal(p, bytes, where, stream);
    return cu::kNotSupported;
}

// THE PLACEMENT of a new managed buffer of route 3 (forms staged and advised): the host side of
// transfers preferred on the host and mapped for the card, which reads it over the bus as it
// reads pinned memory; every other buffer preferred on the card. The driver's result.
cu::Result place(std::uintptr_t address, std::size_t bytes, bool staging, cu::Device card) {
    if (!staging) return advise(address, bytes, cu::kAdviseSetPreferredLocation, card);
    cu::Result result = advise(address, bytes, cu::kAdviseSetPreferredLocation, cu::kDeviceCpu);
    if (result == cu::kSuccess) result = advise(address, bytes, cu::kAdviseSetAccessedBy, card);
    return result;
}

// Writes `bytes` of `data` as a query's answer (OpenCL's size protocol).
cl::Int answer(const void* data, std::size_t bytes, std::size_t size, void* value, std::size_t* size_ret) {
    if (size_ret != nullptr) *size_ret = bytes;
    if (value != nullptr) {
        if (size < bytes) return kInvalidValue;
        std::memcpy(value, data, bytes);
    }
    return cl::kSuccess;
}

cl::Int answer_text(const std::string& text, std::size_t size, void* value, std::size_t* size_ret) {
    return answer(text.c_str(), text.size() + 1, size, value, size_ret);
}

template <class T>
cl::Int answer_value(T v, std::size_t size, void* value, std::size_t* size_ret) {
    return answer(&v, sizeof(T), size, value, size_ret);
}

// ------------------------------------------------------------------ the shipped programs

// FNV-1a, 64 bits, over a text (python/_cudabuild.py names each fatbin by it). O(text).
std::uint64_t fnv1a(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char c : text) hash = (hash ^ c) * 1099511628211ULL;
    return hash;
}

// The folder of the extension this code is linked into: where the build put the fatbins.
std::string kernels_folder() {
    Dl_info info{};
    if (::dladdr(reinterpret_cast<void*>(&fnv1a), &info) == 0 || info.dli_fname == nullptr) return {};
    const std::string path = info.dli_fname;
    const auto slash = path.rfind('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

// The fatbin the build compiled from `source`, or empty with `why`. O(file size).
std::vector<unsigned char> shipped_program(const std::string& source, std::string& why) {
    char name[48];
    std::snprintf(name, sizeof(name), "lane-cuda-%016llx.fatbin", static_cast<unsigned long long>(fnv1a(source)));
    const std::string path = kernels_folder() + "/" + name;
    std::ifstream input(path, std::ios::binary);
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (bytes.empty())
        why = "the build compiled no CUDA program for this source (" + path +
              "): it found no CUDA toolkit or no card, or the source is not the lane's own";
    return bytes;
}

template <class F>
bool take(void* library, const char* name, F& slot) {
    void* symbol = ::dlsym(library, name);
    if (symbol == nullptr) return false;
    slot = reinterpret_cast<F>(symbol);
    return true;
}

// ------------------------------------------------------------------ the entry points

cl::Int get_platform_ids(cl::Uint entries, cl::PlatformId* platforms, cl::Uint* count) {
    Routes& r = routes();
    if (count != nullptr) *count = static_cast<cl::Uint>(r.platforms.size());
    if (platforms != nullptr) {
        if (entries == 0) return kInvalidValue;
        for (cl::Uint i = 0; i < entries && i < r.platforms.size(); ++i)
            platforms[i] = reinterpret_cast<cl::PlatformId>(&r.platforms[i]);
    }
    return r.platforms.empty() ? kDeviceNotFound : cl::kSuccess;
}

cl::Int get_platform_info(cl::PlatformId platform, cl::Uint what, std::size_t size, void* value, std::size_t* ret) {
    const auto* p = reinterpret_cast<const PlatformObject*>(platform);
    if (p == nullptr) return kInvalidPlatform;
    if (what == cl::kPlatformName)
        return answer_text(p->route == kUnifiedRoute ? "CUDA driver, unified memory" : "CUDA driver, device memory",
                           size, value, ret);
    if (what == cl::kPlatformVersion) return answer_text("CUDA " + routes().driver_version, size, value, ret);
    return kInvalidValue;
}

cl::Int get_device_ids(cl::PlatformId platform, cl::Bitfield type, cl::Uint entries, cl::DeviceId* devices,
                       cl::Uint* count) {
    const auto* p = reinterpret_cast<const PlatformObject*>(platform);
    if (p == nullptr) return kInvalidPlatform;
    const bool wanted = (type & (cl::kDeviceTypeGpu | 1u)) != 0 || type == cl::kDeviceTypeAll;
    const cl::Uint n = wanted ? static_cast<cl::Uint>(p->devices.size()) : 0;
    if (count != nullptr) *count = n;
    if (devices != nullptr)
        for (cl::Uint i = 0; i < entries && i < n; ++i) devices[i] = reinterpret_cast<cl::DeviceId>(p->devices[i]);
    return n == 0 ? kDeviceNotFound : cl::kSuccess;
}

cl::Int get_device_info(cl::DeviceId device, cl::Uint what, std::size_t size, void* value, std::size_t* ret) {
    const auto* d = reinterpret_cast<const DeviceObject*>(device);
    if (d == nullptr || d->card == nullptr) return kInvalidDevice;
    const Card& c = *d->card;
    switch (what) {
        case cl::kDeviceType: return answer_value<cl::Bitfield>(cl::kDeviceTypeGpu, size, value, ret);
        case cl::kDeviceMaxComputeUnits: return answer_value<cl::Uint>(static_cast<cl::Uint>(c.units), size, value, ret);
        case cl::kDeviceMaxWorkGroupSize:
            return answer_value<std::size_t>(static_cast<std::size_t>(c.max_threads), size, value, ret);
        case cl::kDeviceMaxMemAllocSize:
        case cl::kDeviceGlobalMemSize: return answer_value<cl::Ulong>(c.memory, size, value, ret);
        case cl::kDeviceLocalMemSize:
            return answer_value<cl::Ulong>(static_cast<cl::Ulong>(c.shared_bytes), size, value, ret);
        case cl::kDeviceName:  // route 3's devices name their form: one device per card and form
            return answer_text(d->route == kUnifiedRoute ? c.name + " [unified memory: " + form_name(d->form) + "]"
                                                         : c.name,
                               size, value, ret);
        case cl::kDeviceVendor: return answer_text("NVIDIA Corporation", size, value, ret);
        case cl::kDriverVersion: return answer_text(routes().driver_version, size, value, ret);
        case cl::kDeviceVersion:
            return answer_text("CUDA " + std::to_string(c.major) + "." + std::to_string(c.minor), size, value, ret);
        case kDeviceProfile: return answer_text("FULL_PROFILE", size, value, ret);
        case cl::kDeviceExtensions:
            return answer_text("cl_khr_fp64 cl_khr_int64_base_atomics cl_khr_pci_bus_info", size, value, ret);
        case cl::kDeviceHostUnifiedMemory:
            return answer_value<cl::Bool>(d->route == kUnifiedRoute ? 1u : 0u, size, value, ret);
        case kDevicePciBusInfo: {
            const cl::Uint pci[4] = {c.pci_domain, c.pci_bus, c.pci_device, 0};
            return answer(pci, sizeof(pci), size, value, ret);
        }
        default: return kInvalidValue;
    }
}

cl::Context create_context(const cl::ContextProperty*, cl::Uint count, const cl::DeviceId* devices,
                           void (*)(const char*, const void*, std::size_t, void*), void*, cl::Int* rc) {
    const auto* d = count == 1 && devices != nullptr ? reinterpret_cast<const DeviceObject*>(devices[0]) : nullptr;
    if (d == nullptr) {
        if (rc != nullptr) *rc = kInvalidDevice;
        return nullptr;
    }
    auto* context = new ContextObject();
    context->device = d;
    const cu::Result result = routes().driver.DevicePrimaryCtxRetain(&context->context, d->card->ordinal);
    if (result != cu::kSuccess) {
        delete context;
        if (rc != nullptr) *rc = failed(result);
        return nullptr;
    }
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::Context>(context);
}

cl::CommandQueue create_queue(cl::Context context, cl::DeviceId, cl::Bitfield, cl::Int* rc) {
    auto* c = reinterpret_cast<ContextObject*>(context);
    auto* queue = new QueueObject();
    queue->context = c;
    cu::Result result = use(c);
    if (result == cu::kSuccess) result = routes().driver.StreamCreate(&queue->stream, cu::kStreamNonBlocking);
    if (result != cu::kSuccess) {
        delete queue;
        if (rc != nullptr) *rc = failed(result);
        return nullptr;
    }
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::CommandQueue>(queue);
}

cl::Program create_program_with_source(cl::Context context, cl::Uint count, const char** strings,
                                       const std::size_t* lengths, cl::Int* rc) {
    auto* program = new ProgramObject();
    program->context = reinterpret_cast<ContextObject*>(context);
    for (cl::Uint i = 0; i < count; ++i)
        program->source += lengths != nullptr && lengths[i] != 0 ? std::string(strings[i], lengths[i]) : std::string(strings[i]);
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::Program>(program);
}

cl::Program create_program_with_binary(cl::Context context, cl::Uint count, const cl::DeviceId*,
                                       const std::size_t* lengths, const unsigned char** binaries, cl::Int* status,
                                       cl::Int* rc) {
    if (count != 1 || lengths == nullptr || binaries == nullptr || lengths[0] == 0) {
        if (rc != nullptr) *rc = kInvalidValue;
        return nullptr;
    }
    auto* program = new ProgramObject();
    program->context = reinterpret_cast<ContextObject*>(context);
    program->binary.assign(binaries[0], binaries[0] + lengths[0]);
    if (status != nullptr) status[0] = cl::kSuccess;
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::Program>(program);
}

// A program from source is the fatbin the build compiled from that source (the options are the
// identity's, not a compiler's: the build compiled it).
cl::Int build_program(cl::Program handle, cl::Uint, const cl::DeviceId*, const char*, void (*)(cl::Program, void*),
                      void*) {
    auto* program = reinterpret_cast<ProgramObject*>(handle);
    if (program == nullptr) return kInvalidValue;
    if (program->module != nullptr) return cl::kSuccess;
    if (program->binary.empty()) {
        program->binary = shipped_program(program->source, program->log);
        if (program->binary.empty()) return kBuildFailure;
    }
    cu::Result result = use(program->context);
    if (result == cu::kSuccess) result = routes().driver.ModuleLoadData(&program->module, program->binary.data());
    if (result != cu::kSuccess) {
        program->module = nullptr;
        program->log += "the card refused the built kernels (CUDA error " + std::to_string(result) +
                        "; 209: none for this card's architecture)";
        return program->source.empty() ? kInvalidBinary : kBuildFailure;
    }
    return cl::kSuccess;
}

cl::Int get_program_build_info(cl::Program handle, cl::DeviceId, cl::Uint what, std::size_t size, void* value,
                               std::size_t* ret) {
    const auto* program = reinterpret_cast<const ProgramObject*>(handle);
    if (program == nullptr || what != cl::kProgramBuildLog) return kInvalidValue;
    return answer_text(program->log, size, value, ret);
}

// A program built from the shipped fatbin offers no binary: the lane's own cache would only copy
// a file the package already holds.
cl::Int get_program_info(cl::Program handle, cl::Uint what, std::size_t size, void* value, std::size_t* ret) {
    const auto* program = reinterpret_cast<const ProgramObject*>(handle);
    if (program == nullptr || program->binary.empty() || !program->source.empty()) return kInvalidValue;
    if (what == cl::kProgramBinarySizes) return answer_value<std::size_t>(program->binary.size(), size, value, ret);
    if (what == cl::kProgramBinaries) {
        if (ret != nullptr) *ret = sizeof(unsigned char*);
        if (value == nullptr) return cl::kSuccess;
        if (size < sizeof(unsigned char*)) return kInvalidValue;
        unsigned char* destination = *static_cast<unsigned char**>(value);
        if (destination == nullptr) return kInvalidValue;
        std::memcpy(destination, program->binary.data(), program->binary.size());
        return cl::kSuccess;
    }
    return kInvalidValue;
}

cl::Kernel create_kernel(cl::Program handle, const char* name, cl::Int* rc) {
    auto* program = reinterpret_cast<ProgramObject*>(handle);
    if (program == nullptr || program->module == nullptr || name == nullptr) {
        if (rc != nullptr) *rc = kInvalidValue;
        return nullptr;
    }
    auto* kernel = new KernelObject();
    kernel->program = program;
    const cu::Driver& d = routes().driver;
    cu::Result result = use(program->context);
    if (result == cu::kSuccess) result = d.ModuleGetFunction(&kernel->function, program->module, name);
    if (result == cu::kSuccess) result = d.FuncGetAttribute(&kernel->max_threads, cu::kFuncMaxThreadsPerBlock,
                                                           kernel->function);
    if (result == cu::kSuccess) result = d.FuncGetAttribute(&kernel->local_bytes, cu::kFuncLocalSizeBytes,
                                                           kernel->function);
    if (result != cu::kSuccess) {
        delete kernel;
        if (rc != nullptr) *rc = kInvalidKernelName;
        return nullptr;
    }
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::Kernel>(kernel);
}

// A buffer's argument is its handle's 8 bytes, which are its address; a local-memory argument
// (no value) is a null pointer the kernel rebinds to the launch's dynamic shared memory
// (LANE_LOCAL_BIND), its size added to the launch's.
cl::Int set_kernel_arg(cl::Kernel handle, cl::Uint index, std::size_t size, const void* value) {
    auto* kernel = reinterpret_cast<KernelObject*>(handle);
    if (kernel == nullptr || index > 64) return kInvalidArgIndex;
    if (kernel->arguments.size() <= index) {
        kernel->arguments.resize(index + 1);
        kernel->shared.resize(index + 1, 0);
    }
    if (value == nullptr) {
        kernel->arguments[index].assign(sizeof(void*), 0);
        kernel->shared[index] = size;
    } else {
        const auto* bytes = static_cast<const unsigned char*>(value);
        kernel->arguments[index].assign(bytes, bytes + size);
        kernel->shared[index] = 0;
    }
    return cl::kSuccess;
}

cl::Int get_kernel_work_group_info(cl::Kernel handle, cl::DeviceId device, cl::Uint what, std::size_t size,
                                   void* value, std::size_t* ret) {
    const auto* kernel = reinterpret_cast<const KernelObject*>(handle);
    const auto* d = reinterpret_cast<const DeviceObject*>(device);
    if (kernel == nullptr || d == nullptr) return kInvalidValue;
    if (what == cl::kKernelWorkGroupSize)
        return answer_value<std::size_t>(static_cast<std::size_t>(kernel->max_threads), size, value, ret);
    if (what == cl::kKernelPreferredWorkGroupSizeMultiple)
        return answer_value<std::size_t>(static_cast<std::size_t>(d->card->warp), size, value, ret);
    if (what == cl::kKernelPrivateMemSize)
        return answer_value<cl::Ulong>(static_cast<cl::Ulong>(kernel->local_bytes), size, value, ret);
    return kInvalidValue;
}

// Records `event` on the queue when the caller asks for one. The driver's result.
cu::Result record(const QueueObject* queue, cl::Event* event) {
    if (event == nullptr) return cu::kSuccess;
    const cu::Driver& d = routes().driver;
    cu::Event e = nullptr;
    cu::Result result = d.EventCreate(&e, cu::kEventDisableTiming);
    if (result == cu::kSuccess) result = d.EventRecord(e, queue->stream);
    if (result != cu::kSuccess) {
        if (e != nullptr) d.EventDestroy(e);
        *event = nullptr;
        return result;
    }
    *event = reinterpret_cast<cl::Event>(e);
    return cu::kSuccess;
}

// The kind of a registered buffer, or false when `mem` names none.
bool lookup(cl::Mem mem, Buffer& buffer) {
    Routes& r = routes();
    std::lock_guard<std::mutex> guard(r.lock);
    const auto found = r.buffers.find(reinterpret_cast<std::uintptr_t>(mem));
    if (found == r.buffers.end()) return false;
    buffer = found->second;
    return true;
}

// Changes the registered buffer at `address` under the registry's lock; false when none is.
template <class Change>
bool update(std::uintptr_t address, Change change) {
    Routes& r = routes();
    std::lock_guard<std::mutex> guard(r.lock);
    const auto found = r.buffers.find(address);
    if (found == r.buffers.end()) return false;
    change(found->second);
    return true;
}

// SENDS A PLACED MANAGED BUFFER TO THE CARD (forms staged and advised) on the queue's stream,
// ahead of the copy, fill or kernel that touches it there: the whole buffer the first time, and
// afterwards only the range a host map took from the card, so the card finds its pages
// resident instead of faulting them in one by one, and a large kept buffer is not moved whole
// for a small call. Any other buffer, and a staging half, is left where it is. The driver's
// result.
cu::Result to_card(const QueueObject* queue, std::uintptr_t address) {
    if (queue->context->device->route != kUnifiedRoute || !placed_form(queue->context->device->form))
        return cu::kSuccess;
    std::size_t begin = 0, end = 0;
    update(address, [&](Buffer& b) {
        if (b.kind != Kind::Managed || b.staging || b.host_side) return;
        begin = b.populated ? b.away_begin : 0;
        end = b.populated ? b.away_end : b.bytes;
        b.populated = true;
        b.away_begin = b.away_end = 0;
    });
    if (end <= begin) return cu::kSuccess;
    const cu::Result result =
        prefetch(address + begin, end - begin, queue->context->device->card->ordinal, queue->stream);
    if (result != cu::kSuccess)
        update(address, [&](Buffer& b) {  // still away: the next use tries again
            b.away_begin = begin;
            b.away_end = end;
        });
    return result;
}

// System memory for route 3's system form: page-aligned, whole pages. Null when refused.
void* system_memory(std::size_t bytes) {
    constexpr std::size_t kPage = 4096;
    return std::aligned_alloc(kPage, std::max<std::size_t>((bytes + kPage - 1) / kPage * kPage, kPage));
}

cl::Mem create_buffer(cl::Context context, cl::Bitfield flags, std::size_t bytes, void*, cl::Int* rc) {
    auto* c = reinterpret_cast<ContextObject*>(context);
    Routes& r = routes();
    const cu::Driver& d = r.driver;
    cu::Result result = use(c);
    Buffer buffer;
    buffer.bytes = bytes;
    buffer.context = c;
    std::uintptr_t address = 0;
    if (result == cu::kSuccess) {
        if (c->device->route == kUnifiedRoute && c->device->form == Form::System) {
            buffer.kind = Kind::System;
            buffer.staging = (flags & cl::kMemAllocHostPtr) != 0;
            address = reinterpret_cast<std::uintptr_t>(system_memory(bytes));
        } else if (c->device->route == kUnifiedRoute) {
            buffer.kind = Kind::Managed;
            buffer.staging = (flags & cl::kMemAllocHostPtr) != 0;
            cu::DevicePtr p = 0;
            result = d.MemAllocManaged(&p, bytes, cu::kMemAttachGlobal);
            address = static_cast<std::uintptr_t>(p);
            if (result == cu::kSuccess && c->device->form != Form::Managed) {
                result = place(address, bytes, buffer.staging, c->device->card->ordinal);
                if (result != cu::kSuccess) d.MemFree(p);
            }
        } else if ((flags & cl::kMemAllocHostPtr) != 0) {
            buffer.kind = Kind::Pinned;
            void* p = nullptr;
            result = d.MemHostAlloc(&p, bytes, 0);
            address = reinterpret_cast<std::uintptr_t>(p);
        } else {
            buffer.kind = Kind::Device;
            cu::DevicePtr p = 0;
            result = d.MemAlloc(&p, bytes);
            address = static_cast<std::uintptr_t>(p);
        }
    }
    if (result != cu::kSuccess || address == 0) {
        if (rc != nullptr) *rc = result != cu::kSuccess ? failed(result) : kAllocationFailure;
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> guard(r.lock);
        r.buffers[address] = buffer;
    }
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<cl::Mem>(address);
}

cl::Int release_mem_object(cl::Mem mem) {
    Routes& r = routes();
    Buffer buffer;
    {
        std::lock_guard<std::mutex> guard(r.lock);
        const auto found = r.buffers.find(reinterpret_cast<std::uintptr_t>(mem));
        if (found == r.buffers.end()) return kInvalidMemObject;
        buffer = found->second;
        r.buffers.erase(found);
    }
    cu::Result result = use(buffer.context);
    if (result == cu::kSuccess && buffer.kind == Kind::System) {
        // host memory a kernel may still read: every stream of the card's context drains first
        result = r.driver.CtxSynchronize();
        if (result == cu::kSuccess) std::free(reinterpret_cast<void*>(mem));
    } else if (result == cu::kSuccess) {
        result = buffer.kind == Kind::Pinned ? r.driver.MemFreeHost(reinterpret_cast<void*>(mem))
                                             : r.driver.MemFree(reinterpret_cast<cu::DevicePtr>(mem));
    }
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

// A COPY OR FILL ON SYSTEM MEMORY (route 3's system form) is the host's: the queue's stream
// drains (a kernel before it may still use the buffer), then the host moves the bytes, so the
// order is the queue's as on every other buffer. The driver's result.
cu::Result host_side(const QueueObject* queue) { return routes().driver.StreamSynchronize(queue->stream); }

// One copy between a buffer (at `offset`) and host memory, on the queue's stream: to the
// buffer when `to_buffer`, else from it; synchronised when blocking.
cl::Int copy(cl::CommandQueue handle, cl::Mem mem, cl::Bool blocking, std::size_t offset, std::size_t bytes,
             void* host, bool to_buffer, cl::Event* event) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    Buffer buffer;
    if (queue == nullptr || !lookup(mem, buffer)) return kInvalidMemObject;
    if (offset + bytes > buffer.bytes) return kInvalidValue;
    const cu::Driver& d = routes().driver;
    const cu::DevicePtr at = static_cast<cu::DevicePtr>(reinterpret_cast<std::uintptr_t>(mem) + offset);
    const cu::DevicePtr other = static_cast<cu::DevicePtr>(reinterpret_cast<std::uintptr_t>(host));
    cu::Result result = use(queue->context);
    if (result == cu::kSuccess && bytes > 0 && buffer.kind == Kind::System) {
        result = host_side(queue);
        if (result == cu::kSuccess) {
            char* inside = reinterpret_cast<char*>(mem) + offset;
            if (to_buffer) std::memcpy(inside, host, bytes);
            else std::memcpy(host, inside, bytes);
        }
    } else if (result == cu::kSuccess && bytes > 0) {
        if (to_buffer) result = to_card(queue, reinterpret_cast<std::uintptr_t>(mem));
        if (result == cu::kSuccess)
            result = to_buffer ? d.MemcpyAsync(at, other, bytes, queue->stream)
                               : d.MemcpyAsync(other, at, bytes, queue->stream);
    }
    if (result == cu::kSuccess) result = record(queue, event);
    if (result == cu::kSuccess && blocking) result = d.StreamSynchronize(queue->stream);
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

cl::Int enqueue_write_buffer(cl::CommandQueue queue, cl::Mem mem, cl::Bool blocking, std::size_t offset,
                             std::size_t bytes, const void* host, cl::Uint, const cl::Event*, cl::Event* event) {
    return copy(queue, mem, blocking, offset, bytes, const_cast<void*>(host), true, event);
}

cl::Int enqueue_read_buffer(cl::CommandQueue queue, cl::Mem mem, cl::Bool blocking, std::size_t offset,
                            std::size_t bytes, void* host, cl::Uint, const cl::Event*, cl::Event* event) {
    return copy(queue, mem, blocking, offset, bytes, host, false, event);
}

// A fill whose pattern is one repeated byte, or a 2- or 4-byte value (the lane fills zeros).
cl::Int enqueue_fill_buffer(cl::CommandQueue handle, cl::Mem mem, const void* pattern, std::size_t pattern_bytes,
                            std::size_t offset, std::size_t bytes, cl::Uint, const cl::Event*, cl::Event* event) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    Buffer buffer;
    if (queue == nullptr || !lookup(mem, buffer)) return kInvalidMemObject;
    if (pattern == nullptr || pattern_bytes == 0 || offset + bytes > buffer.bytes || bytes % pattern_bytes != 0)
        return kInvalidValue;
    const auto* p = static_cast<const unsigned char*>(pattern);
    const bool one_byte = std::all_of(p, p + pattern_bytes, [&](unsigned char b) { return b == p[0]; });
    const cu::Driver& d = routes().driver;
    const cu::DevicePtr at = static_cast<cu::DevicePtr>(reinterpret_cast<std::uintptr_t>(mem) + offset);
    cu::Result result = use(queue->context);
    if (!one_byte && pattern_bytes != 2 && pattern_bytes != 4) return kInvalidValue;
    if (result == cu::kSuccess && bytes > 0 && buffer.kind == Kind::System) {
        result = host_side(queue);
        char* inside = reinterpret_cast<char*>(mem) + offset;
        if (result == cu::kSuccess && one_byte) std::memset(inside, p[0], bytes);
        for (std::size_t at_byte = 0; result == cu::kSuccess && !one_byte && at_byte < bytes; at_byte += pattern_bytes)
            std::memcpy(inside + at_byte, p, pattern_bytes);
    } else if (result == cu::kSuccess && bytes > 0) {
        result = to_card(queue, reinterpret_cast<std::uintptr_t>(mem));
        if (result == cu::kSuccess && one_byte) {
            result = d.MemsetD8Async(at, p[0], bytes, queue->stream);
        } else if (result == cu::kSuccess && pattern_bytes == 4) {
            unsigned value = 0;
            std::memcpy(&value, p, 4);
            result = d.MemsetD32Async(at, value, bytes / 4, queue->stream);
        } else if (result == cu::kSuccess) {
            unsigned short value = 0;
            std::memcpy(&value, p, 2);
            result = d.MemsetD16Async(at, value, bytes / 2, queue->stream);
        }
    }
    if (result == cu::kSuccess) result = record(queue, event);
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

// One dimension; the groups as given (the lane rounds the work up to whole groups), or, when
// none is given, the largest group of at most 256 that divides the work.
cl::Int enqueue_nd_range_kernel(cl::CommandQueue handle, cl::Kernel kernel_handle, cl::Uint dimensions,
                                const std::size_t* offset, const std::size_t* global, const std::size_t* local,
                                cl::Uint, const cl::Event*, cl::Event* event) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    auto* kernel = reinterpret_cast<KernelObject*>(kernel_handle);
    if (queue == nullptr || kernel == nullptr || dimensions != 1 || global == nullptr || global[0] == 0 ||
        (offset != nullptr && offset[0] != 0))
        return kInvalidValue;
    std::size_t group = local != nullptr ? local[0] : 0;
    if (group == 0) {
        const std::size_t most = std::min<std::size_t>(256, static_cast<std::size_t>(std::max(kernel->max_threads, 1)));
        group = std::min(most, global[0]);
        while (global[0] % group != 0) --group;
    }
    if (group > static_cast<std::size_t>(kernel->max_threads) || global[0] % group != 0 ||
        global[0] / group > 0x7FFFFFFFu)
        return kInvalidWorkGroupSize;
    std::vector<void*> parameters;
    std::size_t shared = 0;
    for (std::size_t i = 0; i < kernel->arguments.size(); ++i) {
        parameters.push_back(kernel->arguments[i].data());
        shared += kernel->shared[i];
    }
    const cu::Driver& d = routes().driver;
    cu::Result result = use(queue->context);
    // every placed managed buffer the kernel is given goes to the card first (to_card: a no-op
    // for any other argument, which matches no buffer of the registry)
    for (std::size_t i = 0; result == cu::kSuccess && i < kernel->arguments.size(); ++i) {
        if (kernel->arguments[i].size() != sizeof(std::uintptr_t) || kernel->shared[i] != 0) continue;
        std::uintptr_t address = 0;
        std::memcpy(&address, kernel->arguments[i].data(), sizeof(address));
        if (address != 0) result = to_card(queue, address);
    }
    if (result == cu::kSuccess)
        result = d.LaunchKernel(kernel->function, static_cast<unsigned>(global[0] / group), 1, 1,
                                static_cast<unsigned>(group), 1, 1, static_cast<unsigned>(shared), queue->stream,
                                parameters.data(), nullptr);
    if (result == cu::kSuccess) result = record(queue, event);
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

// Pinned, managed and system buffers are the host's memory already: mapping one is its address.
// ROUTE 3's ADVISED FORM moves the pages around the host's access: a map takes its range back
// to the host first (one prefetch on the stream, then the wait), so the host reads and writes
// resident pages without a fault per page; the unmap of a map that wrote sends the range to the
// card again, and a map that read leaves it to the next use (to_card). THE MAPPED FORM keeps a
// buffer the host writes (an input) in host memory from its first write map on: preferred on
// the host, mapped for the card, never prefetched either way.
void* enqueue_map_buffer(cl::CommandQueue handle, cl::Mem mem, cl::Bool blocking, cl::Bitfield flags,
                         std::size_t offset, std::size_t bytes, cl::Uint, const cl::Event*, cl::Event* event,
                         cl::Int* rc) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    Buffer buffer;
    if (queue == nullptr || !lookup(mem, buffer) || offset + bytes > buffer.bytes) {
        if (rc != nullptr) *rc = kInvalidMemObject;
        return nullptr;
    }
    if (buffer.kind == Kind::Device) {
        if (rc != nullptr) *rc = kInvalidOperation;
        return nullptr;
    }
    const cu::Driver& d = routes().driver;
    const auto address = reinterpret_cast<std::uintptr_t>(mem);
    cu::Result result = use(queue->context);
    const Form form = queue->context->device->form;
    const bool placed = buffer.kind == Kind::Managed && !buffer.staging &&
                        queue->context->device->route == kUnifiedRoute &&
                        (form == Form::Advised || form == Form::Mapped);
    const bool reads = (flags & cl::kMapRead) != 0;
    const bool keep_home = placed && form == Form::Mapped && !reads && !buffer.host_side;
    if (result == cu::kSuccess && keep_home)
        result = advise(address, buffer.bytes, cu::kAdviseSetPreferredLocation, cu::kDeviceCpu);
    if (result == cu::kSuccess && keep_home)
        result = advise(address, buffer.bytes, cu::kAdviseSetAccessedBy, queue->context->device->card->ordinal);
    if (result == cu::kSuccess && placed && buffer.populated && !buffer.host_side && bytes > 0)
        result = prefetch(address + offset, bytes, cu::kDeviceCpu, queue->stream);
    if (result == cu::kSuccess && placed)
        update(address, [&](Buffer& b) {
            b.host_side = b.host_side || keep_home;
            if (b.populated && !b.host_side && bytes > 0) {  // the range is the host's now: away from the card
                b.away_begin = b.away_end > b.away_begin ? std::min(b.away_begin, offset) : offset;
                b.away_end = std::max(b.away_end, offset + bytes);
            }
            b.mapped_write = !reads;
            b.mapped_offset = offset;
            b.mapped_bytes = bytes;
        });
    if (result == cu::kSuccess && blocking) result = d.StreamSynchronize(queue->stream);
    if (result == cu::kSuccess) result = record(queue, event);
    if (result != cu::kSuccess) {
        if (rc != nullptr) *rc = failed(result);
        return nullptr;
    }
    if (rc != nullptr) *rc = cl::kSuccess;
    return reinterpret_cast<char*>(mem) + offset;
}

cl::Int enqueue_unmap(cl::CommandQueue handle, cl::Mem mem, void*, cl::Uint, const cl::Event*, cl::Event* event) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    if (queue == nullptr) return kInvalidValue;
    cu::Result result = use(queue->context);
    // the advised form's written range goes to the card on the stream, ahead of the kernel that
    // reads it (a buffer never sent goes whole at its first use instead: to_card)
    const auto address = reinterpret_cast<std::uintptr_t>(mem);
    std::size_t at = 0, bytes = 0;
    const Form form = queue->context->device->form;
    if (queue->context->device->route == kUnifiedRoute && (form == Form::Advised || form == Form::Mapped))
        update(address, [&](Buffer& b) {
            if (b.kind != Kind::Managed || b.staging || !b.mapped_write) return;
            b.mapped_write = false;
            if (!b.populated || b.host_side) return;
            at = b.mapped_offset;
            bytes = b.mapped_bytes;
            // what the host took is back on the card, unless more was taken than this map wrote
            if (b.away_begin >= at && b.away_end <= at + bytes) b.away_begin = b.away_end = 0;
        });
    if (result == cu::kSuccess && bytes > 0)
        result = prefetch(address + at, bytes, queue->context->device->card->ordinal, queue->stream);
    if (result == cu::kSuccess) result = record(queue, event);
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

cl::Int wait_for_events(cl::Uint count, const cl::Event* events) {
    if (count == 0 || events == nullptr) return kInvalidValue;
    for (cl::Uint i = 0; i < count; ++i) {
        const cu::Result result = routes().driver.EventSynchronize(reinterpret_cast<cu::Event>(events[i]));
        if (result != cu::kSuccess) return failed(result);
    }
    return cl::kSuccess;
}

cl::Int release_event(cl::Event event) {
    const cu::Result result = routes().driver.EventDestroy(reinterpret_cast<cu::Event>(event));
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

cl::Int flush(cl::CommandQueue) { return cl::kSuccess; }

cl::Int finish(cl::CommandQueue handle) {
    const auto* queue = reinterpret_cast<const QueueObject*>(handle);
    if (queue == nullptr) return kInvalidValue;
    cu::Result result = use(queue->context);
    if (result == cu::kSuccess) result = routes().driver.StreamSynchronize(queue->stream);
    return result == cu::kSuccess ? cl::kSuccess : failed(result);
}

cl::Int release_kernel(cl::Kernel kernel) {
    delete reinterpret_cast<KernelObject*>(kernel);
    return cl::kSuccess;
}

cl::Int release_program(cl::Program handle) {
    auto* program = reinterpret_cast<ProgramObject*>(handle);
    if (program == nullptr) return kInvalidValue;
    if (program->module != nullptr && use(program->context) == cu::kSuccess)
        routes().driver.ModuleUnload(program->module);
    delete program;
    return cl::kSuccess;
}

cl::Int release_queue(cl::CommandQueue handle) {
    auto* queue = reinterpret_cast<QueueObject*>(handle);
    if (queue == nullptr) return kInvalidValue;
    if (use(queue->context) == cu::kSuccess) routes().driver.StreamDestroy(queue->stream);
    delete queue;
    return cl::kSuccess;
}

cl::Int release_context(cl::Context handle) {
    auto* context = reinterpret_cast<ContextObject*>(handle);
    if (context == nullptr) return kInvalidValue;
    routes().driver.DevicePrimaryCtxRelease(context->device->card->ordinal);
    delete context;
    return cl::kSuccess;
}

// Binds the driver's entry points; false when one is missing.
bool bind_driver(void* l, cu::Driver& d) {
    return take(l, "cuInit", d.Init) && take(l, "cuDriverGetVersion", d.DriverGetVersion) &&
           take(l, "cuDeviceGetCount", d.DeviceGetCount) && take(l, "cuDeviceGet", d.DeviceGet) &&
           take(l, "cuDeviceGetName", d.DeviceGetName) && take(l, "cuDeviceTotalMem_v2", d.DeviceTotalMem) &&
           take(l, "cuDeviceGetAttribute", d.DeviceGetAttribute) &&
           take(l, "cuDevicePrimaryCtxRetain", d.DevicePrimaryCtxRetain) &&
           take(l, "cuDevicePrimaryCtxRelease_v2", d.DevicePrimaryCtxRelease) &&
           take(l, "cuCtxSetCurrent", d.CtxSetCurrent) && take(l, "cuStreamCreate", d.StreamCreate) &&
           take(l, "cuStreamDestroy_v2", d.StreamDestroy) && take(l, "cuStreamSynchronize", d.StreamSynchronize) &&
           take(l, "cuEventCreate", d.EventCreate) && take(l, "cuEventRecord", d.EventRecord) &&
           take(l, "cuEventSynchronize", d.EventSynchronize) && take(l, "cuEventDestroy_v2", d.EventDestroy) &&
           take(l, "cuMemAlloc_v2", d.MemAlloc) && take(l, "cuMemAllocManaged", d.MemAllocManaged) &&
           take(l, "cuMemFree_v2", d.MemFree) && take(l, "cuMemHostAlloc", d.MemHostAlloc) &&
           take(l, "cuMemFreeHost", d.MemFreeHost) && take(l, "cuMemcpyAsync", d.MemcpyAsync) &&
           take(l, "cuMemsetD8Async", d.MemsetD8Async) && take(l, "cuMemsetD16Async", d.MemsetD16Async) &&
           take(l, "cuMemsetD32Async", d.MemsetD32Async) && take(l, "cuModuleLoadData", d.ModuleLoadData) &&
           take(l, "cuModuleUnload", d.ModuleUnload) && take(l, "cuModuleGetFunction", d.ModuleGetFunction) &&
           take(l, "cuFuncGetAttribute", d.FuncGetAttribute) && take(l, "cuLaunchKernel", d.LaunchKernel);
}

// Binds the optional entry points of route 3 (any of them may be missing). The CUDA 12.2+
// forms first: a driver that exports them also exports the older ones, with the older signature.
void bind_unified(void* l, cu::Driver& d) {
    if (!take(l, "cuMemAdvise_v2", d.MemAdviseLocation)) take(l, "cuMemAdvise", d.MemAdviseOrdinal);
    if (!take(l, "cuMemPrefetchAsync_v2", d.MemPrefetchLocation)) take(l, "cuMemPrefetchAsync", d.MemPrefetchOrdinal);
    take(l, "cuCtxSynchronize", d.CtxSynchronize);
}

// What the package build decided about route 3: "" when it built it, else its line of
// cuda-routes.txt (python/_cudabuild.py), or why there is none. O(file).
std::string unified_build_refusal() {
    const std::string path = kernels_folder() + "/cuda-routes.txt";
    std::ifstream record(path);
    if (!record) return "the package carries no record of its CUDA build (" + path + ")";
    for (std::string line; std::getline(record, line);) {
        if (line.rfind(kUnifiedBuilt, 0) == 0) return {};
        if (line.rfind(kUnifiedLine, 0) == 0) return "the package build did not build it (" + line + ")";
    }
    return "the package was built before route 3 was a build decision (" + path + " says nothing of it)";
}

// THE RULE THAT OFFERS ROUTE 3 on a card, in order (python/_cudabuild.py, unified_verdict,
// applies the same rule to the build machine's cards): the package build built it; the card
// has managed memory, lets the host touch it while kernels run (concurrent managed access) and
// reads pageable host memory (HMM, or address translation services); the driver exports the
// entry points the chosen form needs. "" when it is offered, else why not. O(1).
std::string unified_refusal(const cu::Driver& d, int managed, int concurrent, int pageable,
                            const std::string& build_refusal, Form form) {
    if (!build_refusal.empty()) return build_refusal;
    if (managed == 0) return "the card has no managed memory (CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY 0)";
    if (concurrent == 0)
        return "the host cannot touch managed memory while the card runs (concurrent managed access 0)";
    if (pageable == 0)
        return "the card does not read pageable host memory (pageable memory access 0: no HMM; is nvidia_uvm "
               "loaded with HMM on?)";
    const bool hints = (d.MemAdviseLocation != nullptr || d.MemAdviseOrdinal != nullptr) &&
                       (d.MemPrefetchLocation != nullptr || d.MemPrefetchOrdinal != nullptr);
    if (placed_form(form) && !hints)
        return "the CUDA driver exports no cuMemAdvise / cuMemPrefetchAsync (form " + std::string(form_name(form)) +
               " places its memory with them; DAVINCI_CUDA_UVM_FORM=managed runs without)";
    if (form == Form::System && d.CtxSynchronize == nullptr)
        return "the CUDA driver exports no cuCtxSynchronize (form system frees host memory after it)";
    return {};
}

// Opens the driver and lists the cards and the platforms (under the routes' lock).
bool open_driver(Routes& r) {
    r.library = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (r.library == nullptr) r.library = ::dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    if (r.library == nullptr) {
        r.why = "no CUDA driver (libcuda.so.1)";
        return false;
    }
    cu::Driver& d = r.driver;
    if (!bind_driver(r.library, d)) {
        r.why = "the CUDA driver lacks an entry point the lane needs";
        return false;
    }
    bind_unified(r.library, d);
    const std::string build_refusal = unified_build_refusal();
    driver_opened.store(true, std::memory_order_relaxed);
    const cu::Result started = d.Init(0);
    if (started != cu::kSuccess) {
        r.why = started == 100 ? "no CUDA device" : "the CUDA driver did not start (cuInit returned " +
                                                       std::to_string(started) + ")";
        return false;
    }
    int version = 0, count = 0;
    if (d.DriverGetVersion(&version) != cu::kSuccess || d.DeviceGetCount(&count) != cu::kSuccess || count <= 0) {
        r.why = "no CUDA device";
        return false;
    }
    r.driver_version = std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
    for (int ordinal = 0; ordinal < count && ordinal < 64; ++ordinal) {
        Card card;
        if (d.DeviceGet(&card.ordinal, ordinal) != cu::kSuccess) continue;
        char name[256] = {0};
        std::size_t memory = 0;
        if (d.DeviceGetName(name, sizeof(name) - 1, card.ordinal) != cu::kSuccess ||
            d.DeviceTotalMem(&memory, card.ordinal) != cu::kSuccess)
            continue;
        card.name = name;
        card.memory = memory;
        const auto attribute = [&](int which) {
            int value = 0;
            return d.DeviceGetAttribute(&value, which, card.ordinal) == cu::kSuccess ? value : 0;
        };
        card.major = attribute(cu::kAttrComputeCapabilityMajor);
        card.minor = attribute(cu::kAttrComputeCapabilityMinor);
        card.units = attribute(cu::kAttrMultiprocessorCount);
        card.max_threads = attribute(cu::kAttrMaxThreadsPerBlock);
        card.shared_bytes = attribute(cu::kAttrSharedMemoryPerBlock);
        card.warp = std::max(attribute(cu::kAttrWarpSize), 1);
        card.pci_domain = static_cast<unsigned>(attribute(cu::kAttrPciDomainId));
        card.pci_bus = static_cast<unsigned>(attribute(cu::kAttrPciBusId));
        card.pci_device = static_cast<unsigned>(attribute(cu::kAttrPciDeviceId));
        // every buffer a kernel reads is a device pointer of the unified address space
        if (attribute(cu::kAttrUnifiedAddressing) == 0 || card.major < 6 || card.max_threads <= 0) continue;
        // route 3: the forms this card runs (each refused form says why)
        const bool ats = attribute(cu::kAttrPageableMemoryAccessUsesHostPageTables) != 0;
        for (const Form form : offered_forms()) {
            std::string refusal = unified_refusal(d, attribute(cu::kAttrManagedMemory),
                                                  attribute(cu::kAttrConcurrentManagedAccess),
                                                  attribute(cu::kAttrPageableMemoryAccess), build_refusal, form);
            if (refusal.empty() && ats_only_form(form) && !ats && !form_named())
                refusal = "offered by default only on ATS hardware (the card reads host memory through the "
                          "host's page tables); DAVINCI_CUDA_UVM_FORM=" + std::string(form_name(form)) + " runs it";
            if (refusal.empty()) card.forms.push_back(form);
            else r.unified_why += (r.unified_why.empty() ? "" : "; ") + card.name + " (" + form_name(form) + "): " + refusal;
        }
        card.unified = !card.forms.empty();
        r.cards.push_back(card);
    }
    if (r.cards.empty()) {
        r.why = "no CUDA device the lane can use (compute capability 6.0 or later, unified addressing)";
        return false;
    }
    r.devices.reserve(r.cards.size() * (1 + offered_forms().size()));  // stable: the handles point into it
    for (const auto& card : r.cards) r.devices.push_back({kDeviceRoute, &card, Form::Advised});
    for (const auto& card : r.cards)
        for (const Form form : card.forms) r.devices.push_back({kUnifiedRoute, &card, form});
    r.platforms.push_back({kDeviceRoute, {}});
    for (auto& device : r.devices)
        if (device.route == kDeviceRoute) r.platforms.back().devices.push_back(&device);
    if (r.devices.size() > r.cards.size()) {
        r.platforms.push_back({kUnifiedRoute, {}});
        for (auto& device : r.devices)
            if (device.route == kUnifiedRoute) r.platforms.back().devices.push_back(&device);
    }
    return true;
}

}  // namespace

bool load(cl::Api& api, std::string& why) {
    Routes& r = routes();
    {
        std::lock_guard<std::mutex> guard(r.lock);
        if (!r.attempted) {
            r.attempted = true;
            r.ready = open_driver(r);
        }
        if (!r.ready) {
            why = r.why;
            return false;
        }
    }
    api.GetPlatformIDs = get_platform_ids;
    api.GetPlatformInfo = get_platform_info;
    api.GetDeviceIDs = get_device_ids;
    api.GetDeviceInfo = get_device_info;
    api.CreateContext = create_context;
    api.CreateCommandQueue = create_queue;
    api.CreateProgramWithSource = create_program_with_source;
    api.CreateProgramWithBinary = create_program_with_binary;
    api.BuildProgram = build_program;
    api.GetProgramBuildInfo = get_program_build_info;
    api.GetProgramInfo = get_program_info;
    api.CreateKernel = create_kernel;
    api.SetKernelArg = set_kernel_arg;
    api.GetKernelWorkGroupInfo = get_kernel_work_group_info;
    api.CreateBuffer = create_buffer;
    api.ReleaseMemObject = release_mem_object;
    api.EnqueueWriteBuffer = enqueue_write_buffer;
    api.EnqueueReadBuffer = enqueue_read_buffer;
    api.EnqueueFillBuffer = enqueue_fill_buffer;
    api.EnqueueNDRangeKernel = enqueue_nd_range_kernel;
    api.EnqueueMapBuffer = enqueue_map_buffer;
    api.EnqueueUnmapMemObject = enqueue_unmap;
    api.WaitForEvents = wait_for_events;
    api.ReleaseEvent = release_event;
    api.Flush = flush;
    api.Finish = finish;
    api.ReleaseKernel = release_kernel;
    api.ReleaseProgram = release_program;
    api.ReleaseCommandQueue = release_queue;
    api.ReleaseContext = release_context;
    return true;
}

bool loaded() { return driver_opened.load(std::memory_order_relaxed); }

int route_of(cl::PlatformId platform) {
    Routes& r = routes();
    for (const auto& p : r.platforms)
        if (reinterpret_cast<cl::PlatformId>(const_cast<PlatformObject*>(&p)) == platform) return p.route;
    return 0;
}

std::string build_options(cl::DeviceId device) {
    const auto* d = reinterpret_cast<const DeviceObject*>(device);
    if (d == nullptr || d->card == nullptr) return {};
    const std::string built = "built for sm_" + std::to_string(d->card->major) + std::to_string(d->card->minor) +
                              " by the package build (nvcc --fmad=false)";
    // route 3's form is part of the identity: each form is measured (and cached) on its own
    return d->route == kUnifiedRoute ? built + "; unified memory: " + form_name(d->form) : built;
}

std::string unified_reason() {
    Routes& r = routes();
    std::lock_guard<std::mutex> guard(r.lock);
    if (!r.attempted) return "the CUDA driver is not opened";
    if (!r.ready) return r.why;
    return r.unified_why;
}

bool direct_transfers(cl::DeviceId device) {
    Routes& r = routes();
    for (const auto& d : r.devices)
        if (reinterpret_cast<cl::DeviceId>(const_cast<DeviceObject*>(&d)) == device)
            return d.route == kUnifiedRoute && direct_form(d.form);
    return false;
}

}  // namespace davinci::checks::lane::cuda
