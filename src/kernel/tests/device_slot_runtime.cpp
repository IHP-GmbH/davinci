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

// A configuration-only OpenCL runtime: verify context sharing and minimal programs without
// pretending to execute kernels. Unexpected execution returns an error, never fake answers.
#include "checks/lane/opencl_api.hpp"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <mutex>
#include <unistd.h>
using namespace davinci::checks::lane::cl;
namespace davinci::checks::lane::cl {
struct OpaqueContext {};
struct OpaqueProgram { std::string source; };
struct OpaqueKernel {};
}
namespace {
// Record allocations/program kinds for subprocess assertions. O(line length).
void trace(const std::string& text) {
    if (const char* path = std::getenv("TEST_LANE_TRACE")) std::ofstream(path, std::ios::app) << text << '\n';
}
// Return a typed OpenCL property, reporting its byte size. O(size).
Int property(const void* value, std::size_t bytes, std::size_t capacity, void* out, std::size_t* size) {
    if (size) *size = bytes;
    if (out) { if (capacity < bytes) return -30; std::memcpy(out, value, bytes); }
    return kSuccess;
}
// Return a NUL-terminated string property. O(text length).
Int text_property(const char* text, std::size_t capacity, void* out, std::size_t* size) {
    return property(text, std::strlen(text) + 1, capacity, out, size);
}
}
extern "C" {
// One platform, available in all test scenarios. O(1).
Int clGetPlatformIDs(Uint n, PlatformId* out, Uint* count) {
    static std::mutex enumeration;
    std::lock_guard<std::mutex> guard(enumeration);
    if (const char* descriptors = std::getenv("TEST_ENUMERATION_PIPES")) {
        int entered = -1, release = -1;
        if (std::sscanf(descriptors, "%d:%d", &entered, &release) == 2) {
            char byte = 1;
            if (::write(entered, &byte, 1) != 1 || ::read(release, &byte, 1) != 1) return -5;
        }
    }
    if (count) *count = 1;
    if (n && out) out[0] = reinterpret_cast<PlatformId>(1);
    return kSuccess;
}
// Stable platform name and version. O(text).
Int clGetPlatformInfo(PlatformId, Uint what, std::size_t capacity, void* out, std::size_t* size) {
    const char* version = std::getenv("TEST_PLATFORM_VERSION");
    return text_property(what == kPlatformName ? "Test platform" : (version ? version : "OpenCL 1.2"), capacity, out, size);
}
// Two devices: the first supports space, the second only integer nets. O(devices).
Int clGetDeviceIDs(PlatformId, Bitfield, Uint n, DeviceId* out, Uint* count) {
    if (count) *count = 2;
    for (Uint i = 0; i < n && i < 2; ++i) out[i] = reinterpret_cast<DeviceId>(std::uintptr_t(i + 1));
    return kSuccess;
}
// Device requirements and stable PCI identity; scalar queries use the production ABI. O(1).
Int clGetDeviceInfo(DeviceId device, Uint what, std::size_t capacity, void* out, std::size_t* size) {
    const bool first = reinterpret_cast<std::uintptr_t>(device) == 1;
    if (what == kDeviceName) return text_property(first ? "Full device" : "Integer device", capacity, out, size);
    if (what == kDriverVersion) return text_property("1", capacity, out, size);
    if (what == 0x102E) return text_property("FULL_PROFILE", capacity, out, size);
    if (what == kDeviceExtensions && std::getenv("TEST_NO_ATOMICS"))
        return text_property("cl_khr_fp64 cl_khr_pci_bus_info", capacity, out, size);
    if (what == kDeviceExtensions)
        return text_property(first ? "cl_khr_fp64 cl_khr_int64_base_atomics cl_khr_pci_bus_info" :
                                     "cl_khr_pci_bus_info", capacity, out, size);
    if (what == 0x410F) {
        const Uint pci[] = {0, first ? 1u : 2u, 0, 0};
        return property(pci, sizeof(pci), capacity, out, size);
    }
    if (what == kDeviceType) {
        const Bitfield type = std::getenv("TEST_LANE_CPU_ONLY") ? kDeviceTypeCpu : kDeviceTypeGpu;
        return property(&type, sizeof(type), capacity, out, size);
    }
    if (what == kDeviceMaxComputeUnits) {
        const Uint units = 8;
        return property(&units, sizeof(units), capacity, out, size);
    }
    const Ulong memory = Ulong{1} << 30;
    return property(&memory, sizeof(memory), capacity, out, size);
}
// Count real context opens; the two operation programs must share one. O(1).
Context clCreateContext(const ContextProperty*, Uint, const DeviceId* device,
                        void (*)(const char*, const void*, std::size_t, void*), void*, Int* error) {
    *error = 0;
    trace("context:" + std::to_string(reinterpret_cast<std::uintptr_t>(*device) - 1));
    return new OpaqueContext;
}
// One in-order queue per slot, no actual work is accepted. O(1).
CommandQueue clCreateCommandQueue(Context, DeviceId, Bitfield, Int* error) {
    *error = 0;
    trace("queue");
    return reinterpret_cast<CommandQueue>(1);
}
// Retain source and identify the minimal program; build refuses mixed sources. O(source).
Program clCreateProgramWithSource(Context, Uint, const char** sources, const std::size_t*, Int* error) {
    *error = 0;
    auto* program = new OpaqueProgram{sources[0]};
    const bool space = program->source.find("__kernel void lane_pairs") != std::string::npos;
    const bool nets = program->source.find("__kernel void net_decide") != std::string::npos;
    trace(space && !nets ? "program:space" : (nets && !space ? "program:nets" : "program:invalid"));
    return program;
}
// Only minimal programs with all shared helpers can build. O(source).
Int clBuildProgram(Program program, Uint, const DeviceId*, const char*, void (*)(Program, void*), void*) {
    const auto& s = program->source;
    const bool space = s.find("__kernel void lane_pairs") != std::string::npos;
    const bool nets = s.find("__kernel void net_decide") != std::string::npos;
    return space != nets && s.find("__kernel void lane_scan_blocks") != std::string::npos &&
           s.find("int cell_of") != std::string::npos &&
           (!nets || s.find("cl_khr_fp64") == std::string::npos) ? kSuccess : -11;
}
// Serialize the mock source as a binary, exercising the production cache transport. O(source).
Int clGetProgramInfo(Program program, Uint what, std::size_t capacity, void* out, std::size_t* size) {
    if (what == kProgramBinarySizes) {
        const auto bytes = program->source.size();
        return property(&bytes, sizeof(bytes), capacity, out, size);
    }
    if (what == kProgramBinaries && out) {
        std::memcpy(*static_cast<unsigned char**>(out), program->source.data(), program->source.size());
        return kSuccess;
    }
    return -30;
}
// Refuse kernels absent from this operation's program. O(source).
Kernel clCreateKernel(Program program, const char* name, Int* error) {
    *error = program->source.find(std::string("__kernel void ") + name) != std::string::npos ? 0 : -46;
    return *error == 0 ? new OpaqueKernel : nullptr;
}
// A valid fixed work-group limit/preference. O(1).
Int clGetKernelWorkGroupInfo(Kernel, DeviceId, Uint, std::size_t capacity, void* out, std::size_t* size) {
    const std::size_t group = 128;
    return property(&group, sizeof(group), capacity, out, size);
}
// Release a configuration kernel. O(1).
Int clReleaseKernel(Kernel kernel) { delete kernel; return 0; }
// Release retained source. O(source allocation).
Int clReleaseProgram(Program program) { delete program; return 0; }
// Release a slot context. O(1).
Int clReleaseContext(Context context) { delete context; return 0; }
// The mock queue owns no storage. O(1).
Int clReleaseCommandQueue(CommandQueue) { return 0; }
// Restore the source payload while recording that a cached binary reached the runtime. O(bytes).
Program clCreateProgramWithBinary(Context, Uint, const DeviceId*, const std::size_t* size,
                                const unsigned char** data, Int* status, Int* error) {
    *status = *error = kSuccess;
    trace("binary");
    return new OpaqueProgram{std::string(reinterpret_cast<const char*>(*data), *size)};
}
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clGetProgramBuildInfo(Program, DeviceId, Uint, std::size_t, void*, std::size_t*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clSetKernelArg(Kernel, Uint, std::size_t, const void*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Mem clCreateBuffer(Context, Bitfield, std::size_t, void*, Int*) { return nullptr; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clReleaseMemObject(Mem) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clEnqueueWriteBuffer(CommandQueue, Mem, Bool, std::size_t, std::size_t, const void*, Uint, const Event*, Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clEnqueueReadBuffer(CommandQueue, Mem, Bool, std::size_t, std::size_t, void*, Uint, const Event*, Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clEnqueueFillBuffer(CommandQueue, Mem, const void*, std::size_t, std::size_t, std::size_t, Uint, const Event*, Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clEnqueueNDRangeKernel(CommandQueue, Kernel, Uint, const std::size_t*, const std::size_t*, const std::size_t*, Uint, const Event*, Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
void* clEnqueueMapBuffer(CommandQueue, Mem, Bool, Bitfield, std::size_t, std::size_t, Uint, const Event*, Event*, Int*) { return nullptr; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clEnqueueUnmapMemObject(CommandQueue, Mem, void*, Uint, const Event*, Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clWaitForEvents(Uint, const Event*) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clReleaseEvent(Event) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clFlush(CommandQueue) { return -5; }
// Configuration never executes this entry; refuse unexpected use. O(1).
Int clFinish(CommandQueue) { return -5; }
}  // extern "C"
