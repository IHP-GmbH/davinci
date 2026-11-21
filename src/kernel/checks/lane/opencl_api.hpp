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

// THE PART OF THE OPENCL 1.2 C INTERFACE THE DEVICE LANE USES, declared here so that the
// engine builds without an OpenCL SDK and runs without an OpenCL library: the lane opens
// the installable-client loader (libOpenCL.so.1) at run time and takes each entry point
// with dlsym (lane/driver.cpp). The types are what the C interface passes -- 32-bit
// results, 64-bit bit fields, opaque handles -- and the constants are the values the
// OpenCL 1.2 specification assigns. Nothing else of the interface is used.

#pragma once

#include <cstddef>
#include <cstdint>

namespace davinci::checks::lane::cl {

using Int = std::int32_t;
using Uint = std::uint32_t;
using Ulong = std::uint64_t;
using Bitfield = Ulong;
using Bool = Uint;

using PlatformId = struct OpaquePlatform*;
using DeviceId = struct OpaqueDevice*;
using Context = struct OpaqueContext*;
using CommandQueue = struct OpaqueQueue*;
using Mem = struct OpaqueMem*;
using Program = struct OpaqueProgram*;
using Kernel = struct OpaqueKernel*;
using Event = struct OpaqueEvent*;
using ContextProperty = std::intptr_t;

// results
constexpr Int kSuccess = 0;
constexpr Int kOutOfResources = -5;

// device types
constexpr Bitfield kDeviceTypeCpu = 1u << 1;
constexpr Bitfield kDeviceTypeGpu = 1u << 2;
constexpr Bitfield kDeviceTypeAccelerator = 1u << 3;
constexpr Bitfield kDeviceTypeAll = 0xFFFFFFFFu;

// platform and device queries
constexpr Uint kPlatformVersion = 0x0901;
constexpr Uint kPlatformName = 0x0902;
constexpr Uint kDeviceType = 0x1000;
constexpr Uint kDeviceMaxComputeUnits = 0x1002;
constexpr Uint kDeviceMaxWorkGroupSize = 0x1004;
constexpr Uint kDeviceMaxMemAllocSize = 0x1010;
constexpr Uint kDeviceGlobalMemSize = 0x101F;
constexpr Uint kDeviceLocalMemSize = 0x1023;
constexpr Uint kDeviceName = 0x102B;
constexpr Uint kDeviceVendor = 0x102C;
constexpr Uint kDriverVersion = 0x102D;
constexpr Uint kDeviceVersion = 0x102F;
constexpr Uint kDeviceExtensions = 0x1030;
constexpr Uint kDeviceHostUnifiedMemory = 0x1035;

// context, buffers, maps
constexpr ContextProperty kContextPlatform = 0x1084;
constexpr Bitfield kMemReadWrite = 1u << 0;
constexpr Bitfield kMemWriteOnly = 1u << 1;
constexpr Bitfield kMemReadOnly = 1u << 2;
constexpr Bitfield kMemAllocHostPtr = 1u << 4;
constexpr Bitfield kMapRead = 1u << 0;
constexpr Bitfield kMapWrite = 1u << 1;

// programs and kernels
constexpr Uint kProgramBinarySizes = 0x1165;
constexpr Uint kProgramBinaries = 0x1166;
constexpr Uint kProgramBuildLog = 0x1183;
constexpr Uint kKernelWorkGroupSize = 0x11B0;
constexpr Uint kKernelPreferredWorkGroupSizeMultiple = 0x11B3;
constexpr Uint kKernelPrivateMemSize = 0x11B4;

// The entry points the lane calls, with their OpenCL 1.2 C signatures.
struct Api {
    Int (*GetPlatformIDs)(Uint, PlatformId*, Uint*) = nullptr;
    Int (*GetPlatformInfo)(PlatformId, Uint, std::size_t, void*, std::size_t*) = nullptr;
    Int (*GetDeviceIDs)(PlatformId, Bitfield, Uint, DeviceId*, Uint*) = nullptr;
    Int (*GetDeviceInfo)(DeviceId, Uint, std::size_t, void*, std::size_t*) = nullptr;
    Context (*CreateContext)(const ContextProperty*, Uint, const DeviceId*,
                             void (*)(const char*, const void*, std::size_t, void*), void*, Int*) = nullptr;
    CommandQueue (*CreateCommandQueue)(Context, DeviceId, Bitfield, Int*) = nullptr;
    Program (*CreateProgramWithSource)(Context, Uint, const char**, const std::size_t*, Int*) = nullptr;
    Program (*CreateProgramWithBinary)(Context, Uint, const DeviceId*, const std::size_t*, const unsigned char**,
                                       Int*, Int*) = nullptr;
    Int (*BuildProgram)(Program, Uint, const DeviceId*, const char*, void (*)(Program, void*), void*) = nullptr;
    Int (*GetProgramBuildInfo)(Program, DeviceId, Uint, std::size_t, void*, std::size_t*) = nullptr;
    Int (*GetProgramInfo)(Program, Uint, std::size_t, void*, std::size_t*) = nullptr;
    Kernel (*CreateKernel)(Program, const char*, Int*) = nullptr;
    Int (*SetKernelArg)(Kernel, Uint, std::size_t, const void*) = nullptr;
    Int (*GetKernelWorkGroupInfo)(Kernel, DeviceId, Uint, std::size_t, void*, std::size_t*) = nullptr;
    Mem (*CreateBuffer)(Context, Bitfield, std::size_t, void*, Int*) = nullptr;
    Int (*ReleaseMemObject)(Mem) = nullptr;
    Int (*EnqueueWriteBuffer)(CommandQueue, Mem, Bool, std::size_t, std::size_t, const void*, Uint, const Event*,
                              Event*) = nullptr;
    Int (*EnqueueReadBuffer)(CommandQueue, Mem, Bool, std::size_t, std::size_t, void*, Uint, const Event*,
                             Event*) = nullptr;
    Int (*EnqueueFillBuffer)(CommandQueue, Mem, const void*, std::size_t, std::size_t, std::size_t, Uint,
                             const Event*, Event*) = nullptr;
    Int (*EnqueueNDRangeKernel)(CommandQueue, Kernel, Uint, const std::size_t*, const std::size_t*,
                                const std::size_t*, Uint, const Event*, Event*) = nullptr;
    void* (*EnqueueMapBuffer)(CommandQueue, Mem, Bool, Bitfield, std::size_t, std::size_t, Uint, const Event*,
                              Event*, Int*) = nullptr;
    Int (*EnqueueUnmapMemObject)(CommandQueue, Mem, void*, Uint, const Event*, Event*) = nullptr;
    Int (*WaitForEvents)(Uint, const Event*) = nullptr;
    Int (*ReleaseEvent)(Event) = nullptr;
    Int (*Flush)(CommandQueue) = nullptr;
    Int (*Finish)(CommandQueue) = nullptr;
    Int (*ReleaseKernel)(Kernel) = nullptr;
    Int (*ReleaseProgram)(Program) = nullptr;
    Int (*ReleaseCommandQueue)(CommandQueue) = nullptr;
    Int (*ReleaseContext)(Context) = nullptr;
};

}  // namespace davinci::checks::lane::cl
