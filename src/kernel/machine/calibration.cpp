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

// THE MACHINE PROBE'S CALIBRATION: short measurements of the shapes the engine's kernels
// have, on this machine, for the cost model's per-machine coefficients.
//
// On the CPU (about a quarter of a second at the default sizes): memory copy bandwidth on one
// thread and on every usable thread; the int64 key sort the sweeps start with; the int64
// orientation test every edge-pair decision makes; the union-find the nets' joins run. Each
// is the best of a few repetitions, so a busy moment does not set the coefficient.
//
// On an OpenCL device (a second or so, most of it the driver's context and program build):
// the transfers both ways, the cost of one small launch, and the throughput of a 64-bit
// integer multiply-add chain -- whose every result is compared with the host's, so a device
// whose integer arithmetic differs is marked inexact and never offered exact work.

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "checks/lane/opencl_api.hpp"
#include "machine/machine_profile.hpp"
#include "machine/probe_detail.hpp"
#include "machine/isolated_call.hpp"
#include "machine/helper_protocol.hpp"

namespace davinci::machine::detail {

namespace {

// A small, fast, seedable 64-bit generator (splitmix64) for synthetic inputs.
struct SplitMix {
    std::uint64_t state;
    // Advance the generator and return a reproducible full-width synthetic value.
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// The best (shortest) of `repeats` timings of `body`, in seconds.
template <typename Body>
double best_of(int repeats, Body body) {
    double best = 1e300;
    for (int r = 0; r < repeats; ++r) {
        const double began = now_seconds();
        body();
        best = std::min(best, now_seconds() - began);
    }
    return std::max(best, 1e-9);
}

// The root of `node`, halving the path on the way.
std::uint32_t find_root(std::vector<std::uint32_t>& parent, std::uint32_t node) {
    while (parent[node] != node) {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    return node;
}

}  // namespace

// Measure bounded synthetic host work; a one-thread copy never enters the parallel runtime.
// Optimization sinks and all storage belong to this invocation.
CpuCalibration local_calibrate_cpu(int threads, std::int64_t bytes) {
    CpuCalibration result;
    if (bytes < (64<<10)) return result;
    bytes = std::min<std::int64_t>(bytes,64ll<<20);
    std::size_t items = 64;
    while (items < (1u<<20) && items*2 <= static_cast<std::uint64_t>(bytes)/128) items *= 2;
    const double began = now_seconds();
    threads = std::max(1, threads);

    // Copy bandwidth: two buffers of half the size each, touched once before timing.
    const std::size_t half = static_cast<std::size_t>(bytes / 8);
    std::vector<unsigned char> source(half, 1);
    std::vector<unsigned char> target(half, 0);
    const double one = best_of(3, [&] { std::memcpy(target.data(), source.data(), half); });
    result.copy_gbps_one = static_cast<double>(half) / one / 1e9;
    // Each thread copies at least 2 MiB, so the team's start-up does not dominate a small copy.
    const int team = static_cast<int>(std::max<std::size_t>(
        1, std::min<std::size_t>(static_cast<std::size_t>(threads), half / (2u << 20))));
    const double all = best_of(4, [&] {
        if(team==1) {std::memcpy(target.data(),source.data(),half);return;}
        const std::size_t chunk = (half + static_cast<std::size_t>(team) - 1) / static_cast<std::size_t>(team);
#pragma omp parallel for num_threads(team) schedule(static)
        for (int t = 0; t < team; ++t) {
            const std::size_t start = static_cast<std::size_t>(t) * chunk;
            if (start < half) {
                std::memcpy(target.data() + start, source.data() + start, std::min(chunk, half - start));
            }
        }
    });
    result.copy_gbps_all = static_cast<double>(half) / all / 1e9;

    // int64 key sort, 2^20 keys.
    const std::size_t kKeys = items;
    std::vector<std::int64_t> keys(kKeys);
    std::vector<std::int64_t> work(kKeys);
    SplitMix random{12345};
    for (std::int64_t& key : keys) {
        key = static_cast<std::int64_t>(random.next() >> 2);
    }
    const double sorted = best_of(2, [&] {
        work = keys;
        std::sort(work.begin(), work.end());
    });
    result.sort_mkeys_one = static_cast<double>(kKeys) / sorted / 1e6;

    // Edge-pair orientation tests: the sign of (b - a) x (p - a) in int64 over int32 coordinates.
    const std::size_t kEdges = items;
    std::vector<std::int32_t> coordinates(4 * kEdges);
    for (std::int32_t& c : coordinates) {
        c = static_cast<std::int32_t>(random.next() % (1u << 29));
    }
    // The count goes to a volatile sink: otherwise the optimiser sees an unused result and drops
    // the whole loop (a laptop build reported 7e7 million pairs a second).
    volatile std::int64_t positive = 0;
    const double tested = best_of(3, [&] {
        std::int64_t count = 0;
        for (std::size_t i = 0; i < kEdges; ++i) {
            const std::int32_t* edge = &coordinates[4 * i];
            const std::int32_t* other = &coordinates[4 * ((i * 7919u) & (kEdges - 1))];
            const std::int64_t dx = std::int64_t{edge[2]} - edge[0];
            const std::int64_t dy = std::int64_t{edge[3]} - edge[1];
            const std::int64_t px = std::int64_t{other[0]} - edge[0];
            const std::int64_t py = std::int64_t{other[1]} - edge[1];
            count += (dx * py - dy * px) > 0;
        }
        positive = count;
    });
    result.pair_test_mpairs_one = static_cast<double>(kEdges) / tested / 1e6;

    // Union-find, 2^20 nodes and as many random unions.
    const std::uint32_t kNodes = static_cast<std::uint32_t>(items);
    std::vector<std::uint32_t> parent(kNodes);
    std::vector<std::uint32_t> pairs(2 * kNodes);
    for (std::uint32_t& p : pairs) {
        p = static_cast<std::uint32_t>(random.next() & (kNodes - 1));
    }
    const double joined = best_of(2, [&] {
        std::iota(parent.begin(), parent.end(), 0u);
        for (std::uint32_t i = 0; i < kNodes; ++i) {
            const std::uint32_t a = find_root(parent, pairs[2 * i]);
            const std::uint32_t b = find_root(parent, pairs[2 * i + 1]);
            if (a != b) {
                parent[std::max(a, b)] = std::min(a, b);
            }
        }
    });
    result.union_find_mops_one = static_cast<double>(kNodes) / joined / 1e6;
    result.measured = true;
    result.seconds = now_seconds() - began;
    return result;
}

namespace {

namespace cl = davinci::checks::lane::cl;

// Stop immediately on a failed transfer, argument, launch or completion; no coefficient is published.
void calibration_status(cl::Int status) {
    if (status != cl::kSuccess) throw std::runtime_error("calibration runtime status " + std::to_string(status));
}

// The calibration kernels: one that touches a word (the launch cost) and an unsigned 64-bit
// multiply-add chain (unsigned, so its wrap-around is defined on every device and the host
// computes the identical value).
const char* const kCalibrationSource = R"CLC(
__kernel void touch(__global uint* word) {
    if (get_global_id(0) == 0) word[0] += 1u;
}
__kernel void chain(__global const ulong* seed, __global ulong* result, int rounds) {
    size_t i = get_global_id(0);
    ulong a = seed[i];
    ulong b = a ^ 0x5bd1e9955bd1e995UL;
    ulong acc = 0;
    for (int r = 0; r < rounds; ++r) {
        acc = acc * 6364136223846793005UL + a * b;
        a += 1442695040888963407UL;
        b ^= acc >> 7;
    }
    result[i] = acc;
}
)CLC";

// The host's copy of the `chain` kernel.
std::uint64_t chain_on_host(std::uint64_t a, int rounds) {
    std::uint64_t b = a ^ 0x5bd1e9955bd1e995ULL;
    std::uint64_t acc = 0;
    for (int r = 0; r < rounds; ++r) {
        acc = acc * 6364136223846793005ULL + a * b;
        a += 1442695040888963407ULL;
        b ^= acc >> 7;
    }
    return acc;
}

// Every OpenCL object the calibration made, released in reverse on scope exit.
struct OclSession {
    cl::Api api;
    cl::Context context = nullptr;
    cl::CommandQueue queue = nullptr;
    cl::Program program = nullptr;
    std::vector<cl::Kernel> kernels;
    std::vector<cl::Mem> buffers;
    // Release buffers, kernels and runtime objects in reverse ownership order.
    ~OclSession() {
        for (cl::Mem buffer : buffers) {
            if (buffer != nullptr) api.ReleaseMemObject(buffer);
        }
        for (cl::Kernel kernel : kernels) {
            if (kernel != nullptr) api.ReleaseKernel(kernel);
        }
        if (program != nullptr) api.ReleaseProgram(program);
        if (queue != nullptr) api.ReleaseCommandQueue(queue);
        if (context != nullptr) api.ReleaseContext(context);
    }
};

}  // namespace

// Verify every runtime status and every result before publishing exact measured coefficients.
DeviceCalibration local_calibrate_opencl_view(const AcceleratorRecord& record, const ProbeOptions& options) try {
    DeviceCalibration result;
    result.view = record.id;
    if (options.calibration_bytes < (1<<20)) {result.reason="calibration allowance below minimum";return result;}
    const auto allowance=std::min<std::int64_t>(options.calibration_bytes,64ll<<20);
    const double began = now_seconds();
    unsigned platform_index = 0;
    unsigned device_index = 0;
    if (!resolve_opencl_view(record.id, options, platform_index, device_index, result.reason)) {
        return result;
    }
    ApiStatus status;
    Library library;
    if (!open_library("opencl", {"libOpenCL.so.1", "libOpenCL.so"}, options, library, status)) {
        result.reason = status.reason;
        return result;
    }
    OclSession s;
    cl::Api& api = s.api;
    const bool bound =
        take_symbol(library.handle, "clGetPlatformIDs", reinterpret_cast<void*&>(api.GetPlatformIDs)) &&
        take_symbol(library.handle, "clGetDeviceIDs", reinterpret_cast<void*&>(api.GetDeviceIDs)) &&
        take_symbol(library.handle, "clCreateContext", reinterpret_cast<void*&>(api.CreateContext)) &&
        take_symbol(library.handle, "clCreateCommandQueue", reinterpret_cast<void*&>(api.CreateCommandQueue)) &&
        take_symbol(library.handle, "clCreateProgramWithSource",
                    reinterpret_cast<void*&>(api.CreateProgramWithSource)) &&
        take_symbol(library.handle, "clBuildProgram", reinterpret_cast<void*&>(api.BuildProgram)) &&
        take_symbol(library.handle, "clCreateKernel", reinterpret_cast<void*&>(api.CreateKernel)) &&
        take_symbol(library.handle, "clSetKernelArg", reinterpret_cast<void*&>(api.SetKernelArg)) &&
        take_symbol(library.handle, "clCreateBuffer", reinterpret_cast<void*&>(api.CreateBuffer)) &&
        take_symbol(library.handle, "clReleaseMemObject", reinterpret_cast<void*&>(api.ReleaseMemObject)) &&
        take_symbol(library.handle, "clEnqueueWriteBuffer", reinterpret_cast<void*&>(api.EnqueueWriteBuffer)) &&
        take_symbol(library.handle, "clEnqueueReadBuffer", reinterpret_cast<void*&>(api.EnqueueReadBuffer)) &&
        take_symbol(library.handle, "clEnqueueNDRangeKernel", reinterpret_cast<void*&>(api.EnqueueNDRangeKernel)) &&
        take_symbol(library.handle, "clFinish", reinterpret_cast<void*&>(api.Finish)) &&
        take_symbol(library.handle, "clReleaseKernel", reinterpret_cast<void*&>(api.ReleaseKernel)) &&
        take_symbol(library.handle, "clReleaseProgram", reinterpret_cast<void*&>(api.ReleaseProgram)) &&
        take_symbol(library.handle, "clReleaseCommandQueue", reinterpret_cast<void*&>(api.ReleaseCommandQueue)) &&
        take_symbol(library.handle, "clReleaseContext", reinterpret_cast<void*&>(api.ReleaseContext));
    if (!bound) {
        result.reason = "the OpenCL loader lacks an entry point";
        return result;
    }
    cl::Uint platform_count = 0;
    calibration_status(api.GetPlatformIDs(0, nullptr, &platform_count));
    if (platform_count > 256 || platform_index >= platform_count) {
        result.reason = "the platform is gone";
        return result;
    }
    std::vector<cl::PlatformId> platforms(platform_count);
    calibration_status(api.GetPlatformIDs(platform_count, platforms.data(), nullptr));
    cl::Uint device_count = 0;
    calibration_status(api.GetDeviceIDs(platforms[platform_index], cl::kDeviceTypeAll, 0, nullptr, &device_count));
    if (device_count > 256 || device_index >= device_count) {
        result.reason = "the device is gone";
        return result;
    }
    std::vector<cl::DeviceId> devices(device_count);
    calibration_status(api.GetDeviceIDs(platforms[platform_index], cl::kDeviceTypeAll, device_count, devices.data(), nullptr));
    if (!platforms[platform_index] || !devices[device_index]) {result.reason="null enumeration handle";return result;}
    const cl::DeviceId device = devices[device_index];

    cl::Int error = 0;
    const cl::ContextProperty properties[] = {cl::kContextPlatform,
                                              reinterpret_cast<cl::ContextProperty>(platforms[platform_index]), 0};
    s.context = api.CreateContext(properties, 1, &device, nullptr, nullptr, &error);
    if (s.context == nullptr || error != cl::kSuccess) {
        result.reason = "clCreateContext returned " + std::to_string(error);
        return result;
    }
    s.queue = api.CreateCommandQueue(s.context, device, 0, &error);
    if (s.queue == nullptr || error != cl::kSuccess) {
        result.reason = "clCreateCommandQueue returned " + std::to_string(error);
        return result;
    }
    const char* source = kCalibrationSource;
    s.program = api.CreateProgramWithSource(s.context, 1, &source, nullptr, &error);
    if (s.program == nullptr || error != cl::kSuccess || api.BuildProgram(s.program, 1, &device, "", nullptr, nullptr) != cl::kSuccess) {
        result.reason = "the calibration program does not build";
        return result;
    }
    cl::Kernel touch = api.CreateKernel(s.program, "touch", &error);
    s.kernels.push_back(touch);
    calibration_status(error);
    cl::Kernel chain = api.CreateKernel(s.program, "chain", &error);
    s.kernels.push_back(chain);
    calibration_status(error);
    if (touch == nullptr || chain == nullptr) {
        result.reason = "the calibration kernels are missing";
        return result;
    }
    result.setup_seconds = now_seconds() - began;

    // Transfers: one buffer of up to calibration_bytes (a quarter of the largest allocation).
    std::int64_t size = allowance / 8;
    if (record.max_alloc_bytes > 0) {
        size = std::min<std::int64_t>(size, record.max_alloc_bytes / 4);
    }
    std::vector<unsigned char> host(static_cast<std::size_t>(size), 7);
    cl::Mem transfer = api.CreateBuffer(s.context, cl::kMemReadWrite, static_cast<std::size_t>(size), nullptr, &error);
    s.buffers.push_back(transfer);
    calibration_status(error);
    if (transfer == nullptr) {
        result.reason = "clCreateBuffer returned " + std::to_string(error);
        return result;
    }
    // The first write also places the buffer on the device; it is not timed.
    calibration_status(api.EnqueueWriteBuffer(s.queue, transfer, 1, 0, static_cast<std::size_t>(size), host.data(), 0, nullptr, nullptr));
    const double up = best_of(3, [&] {
        calibration_status(api.EnqueueWriteBuffer(s.queue, transfer, 1, 0, static_cast<std::size_t>(size), host.data(), 0, nullptr,
                               nullptr));
    });
    const double down = best_of(3, [&] {
        calibration_status(api.EnqueueReadBuffer(s.queue, transfer, 1, 0, static_cast<std::size_t>(size), host.data(), 0, nullptr,
                              nullptr));
    });
    result.h2d_gbps = static_cast<double>(size) / up / 1e9;
    result.d2h_gbps = static_cast<double>(size) / down / 1e9;

    // One launch, enqueue to completion, averaged over 50 after a warm-up.
    calibration_status(api.SetKernelArg(touch, 0, sizeof(cl::Mem), &transfer));
    const std::size_t one = 1;
    calibration_status(api.EnqueueNDRangeKernel(s.queue, touch, 1, nullptr, &one, nullptr, 0, nullptr, nullptr));
    calibration_status(api.Finish(s.queue));
    const double launches_began = now_seconds();
    constexpr int kLaunches = 50;
    for (int i = 0; i < kLaunches; ++i) {
        calibration_status(api.EnqueueNDRangeKernel(s.queue, touch, 1, nullptr, &one, nullptr, 0, nullptr, nullptr));
        calibration_status(api.Finish(s.queue));
    }
    result.launch_us = (now_seconds() - launches_began) / kLaunches * 1e6;

    // The int64 chain over 2^18 items, 256 rounds each, compared with the host bit for bit.
    const std::size_t kItems = static_cast<std::size_t>(std::min<std::int64_t>(1<<18,allowance/128));
    constexpr int kRounds = 256;
    std::vector<std::uint64_t> seeds(kItems);
    SplitMix random{987654321};
    for (std::uint64_t& seed : seeds) {
        seed = random.next();
    }
    cl::Mem seed_buffer = api.CreateBuffer(s.context, cl::kMemReadOnly, kItems * 8, nullptr, &error);
    s.buffers.push_back(seed_buffer);
    calibration_status(error);
    cl::Mem result_buffer = api.CreateBuffer(s.context, cl::kMemWriteOnly, kItems * 8, nullptr, &error);
    s.buffers.push_back(result_buffer);
    calibration_status(error);
    if (seed_buffer == nullptr || result_buffer == nullptr) {
        result.reason = "clCreateBuffer returned " + std::to_string(error);
        return result;
    }
    calibration_status(api.EnqueueWriteBuffer(s.queue, seed_buffer, 1, 0, kItems * 8, seeds.data(), 0, nullptr, nullptr));
    const int rounds = kRounds;
    calibration_status(api.SetKernelArg(chain, 0, sizeof(cl::Mem), &seed_buffer));
    calibration_status(api.SetKernelArg(chain, 1, sizeof(cl::Mem), &result_buffer));
    calibration_status(api.SetKernelArg(chain, 2, sizeof(int), &rounds));
    const std::size_t items = kItems;
    calibration_status(api.EnqueueNDRangeKernel(s.queue, chain, 1, nullptr, &items, nullptr, 0, nullptr, nullptr));
    calibration_status(api.Finish(s.queue));
    const double computed = best_of(3, [&] {
        calibration_status(api.EnqueueNDRangeKernel(s.queue, chain, 1, nullptr, &items, nullptr, 0, nullptr, nullptr));
        calibration_status(api.Finish(s.queue));
    });
    result.int64_gops = static_cast<double>(kItems) * kRounds / computed / 1e9;
    std::vector<std::uint64_t> answers(kItems);
    calibration_status(api.EnqueueReadBuffer(s.queue, result_buffer, 1, 0, kItems * 8, answers.data(), 0, nullptr, nullptr));
    result.exact = true;
    for (std::size_t i = 0; i < kItems; ++i) {  // every bounded result participates in certification
        if (answers[i] != chain_on_host(seeds[i], kRounds)) {
            result.exact = false;
            result.reason = "the int64 chain differs from the host at item " + std::to_string(i);
            break;
        }
    }
    result.measured = result.exact;
    result.seconds = now_seconds() - began;
    return result;
} catch (const std::exception& e) {
    DeviceCalibration failed;
    failed.view = record.id;
    failed.reason = e.what();
    return failed;
}

// Intersect the requested allocation allowance with live headroom and a fixed workload ceiling.
std::int64_t calibration_allowance(std::int64_t requested, const std::string& root = "") {
    const auto memory=read_memory(root);
    const auto headroom=std::max<std::int64_t>(0,memory.usable_bytes-memory.process_resident_bytes);
    return std::max<std::int64_t>(0,std::min({requested,headroom/2,std::int64_t(64)<<20}));
}

// Start host calibration from decoded scalar bounds in a fresh parallel runtime.
std::string cpu_calibration_task(const std::string& input) {
    TaskReader r(input);const auto threads=r.scalar<int>();const auto bytes=r.scalar<std::int64_t>();r.finish();
    MachineProfile p;p.cpu_calibration=local_calibrate_cpu(threads,bytes);return to_json(p);
}

// Small serial measurements execute bounded local loops without entering a parallel runtime.
// Parallel measurements start in a fresh image so prior teams cannot leave inherited locks.
CpuCalibration calibrate_cpu(int threads, std::int64_t bytes) try {
    bytes=calibration_allowance(bytes);
    if(bytes < (64<<10)) return {};
    if(in_helper) return local_calibrate_cpu(threads,bytes);
    // At these sizes the copy team is one regardless of the requested thread count.
    // Keep this serial path local: the helper's transport alone can exceed the allowance.
    if(bytes<=(8<<20)) return local_calibrate_cpu(1,bytes);
    std::string text,why;
    MachineProfile result;
    TaskWriter request;request.scalar(threads);request.scalar(bytes);
    // The helper's ceiling holds its image and its OpenMP team's stacks besides the
    // measurement's bytes (as the math router sizes its calibration helper): with the bytes
    // alone, a 48-thread team outgrew it, libgomp ended the helper on every run ("Thread
    // creation failed: Resource temporarily unavailable") and the calibration was skipped.
    const std::uint64_t ceiling=static_cast<std::uint64_t>(bytes)+kHelperImageBytes+helper_team_bytes(threads);
    if(isolated_request(cpu_calibration_task,request.data,text,why,1u<<20,5000,ceiling)
       && from_json(text,result,why))
        return result.cpu_calibration;
    return {};
} catch(...) {return {};}

// Decode one selected view and execute its bounded device calibration after exec.
std::string device_calibration_task(const std::string& input) {
    TaskReader reader(input);MachineProfile p;std::string why;
    if(!from_json(reader.text(),p,why) || p.accelerators.size()!=1) throw std::invalid_argument("invalid calibration view");
    const auto options=read_probe_options(reader);reader.finish();
    const auto& view=p.accelerators.front();
    const bool shared=view.unified_memory || view.kind==DeviceKind::IntegratedGpu ||
                      view.kind==DeviceKind::Npu || view.kind==DeviceKind::CpuDevice;
    // Transfer storage plus both chain buffers retain at most one quarter of this allowance.
    SharedHelperMemory reservation(shared ? static_cast<std::uint64_t>(
        std::max<std::int64_t>(0,std::min<std::int64_t>(options.calibration_bytes,64ll<<20)))/4 : 0);
    p.device_calibrations.push_back(local_calibrate_opencl_view(view,options));
    return to_json(p);
}

// Bound host and device calibration storage before opening the runtime, then isolate all calls.
DeviceCalibration calibrate_opencl_view(const AcceleratorRecord& record,const ProbeOptions& requested) try {
    ProbeOptions options=requested;
    options.calibration_bytes=calibration_allowance(options.calibration_bytes,options.fs_root);
    const auto device_limit=record.memory_bytes>0 ? record.memory_bytes/4 : record.max_alloc_bytes/4;
    options.calibration_bytes=std::max<std::int64_t>(0,std::min(options.calibration_bytes,device_limit));
    DeviceCalibration failed; failed.view=record.id;
    if(options.calibration_bytes < (1<<20)) {failed.reason="calibration allowance below minimum";return failed;}
    if(in_helper) return local_calibrate_opencl_view(record,options);
    std::string text,why;
    MachineProfile result;
    MachineProfile request_profile;request_profile.accelerators.push_back(record);
    TaskWriter request;request.text(to_json(request_profile));write_probe_options(request,options);
    if(isolated_request(device_calibration_task,request.data,text,why,1u<<20,5000,
                        static_cast<std::uint64_t>(options.calibration_bytes),true,true) &&
        from_json(text,result,why) && result.device_calibrations.size()==1)
        return result.device_calibrations.front();
    failed.reason=why.empty() ? "invalid calibration helper output" : why;
    return failed;
} catch(const std::exception& error) {
    DeviceCalibration failed;failed.view=record.id;failed.reason=error.what();return failed;
}

}  // namespace davinci::machine::detail
