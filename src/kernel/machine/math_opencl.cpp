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

#define CL_TARGET_OPENCL_VERSION 300
// The optional dense-matrix library is opened at run time (dlopen), never
// linked, so its header is not a build dependency: with the header present
// its own declarations are used; without it, the one entry point and the
// three enum types the form calls are declared here with the library's
// published C values (row-major 101, no-transpose 111, success 0). The
// OpenCL handles are opaque pointers either way.
#if __has_include(<clblast_c.h>)
#include <clblast_c.h>
#else
#include <cstddef>
extern "C" {
typedef struct _cl_mem* cl_mem;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_event* cl_event;
typedef enum CLBlastStatusCode_ { CLBlastSuccess = 0 } CLBlastStatusCode;
typedef enum CLBlastLayout_ { CLBlastLayoutRowMajor = 101, CLBlastLayoutColMajor = 102 } CLBlastLayout;
typedef enum CLBlastTranspose_ {
  CLBlastTransposeNo = 111, CLBlastTransposeYes = 112, CLBlastTransposeConjugate = 113
} CLBlastTranspose;
CLBlastStatusCode CLBlastDgemm(const CLBlastLayout layout, const CLBlastTranspose a_transpose,
                               const CLBlastTranspose b_transpose, const size_t m, const size_t n,
                               const size_t k, const double alpha, const cl_mem a_buffer,
                               const size_t a_offset, const size_t a_ld, const cl_mem b_buffer,
                               const size_t b_offset, const size_t b_ld, const double beta, cl_mem c_buffer,
                               const size_t c_offset, const size_t c_ld, cl_command_queue* queue,
                               cl_event* event);
}
#endif

#include "machine/math.hpp"
#include "machine/checked_shape.hpp"
#include "machine/isolated_call.hpp"
#include "machine/helper_protocol.hpp"
#include "machine/probe_detail.hpp"
#include "checks/lane/opencl_api.hpp"

#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
#include <utility>

namespace davinci::machine::math {
namespace {
namespace cl = davinci::checks::lane::cl;
constexpr cl::Uint kDeviceProfile = 0x102E;
constexpr cl::Uint kDeviceMaxWorkItemDimensions = 0x1003;
constexpr cl::Uint kDeviceMaxWorkItemSizes = 0x1005;

// Immutable source is compiled per backend so no device state is shared across instances.
constexpr const char* kSource = R"CLC(
#ifdef cles_khr_int64
#pragma OPENCL EXTENSION cles_khr_int64 : enable
#endif
// Block-exclusive prefixes and totals; padded lanes make all barriers uniform. O(W log W) per block.
__kernel void scan(__global const ulong* x, __global ulong* y, __global ulong* totals,
                   ulong n, __local ulong* a) {
    size_t i=get_global_id(0), t=get_local_id(0), w=get_local_size(0);
    a[t]=i<n ? x[i] : 0; barrier(CLK_LOCAL_MEM_FENCE);
    for(size_t d=1; d<w; d*=2) {
        ulong v=t>=d ? a[t-d] : 0;
        barrier(CLK_LOCAL_MEM_FENCE); a[t]+=v; barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(i<n) y[i]=t ? a[t-1] : 0;
    if(t==w-1) totals[get_group_id(0)]=a[t];
}
// Add recursively scanned block offsets to prefixes; distinct output lanes, O(n).
__kernel void add(__global ulong* y, __global const ulong* offsets, ulong n) {
    size_t i=get_global_id(0); if(i<n) y[i]+=offsets[get_group_id(0)];
}
// One partial result per group, with signed comparisons and unsigned sums; O(n).
__kernel void reduce_values(__global const ulong* x, __global ulong* y, ulong n,
                            int kind, __local ulong* a) {
    size_t i=get_global_id(0), t=get_local_id(0), w=get_local_size(0);
    a[t]=i<n ? x[i] : (kind==1 ? 0x7fffffffffffffffUL : (kind==2 ? 0x8000000000000000UL : 0UL));
    barrier(CLK_LOCAL_MEM_FENCE);
    for(size_t d=w/2; d; d/=2) {
        if(t<d) a[t]=kind==0 ? a[t]+a[t+d] :
            as_ulong(kind==1 ? min(as_long(a[t]),as_long(a[t+d])) : max(as_long(a[t]),as_long(a[t+d])));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!t) y[get_group_id(0)]=a[0];
}
// Independent CSR rows avoid atomics and preserve modular arithmetic; O(entries+rows).
__kernel void segmented(__global const ulong* starts, __global const uint* cols,
                        __global const ulong* x, __global ulong* y, ulong rows) {
    size_t r=get_global_id(0); if(r>=rows) return;
    ulong s=0; for(ulong k=starts[r]; k<starts[r+1]; ++k) s+=x[cols[k]]; y[r]=s;
}
// Identity labels include isolated vertices; O(vertices).
__kernel void init_labels(__global uint* labels, ulong n) {
    size_t i=get_global_id(0); if(i<n) labels[i]=(uint)i;
}
// Atomic reads and writes avoid data races between incident edges; O(edges) per round.
__kernel void edges(__global uint* labels, __global const uint* pairs, ulong n, __global uint* changed) {
    size_t i=get_global_id(0); if(i>=n) return;
    uint a=pairs[2*i], b=pairs[2*i+1];
    uint v=min(atomic_add(labels+a,0u),atomic_add(labels+b,0u));
    uint x=atomic_min(labels+a,v), y=atomic_min(labels+b,v);
    if(x>v || y>v) atomic_or(changed,1u);
}
// Monotone atomic pointer jumping shortens chains without racing other lanes; O(vertices) per round.
__kernel void jump(__global uint* labels, ulong n, __global uint* changed) {
    size_t i=get_global_id(0); if(i>=n) return;
    uint p=atomic_add(labels+i,0u), q=atomic_add(labels+p,0u);
    if(atomic_min(labels+i,q)>q) atomic_or(changed,1u);
}
// Inclusive row prefixes need no padded zero border; O(rows*cols).
__kernel void row_prefix(__global const ulong* grid, __global ulong* table, ulong rows, ulong cols) {
    size_t r=get_global_id(0); if(r>=rows) return;
    ulong s=0; for(ulong c=0;c<cols;++c) {s+=grid[r*cols+c];table[r*cols+c]=s;}
}
// Column prefixes complete the summed-area table; O(rows*cols).
__kernel void col_prefix(__global ulong* table, ulong rows, ulong cols) {
    size_t c=get_global_id(0); if(c>=cols) return;
    ulong s=0; for(ulong r=0;r<rows;++r) {s+=table[r*cols+c];table[r*cols+c]=s;}
}
// Missing top/left corners are zero; O(output size), all subtraction modulo 2^64.
__kernel void windows(__global const ulong* t, __global ulong* out, ulong cols,
                      ulong wr, ulong wc, ulong sr, ulong sc, ulong oc, ulong n) {
    size_t i=get_global_id(0); if(i>=n) return;
    ulong r0=(i/oc)*sr,c0=(i%oc)*sc,r1=r0+wr-1,c1=c0+wc-1;
    ulong s=t[r1*cols+c1];
    if(r0) s-=t[(r0-1)*cols+c1]; if(c0) s-=t[r1*cols+c0-1];
    if(r0 && c0) s+=t[(r0-1)*cols+c0-1]; out[i]=s;
}
// Bounded coordinates make each product and determinant fit long; O(n).
__kernel void orient(__global const int* s, __global const int* p, __global char* out, ulong n) {
    size_t i=get_global_id(0); if(i>=n) return;
    long dx=(long)s[4*i+2]-s[4*i],dy=(long)s[4*i+3]-s[4*i+1];
    long px=(long)p[2*i]-s[4*i],py=(long)p[2*i+1]-s[4*i+1];
    long c=dx*py-dy*px; out[i]=(char)((c>0)-(c<0));
}
)CLC";
// Check an API result; input status, throws on failure, O(1) on success.
void check(cl::Int code) {
    if (code != cl::kSuccess) throw std::runtime_error("OpenCL error " + std::to_string(code));
}

// Best-effort diagnostic even under allocation failure; output never propagates exceptions, O(message).
void reason(std::string& why, const char* message) noexcept {
    try {
        why = message;
    } catch (...) {}
}

// The library's scratch-buffer GEMM pair (exported since its 1.5 release), declared here so
// the build does not need a header that has them: the scratch size of one product, and the
// product on a caller-owned scratch buffer.
using GemmScratchSize = CLBlastStatusCode (*)(CLBlastLayout, CLBlastTranspose, CLBlastTranspose, std::size_t,
                                              std::size_t, std::size_t, std::size_t, std::size_t, std::size_t,
                                              std::size_t, std::size_t, std::size_t, cl_command_queue*,
                                              std::size_t*);
using GemmWithScratch = CLBlastStatusCode (*)(CLBlastLayout, CLBlastTranspose, CLBlastTranspose, std::size_t,
                                              std::size_t, std::size_t, double, cl_mem, std::size_t, std::size_t,
                                              cl_mem, std::size_t, std::size_t, double, cl_mem, std::size_t,
                                              std::size_t, cl_command_queue*, cl_event*, cl_mem);

class OpenClBackend final : public Backend {
    cl::Api api_;
    void* clblast_library_ = nullptr;
    decltype(&CLBlastDgemm) dgemm_ = nullptr;
    GemmScratchSize gemm_scratch_size_ = nullptr;
    GemmWithScratch gemm_with_scratch_ = nullptr;
    detail::Library library_;
    BackendInfo info_;
    cl::Context context_ = nullptr;
    cl::CommandQueue queue_ = nullptr;
    cl::Program program_ = nullptr;
    std::array<cl::Kernel, 11> kernels_{};
    cl::Ulong max_alloc_ = 0;
    std::size_t group_ = 1;
    std::int64_t budget_ = 0;
    bool shared_ = false;
    std::mutex mutex_;

    // Per-call ownership, bounded by the logarithmic scan depth; no allocation during tracking, O(buffers).
    struct Buffers {
        OpenClBackend& backend;
        std::array<cl::Mem, 128> handles{};
        std::size_t count = 0;
        std::uint64_t live = 0;

        // Bind a call's resources to the backend; requires a held backend lock, O(1).
        explicit Buffers(OpenClBackend& backend) : backend(backend) {}

        // Drain failed enqueues before releasing their storage; O(outstanding work + buffers).
        ~Buffers() {
            if (count) backend.api_.Finish(backend.queue_);
            while (count) backend.api_.ReleaseMemObject(handles[--count]);
        }

        // Allocate checked bytes, optionally upload; zero logical arrays get a harmless word, O(bytes).
        cl::Mem make(std::uint64_t count_items, std::size_t width, const void* input = nullptr) {
            const auto bytes = backend.bytes(std::max<std::uint64_t>(1, count_items), width);
            const auto cap = static_cast<std::uint64_t>(backend.shared_ ?
                std::min(backend.budget_, DispatchScope::host_remaining()) : backend.budget_);
            if (live > cap || bytes > cap - live) throw std::runtime_error("device allocation exceeds granted memory");
            if (count == handles.size()) throw std::runtime_error("too many temporary buffers");
            cl::Int error = 0;
            cl::Mem mem = backend.api_.CreateBuffer(backend.context_, cl::kMemReadWrite, bytes, nullptr, &error);
            if (mem) { handles[count++] = mem; live += bytes; }
            check(error);
            if (!mem) throw std::runtime_error("null device buffer");
            if (input && count_items) check(backend.api_.EnqueueWriteBuffer(backend.queue_, mem, 1, 0, bytes, input, 0, nullptr, nullptr));
            return mem;
        }
    };

    // Check multiplication before allocating or transferring; O(1), throws locally on overflow/limit.
    std::size_t bytes(std::uint64_t n, std::size_t width) const {
        if (n > std::numeric_limits<std::size_t>::max() / width || n > max_alloc_ / width)
            throw std::runtime_error("buffer exceeds device allocation limit");
        return static_cast<std::size_t>(n) * width;
    }

    // Check the operation peak against both grants and reserve only that peak for shared storage.
    // The caller keeps this owner alive until all device buffers have been released; O(1).
    detail::SharedHelperMemory admit(Op op, const MemoryShape& shape) const {
        const auto peak = peak_device_bytes(op, shape);
        const auto cap = shared_ ? std::min(budget_, DispatchScope::host_remaining()) : budget_;
        if (peak < 0 || peak > cap) throw std::runtime_error("operation peak exceeds granted device memory");
        return detail::SharedHelperMemory(shared_ ? static_cast<std::uint64_t>(peak) : 0);
    }

    // Bind one scalar or memory handle; valid kernel/argument required, O(1).
    template <class T> void arg(int kernel, cl::Uint index, const T& value) {
        check(api_.SetKernelArg(kernels_[kernel], index, sizeof(T), &value));
    }

    // Launch padded lanes with a checked, device-compatible group size; n>0, O(1) enqueue.
    void run(int kernel, std::uint64_t n) {
        if (!n) return;
        if (n > std::numeric_limits<std::size_t>::max() - group_) throw std::runtime_error("launch size overflow");
        const std::size_t global = (static_cast<std::size_t>(n) + group_ - 1) / group_ * group_;
        check(api_.EnqueueNDRangeKernel(queue_, kernels_[kernel], 1, nullptr, &global, &group_, 0, nullptr, nullptr));
    }

    // Blocking read includes completion and transfer cost; checked n elements, O(n).
    template <class T> void read(cl::Mem mem, T* out, std::uint64_t n) {
        check(api_.EnqueueReadBuffer(queue_, mem, 1, 0, bytes(n, sizeof(T)), out, 0, nullptr, nullptr));
    }

    // Hierarchical device-only prefixes; distinct buffers, n>0; O(n log(group)) work, O(log n) launches.
    void scan(Buffers& buffers, cl::Mem input, cl::Mem output, cl::Ulong n) {
        const cl::Ulong blocks = (n + group_ - 1) / group_;
        auto totals = buffers.make(blocks, 8);
        arg(0, 0, input);
        arg(0, 1, output);
        arg(0, 2, totals);
        arg(0, 3, n);
        check(api_.SetKernelArg(kernels_[0], 4, group_ * 8, nullptr));
        run(0, n);
        if (blocks > 1) {
            auto offsets = buffers.make(blocks, 8);
            scan(buffers, totals, offsets, blocks);
            arg(1, 0, output);
            arg(1, 1, offsets);
            arg(1, 2, n);
            run(1, n);
        }
    }

    // Serialize calls and contain every host/device exception; callback returns exact output, O(callback).
    template <class F> bool guarded(std::string& why, F&& f) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            why.clear();
            f();
            return true;
        } catch (const std::exception& e) {
            reason(why, e.what());
        } catch (...) {
            reason(why, "backend failure");
        }
        return false;
    }

    // Reject a negative element count before device indexing; input n, throws on failure, O(1).
    static void nonnegative(std::int64_t n) {
        if (n < 0) throw std::runtime_error("negative size");
    }

    // Query a device property; input device/key, output trimmed string or exception, O(string size).
    std::string device_string(cl::DeviceId device, cl::Uint key) {
        std::size_t size = 0;
        check(api_.GetDeviceInfo(device, key, 0, nullptr, &size));
        if (size > (1u<<20)) throw std::runtime_error("device property exceeds bound");
        std::string text(size, '\0');
        check(api_.GetDeviceInfo(device, key, size, text.data(), nullptr));
        if (!text.empty() && !text.back()) text.pop_back();
        return text;
    }

    // Build row then column prefixes in queue order; input grid/shape, output table, O(rows*cols).
    void summed_area_table(cl::Mem grid, cl::Mem table, cl::Ulong rows, cl::Ulong cols) {
        // The in-order queue makes column prefixes consume completed row prefixes.
        arg(7, 0, grid);
        arg(7, 1, table);
        arg(7, 2, rows);
        arg(7, 3, cols);
        run(7, rows);
        arg(8, 0, table);
        arg(8, 1, rows);
        arg(8, 2, cols);
        run(8, cols);
    }

    // Prove every determinant fits before dispatch; input arrays/count, throws on range failure, O(n).
    static void validate_coordinates(const std::int32_t* segments, const std::int32_t* points, std::int64_t n) {
        constexpr std::int32_t limit = 1 << 30;
        for (std::int64_t i = 0; i < n; ++i) {
            for (int j = 0; j < 4; ++j) {
                if (segments[4 * i + j] < -limit || segments[4 * i + j] > limit)
                    throw std::runtime_error("orientation coordinate outside exact range");
            }
            for (int j = 0; j < 2; ++j) {
                if (points[2 * i + j] < -limit || points[2 * i + j] > limit)
                    throw std::runtime_error("orientation coordinate outside exact range");
            }
        }
    }

    // Iterate bound edge/jump kernels to convergence; input flag and counts, output device labels, O(rounds*(V+E)).
    void propagate_labels(cl::Mem flag, cl::Ulong vertices, cl::Ulong edges) {
        cl::Uint changed = 1;
        // Minimum labels only decrease, so a zero flag proves a fixed point.
        while (changed && edges) {
            changed = 0;
            check(api_.EnqueueWriteBuffer(queue_, flag, 1, 0, sizeof(changed), &changed, 0, nullptr, nullptr));
            run(5, edges);
            run(6, vertices);
            read(flag, &changed, 1);
        }
    }
public:
    // Empty ownership supports cleanup after partial initialization; O(1).
    OpenClBackend() = default;

    // Release in dependency order, including partial construction; exclusive ownership, O(kernels).
    ~OpenClBackend() override {
        if (queue_) api_.Finish(queue_);
        for (auto k : kernels_) if (k) api_.ReleaseKernel(k);
        if (program_) api_.ReleaseProgram(program_);
        if (queue_) api_.ReleaseCommandQueue(queue_);
        if (context_) api_.ReleaseContext(context_);

        // The loader stays loaded: unloading a GPU runtime while its driver threads live is unsafe
        // on several drivers, and the distance checks' lane holds the same library anyway.
    }
private:
    // Load the requested library and bind the API; input optional path, output api_, O(symbols).
    void load_api(const std::string& override_path) {
        ProbeOptions options;
        if (!override_path.empty()) options.library_overrides.push_back("opencl=" + override_path);
        ApiStatus status;
        if (!detail::open_library("opencl", {"libOpenCL.so.1", "libOpenCL.so"}, options, library_, status))
            throw std::runtime_error(status.reason);
#define BIND(name) if (!detail::take_symbol(library_.handle, "cl" #name, reinterpret_cast<void*&>(api_.name))) \
throw std::runtime_error("missing cl" #name)
        BIND(GetPlatformIDs);
        BIND(GetDeviceIDs);
        BIND(GetDeviceInfo);
        BIND(CreateContext);
        BIND(CreateCommandQueue);
        BIND(CreateProgramWithSource);
        BIND(BuildProgram);
        BIND(GetProgramBuildInfo);
        BIND(CreateKernel);
        BIND(SetKernelArg);
        BIND(GetKernelWorkGroupInfo);
        BIND(CreateBuffer);
        BIND(ReleaseMemObject);
        BIND(EnqueueWriteBuffer);
        BIND(EnqueueReadBuffer);
        BIND(EnqueueNDRangeKernel);
        BIND(Finish);
        BIND(ReleaseKernel);
        BIND(ReleaseProgram);
        BIND(ReleaseCommandQueue);
        BIND(ReleaseContext);
#undef BIND
    }

    // Resolve the current handles after identity matching; input indices, output platform/device, O(platforms+devices).
    std::pair<cl::PlatformId, cl::DeviceId> select_device(unsigned platform_index, unsigned device_index) {
        cl::Uint platform_count = 0;
        check(api_.GetPlatformIDs(0, nullptr, &platform_count));
        if (platform_count > 256 || platform_index >= platform_count) throw std::runtime_error("platform unavailable");
        std::vector<cl::PlatformId> platforms(platform_count);
        check(api_.GetPlatformIDs(platform_count, platforms.data(), nullptr));
        cl::Uint device_count = 0;
        check(api_.GetDeviceIDs(platforms[platform_index], cl::kDeviceTypeAll, 0, nullptr, &device_count));
        if (device_count > 256 || device_index >= device_count) throw std::runtime_error("device unavailable");
        std::vector<cl::DeviceId> devices(device_count);
        check(api_.GetDeviceIDs(platforms[platform_index], cl::kDeviceTypeAll, device_count, devices.data(), nullptr));
        if (!platforms[platform_index] || !devices[device_index]) throw std::runtime_error("null enumeration handle");
        return {platforms[platform_index], devices[device_index]};
    }

    // Validate integer support and query launch limits; input device, output allocation cap and group cap, O(properties).
    std::size_t device_limits(cl::DeviceId device) {
        const auto extensions = " " + device_string(device, cl::kDeviceExtensions) + " ";
        if (device_string(device, kDeviceProfile) != "FULL_PROFILE" && extensions.find(" cles_khr_int64 ") == std::string::npos)
            throw std::runtime_error("device lacks 64-bit integers");
        check(api_.GetDeviceInfo(device, cl::kDeviceMaxMemAllocSize, sizeof(max_alloc_), &max_alloc_, nullptr));
        std::size_t max_group = 0;
        cl::Ulong local_mem = 0;
        cl::Uint dimensions = 0;
        check(api_.GetDeviceInfo(device, cl::kDeviceMaxWorkGroupSize, sizeof(max_group), &max_group, nullptr));
        check(api_.GetDeviceInfo(device, cl::kDeviceLocalMemSize, sizeof(local_mem), &local_mem, nullptr));
        check(api_.GetDeviceInfo(device, kDeviceMaxWorkItemDimensions, sizeof(dimensions), &dimensions, nullptr));
        if (!dimensions || dimensions > 64) throw std::runtime_error("device has no work-item dimensions");
        std::vector<std::size_t> sizes(dimensions);
        check(api_.GetDeviceInfo(device, kDeviceMaxWorkItemSizes, sizes.size() * sizeof(std::size_t), sizes.data(), nullptr));
        max_group = std::min({max_group, sizes[0], std::size_t(256), static_cast<std::size_t>(local_mem / 8)});
        return max_group;
    }

    // Create an in-order queue and its context; input platform/device, output owned handles, O(driver setup).
    void create_context_queue(cl::PlatformId platform, cl::DeviceId device) {
        cl::Int error = 0;
        const cl::ContextProperty properties[] = {cl::kContextPlatform, reinterpret_cast<cl::ContextProperty>(platform), 0};
        context_ = api_.CreateContext(properties, 1, &device, nullptr, nullptr, &error);
        check(error);
        if (!context_) throw std::runtime_error("null context");
        queue_ = api_.CreateCommandQueue(context_, device, 0, &error);
        check(error);
        if (!queue_) throw std::runtime_error("null queue");
    }

    // Compile the immutable kernels; input device, output program_ or build diagnostic, O(source build).
    void build_program(cl::DeviceId device) {
        cl::Int error = 0;
        const char* source = kSource;
        program_ = api_.CreateProgramWithSource(context_, 1, &source, nullptr, &error);
        check(error);
        if (!program_) throw std::runtime_error("null program");
        error = api_.BuildProgram(program_, 1, &device, "-cl-std=CL1.2", nullptr, nullptr);
        if (error != cl::kSuccess) {
            std::size_t size = 0;
            check(api_.GetProgramBuildInfo(program_, device, cl::kProgramBuildLog, 0, nullptr, &size));
            if (size > (1u<<20)) throw std::runtime_error("build log exceeds bound");
            std::string log(size, '\0');
            check(api_.GetProgramBuildInfo(program_, device, cl::kProgramBuildLog, size, log.data(), nullptr));
            throw std::runtime_error("kernel build failed: " + log);
        }
    }

    // Create kernels and choose a common power-of-two group; input device/cap, output kernels_/group_, O(kernels).
    void create_kernels(cl::DeviceId device, std::size_t max_group) {
        cl::Int error = 0;
        const char* names[] = {"scan", "add", "reduce_values", "segmented", "init_labels", "edges", "jump",
                             "row_prefix", "col_prefix", "windows", "orient"};
        for (std::size_t i = 0; i < kernels_.size(); ++i) {
            kernels_[i] = api_.CreateKernel(program_, names[i], &error);
            check(error);
            if (!kernels_[i]) throw std::runtime_error("null kernel");
            std::size_t cap = 0;
            check(api_.GetKernelWorkGroupInfo(kernels_[i], device, cl::kKernelWorkGroupSize, sizeof(cap), &cap, nullptr));
            max_group = std::min(max_group, cap);
        }
        if (max_group < 2) throw std::runtime_error("device work groups too small for hierarchical scan");
        // Both the reduction tree and recursive scan require a power of two.
        while (group_ * 2 <= max_group) group_ *= 2;
    }
public:
    // Open one view and compile its kernels; input view/path, output initialized backend, O(enumeration+build).
    void initialize(const std::string& view, const std::string& override_path, bool clblast = false) {
        ProbeOptions options;
        if (!override_path.empty()) options.library_overrides.push_back("opencl=" + override_path);
        unsigned platform_index = 0, device_index = 0;
        std::string why;
        if (!detail::resolve_opencl_view(view, options, platform_index, device_index, why))
            throw std::runtime_error(why);
        load_api(override_path);
        const auto [platform, device] = select_device(platform_index, device_index);
        const auto max_group = device_limits(device);
        create_context_queue(platform, device);
        if (clblast) {
            if (device_string(device, cl::kDeviceExtensions).find("cl_khr_fp64") == std::string::npos)
                throw std::runtime_error("CLBlast double precision unavailable");
            // Optional system library only: no static linkage or unversioned fallback.
            clblast_library_ = ::dlopen("libclblast.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!clblast_library_) throw std::runtime_error("libclblast.so.1 not present");
            dgemm_ = reinterpret_cast<decltype(dgemm_)>(::dlsym(clblast_library_, "CLBlastDgemm"));
            if (!dgemm_) throw std::runtime_error("CLBlastDgemm not present");
            // Only the scratch-buffer form bounds the library's device storage.
            gemm_scratch_size_ = reinterpret_cast<GemmScratchSize>(::dlsym(clblast_library_, "CLBlastDGemmTempBufferSize"));
            gemm_with_scratch_ = reinterpret_cast<GemmWithScratch>(::dlsym(clblast_library_, "CLBlastDgemmWithTempBuffer"));
            if (!gemm_scratch_size_ || !gemm_with_scratch_)
                throw std::runtime_error("CLBlast lacks the scratch-buffer product (needs 1.5 or later)");
            info_ = {"clblast:" + view, "", "clblast", "libclblast.so.1", false};
        } else {
            build_program(device);
            create_kernels(device, max_group);
            info_ = {view, "", "opencl", library_.path, false};
        }
    }

    // Configure once before publication; every call sums retained buffers against this cap.
    void memory_budget(std::int64_t bytes, bool shared) override {
        budget_ = std::max<std::int64_t>(0, bytes);
        shared_ = shared;
    }

    // Stable immutable identity; no preconditions, O(1).
    const BackendInfo& info() const override {
        return info_;
    }

    // Offer six integer operations, or only FP64 GEMM for the optional library form; O(1).
    bool offers(Op op) const override {
        if (dgemm_) return op == Op::DenseGemm;
        return op == Op::ExclusiveScan || op == Op::Reduce || op == Op::SegmentedSum ||
            op == Op::ConnectedComponents || op == Op::WindowSum2D || op == Op::OrientationSigns;
    }

    // Optional FP64 row-major product; the router proves exact integer range before dispatch.
    bool dense_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const double* a, const double* b,
                    double* c, std::string& why) override {
        if (!dgemm_) { why = "no CLBlast form"; return false; }
        return guarded(why, [&] {
            nonnegative(m); nonnegative(n); nonnegative(k);
            if (!m || !n) return;
            if (static_cast<std::uint64_t>(m) > UINT64_MAX / static_cast<std::uint64_t>(n))
                throw std::runtime_error("matrix size overflow");
            const auto output_count = bytes(static_cast<std::uint64_t>(m) * n, sizeof(double)) / sizeof(double);
            if (!k) { std::fill(c, c + output_count, 0.0); return; }
            if (static_cast<std::uint64_t>(m) > UINT64_MAX / static_cast<std::uint64_t>(k) ||
                static_cast<std::uint64_t>(k) > UINT64_MAX / static_cast<std::uint64_t>(n))
                throw std::runtime_error("matrix size overflow");
            auto queue = reinterpret_cast<cl_command_queue>(queue_);
            // The whole device peak -- A, B, C and the library's scratch -- is known before
            // anything is allocated, and admitted against the grant like every other form.
            std::size_t scratch = 0;
            const auto sizing = gemm_scratch_size_(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo,
                m, n, k, 0, k, 0, n, 0, n, &queue, &scratch);
            if (sizing != CLBlastSuccess) throw std::runtime_error("CLBlast sizing error " + std::to_string(sizing));
            // The size is documented in bytes; reserving it as a count of doubles is an upper
            // bound whichever unit a release uses, so the buffer can never be too small.
            if (scratch > std::numeric_limits<std::size_t>::max() / sizeof(double))
                throw std::runtime_error("CLBlast scratch size overflow");
            scratch *= sizeof(double);
            const __int128 peak = (__int128(m) * k + __int128(k) * n + __int128(m) * n) * 8 + scratch;
            const auto cap = shared_ ? std::min(budget_, DispatchScope::host_remaining()) : budget_;
            if (peak > cap) throw std::runtime_error("operation peak exceeds granted device memory");
            detail::SharedHelperMemory reservation(shared_ ? static_cast<std::uint64_t>(peak) : 0);
            Buffers buffers(*this);
            auto aa = buffers.make(static_cast<std::uint64_t>(m) * k, sizeof(double), a);
            auto bb = buffers.make(static_cast<std::uint64_t>(k) * n, sizeof(double), b);
            auto cc = buffers.make(static_cast<std::uint64_t>(m) * n, sizeof(double));
            auto scratch_buffer = buffers.make(std::max<std::uint64_t>(1, scratch), 1);
            const auto status = gemm_with_scratch_(CLBlastLayoutRowMajor, CLBlastTransposeNo, CLBlastTransposeNo,
                m, n, k, 1.0, reinterpret_cast<cl_mem>(aa), 0, k, reinterpret_cast<cl_mem>(bb), 0, n,
                0.0, reinterpret_cast<cl_mem>(cc), 0, n, &queue, nullptr, reinterpret_cast<cl_mem>(scratch_buffer));
            if (status != CLBlastSuccess) throw std::runtime_error("CLBlast error " + std::to_string(status));
            check(api_.Finish(queue_));
            read(cc, c, static_cast<std::uint64_t>(m) * n);
        });
    }

    // Exact modular exclusive prefixes, host aliasing allowed; valid n-element arrays, O(n log(group)).
    bool exclusive_scan(const std::int64_t* in, std::int64_t* out, std::int64_t n, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(n);
            if (!n) return;
            MemoryShape shape; shape.items = n;
            auto reservation = admit(Op::ExclusiveScan, shape);
            Buffers buffers(*this);
            auto input_buffer = buffers.make(n, 8, in);
            auto output_buffer = buffers.make(n, 8);
            scan(buffers, input_buffer, output_buffer, n);
            read(output_buffer, out, n);
        });
    }

    // Group reduction followed by a small host fold; valid array, O(n), O(n/group) host storage.
    bool reduce(const std::int64_t* in, std::int64_t n, ReduceKind kind, std::int64_t& result, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(n);
            if (kind != ReduceKind::Sum && kind != ReduceKind::Min && kind != ReduceKind::Max)
                throw std::runtime_error("invalid reduction kind");
            result = kind == ReduceKind::Min ? INT64_MAX : (kind == ReduceKind::Max ? INT64_MIN : 0);
            if (!n) return;
            MemoryShape shape; shape.items = n;
            auto reservation = admit(Op::Reduce, shape);
            Buffers buffers(*this);
            cl::Ulong count = n, blocks = (count + group_ - 1) / group_;
            auto input_buffer = buffers.make(n, 8, in);
            auto partial_buffer = buffers.make(blocks, 8);
            int kind_code = static_cast<int>(kind);
            arg(2, 0, input_buffer);
            arg(2, 1, partial_buffer);
            arg(2, 2, count);
            arg(2, 3, kind_code);
            check(api_.SetKernelArg(kernels_[2], 4, group_ * 8, nullptr));
            run(2, n);
            std::vector<std::int64_t> partial(blocks);
            read(partial_buffer, partial.data(), blocks);
            std::uint64_t sum = 0;
            for (auto value : partial) {
                if (kind == ReduceKind::Sum) sum += static_cast<std::uint64_t>(value);
                else if (kind == ReduceKind::Min) result = std::min(result, value);
                else result = std::max(result, value);
            }
            if (kind == ReduceKind::Sum) result = static_cast<std::int64_t>(sum);
        });
    }

    // CSR sums transfer the referenced x prefix only; valid CSR/indices, O(rows+entries+max column).
    bool segmented_sum(const std::int64_t* starts, std::int64_t rows, const std::uint32_t* column,
        const std::int64_t* values, std::int64_t* sums, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(rows);
            if (!rows) return;
            if (rows == INT64_MAX) throw std::runtime_error("row count overflow");
            nonnegative(starts[rows]);
            cl::Ulong entries = starts[rows], value_count = 0, row_count = rows;
            bytes(entries, 4);
            for (cl::Ulong i = 0; i < entries; ++i) value_count = std::max(value_count, static_cast<cl::Ulong>(column[i]) + 1);
            MemoryShape shape; shape.rows = rows; shape.entries = entries; shape.values = value_count;
            auto reservation = admit(Op::SegmentedSum, shape);
            Buffers buffers(*this);
            auto row_buffer = buffers.make(row_count + 1, 8, starts);
            auto column_buffer = buffers.make(entries, 4, column);
            auto value_buffer = buffers.make(value_count, 8, values);
            auto output_buffer = buffers.make(row_count, 8);
            arg(3, 0, row_buffer);
            arg(3, 1, column_buffer);
            arg(3, 2, value_buffer);
            arg(3, 3, output_buffer);
            arg(3, 4, row_count);
            run(3, row_count);
            read(output_buffer, sums, row_count);
        });
    }

    // Monotone label propagation and jumping converge to minimum IDs; valid endpoints, O(rounds*(V+E)).
    bool connected_components(std::int64_t vertices, const std::uint32_t* pairs, std::int64_t edges,
        std::uint32_t* labels, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(vertices);
            nonnegative(edges);
            if (vertices > UINT32_MAX) throw std::runtime_error("more vertices than a uint32 label names");
            if (!vertices) return;
            cl::Ulong vertex_count = vertices, edge_count = edges;
            if (edge_count > UINT64_MAX / 2) throw std::runtime_error("edge count overflow");
            MemoryShape shape; shape.items = vertices; shape.entries = edges;
            auto reservation = admit(Op::ConnectedComponents, shape);
            Buffers buffers(*this);
            auto label_buffer = buffers.make(vertex_count, 4);
            auto pair_buffer = buffers.make(edge_count * 2, 4, pairs);
            auto changed_buffer = buffers.make(1, 4);
            arg(4, 0, label_buffer);
            arg(4, 1, vertex_count);
            run(4, vertex_count);
            arg(5, 0, label_buffer);
            arg(5, 1, pair_buffer);
            arg(5, 2, edge_count);
            arg(5, 3, changed_buffer);
            arg(6, 0, label_buffer);
            arg(6, 1, vertex_count);
            arg(6, 2, changed_buffer);
            propagate_labels(changed_buffer, vertex_count, edge_count);
            read(label_buffer, labels, vertex_count);
        });
    }

    // Unsigned summed-area table and four corners; valid nonnegative grid shape, O(grid+output).
    bool window_sum_2d(const std::int64_t* grid, const WindowSpec& spec, std::int64_t* sums, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(spec.rows);
            nonnegative(spec.cols);
            if (spec.window_rows <= 0 || spec.window_cols <= 0 || spec.step_rows <= 0 || spec.step_cols <= 0)
                throw std::runtime_error("invalid window shape");
            cl::Ulong rows = spec.rows, cols = spec.cols;
            cl::Ulong window_rows = spec.window_rows, window_cols = spec.window_cols;
            cl::Ulong step_rows = spec.step_rows, step_cols = spec.step_cols;
            cl::Ulong output_cols = spec.out_cols(), output_rows = spec.out_rows();
            if (!output_cols || !output_rows) return;
            if (rows > UINT64_MAX / cols || output_rows > UINT64_MAX / output_cols) throw std::runtime_error("grid size overflow");
            cl::Ulong output_count = output_rows * output_cols;
            MemoryShape shape; shape.rows = spec.rows; shape.cols = spec.cols; shape.outputs = output_count;
            auto reservation = admit(Op::WindowSum2D, shape);
            Buffers buffers(*this);
            auto grid_buffer = buffers.make(rows * cols, 8, grid);
            auto table_buffer = buffers.make(rows * cols, 8);
            auto output_buffer = buffers.make(output_count, 8);
            summed_area_table(grid_buffer, table_buffer, rows, cols);
            arg(9, 0, table_buffer);
            arg(9, 1, output_buffer);
            arg(9, 2, cols);
            arg(9, 3, window_rows);
            arg(9, 4, window_cols);
            arg(9, 5, step_rows);
            arg(9, 6, step_cols);
            arg(9, 7, output_cols);
            arg(9, 8, output_count);
            run(9, output_count);
            read(output_buffer, sums, output_count);
        });
    }

    // Validate all coordinates before device work; valid arrays, O(n), exact bounded determinants.
    bool orientation_signs(const std::int32_t* segments, const std::int32_t* points, std::int64_t n,
        std::int8_t* signs, std::string& why) override {
        return guarded(why, [&] {
            nonnegative(n);
            if (!n) return;
            bytes(n, 16);
            validate_coordinates(segments, points, n);
            cl::Ulong count = n;
            MemoryShape shape; shape.items = n;
            auto reservation = admit(Op::OrientationSigns, shape);
            Buffers buffers(*this);
            auto segment_buffer = buffers.make(count, 16, segments);
            auto point_buffer = buffers.make(count, 8, points);
            auto output_buffer = buffers.make(count, 1);
            arg(10, 0, segment_buffer);
            arg(10, 1, point_buffer);
            arg(10, 2, output_buffer);
            arg(10, 3, count);
            run(10, count);
            read(output_buffer, signs, count);
        });
    }
};
} // namespace

namespace {
// Execute one pointer-free device request within one total host allowance; each operation reserves
// its checked shared-storage peak after decoding, independently of the configured device maximum.
std::string device_task(const std::string& input) {
    detail::TaskReader r(input);
    const auto op=r.scalar<int>();const auto count=r.scalar<std::int64_t>();
    const auto cap=r.scalar<std::int64_t>();const auto shared=r.scalar<bool>();
    const auto threads=r.scalar<int>();const auto host=r.scalar<std::int64_t>();
    const auto view=r.text(),library=r.text();
    DispatchScope share(threads,host);
    // -2 and DenseGemm open the matrix library's form of the device; everything else its kernels.
    const bool matrix=op==-2 || op==static_cast<int>(Op::DenseGemm);
    OpenClBackend backend;backend.memory_budget(cap,shared);backend.initialize(view,library,matrix);
    if(op<0) {r.finish();return "ready";}
    std::string why,result;bool ok=false;
    // Encode a typed result only after the runtime has completed successfully.
    const auto keep=[&](const auto& out) {
        if(ok && !out.empty()) result.assign(reinterpret_cast<const char*>(out.data()),out.size()*sizeof(out[0]));
    };
    switch(static_cast<Op>(op)) {
        case Op::DenseGemm: {
            const auto m=r.scalar<std::int64_t>(),n=r.scalar<std::int64_t>(),k=r.scalar<std::int64_t>();
            auto a=r.array<double>();auto b=r.array<double>();r.finish();
            std::int64_t ac=0,bc=0,cc=0,work=0;
            if(!matrix_shape(m,n,k,ac,bc,cc,work) || cc!=count || a.size()!=static_cast<std::size_t>(ac) ||
               b.size()!=static_cast<std::size_t>(bc) || !gemm_is_exact(a.data(),ac,b.data(),bc,k))break;
            std::vector<double> out(count);ok=backend.dense_gemm(m,n,k,a.data(),b.data(),out.data(),why);keep(out);break;
        }
        case Op::ExclusiveScan: {
            auto in=r.array<std::int64_t>();r.finish();if(in.size()!=static_cast<std::size_t>(count))break;
            std::vector<std::int64_t> out(count);ok=backend.exclusive_scan(in.data(),out.data(),count,why);keep(out);break;
        }
        case Op::Reduce: {
            const auto kind=r.scalar<ReduceKind>();auto in=r.array<std::int64_t>();r.finish();
            std::vector<std::int64_t> out(1);ok=backend.reduce(in.data(),in.size(),kind,out[0],why);keep(out);break;
        }
        case Op::SegmentedSum: {
            auto starts=r.array<std::int64_t>();auto columns=r.array<std::uint32_t>();auto values=r.array<std::int64_t>();r.finish();
            if(starts.size()!=static_cast<std::size_t>(count)+1 || !sparse_shape(starts.data(),count) ||
               static_cast<std::uint64_t>(starts.back())!=columns.size())break;
            for(auto column:columns)if(column>=values.size())throw std::invalid_argument("invalid sparse value extent");
            std::vector<std::int64_t> out(count);ok=backend.segmented_sum(starts.data(),count,columns.data(),values.data(),out.data(),why);keep(out);break;
        }
        case Op::ConnectedComponents: {
            auto pairs=r.array<std::uint32_t>();r.finish();if(pairs.size()%2)break;
            std::vector<std::uint32_t> out(count);ok=backend.connected_components(count,pairs.data(),pairs.size()/2,out.data(),why);keep(out);break;
        }
        case Op::WindowSum2D: {
            const auto spec=r.scalar<WindowSpec>();auto grid=r.array<std::int64_t>();r.finish();std::int64_t cells=0,outputs=0;
            if(!window_shape(spec,cells,outputs) || static_cast<std::uint64_t>(cells)!=grid.size() || outputs!=count)break;
            std::vector<std::int64_t> out(count);ok=backend.window_sum_2d(grid.data(),spec,out.data(),why);keep(out);break;
        }
        case Op::OrientationSigns: {
            auto segments=r.array<std::int32_t>();auto points=r.array<std::int32_t>();r.finish();
            if(segments.size()!=static_cast<std::uint64_t>(count)*4 || points.size()!=static_cast<std::uint64_t>(count)*2)break;
            std::vector<std::int8_t> out(count);ok=backend.orientation_signs(segments.data(),points.data(),count,out.data(),why);keep(out);break;
        }
        default:break;
    }
    if(!ok)throw std::runtime_error(why.empty() ? "invalid device task" : why);
    return result;
}

// Encode immutable selection and grants before operation-specific array fields.
void device_request(detail::TaskWriter& w,int op,std::int64_t count,std::int64_t cap,bool shared,
                    const std::string& view,const std::string& library,std::int64_t host) {
    w.scalar(op);w.scalar(count);w.scalar(cap);w.scalar(shared);w.scalar(DispatchScope::threads());
    w.scalar(host);w.text(view);w.text(library);
}

// Each call builds, executes and releases its runtime in a bounded helper. No driver handle
// or output mutation crosses the boundary; setup cost is included in measured routing cost.
class IsolatedBackend final : public Backend {
    BackendInfo info_;
    std::string view_, library_;
    std::int64_t cap_ = 0;
    bool shared_ = false;
    bool matrix_ = false;  // the matrix library's form: DenseGemm only
    // Use one host allowance for transport, the fresh image and the operation's shared-storage peak;
    // caller arrays are updated only after a clean helper exit. O(request bytes + output bytes).
    template<class T, class F>
    bool execute(Op op,std::int64_t count,T* out,std::string& why,F fill) try {
        if (!count_fits(count,sizeof(T))) {why="unrepresentable output";return false;}
        const auto bytes=static_cast<std::size_t>(count)*sizeof(T);
        const auto host=DispatchScope::host_remaining();
        const auto helper_grant=host;
        if(bytes>(64u<<20) || bytes>static_cast<std::uint64_t>(helper_grant)/3) {
            why="helper output exceeds remaining host allowance";return false;
        }
        detail::TaskWriter request(static_cast<std::size_t>(helper_grant)/4);
        device_request(request,static_cast<int>(op),count,cap_,shared_,view_,library_,shared_ ? host : 0);
        fill(request);
        std::string text;
        const bool ok=detail::isolated_request(device_task,request.data,text,why,bytes,5000,
                                               static_cast<std::uint64_t>(helper_grant),true);
        if(!ok || text.size()!=bytes) return false;
        if(bytes) std::memcpy(out,text.data(),bytes);
        return true;
    } catch(const std::exception& error) {why=error.what();return false;}

public:
    // Store only immutable strings in the caller process; the runtime is opened inside execute.
    IsolatedBackend(std::string view,std::string library,bool matrix=false)
        : view_(std::move(view)),library_(std::move(library)),matrix_(matrix) {
        if(matrix_) {info_.id="clblast:"+view_; info_.api="clblast"; info_.library="libclblast.so.1";}
        else {info_.id=view_; info_.api="opencl"; info_.library=library_;}
    }
    // Expose identity without touching a runtime.
    const BackendInfo& info() const override {return info_;}
    // The bounded integer kernels, or the matrix library's product alone.
    bool offers(Op op) const override {
        if(matrix_) return op==Op::DenseGemm;
        return op!=Op::SortKeys && op!=Op::DenseGemm && op!=Op::ArgSort;
    }
    // c = a b on the matrix library (the router proved it exact; the helper checks again).
    bool dense_gemm(std::int64_t m,std::int64_t n,std::int64_t k,const double* a,const double* b,double* c,
                    std::string& why) override {
        if(!matrix_) {why="dense_gemm is not offered by this backend";return false;}
        std::int64_t ac=0,bc=0,cc=0,work=0;
        if(!shape_ok(matrix_shape(m,n,k,ac,bc,cc,work),why))return false;
        if(!cc)return true;
        if(!k) {std::fill(c,c+cc,0.0);return true;}
        return execute(Op::DenseGemm,cc,c,why,[&](auto& w){
            w.scalar(m);w.scalar(n);w.scalar(k);
            w.array(a,static_cast<std::size_t>(ac));w.array(b,static_cast<std::size_t>(bc));
        });
    }
    // Install the selected physical device's allocation allowance before publication.
    void memory_budget(std::int64_t cap,bool shared) override {cap_=std::max<std::int64_t>(0,cap);shared_=shared;}
    // Return all prefixes atomically after successful isolated computation.
    bool exclusive_scan(const std::int64_t* in,std::int64_t* out,std::int64_t n,std::string& why) override {
        return execute(Op::ExclusiveScan,n,out,why,[&](auto& w){w.array(in,n);});
    }
    // Return one reduction result after isolated computation.
    bool reduce(const std::int64_t* in,std::int64_t n,ReduceKind kind,std::int64_t& out,std::string& why) override {
        if(!count_fits(n)) {why="invalid reduction size";return false;}
        return execute(Op::Reduce,1,&out,why,[&](auto& w){w.scalar(kind);w.array(in,n);});
    }
    // Validate row offsets before transferring the isolated row sums.
    bool segmented_sum(const std::int64_t* starts,std::int64_t rows,const std::uint32_t* columns,
                       const std::int64_t* values,std::int64_t* out,std::string& why) override {
        if(!sparse_shape(starts,rows)) {why="invalid sparse shape";return false;}
        if(!rows)return true;
        return execute(Op::SegmentedSum,rows,out,why,[&](auto& w){
            w.array(starts,static_cast<std::size_t>(rows)+1);w.array(columns,starts[rows]);
            std::uint64_t extent=0;for(std::int64_t i=0;i<starts[rows];++i)extent=std::max(extent,std::uint64_t(columns[i])+1);
            w.array(values,extent);
        });
    }
    // Reject unsupported labels before the helper reads endpoints.
    bool connected_components(std::int64_t vertices,const std::uint32_t* pairs,std::int64_t edges,
                              std::uint32_t* out,std::string& why) override {
        if(vertices<0 || vertices>UINT32_MAX || !count_fits(edges,8)) {why="invalid component shape";return false;}
        return execute(Op::ConnectedComponents,vertices,out,why,[&](auto& w){w.array(pairs,static_cast<std::size_t>(edges)*2);});
    }
    // Validate every grid count before allocating the isolated answer.
    bool window_sum_2d(const std::int64_t* grid,const WindowSpec& spec,std::int64_t* out,std::string& why) override {
        std::int64_t cells=0,outputs=0;
        if(!window_shape(spec,cells,outputs)) {why="invalid window shape";return false;}
        if(!outputs)return true;
        return execute(Op::WindowSum2D,outputs,out,why,[&](auto& w){w.scalar(spec);w.array(grid,cells);});
    }
    // Check array extents before the helper proves the coordinate range.
    bool orientation_signs(const std::int32_t* segments,const std::int32_t* points,std::int64_t n,
                           std::int8_t* out,std::string& why) override {
        if(!count_fits(n,16)) {why="invalid orientation shape";return false;}
        return execute(Op::OrientationSigns,n,out,why,[&](auto& w){
            w.array(segments,static_cast<std::size_t>(n)*4);w.array(points,static_cast<std::size_t>(n)*2);
        });
    }
};
} // namespace

// Validate setup in a bounded helper, then return a proxy owning no driver state in the caller.
std::unique_ptr<Backend> make_opencl_backend(const std::string& view,const std::string& library_override,
                                           std::string& why) try {
    std::string result;
    const auto host=DispatchScope::host_remaining();
    if(host < (8<<20)) {why="insufficient host grant for runtime setup";return nullptr;}
    detail::TaskWriter request;
    device_request(request,-1,0,0,false,view,library_override,host);
    if(!detail::isolated_request(device_task,request.data,result,why,16,5000,
                                static_cast<std::uint64_t>(host),true) || result!="ready") return nullptr;
    return std::make_unique<IsolatedBackend>(view,library_override);
} catch(const std::exception& error) {why=error.what();return nullptr;}
// Build an optional CLBlast form for a named device: open it once in a bounded helper (library,
// scratch-buffer entry points, double precision), then return a proxy owning no driver state.
std::unique_ptr<Backend> make_clblast_backend(const std::string& view, const std::string& library_override,
                                              std::string& why) try {
    std::string result;
    const auto host=DispatchScope::host_remaining();
    if(host < (8<<20)) {why="insufficient host grant for runtime setup";return nullptr;}
    detail::TaskWriter request;
    device_request(request,-2,0,0,false,view,library_override,host);
    if(!detail::isolated_request(device_task,request.data,result,why,16,5000,
                                static_cast<std::uint64_t>(host),true) || result!="ready") return nullptr;
    return std::make_unique<IsolatedBackend>(view,library_override,true);
} catch(const std::exception& error) {why=error.what();return nullptr;}

} // namespace davinci::machine::math
