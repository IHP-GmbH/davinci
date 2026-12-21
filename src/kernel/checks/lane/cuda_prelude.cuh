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

// OPENCL C ON CUDA: the prelude the build (python/_cudabuild.py) puts before the device lane's
// OpenCL source (lane/kernel_source.cpp, lane/net_kernel_source.cpp) to compile it with nvcc for
// the CUDA routes. It maps the qualifiers, the work-item functions, the barrier, the atomics and
// the few builtins the kernels use onto CUDA's, with OpenCL's meaning:
//   min(x, y): y if y < x, else x;  max(x, y): y if x < y, else x;  clamp: min(max(v, lo), hi);
//   convert_long: towards zero;  mul_hi: the high half of the full product;
//   atomic_* / atom_*: the value before the operation.
// The build marks every function of the source a device function and strips its OpenCL-only
// pragmas; floating-point contraction is off (--fmad=false), as the source's FP_CONTRACT OFF asks.

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;

#define __kernel extern "C" __global__
#define __global
#define __local __shared__
#define __constant const
#define __private

// a local-memory argument: a pointer the kernel rebinds to the launch's dynamic shared memory
#define LANE_LOCAL_ARG(T, name) T* name
#define LANE_LOCAL_BIND(T, name) extern __shared__ T lane_dynamic_##name[]; name = lane_dynamic_##name
#define LANE_INT4(a, b, c, d) make_int4((a), (b), (c), (d))
#define LANE_UINT2(a, b) make_uint2((a), (b))

#define CLK_LOCAL_MEM_FENCE 1
#define CLK_GLOBAL_MEM_FENCE 2
#define barrier(fence) __syncthreads()
#define get_global_id(d) ((size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x)
#define get_local_id(d) ((size_t)threadIdx.x)
#define get_group_id(d) ((size_t)blockIdx.x)
#define get_local_size(d) ((size_t)blockDim.x)
#define get_global_size(d) ((size_t)gridDim.x * (size_t)blockDim.x)
#define get_num_groups(d) ((size_t)gridDim.x)

template <class A, class B>
__device__ __forceinline__ auto lane_min_(A a, B b) -> decltype(a + b) {
    return b < a ? b : a;
}
template <class A, class B>
__device__ __forceinline__ auto lane_max_(A a, B b) -> decltype(a + b) {
    return a < b ? b : a;
}
template <class T>
__device__ __forceinline__ T lane_clamp_(T v, T lo, T hi) {
    return lane_min_(lane_max_(v, lo), hi);
}
#define min(a, b) lane_min_((a), (b))
#define max(a, b) lane_max_((a), (b))
#define clamp(v, lo, hi) lane_clamp_((v), (lo), (hi))

__device__ __forceinline__ long mul_hi(long a, long b) { return (long)__mul64hi((long long)a, (long long)b); }
__device__ __forceinline__ ulong mul_hi(ulong a, ulong b) {
    return (ulong)__umul64hi((unsigned long long)a, (unsigned long long)b);
}
__device__ __forceinline__ int mul_hi(int a, int b) { return __mulhi(a, b); }
__device__ __forceinline__ uint mul_hi(uint a, uint b) { return __umulhi(a, b); }
__device__ __forceinline__ long convert_long(double v) { return (long)v; }

__device__ __forceinline__ int atomic_inc(volatile int* p) { return atomicAdd((int*)p, 1); }
__device__ __forceinline__ uint atomic_inc(volatile uint* p) { return atomicAdd((uint*)p, 1u); }
__device__ __forceinline__ int atomic_add(volatile int* p, int v) { return atomicAdd((int*)p, v); }
__device__ __forceinline__ uint atomic_add(volatile uint* p, uint v) { return atomicAdd((uint*)p, v); }
__device__ __forceinline__ int atomic_cmpxchg(volatile int* p, int c, int v) { return atomicCAS((int*)p, c, v); }
__device__ __forceinline__ uint atomic_cmpxchg(volatile uint* p, uint c, uint v) {
    return atomicCAS((uint*)p, c, v);
}
__device__ __forceinline__ ulong atom_inc(volatile ulong* p) {
    return (ulong)atomicAdd((unsigned long long*)p, 1ull);
}
__device__ __forceinline__ ulong atom_add(volatile ulong* p, ulong v) {
    return (ulong)atomicAdd((unsigned long long*)p, (unsigned long long)v);
}
