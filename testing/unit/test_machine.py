# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""The machine-capability probe and the resource budget (``davinci.machine``).

Three kinds of machine are used:

* THIS ONE, as it is: whatever APIs it has are enumerated, whatever it
  lacks is recorded as absent, and the profile must still be whole;
* A FABRICATED ONE: a /proc and /sys tree written by the test (cgroup v2
  levels with memory and cpu limits, cgroup v1, CPU topology, caches,
  NUMA, PCI display and accelerator devices with their drivers, a compute
  accelerator node), read through the probe's ``fs_root``;
* FAKE DEVICE APIS: one small C library, compiled here, that answers as
  the OpenCL, Level Zero, CUDA, Vulkan and OpenVINO loaders would for a
  laptop with a discrete GPU, an integrated GPU and an NPU. Each API is
  pointed at it by a library override, so every enumerator runs, and the
  views group only when the API supplies a physical identity. Views
  without one remain separate, ineligible diagnostics.

Plus the cases that must never fail a run: a loader that is missing, one
that lacks an entry point, an API disabled, an unreadable cache.
"""

import argparse
import json
import os
import shlex
import subprocess
import sysconfig

import pytest

from davinci import _kernel, machine
from davinci.settings import settings

GIB = 1 << 30

_FAKE_APIS = r"""
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- OpenCL: one NVIDIA GPU platform ---- */
static int cl_platform, cl_device;
static int cl_put(const void* v, size_t n, size_t cap, void* out, size_t* ret) {
    if (ret) *ret = n;
    if (out) { if (cap < n) return -30; memcpy(out, v, n); }
    return 0;
}
static int cl_text(const char* s, size_t cap, void* out, size_t* ret) {
    return cl_put(s, strlen(s) + 1, cap, out, ret);
}
int clGetPlatformIDs(uint32_t n, void** ids, uint32_t* count) {
    if (count) *count = 1;
    if (ids && n > 0) ids[0] = &cl_platform;
    return 0;
}
int clGetPlatformInfo(void* p, uint32_t what, size_t cap, void* out, size_t* ret) {
    (void)p;
    return cl_text(what == 0x0901 ? "OpenCL 3.0 FAKE" : "Fake Platform", cap, out, ret);
}
int clGetDeviceIDs(void* p, uint64_t type, uint32_t n, void** ids, uint32_t* count) {
    (void)p; (void)type;
    if (count) *count = 1;
    if (ids && n > 0) ids[0] = &cl_device;
    return 0;
}
int clGetDeviceInfo(void* d, uint32_t what, size_t cap, void* out, size_t* ret) {
    uint64_t u64; uint32_t u32; (void)d;
    switch (what) {
    case 0x102B: return cl_text("Fake RTX OpenCL", cap, out, ret);
    case 0x102C: return cl_text("NVIDIA Corporation", cap, out, ret);
    case 0x102D: return cl_text("570.86", cap, out, ret);
    case 0x102F: return cl_text("OpenCL 3.0 CUDA", cap, out, ret);
    case 0x102E: return cl_text("FULL_PROFILE", cap, out, ret);
    case 0x1030: return cl_text("cl_khr_fp64 cl_nv_device_attribute_query", cap, out, ret);
    case 0x1000: u64 = 4; return cl_put(&u64, 8, cap, out, ret);
    case 0x101F: u64 = 8ull << 30; return cl_put(&u64, 8, cap, out, ret);
    case 0x1010: u64 = 2ull << 30; return cl_put(&u64, 8, cap, out, ret);
    case 0x1032: u64 = 63; return cl_put(&u64, 8, cap, out, ret);
    case 0x1002: u32 = 36; return cl_put(&u32, 4, cap, out, ret);
    case 0x100C: u32 = 2000; return cl_put(&u32, 4, cap, out, ret);
    case 0x1001: u32 = 0x10de; return cl_put(&u32, 4, cap, out, ret);
    case 0x1035: u32 = 0; return cl_put(&u32, 4, cap, out, ret);
    case 0x4008: u32 = 1; return cl_put(&u32, 4, cap, out, ret);
    case 0x4009: u32 = 0; return cl_put(&u32, 4, cap, out, ret);
    case 0x400A: u32 = 0; return cl_put(&u32, 4, cap, out, ret);
    /* the launch facts: work-group, local memory, vector widths, compute capability, warp */
    case 0x1004: u64 = 1024; return cl_put(&u64, 8, cap, out, ret);
    case 0x1023: u64 = 48ull << 10; return cl_put(&u64, 8, cap, out, ret);
    case 0x1008: case 0x1009: case 0x1038: case 0x1039: u32 = 1; return cl_put(&u32, 4, cap, out, ret);
    case 0x4000: u32 = 9; return cl_put(&u32, 4, cap, out, ret);
    case 0x4001: u32 = 0; return cl_put(&u32, 4, cap, out, ret);
    case 0x4003: u32 = 32; return cl_put(&u32, 4, cap, out, ret);
    }
    return -30;
}

/* ---- Level Zero: an integrated GPU and an NPU, laid out as the spec's C structures ---- */
typedef struct {
    uint32_t stype; void* pNext; uint32_t type, vendorId, deviceId, flags, subdeviceId, coreClockRate;
    uint64_t maxMemAllocSize; uint32_t maxHardwareContexts, maxCommandQueuePriority, numThreadsPerEU,
    physicalEUSimdWidth, numEUsPerSubslice, numSubslicesPerSlice, numSlices; uint64_t timerResolution;
    uint32_t timestampValidBits, kernelTimestampValidBits; uint8_t uuid[16]; char name[256];
} ze_device_properties_t;
typedef struct {
    uint32_t stype; void* pNext; uint32_t flags, maxClockRate, maxBusWidth; uint64_t totalSize; char name[256];
} ze_device_memory_properties_t;
typedef struct { uint32_t stype; void* pNext; uint8_t uuid[16]; uint32_t driverVersion; } ze_driver_properties_t;
_Static_assert(offsetof(ze_device_properties_t, type) == 16, "type");
_Static_assert(offsetof(ze_device_properties_t, maxMemAllocSize) == 40, "maxMemAllocSize");
_Static_assert(offsetof(ze_device_properties_t, numSlices) == 72, "numSlices");
_Static_assert(offsetof(ze_device_properties_t, name) == 112, "name");
_Static_assert(sizeof(ze_device_memory_properties_t) == 296, "memory stride");
_Static_assert(offsetof(ze_device_memory_properties_t, totalSize) == 32, "totalSize");
_Static_assert(offsetof(ze_driver_properties_t, driverVersion) == 32, "driverVersion");
static int ze_driver, ze_device[2];
uint32_t zeInit(uint32_t flags) { (void)flags; return 0; }
uint32_t zeDriverGet(uint32_t* count, void** drivers) {
    if (drivers && *count > 0) drivers[0] = &ze_driver;
    *count = 1;
    return 0;
}
uint32_t zeDriverGetProperties(void* d, ze_driver_properties_t* p) { (void)d; p->driverVersion = 7; return 0; }
uint32_t zeDriverGetApiVersion(void* d, uint32_t* v) { (void)d; *v = (1u << 16) | 5u; return 0; }
uint32_t zeDeviceGet(void* d, uint32_t* count, void** devices) {
    (void)d;
    if (devices) {
        uint32_t n = *count < 2 ? *count : 2;
        for (uint32_t i = 0; i < n; ++i) devices[i] = &ze_device[i];
        *count = n;
    } else {
        *count = 2;
    }
    return 0;
}
uint32_t zeDeviceGetProperties(void* device, ze_device_properties_t* p) {
    int npu = device == &ze_device[1];
    p->type = npu ? 5 : 1;
    p->vendorId = 0x8086;
    p->deviceId = npu ? 0xad1d : 0x7d67;
    p->flags = npu ? 0 : 1;
    p->coreClockRate = 2000;
    p->maxMemAllocSize = 4ull << 30;
    p->numEUsPerSubslice = 8; p->numSubslicesPerSlice = 8; p->numSlices = 1;
    strcpy(p->name, npu ? "Fake NPU" : "Fake iGPU");
    return 0;
}
uint32_t zeDeviceGetMemoryProperties(void* device, uint32_t* count, ze_device_memory_properties_t* m) {
    if (m && *count > 0) m[0].totalSize = device == &ze_device[1] ? 0 : (15ull << 30);
    *count = 1;
    return 0;
}

/* ---- CUDA: the same NVIDIA GPU ---- */
int cuInit(unsigned flags) { (void)flags; return 0; }
int cuDriverGetVersion(int* v) { *v = 12080; return 0; }
int cuDeviceGetCount(int* c) { *c = 1; return 0; }
int cuDeviceGet(int* d, int ordinal) { *d = ordinal; return 0; }
int cuDeviceGetName(char* n, int len, int d) { (void)d; strncpy(n, "Fake RTX", (size_t)len); return 0; }
int cuDeviceTotalMem_v2(size_t* b, int d) { (void)d; *b = 8ull << 30; return 0; }
int cuDeviceGetAttribute(int* v, int a, int d) {
    (void)d;
    *v = a == 16 ? 36 : a == 13 ? 2000000 : a == 75 ? 12 : a == 1 ? 1024 : a == 8 ? 49152 : a == 10 ? 32
       : a == 83 || a == 88 || a == 89 ? 1 : 0;
    return 0;
}
int cuDeviceGetPCIBusId(char* s, int len, int d) { (void)d; strncpy(s, "00000000:01:00.0", (size_t)len); return 0; }

/* ---- Vulkan: the same NVIDIA GPU ---- */
typedef void (*vk_fn)(void);
static int vk_instance, vk_device;
int vkCreateInstance(const void* info, const void* a, void** instance) { (void)info; (void)a; *instance = &vk_instance; return 0; }
void vkDestroyInstance(void* i, const void* a) { (void)i; (void)a; }
int vkEnumeratePhysicalDevices(void* i, uint32_t* count, void** devices) {
    (void)i;
    if (devices) { if (*count > 0) devices[0] = &vk_device; *count = 1; } else { *count = 1; }
    return 0;
}
void vkGetPhysicalDeviceProperties(void* d, unsigned char* p) {
    uint32_t v; (void)d;
    v = (1u << 22) | (3u << 12) | 275u; memcpy(p + 0, &v, 4);
    v = (570u << 22) | (86u << 14); memcpy(p + 4, &v, 4);
    v = 0x10de; memcpy(p + 8, &v, 4);
    v = 0x2d58; memcpy(p + 12, &v, 4);
    v = 2; memcpy(p + 16, &v, 4);
    strcpy((char*)p + 20, "Fake RTX Vulkan");
}
void vkGetPhysicalDeviceMemoryProperties(void* d, unsigned char* m) {
    uint32_t one = 1; uint64_t size = 8ull << 30; (void)d;
    memcpy(m + 260, &one, 4); memcpy(m + 264, &size, 8); memcpy(m + 272, &one, 4);
}
void vkGetPhysicalDeviceFeatures(void* d, uint32_t* f) { (void)d; f[39] = 1; f[40] = 1; }
vk_fn vkGetInstanceProcAddr(void* instance, const char* name) {
    (void)instance;
    if (!strcmp(name, "vkCreateInstance")) return (vk_fn)vkCreateInstance;
    if (!strcmp(name, "vkDestroyInstance")) return (vk_fn)vkDestroyInstance;
    if (!strcmp(name, "vkEnumeratePhysicalDevices")) return (vk_fn)vkEnumeratePhysicalDevices;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties")) return (vk_fn)vkGetPhysicalDeviceProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceMemoryProperties")) return (vk_fn)vkGetPhysicalDeviceMemoryProperties;
    if (!strcmp(name, "vkGetPhysicalDeviceFeatures")) return (vk_fn)vkGetPhysicalDeviceFeatures;
    return 0;
}

/* ---- OpenVINO: its CPU plugin and the NPU ---- */
typedef struct { char** devices; size_t size; } ov_available_devices_t;
static int ov_core;
static char ov_cpu[] = "CPU", ov_npu[] = "NPU";
static char* ov_names[2] = {ov_cpu, ov_npu};
int ov_core_create(void** core) { *core = &ov_core; return 0; }
void ov_core_free(void* core) { (void)core; }
int ov_core_get_available_devices(const void* core, ov_available_devices_t* r) {
    (void)core; r->devices = ov_names; r->size = 2; return 0;
}
void ov_available_devices_free(ov_available_devices_t* r) { (void)r; }
int ov_core_get_property(const void* core, const char* device, const char* key, ...) {
    va_list ap; char** out; (void)core;
    va_start(ap, key); out = va_arg(ap, char**); va_end(ap);
    if (strcmp(key, "FULL_DEVICE_NAME") != 0) return 1;
    *out = strdup(strcmp(device, "NPU") ? "Fake CPU" : "Fake NPU OpenVINO");
    return 0;
}
void ov_free(const char* text) { free((void*)text); }
"""

_APIS = ("opencl", "level_zero", "cuda", "vulkan", "openvino")


def _compiler():
    """The C compiler Python was built with (the one the engine's build used)."""
    return shlex.split(sysconfig.get_config_var("CC") or "cc")


@pytest.fixture(scope="module")
def fake_apis(tmp_path_factory):
    """One shared library answering for all five APIs' loaders."""
    folder = tmp_path_factory.mktemp("fake_apis")
    source = folder / "fake_apis.c"
    source.write_text(_FAKE_APIS)
    library = folder / "libfake_apis.so"
    subprocess.run(_compiler() + ["-shared", "-fPIC", "-O0", "-Wall", "-Werror", "-o", str(library), str(source)],
                   check=True, capture_output=True)
    return str(library)


def _write(root, path, text):
    """Write `text` to root/path, making its folders."""
    target = root / path.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def _link(root, path, target):
    """Make root/path a symbolic link to `target`."""
    link = root / path.lstrip("/")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


@pytest.fixture
def laptop_tree(tmp_path):
    """A fabricated laptop: 8 CPUs on 4 cores, two cgroup v2 levels, a
    discrete GPU, an integrated GPU and an NPU on the PCI bus."""
    root = tmp_path / "root"
    _write(root, "/proc/cpuinfo",
           "processor\t: 0\nmodel name\t: Fake Core 9 275HX\n"
           "flags\t\t: fpu sse2 sse4_2 avx avx2 fma bmi2 popcnt avx_vnni\n\n"
           "processor\t: 1\nmodel name\t: Fake Core 9 275HX\nflags\t\t: fpu\n")
    _write(root, "/proc/meminfo",
           "MemTotal:       16777216 kB\nMemAvailable:   10485760 kB\n"
           "SwapTotal:      0 kB\nSwapFree:       0 kB\n")
    _write(root, "/proc/self/status", "Name:\tpython\nVmRSS:\t  102400 kB\n")
    _write(root, "/proc/self/cgroup", "0::/a/b\n")
    _write(root, "/proc/sys/kernel/osrelease", "6.99.0-fake\n")
    # level b: 4 GiB limit, 1 GiB charged of which 0.5 GiB is inactive file
    # pages (headroom 3.5 GiB); level a: 2 GiB limit, 1.5 GiB charged
    # (headroom 0.5 GiB, the tighter); cpu quota 2.5 CPUs at b.
    _write(root, "/sys/fs/cgroup/a/b/memory.max", f"{4 * GIB}\n")
    _write(root, "/sys/fs/cgroup/a/b/memory.current", f"{GIB}\n")
    _write(root, "/sys/fs/cgroup/a/b/memory.stat", f"anon 1\ninactive_file {GIB // 2}\n")
    _write(root, "/sys/fs/cgroup/a/b/cpu.max", "250000 100000\n")
    _write(root, "/sys/fs/cgroup/a/memory.max", f"{2 * GIB}\n")
    _write(root, "/sys/fs/cgroup/a/memory.current", f"{3 * GIB // 2}\n")
    _write(root, "/sys/fs/cgroup/a/cpu.max", "max 100000\n")
    _write(root, "/sys/devices/system/cpu/online", "0-7\n")
    for cpu in range(8):
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
        _write(root, base + "physical_package_id", "0\n")
        _write(root, base + "core_id", f"{cpu // 2}\n")
    _write(root, "/sys/devices/system/cpu/cpu0/topology/core_cpus_list", "0-1\n")
    for index, (level, kind, size) in enumerate(
            [(1, "Data", "48K"), (1, "Instruction", "64K"), (2, "Unified", "3072K"), (3, "Unified", "36M")]):
        base = f"/sys/devices/system/cpu/cpu0/cache/index{index}/"
        _write(root, base + "level", f"{level}\n")
        _write(root, base + "type", f"{kind}\n")
        _write(root, base + "size", f"{size}\n")
    _write(root, "/sys/devices/system/node/has_cpu", "0-1\n")
    _write(root, "/sys/kernel/mm/transparent_hugepage/enabled", "always [madvise] never\n")
    for address, vendor, device, klass, driver in [
            ("0000:00:02.0", "0x8086", "0x7d67", "0x030000", "i915"),
            ("0000:01:00.0", "0x10de", "0x2d58", "0x030200", "nvidia"),
            ("0000:00:0b.0", "0x8086", "0xad1d", "0x120000", "intel_vpu"),
            ("0000:00:1f.0", "0x8086", "0x7a0c", "0x060100", "lpc")]:
        base = f"/sys/bus/pci/devices/{address}/"
        _write(root, base + "vendor", vendor + "\n")
        _write(root, base + "device", device + "\n")
        _write(root, base + "class", klass + "\n")
        _link(root, base + "driver", f"../../../bus/pci/drivers/{driver}")
    _write(root, "/sys/module/nvidia/version", "570.86\n")
    _link(root, "/sys/class/accel/accel0/device", "../../../devices/pci0000:00/0000:00:0b.0")
    return str(root)


def _overrides(library):
    """Point every API's loader at `library`."""
    return [f"{api}={library}" for api in _APIS]


def _probe(**options):
    """A profile straight from the binding, as a dict."""
    options.setdefault("cache_mode", "skip")
    text, line = _kernel.machine_probe(**options)
    data = json.loads(text)
    data["_line"] = line
    return data


# ------------------------------------------------------------------ this machine


def test_this_machine_profile_is_whole(tmp_path):
    """The real probe answers every part, whatever APIs this machine has."""
    data = _probe(cache_mode="measure", cache_dir=str(tmp_path), calibration_bytes=4 << 20)
    cpu, memory = data["cpu"], data["memory"]
    assert 1 <= cpu["usable_threads"] <= cpu["online_cpus"]
    # The cores are the physical cores of the CPUs this process may run on; a cgroup cpu quota lowers only the
    # threads (test_fabricated_cgroups_topology_and_memory), so under a quota the cores can exceed the threads.
    assert 1 <= cpu["usable_cores"] <= cpu["affinity_cpus"]
    assert cpu["usable_threads"] <= len(os.sched_getaffinity(0))
    assert 0 < memory["usable_bytes"] <= memory["total_bytes"]
    assert [a["api"] for a in data["apis"]] == list(_APIS)
    assert all(a["state"] in ("ok", "absent", "failed", "skipped") for a in data["apis"])
    assert data["cpu_calibration"]["measured"], data["cache_note"]
    assert data["cpu_calibration"]["sort_mkeys_one"] > 0
    assert data["source"] == "measured"
    assert data["_line"].startswith("[MACHINE] cpu=")
    # every API view sits in exactly one physical device
    views = [v for d in data["devices"] for v in d["views"]]
    assert sorted(views) == sorted(a["id"] for a in data["accelerators"])


def test_cache_is_used_and_keyed(tmp_path):
    """A second call reads the cache; a corrupt cache is measured again."""
    first = _probe(cache_mode="cached", cache_dir=str(tmp_path), calibration_bytes=4 << 20)
    assert first["source"] == "measured"
    assert first["cpu_calibration"]["measured"], first["cache_note"]
    path = first["cache_path"]
    assert os.path.basename(path) == first["fingerprint"] + ".json"
    second = _probe(cache_mode="cached", cache_dir=str(tmp_path), calibration_bytes=4 << 20)
    assert second["fingerprint"] == first["fingerprint"]
    assert second["source"] == "cached", second["cache_note"]
    assert second["accelerators"] == first["accelerators"]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    third = _probe(cache_mode="cached", cache_dir=str(tmp_path), calibration_bytes=4 << 20)
    assert third["source"] == "measured"
    assert third["cache_note"].startswith("cache unreadable")
    # "skip" neither reads nor writes
    fourth = _probe(cache_mode="skip", cache_dir=str(tmp_path))
    assert fourth["source"] == "probed" and fourth["cache_path"] == ""


def test_accelerators_off_opens_no_loader(fake_apis):
    """With accelerators off no API is asked, even one pointed at a library."""
    data = _probe(accelerators=False, library_overrides=_overrides(fake_apis))
    assert all(a["state"] == "skipped" and a["reason"] == "accelerators off" for a in data["apis"])
    assert data["accelerators"] == []
    assert not data["accelerators_probed"]


def test_missing_and_broken_loaders_are_recorded(tmp_path):
    """A missing loader is absent, one without the entry points failed, an
    empty override and a disabled API skipped -- and nothing raises."""
    data = _probe(library_overrides=[f"opencl={tmp_path}/no_such_libOpenCL.so",
                                     f"cuda={_kernel.__file__}",
                                     "vulkan="],
                  disabled_apis=["level_zero"])
    states = {a["api"]: a for a in data["apis"]}
    assert states["opencl"]["state"] == "absent"
    assert "no_such_libOpenCL.so" in states["opencl"]["reason"]
    assert states["cuda"]["state"] == "failed"
    assert "cuInit" in states["cuda"]["reason"]
    assert states["vulkan"]["state"] == "skipped"
    assert states["level_zero"]["state"] == "skipped"
    assert not [a for a in data["accelerators"] if a["api"] in ("opencl", "cuda", "vulkan", "level_zero")]


# ------------------------------------------------------------------ a fabricated machine


def test_fabricated_cgroups_topology_and_memory(laptop_tree):
    """cgroup v2: the tightest memory level wins, the cpu quota caps threads."""
    data = _probe(accelerators=False, fs_root=laptop_tree, affinity_override=8)
    cpu, memory = data["cpu"], data["memory"]
    assert cpu["model"] == "Fake Core 9 275HX"
    assert cpu["online_cpus"] == 8 and cpu["affinity_cpus"] == 8
    assert cpu["cgroup_cpu_limit"] == pytest.approx(2.5)
    assert cpu["usable_threads"] == 3
    assert cpu["usable_cores"] == 4 and cpu["threads_per_core"] == 2
    assert cpu["simd"] == "avx2"
    assert {"avx2", "fma", "bmi2", "avx_vnni"} <= set(cpu["features"])
    assert (cpu["l1d_bytes"], cpu["l2_bytes"], cpu["l3_bytes"]) == (48 << 10, 3 << 20, 36 << 20)
    assert cpu["numa_nodes"] == 2
    assert memory["cgroup_limit_bytes"] == 2 * GIB
    assert memory["cgroup_used_bytes"] == 3 * GIB // 2
    rss = 102400 * 1024
    assert memory["usable_bytes"] == 2 * GIB - 3 * GIB // 2 + rss
    assert memory["transparent_huge_pages"] == "madvise"
    assert data["_line"].startswith("[MACHINE] cpu=Fake Core 9 275HX threads=3/8 cores=4 simd=avx2")


def test_fabricated_cgroup_v1(tmp_path):
    """cgroup v1: memory.limit_in_bytes and the cfs quota, "unlimited" ignored."""
    root = tmp_path / "v1"
    _write(root, "/proc/meminfo", "MemTotal:       8388608 kB\nMemAvailable:   6291456 kB\n")
    _write(root, "/proc/self/cgroup", "5:memory:/job\n4:cpu,cpuacct:/job\n")
    _write(root, "/sys/fs/cgroup/memory/job/memory.limit_in_bytes", f"{GIB}\n")
    _write(root, "/sys/fs/cgroup/memory/job/memory.usage_in_bytes", f"{GIB // 4}\n")
    _write(root, "/sys/fs/cgroup/memory/job/memory.stat", "total_inactive_file 0\n")
    _write(root, "/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_quota_us", "200000\n")
    _write(root, "/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_period_us", "100000\n")
    data = _probe(accelerators=False, fs_root=str(root), affinity_override=16)
    assert data["memory"]["cgroup_limit_bytes"] == GIB
    assert data["memory"]["usable_bytes"] == GIB - GIB // 4
    assert data["cpu"]["usable_threads"] == 2
    _write(root, "/sys/fs/cgroup/memory/job/memory.limit_in_bytes", "9223372036854771712\n")
    data = _probe(accelerators=False, fs_root=str(root), affinity_override=16)
    assert data["memory"]["cgroup_limit_bytes"] == -1
    assert data["memory"]["usable_bytes"] == 6 * GIB


def test_fake_apis_group_into_physical_devices(laptop_tree, fake_apis):
    """Only explicit physical identities merge; unresolved views stay
    separate from each other and from the bare PCI devices."""
    # 1c87e671 removed identity guesses from names and device types.
    data = _probe(fs_root=laptop_tree, affinity_override=8, library_overrides=_overrides(fake_apis))
    assert {a["api"]: a["state"] for a in data["apis"]} == dict.fromkeys(_APIS, "ok")
    records = data["accelerators"]
    assert len(records) == 7
    by_api = {api: [a for a in records if a["api"] == api] for api in _APIS}
    opencl, = by_api["opencl"]
    cuda, = by_api["cuda"]
    igpu, npu = by_api["level_zero"]
    vulkan, = by_api["vulkan"]
    assert opencl["pci_address"] == cuda["pci_address"] == "0000:01:00.0"
    # the launch facts the lane shapes its work-groups by
    assert (opencl["max_work_group"], opencl["local_memory_bytes"], opencl["warp_size"]) == (1024, 48 << 10, 32)
    assert opencl["compute_capability"] == "9.0"
    assert [opencl[k] for k in ("preferred_int_width", "native_int_width",
                                "preferred_long_width", "native_long_width")] == [1, 1, 1, 1]
    # a view that reports none of them (Level Zero here) has zeros, not guesses
    assert (igpu["max_work_group"], igpu["compute_capability"], igpu["warp_size"]) == (0, "", 0)
    assert opencl["id"].startswith("opencl:Fake%20Platform:")
    assert opencl["id"].endswith(":0000%3a01%3a00%2e0")
    assert cuda["id"] == "cuda:pci:0000:01:00.0" and cuda["api_version"] == "cc 12.0"
    # the CUDA view's launch facts, and its unified memory: pageable host memory read by the
    # kernels (HMM), which picks the CUDA route with UVM over the one without
    assert (cuda["max_work_group"], cuda["local_memory_bytes"], cuda["warp_size"]) == (1024, 48 << 10, 32)
    assert cuda["compute_capability"] == "12.0"
    assert [cuda[k] for k in ("pageable_memory_access", "managed_memory", "concurrent_managed_access")] == [1, 1, 1]
    # views that report no unified memory (OpenCL, Level Zero here) have zeros
    assert (opencl["pageable_memory_access"], igpu["managed_memory"]) == (0, 0)
    assert igpu["id"] == npu["id"] == "level_zero:unresolved"
    assert igpu["kind"] == "igpu" and igpu["memory_bytes"] == 15 * GIB
    assert igpu["compute_units"] == 64
    assert npu["kind"] == "npu" and npu["name"] == "Fake NPU"
    assert vulkan["id"] == "vulkan:unresolved" and vulkan["kind"] == "dgpu" and vulkan["int64_ok"]
    assert vulkan["driver_version"] == "570.86"
    assert [a["id"] for a in by_api["openvino"]] == ["openvino:CPU", "openvino:NPU"]
    devices = {d["key"]: d for d in data["devices"]}
    unresolved = [a for a in records if a["physical"].startswith("unresolved:")]
    assert len(unresolved) == len({a["physical"] for a in unresolved}) == 4
    assert set(devices) == {"host", "pci:0000:01:00.0", "pci:0000:00:02.0", "pci:0000:00:0b.0"} | {
        a["physical"] for a in unresolved}
    assert len(data["devices"]) == len(devices) == 8
    assert sorted(devices["pci:0000:01:00.0"]["views"]) == sorted([cuda["id"], opencl["id"]])
    assert devices["pci:0000:01:00.0"]["kind"] == "dgpu"
    assert devices["pci:0000:01:00.0"]["memory_bytes"] == 8 * GIB
    assert devices["pci:0000:00:02.0"]["views"] == []
    assert devices["pci:0000:00:0b.0"]["views"] == []
    for view in unresolved:
        assert devices[view["physical"]]["views"] == [view["id"]]
    assert sorted(v for d in data["devices"] for v in d["views"]) == sorted(a["id"] for a in records)
    assert devices["pci:0000:00:0b.0"]["kind"] == "npu"
    assert devices["host"]["views"] == ["openvino:CPU"]
    sysfs = {d["pci_address"]: d for d in data["sysfs_devices"]}
    assert set(sysfs) == {"0000:00:02.0", "0000:01:00.0", "0000:00:0b.0"}  # not the LPC bridge
    assert sysfs["0000:00:0b.0"]["accel_node"] == "accel0"
    assert sysfs["0000:01:00.0"]["driver_version"] == "570.86"
    # the profile reads back to itself through the cache format
    text, _ = _kernel.machine_probe(fs_root=laptop_tree, affinity_override=8, cache_mode="skip",
                                    library_overrides=_overrides(fake_apis))
    again, _ = _kernel.machine_refresh(text, fs_root=laptop_tree, affinity_override=8)
    assert json.loads(again)["devices"] == json.loads(text)["devices"]
    assert json.loads(again)["accelerators"] == json.loads(text)["accelerators"]


def test_an_npu_of_another_pci_class(tmp_path):
    """An NPU whose PCI class is neither display nor accelerator (AMD's XDNA
    is a signal-processing controller) is still found through its
    /dev/accel node, with its PCI ids and driver."""
    root = tmp_path / "amd"
    _write(root, "/proc/meminfo", "MemTotal:       8388608 kB\nMemAvailable:   6291456 kB\n")
    base = "/sys/bus/pci/devices/0000:c5:00.1/"
    _write(root, base + "vendor", "0x1022\n")
    _write(root, base + "device", "0x17f0\n")
    _write(root, base + "class", "0x118000\n")
    _link(root, base + "driver", "../../../bus/pci/drivers/amdxdna")
    _link(root, "/sys/class/accel/accel0/device", "../../../bus/pci/devices/0000:c5:00.1")
    data = _probe(accelerators=False, fs_root=str(root), affinity_override=4)
    sysfs = data["sysfs_devices"]
    assert len(sysfs) == 1
    assert (sysfs[0]["pci_address"], sysfs[0]["vendor_id"], sysfs[0]["accel_node"]) == ("0000:c5:00.1", 0x1022, "accel0")
    assert [(d["key"], d["kind"]) for d in data["devices"]] == [("pci:0000:c5:00.1", "npu")]


def test_fingerprint_follows_hardware(laptop_tree, tmp_path):
    """A changed device, driver or kernel changes the fingerprint."""
    first = _probe(accelerators=False, fs_root=laptop_tree, affinity_override=8)["fingerprint"]
    assert _probe(accelerators=False, fs_root=laptop_tree, affinity_override=8)["fingerprint"] == first
    root = tmp_path / "root"
    (root / "sys/module/nvidia/version").write_text("575.10\n")
    assert _probe(accelerators=False, fs_root=laptop_tree, affinity_override=8)["fingerprint"] != first


# ------------------------------------------------------------------ the budget


def _budget(profile_text, **switches):
    text, lines = _kernel.machine_resources(profile_text, **switches)
    data = json.loads(text)
    data["_lines"] = lines
    return data


@pytest.fixture
def laptop_profile(laptop_tree, fake_apis):
    """The fabricated laptop's profile, as JSON text."""
    text, _ = _kernel.machine_probe(fs_root=laptop_tree, affinity_override=8, cache_mode="skip",
                                    library_overrides=_overrides(fake_apis))
    return text


def test_budget_auto(laptop_profile):
    """Auto takes the machine: the quota's threads, the cgroup's memory, and
    the GPU on through its exact OpenCL route; the iGPU (no OpenCL view) and
    the NPU (no exact route) are listed, not used. Unresolved API views
    remain diagnostics and add no usable capacity."""
    # 1c87e671 keeps unresolved views listed but excludes them from routing.
    budget = _budget(laptop_profile)
    usable = 2 * GIB - 3 * GIB // 2 + 102400 * 1024
    assert budget["mode"] == "auto"
    assert budget["threads"] == 3
    assert budget["host_bytes"] == usable
    assert budget["reserve_bytes"] == min(max(usable // 16, 512 << 20), usable // 2)
    assert budget["plan_bytes"] == budget["host_bytes"] - budget["reserve_bytes"]
    assert budget["gpu_on"] and budget["gpu_reason"].startswith("auto: 1 usable device")
    devices = budget["devices"]
    assert [d["kind"] for d in devices] == ["dgpu", "dgpu", "igpu", "igpu", "npu", "npu", "npu"]
    assert len({d["key"] for d in devices}) == len(devices)
    by_key = {d["key"]: d for d in devices}
    gpu, igpu, npu = [by_key["pci:" + address] for address in
                      ("0000:01:00.0", "0000:00:02.0", "0000:00:0b.0")]
    assert gpu["usable"] and gpu["route"] == "opencl:Fake%20Platform:Fake%20RTX%20OpenCL:0000%3a01%3a00%2e0" and gpu["budget_bytes"] == 6 * GIB
    assert not gpu["shares_host_memory"]
    assert not igpu["usable"] and igpu["reason"] == "no runtime reaches it"
    assert not npu["usable"] and "NPU" in npu["reason"]
    unresolved = [d for d in devices if d["key"].startswith("unresolved:")]
    assert len(unresolved) == 4
    assert all(not d["usable"] and d["budget_bytes"] == 0 and "unresolved" in d["reason"] for d in unresolved)
    assert sum(d["budget_bytes"] for d in devices) == gpu["budget_bytes"]
    assert "[RES] used mode=auto threads=3" in budget["_lines"]
    assert "via opencl:Fake%20Platform:Fake%20RTX%20OpenCL:0000%3a01%3a00%2e0" in budget["_lines"]


def test_budget_takes_a_card_cuda_alone_reaches(laptop_tree, fake_apis):
    """Without its OpenCL view the discrete GPU is still usable, through its
    CUDA view (the CUDA routes run the lane's kernels; the lane measures which
    route each operation takes)."""
    text, _ = _kernel.machine_probe(fs_root=laptop_tree, affinity_override=8, cache_mode="skip",
                                    library_overrides=_overrides(fake_apis), disabled_apis=["opencl"])
    budget = _budget(text)
    gpu = {d["key"]: d for d in budget["devices"]}["pci:0000:01:00.0"]
    assert gpu["usable"] and gpu["route"] == "cuda:pci:0000:01:00.0", gpu
    assert gpu["budget_bytes"] == 6 * GIB and budget["gpu_on"]
    assert "via cuda:pci:0000:01:00.0" in budget["_lines"]


def test_budget_impose_never_passes_the_machine(laptop_profile):
    """A cap above the machine is lowered to it, with a warning naming the cgroup."""
    budget = _budget(laptop_profile, max_threads=64, max_memory_gb=32)
    assert budget["mode"] == "impose"
    assert budget["threads"] == 3
    assert budget["host_bytes"] == 2 * GIB - 3 * GIB // 2 + 102400 * 1024
    assert any("--max_threads=64" in w for w in budget["warnings"])
    assert any("--max_memory_gb" in w and "cgroup" in w for w in budget["warnings"])
    small = _budget(laptop_profile, max_threads=2, max_memory_gb=0.25, max_gpu_memory_gb=1)
    assert small["threads"] == 2 and small["host_bytes"] == GIB // 4 and small["warnings"] == []
    assert small["reserve_bytes"] == GIB // 8  # never more than half the ceiling
    assert small["devices"][0]["budget_bytes"] == GIB


def test_budget_gpu_switch(laptop_profile, laptop_tree):
    """off: nothing used; on without a usable device: a warning and a CPU
    plan; a device selection that names no usable device turns the GPU off."""
    off = _budget(laptop_profile, gpu="off")
    assert not off["gpu_on"] and off["gpu_reason"] == "--gpu off" and off["mode"] == "impose"
    assert all(not d["usable"] for d in off["devices"])
    bare, _ = _kernel.machine_probe(fs_root=laptop_tree, affinity_override=8, cache_mode="skip",
                                    disabled_apis=list(_APIS))
    on = _budget(bare, gpu="on")
    assert not on["gpu_on"] and any("--gpu on" in w for w in on["warnings"])
    # the PCI devices are still listed, from /sys, with no runtime
    assert {d["kind"] for d in on["devices"]} == {"dgpu", "igpu", "npu"}
    chosen = _budget(laptop_profile, gpu_devices=["igpu"])
    assert not chosen["gpu_on"]
    assert chosen["devices"][0]["reason"] == "not in --gpu_devices"
    by_index = _budget(laptop_profile, gpu_devices=["0"])
    assert by_index["gpu_on"]
    missing = _budget(laptop_profile, gpu_devices=["nothing-like-it"])
    assert any("names no device" in w for w in missing["warnings"])


# ------------------------------------------------------------------ Python surface


@pytest.fixture
def keep():
    """Restore the settings this module touches."""
    saved = {name: getattr(settings, name) for name in
             ("gpu", "gpu_devices", "max_gpu_memory_gb", "machine_probe", "max_threads", "max_memory_gb")}
    yield
    for name, value in saved.items():
        setattr(settings, name, value)


def test_settings_validate_at_the_setter(keep):
    """Each new setting refuses a bad value on assignment and keeps its old one."""
    settings.gpu = "OFF"
    assert settings.gpu == "off"
    with pytest.raises(ValueError):
        settings.gpu = "cuda"
    assert settings.gpu == "off"
    settings.gpu_devices = "0, 5070 ,"
    assert settings.gpu_devices == ("0", "5070")
    settings.gpu_devices = ""
    assert settings.gpu_devices is None
    with pytest.raises(ValueError):
        settings.max_gpu_memory_gb = 0
    settings.max_gpu_memory_gb = 2
    assert settings.max_gpu_memory_gb == 2.0
    with pytest.raises(ValueError):
        settings.machine_probe = "always"
    settings.machine_probe = "skip"
    assert settings.machine_probe == "skip"


def test_python_surface(keep, tmp_path):
    """probe() / resources() / log_lines() read the settings, and the deck
    helper adds only the switches a runner lacks."""
    settings.machine_probe = "skip"
    settings.gpu = "off"
    settings.max_threads = 1
    profile = machine.probe(refresh=True)
    assert all(a["state"] == "skipped" for a in profile.apis)
    budget = machine.resources(profile)
    assert budget.threads == 1 and not budget.gpu_on
    lines = machine.log_lines(profile, budget).splitlines()
    assert lines[0].startswith("[MACHINE]")
    assert lines[1].startswith("[RES] discovered") and lines[2].startswith("[RES] used mode=impose threads=1")
    assert machine.probe().data["fingerprint"] == profile.data["fingerprint"]  # held, live part re-read

    parser = argparse.ArgumentParser()
    parser.add_argument("--max_threads", type=int, default=7)
    machine.add_resource_arguments(parser)
    args = parser.parse_args(["--gpu", "on", "--gpu_devices", "0,1", "--max_memory_gb", "3",
                              "--machine_probe", "measure"])
    assert args.max_threads == 7  # the runner's own switch, untouched
    machine.apply_resource_arguments(args)
    assert settings.gpu == "on" and settings.gpu_devices == ("0", "1")
    assert settings.max_memory_gb == 3.0 and settings.machine_probe == "measure"
    assert settings.max_threads == 7
    with pytest.raises(SystemExit):
        parser.parse_args(["--gpu", "maybe"])

    layout = tmp_path / "layout.gds"
    layout.write_bytes(os.urandom(1 << 20))
    rate = machine.file_read_rate(layout, 1 << 20)
    assert rate["file_bytes"] == 1 << 20
    assert 0.0 <= rate["resident_fraction"] <= 1.0
    with pytest.raises(OSError):
        machine.file_read_rate(tmp_path / "missing.gds")
