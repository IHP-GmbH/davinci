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
"""What this machine has, and what an install of davinci should add to it.

Used by ``install.sh``; also runs on its own (``python3 hwdetect.py
report``) to print the hardware report without installing anything. It
only READS the machine: ``/proc``, ``/sys``, ``/etc``, the dynamic
linker's cache and a few ``--version`` style commands. The standard
library only, Python 3.6 or newer, so the system Python of an older
distribution can run it before any environment exists.

Three steps, each a plain function so the tests can drive them on a fake
machine (``System(root=...)``):

* ``detect(system)`` -- the facts: OS, glibc, CPU, memory, Pythons,
  compilers, package manager, PCI GPUs and NPUs with their kernel
  drivers, and the run-time libraries the engine can open.
* ``decide(facts, options)`` -- the plan: the environment, the engine
  (wheel or source) and, per optional run-time, whether
  it is installed into the environment (``local``), by the package
  manager (``system``) or not at all (``skip``).
* ``render(plan)`` / ``shell_lines(plan)`` -- the report for a person and
  the variables ``install.sh`` reads.

A driver is never installed and never pretended: a GPU or NPU without its
kernel driver is reported, and its user-space run-times are not offered.
"""

import argparse
import glob
import json
import os
import platform
import re
import shlex
import subprocess
import sys

#: The run-time libraries the engine opens with ``dlopen`` when present (the
#: machine probe and the OpenCL lane); none of them is linked.
ENGINE_LIBRARIES = {
    "opencl": ("libOpenCL.so.1",),
    "clblast": ("libclblast.so.1",),
    "level_zero": ("libze_loader.so.1",),
    "intel_gpu_l0": ("libze_intel_gpu.so.1",),
    "intel_npu_umd": ("libze_intel_npu.so.1", "libze_intel_npu.so",
                      "libze_intel_vpu.so.1", "libze_intel_vpu.so"),
    "openvino": ("libopenvino_c.so", "libopenvino_c.so.2610"),
    "cuda": ("libcuda.so.1",),
    "vulkan": ("libvulkan.so.1",),
    "xrt": ("libxrt_coreutil.so.2", "libxrt_coreutil.so"),
    "hip": ("libamdhip64.so.6", "libamdhip64.so"),
}

PCI_VENDORS = {"10de": "NVIDIA", "1002": "AMD", "1022": "AMD",
               "8086": "Intel", "17cb": "Qualcomm"}

#: NPUs by PCI id; their class is not uniform across vendors.
NPU_IDS = {
    ("8086", "7d1d"): "Intel NPU (Meteor Lake)",
    ("8086", "ad1d"): "Intel NPU (Arrow Lake)",
    ("8086", "643e"): "Intel NPU (Lunar Lake)",
    ("8086", "b03e"): "Intel NPU (Panther Lake)",
    ("1022", "1502"): "AMD XDNA NPU (Phoenix / Hawk Point)",
    ("1022", "17f0"): "AMD XDNA 2 NPU (Strix / Krackan)",
}
NPU_DRIVERS = ("intel_vpu", "amdxdna", "qaic")
GPU_DRIVERS = ("nvidia", "nouveau", "amdgpu", "radeon", "i915", "xe")

#: Supported CPython minor versions of the engine's wheels.
PYTHONS = ("3.14", "3.13", "3.12", "3.11", "3.10")
GLIBC_FLOOR = (2, 28)

#: Package names per run-time: conda-forge for ``local``, the distribution's
#: package manager for ``system``. An empty list means "not offered there".
RUNTIMES = {
    "opencl": {
        "title": "OpenCL ICD loader (libOpenCL.so.1)",
        "purpose": "opens any vendor's OpenCL driver: the engine's GPU lane",
        "conda": ["ocl-icd"], "pip": [],
        "apt": ["ocl-icd-libopencl1"], "dnf": ["ocl-icd"],
        "zypper": ["libOpenCL1"], "pacman": ["ocl-icd"]},
    "intel_gpu": {
        "title": "Intel GPU compute run-time (OpenCL + Level Zero driver)",
        "purpose": "OpenCL and Level Zero on an Intel GPU (needs i915 / xe)",
        "conda": ["intel-compute-runtime"], "pip": [],
        "apt": ["intel-opencl-icd", "libze-intel-gpu1"],
        "dnf": ["intel-compute-runtime"], "zypper": ["intel-opencl"],
        "pacman": ["intel-compute-runtime"]},
    "level_zero": {
        "title": "oneAPI Level Zero loader (libze_loader.so.1)",
        "purpose": "Intel GPU device enumeration",
        "conda": ["level-zero"], "pip": [],
        "apt": ["libze1"], "dnf": ["oneapi-level-zero"],
        "zypper": ["level-zero"], "pacman": ["level-zero-loader"]},
    "vulkan": {
        "title": "Vulkan loader (libvulkan.so.1)",
        "purpose": "Vulkan compute device enumeration",
        "conda": ["libvulkan-loader"], "pip": [],
        "apt": ["libvulkan1"], "dnf": ["vulkan-loader"],
        "zypper": ["libvulkan1"], "pacman": ["vulkan-icd-loader"]},
}

#: What each choice means, printed with the questions and in the report.
CHOICE_MEANING = {
    "local": "installed INSIDE the davinci environment (no root needed)",
    "system": "installed system-wide by the package manager (needs root)",
    "skip": "not installed; the engine runs without it (CPU path)",
    "present": "already on this machine; nothing to install",
}


class System:
    """Read access to a machine: the real one, or a fake tree for tests.

    Parameters
    ----------
    root : str
        The file-system root; ``"/"`` for this machine. A fake root holds
        command outputs as files under ``_commands/<name>`` and may hold
        ``_facts.json`` (``glibc``, ``machine``, ``euid``).
    """

    def __init__(self, root="/"):
        self.root = root
        self.fake = root != "/"
        self._facts = {}
        if self.fake:
            text = self.read("/_facts.json")
            self._facts = json.loads(text) if text else {}

    def path(self, name):
        """The real path of a machine path.

        Parameters
        ----------
        name : str
            An absolute path on the machine.

        Returns
        -------
        str
            The path under this system's root.
        """
        return os.path.join(self.root, name.lstrip("/"))

    def read(self, name):
        """The text of a file, or None when it cannot be read.

        Parameters
        ----------
        name : str
            An absolute path on the machine.

        Returns
        -------
        str or None
            The content, stripped of trailing white space.
        """
        try:
            with open(self.path(name), errors="replace") as handle:
                return handle.read().rstrip()
        except OSError:
            return None

    def glob(self, pattern):
        """Machine paths matching a pattern, sorted.

        Parameters
        ----------
        pattern : str
            An absolute glob pattern on the machine.

        Returns
        -------
        list of str
            Matching machine paths (without this system's root).
        """
        cut = len(self.root.rstrip("/"))
        found = glob.glob(self.path(pattern))
        return sorted("/" + p[cut:].lstrip("/") for p in found)

    def link_name(self, name):
        """The last component of a symbolic link's target, or None.

        Parameters
        ----------
        name : str
            An absolute machine path that may be a link (a PCI ``driver``).

        Returns
        -------
        str or None
            The basename of the target.
        """
        try:
            return os.path.basename(os.readlink(self.path(name)))
        except OSError:
            return None

    def run(self, argv):
        """A command's standard output, or None when it fails or is absent.

        Parameters
        ----------
        argv : list of str
            The command; on a fake root, ``_commands/<argv[0]>`` is read.

        Returns
        -------
        str or None
            The output, stripped.
        """
        if self.fake:
            return self.read("/_commands/" + os.path.basename(argv[0]))
        try:
            # From "/": nothing in the caller's folder can shadow a module
            # or a relative path of a probed program (root mode runs these).
            done = subprocess.run(argv, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=20,
                                  universal_newlines=True, cwd="/")
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    def which(self, name):
        """Where a program is on PATH, or None.

        Parameters
        ----------
        name : str
            The program name.

        Returns
        -------
        str or None
            Its path (a fake root answers from ``_commands/``).
        """
        if self.fake:
            hit = os.path.exists(self.path("/_commands/" + name))
            return "/usr/bin/" + name if hit else None
        for folder in os.environ.get("PATH", "").split(os.pathsep):
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def fact(self, key, live):
        """A fact a fake root may pin (``glibc``, ``machine``, ``euid``).

        Parameters
        ----------
        key : str
            The fact's name.
        live : callable
            Returns the value on a real machine.

        Returns
        -------
        object
            The pinned or the live value.
        """
        if key in self._facts:
            return self._facts[key]
        return None if self.fake else live()


def _glibc_live():
    """This process's glibc version, ``"2.39"``, or None (musl / other).

    Returns
    -------
    str or None
        The version.
    """
    try:
        text = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, ValueError, OSError):
        return None
    match = re.search(r"(\d+\.\d+)", text or "")
    return match.group(1) if match else None


def version_tuple(text):
    """``"2.39"`` -> ``(2, 39)``; None or junk -> ``()``.

    Parameters
    ----------
    text : str or None
        A dotted version.

    Returns
    -------
    tuple of int
        The leading numeric parts.
    """
    match = re.match(r"(\d+(?:\.\d+)*)", (text or "").strip())
    return tuple(int(p) for p in match.group(1).split(".")) if match else ()


def detect_os(system):
    """The distribution, kernel, glibc, architecture and container.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``id``, ``like``, ``version``, ``pretty``, ``machine``, ``glibc``,
        ``kernel``, ``container``.
    """
    fields = {}
    for line in (system.read("/etc/os-release") or "").splitlines():
        key, _, value = line.partition("=")
        fields[key.strip()] = value.strip().strip('"')
    container = None
    if system.read("/run/.containerenv") is not None:
        container = "podman"
    elif os.path.exists(system.path("/.dockerenv")):
        container = "docker"
    elif os.environ.get("APPTAINER_CONTAINER") and not system.fake:
        container = "apptainer"
    return {"id": fields.get("ID", "unknown"),
            "like": fields.get("ID_LIKE", ""),
            "version": fields.get("VERSION_ID", ""),
            "pretty": fields.get("PRETTY_NAME", "unknown Linux"),
            "machine": system.fact("machine", platform.machine),
            "glibc": system.fact("glibc", _glibc_live),
            "kernel": (system.read("/proc/sys/kernel/osrelease") or "?"),
            "container": container}


def detect_cpu(system):
    """The CPU model, thread count and x86-64 feature level.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``model``, ``threads``, ``flags`` (the relevant ones) and
        ``level`` (``x86-64-v1`` .. ``v4``).
    """
    text = system.read("/proc/cpuinfo") or ""
    models = re.findall(r"^model name\s*:\s*(.+)$", text, re.M)
    threads = len(re.findall(r"^processor\s*:", text, re.M))
    flag_line = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
    flags = set(flag_line.group(1).split()) if flag_line else set()
    levels = (("x86-64-v4", {"avx512f", "avx512bw", "avx512vl"}),
              ("x86-64-v3", {"avx2", "fma", "bmi2"}),
              ("x86-64-v2", {"sse4_2", "popcnt"}))
    level = next((name for name, need in levels if need <= flags),
                 "x86-64-v1" if flags else "unknown")
    wanted = ("sse4_2", "avx", "avx2", "fma", "avx512f", "amx_tile")
    threads = threads or (os.cpu_count() or 1)
    # The CPUs this process may use (a taskset, a container's cpuset); the live
    # machine only -- a fake root describes another machine.
    usable = threads
    if not system.fake and hasattr(os, "sched_getaffinity"):
        usable = min(threads, len(os.sched_getaffinity(0))) or threads
    return {"model": models[0] if models else "unknown", "threads": threads,
            "usable_threads": usable,
            "flags": [f for f in wanted if f in flags], "level": level}


def detect_memory(system):
    """Total and available memory in GiB.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``total_gib``, ``available_gib`` (0.0 when unknown) -- the machine's,
        from /proc/meminfo -- and ``limit_gib``: the memory this process's
        control group may still use (its limit minus its use, the tightest
        over the group and its parents), None when no limit is set.
    """
    values = {}
    for line in (system.read("/proc/meminfo") or "").splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) / (1 << 20)
    limit = cgroup_headroom(system)
    return {"total_gib": round(values.get("MemTotal", 0.0), 1),
            "available_gib": round(values.get("MemAvailable", 0.0), 1),
            "limit_gib": None if limit is None else round(limit / (1 << 30), 1)}


def cgroup_headroom(system):
    """Bytes this process's control group may still allocate, or None.

    A container (docker --memory, Kubernetes), a CI runner or a systemd scope
    limits memory while /proc/meminfo still shows the whole machine. Reads
    cgroup v2 (``memory.max`` / ``memory.current``) along the process's group
    and its parents, else cgroup v1 (``memory.limit_in_bytes`` /
    ``memory.usage_in_bytes``), and returns the smallest limit minus use.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    int or None
        The headroom in bytes (at least 0); None when no limit is found.
    """
    groups = system.read("/proc/self/cgroup") or ""
    v2 = next((line.split(":", 2)[2] for line in groups.splitlines() if line.startswith("0::")), None)
    v1 = next((line.split(":", 2)[2] for line in groups.splitlines()
               if ":memory:" in line or ",memory:" in line), None)
    candidates = []
    if v2 is not None:
        parts = [p for p in v2.split("/") if p]
        for depth in range(len(parts), -1, -1):
            candidates.append(("/sys/fs/cgroup/" + "/".join(parts[:depth])).rstrip("/")
                              + "/memory.max")
    elif v1 is not None:
        parts = [p for p in v1.split("/") if p]
        for depth in range(len(parts), -1, -1):
            candidates.append(("/sys/fs/cgroup/memory/" + "/".join(parts[:depth])).rstrip("/")
                              + "/memory.limit_in_bytes")
    best = None
    for limit_file in candidates:
        limit = (system.read(limit_file) or "").strip()
        if not limit.isdigit() or int(limit) >= 1 << 60:  # "max" or v1's "no limit" sentinel
            continue
        used_file = limit_file.replace("memory.max", "memory.current") \
            .replace("memory.limit_in_bytes", "memory.usage_in_bytes")
        used = (system.read(used_file) or "0").strip()
        room = max(0, int(limit) - (int(used) if used.isdigit() else 0))
        best = room if best is None else min(best, room)
    return best


def detect_pythons(system):
    """System Pythons that could hold the environment (3.10 - 3.14).

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    list of dict
        ``path``, ``version`` and ``venv`` (venv + ensurepip importable),
        newest first; a fake root lists them in ``_commands/pythons``.
    """
    if system.fake:
        text = system.read("/_commands/pythons")
        return json.loads(text) if text else []
    found, seen = [], set()
    probe = ("import sys, venv, ensurepip; "
             "print('%d.%d' % sys.version_info[:2])")
    for name in ["python" + v for v in PYTHONS] + ["python3"]:
        path = system.which(name)
        real = os.path.realpath(path) if path else None
        if real is None or real in seen:
            continue
        seen.add(real)
        out = system.run([path, "-I", "-c", probe])
        plain = out or system.run([path, "-I", "-c", probe.replace(
            "venv, ensurepip; ", "")])
        if plain and plain in PYTHONS:
            found.append({"path": path, "version": plain, "venv": bool(out)})
    return found


def detect_build_tools(system):
    """The C++ compiler and zlib headers a source build would need.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``cxx`` (path or None), ``cxx_version``, ``zlib_header`` (bool),
        ``package_manager`` (``apt`` / ``dnf`` / ``yum`` / ``zypper`` /
        ``pacman`` or None), ``fetch`` (``curl`` / ``wget`` or None).
    """
    cxx = system.which("g++") or system.which("c++")
    version = system.run([cxx, "-dumpfullversion", "-dumpversion"]) if cxx \
        else None
    managers = ("apt-get", "dnf", "yum", "zypper", "pacman")
    manager = next((m for m in managers if system.which(m)), None)
    return {"cxx": cxx, "cxx_version": version,
            "zlib_header": os.path.exists(system.path("/usr/include/zlib.h")),
            "package_manager": {"apt-get": "apt"}.get(manager, manager),
            "fetch": system.which("curl") and "curl"
            or system.which("wget") and "wget"}


def _pci_kind(vendor, device, pci_class, driver):
    """``"gpu"``, ``"npu"`` or None for one PCI function.

    Parameters
    ----------
    vendor, device : str
        Lower-case hex ids without ``0x``.
    pci_class : str
        The class code, e.g. ``"0x030000"``.
    driver : str or None
        The bound kernel driver.

    Returns
    -------
    str or None
        The kind.
    """
    if (vendor, device) in NPU_IDS or driver in NPU_DRIVERS:
        return "npu"
    if pci_class.startswith("0x03") and vendor in PCI_VENDORS:
        return "gpu"
    return None


def _pci_entry(system, folder):
    """One PCI function as a dict, or None when it is no GPU / NPU.

    Parameters
    ----------
    system : System
        The machine.
    folder : str
        ``/sys/bus/pci/devices/<slot>``.

    Returns
    -------
    dict or None
        ``slot``, ``vendor``, ``device``, ``kind``, ``vendor_name``,
        ``driver``, ``name``, ``integrated``.
    """
    vendor = (system.read(folder + "/vendor") or "").lower()[2:]
    device = (system.read(folder + "/device") or "").lower()[2:]
    pci_class = (system.read(folder + "/class") or "").lower()
    driver = system.link_name(folder + "/driver")
    kind = _pci_kind(vendor, device, pci_class, driver)
    if kind is None:
        return None
    slot = os.path.basename(folder)
    integrated = vendor == "8086" and slot.endswith("00:02.0")
    vram = version_tuple(system.read(folder + "/mem_info_vram_total"))
    if vendor == "1002" and vram:
        integrated = vram[0] <= (2 << 30)
    return {"slot": slot, "vendor": vendor, "device": device, "kind": kind,
            "vendor_name": PCI_VENDORS.get(vendor, vendor),
            "driver": driver, "integrated": integrated,
            "name": NPU_IDS.get((vendor, device), "")}


def detect_devices(system):
    """GPUs and NPUs on the PCI bus with their drivers.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    list of dict
        One entry per GPU / NPU (see ``_pci_entry``), named from
        ``lspci -mm`` when it is installed.
    """
    entries = [e for e in (_pci_entry(system, f) for f in
                           system.glob("/sys/bus/pci/devices/*")) if e]
    names = {}
    for line in (system.run(["lspci", "-mm", "-D"]) or "").splitlines():
        parts = shlex.split(line) if line.count('"') % 2 == 0 else []
        if len(parts) >= 4:
            names[parts[0]] = parts[2] + " " + parts[3]
    for entry in entries:
        entry["name"] = names.get(entry["slot"], entry["name"]) \
            or "%s device %s" % (entry["vendor_name"], entry["device"])
    return entries


def detect_nvidia(system):
    """The NVIDIA driver version and GPUs, when the driver is loaded.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``driver`` (version string or None) and ``gpus`` (name, memory,
        compute capability per GPU).
    """
    text = system.read("/sys/module/nvidia/version") \
        or system.read("/proc/driver/nvidia/version")
    match = re.search(r"(\d+\.\d+(?:\.\d+)?)", text or "")
    gpus = []
    query = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
             "--format=csv,noheader"]
    for line in (system.run(query) or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            gpus.append({"name": parts[0], "memory": parts[1],
                         "compute_cap": parts[2]})
    return {"driver": match.group(1) if match else None, "gpus": gpus}


def _linker_cache(system):
    """Library name -> path from ``ldconfig -p``.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        The x86-64 entries of the dynamic linker's cache.
    """
    text = system.run(["ldconfig", "-p"]) \
        or system.run(["/sbin/ldconfig", "-p"]) or ""
    found = {}
    for line in text.splitlines():
        match = re.match(r"\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(\S+)", line)
        if match and "x86-64" in match.group(2):
            found.setdefault(match.group(1), match.group(3))
    return found


def detect_libraries(system, prefix=None):
    """Where each engine run-time library is, if anywhere.

    Parameters
    ----------
    system : System
        The machine.
    prefix : str or None
        An existing davinci environment; its ``lib`` is searched first.

    Returns
    -------
    dict
        ``ENGINE_LIBRARIES`` key -> ``{"path": str or None, "where":
        "environment" | "system" | None}``.
    """
    cache = _linker_cache(system)
    found = {}
    for key, names in ENGINE_LIBRARIES.items():
        hit = {"path": None, "where": None}
        for name in names:
            local = os.path.join(prefix, "lib", name) if prefix else None
            if local and os.path.exists(local):
                hit = {"path": local, "where": "environment"}
                break
            if name in cache:
                hit = {"path": cache[name], "where": "system"}
                break
        found[key] = hit
    return found


def detect_icds(system):
    """OpenCL and Vulkan driver manifests installed system-wide.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``opencl`` and ``vulkan``: lists of manifest file names.
    """
    vulkan = []
    for folder in ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"):
        vulkan += [os.path.basename(p) for p in system.glob(folder + "/*")]
    opencl = [os.path.basename(p)
              for p in system.glob("/etc/OpenCL/vendors/*.icd")]
    return {"opencl": opencl, "vulkan": vulkan}


def detect(system, prefix=None):
    """Every fact the plan is decided from.

    Parameters
    ----------
    system : System
        The machine.
    prefix : str or None
        An existing davinci environment, if any.

    Returns
    -------
    dict
        ``os``, ``cpu``, ``memory``, ``pythons``, ``build``, ``devices``,
        ``nvidia``, ``libraries``, ``icds``, ``rocm``, ``accel_nodes``,
        ``euid``.
    """
    rocm = system.read("/opt/rocm/.info/version")
    return {"os": detect_os(system), "cpu": detect_cpu(system),
            "memory": detect_memory(system),
            "pythons": detect_pythons(system),
            "build": detect_build_tools(system),
            "devices": detect_devices(system),
            "nvidia": detect_nvidia(system),
            "libraries": detect_libraries(system, prefix),
            "icds": detect_icds(system),
            "rocm": {"version": rocm,
                     "kfd": os.path.exists(system.path("/dev/kfd"))},
            "accel_nodes": system.glob("/dev/accel/accel*"),
            "euid": system.fact("euid", os.geteuid)}


def main(argv=None):
    """Print the facts as JSON (``plan.py report`` prints them for people).

    Parameters
    ----------
    argv : list of str or None
        ``[--root DIR] [--prefix DIR]``.

    Returns
    -------
    int
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="/")
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args(argv)
    facts = detect(System(args.root), args.prefix)
    json.dump(facts, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
