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
"""What this machine has: the facts an install of davinci is decided from.

Used by ``install.sh`` through ``plan.py``; also runs on its own
(``python3 hwdetect.py``) to print the facts as JSON. It only READS the
machine: ``/proc``, ``/sys``, ``/etc``, the dynamic linker's cache and a
few ``--version`` style commands (``dmidecode`` only when run as root). The
standard library only, Python 3.6 or newer, so the system Python of an
older distribution can run it before any environment exists.

``detect(system)`` returns the facts: the OS, virtualisation, the CPU
(cores, caches, frequencies, the CPUs this process may use), memory (the
control group's limit, huge pages, the memory modules when root can read
them), the storage behind the install folders, the Pythons and compilers,
the package manager, every compute device on the PCI bus (GPUs of every
vendor, NPUs, processing accelerators, co-processors, FPGAs) with its
kernel driver, and the user-space run-times present. ``facts["how"]`` says
for each fact where it was read, whether that needs root, and whether it is
reliable here (a virtual machine emulates some of them).

Every function takes a ``System`` so the tests can drive it on a fake
machine (``System(root=...)``). A driver is never installed and never
pretended: a device without its kernel driver is reported as such.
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
import time

#: The run-time libraries the engine opens with ``dlopen`` when present (the
#: machine probe and the OpenCL lane), and the other compute run-times the
#: report lists; none of them is linked.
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

#: What each library is, for the report.
LIBRARY_TITLES = {
    "opencl": "OpenCL ICD loader",
    "clblast": "CLBlast",
    "level_zero": "oneAPI Level Zero loader",
    "intel_gpu_l0": "Intel GPU Level Zero driver",
    "intel_npu_umd": "Intel NPU user-mode driver",
    "openvino": "OpenVINO",
    "cuda": "CUDA driver library",
    "vulkan": "Vulkan loader",
    "xrt": "AMD/Xilinx XRT",
    "hip": "ROCm HIP",
}

PCI_VENDORS = {"10de": "NVIDIA", "1002": "AMD", "1022": "AMD",
               "8086": "Intel", "17cb": "Qualcomm", "10ee": "AMD Xilinx",
               "1172": "Intel (Altera)", "1af4": "Red Hat (virtio)",
               "1b36": "Red Hat (QEMU)", "1234": "QEMU (Bochs)",
               "15ad": "VMware", "1a03": "ASPEED", "102b": "Matrox",
               "80ee": "VirtualBox", "1013": "Cirrus Logic",
               "5143": "Qualcomm", "1e52": "Tenstorrent", "1d0f": "Amazon",
               "1ded": "Alibaba (T-Head)", "1e3e": "Graphcore",
               "1f3f": "Hailo", "1e60": "Hailo", "177d": "Marvell"}

#: GPU vendors whose devices compute (with their driver); any other display
#: controller (a virtual machine's VGA, a server's management controller) is
#: listed as display only.
COMPUTE_GPU_VENDORS = ("10de", "1002", "8086", "17cb", "5143")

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
FPGA_VENDORS = ("10ee", "1172")

#: Supported CPython minor versions of the engine (newest first).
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
}

#: What each choice means, printed with the questions and in the report.
CHOICE_MEANING = {
    "local": "installed INSIDE the davinci environment (no root needed)",
    "system": "installed system-wide by the package manager (needs root)",
    "skip": "not installed; the engine runs without it (CPU path)",
    "present": "already on this machine; nothing to install",
}

#: File systems reached over the network.
NETWORK_FS = ("nfs", "nfs4", "cifs", "smb3", "smbfs", "ceph", "glusterfs",
              "lustre", "gpfs", "beegfs", "fuse.sshfs", "9p", "virtiofs",
              "afs", "pvfs2", "fuse.gcsfuse", "fuse.s3fs")


class System:
    """Read access to a machine: the real one, or a fake tree for tests.

    Parameters
    ----------
    root : str
        The file-system root; ``"/"`` for this machine. A fake root holds
        command outputs as files under ``_commands/<name>`` (or
        ``_commands/<name>@<first argument>`` for one subcommand) and may
        hold ``_facts.json`` (``glibc``, ``machine``, ``euid``,
        ``free_gib`` per path).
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

    def exists(self, name):
        """Whether a machine path exists.

        Parameters
        ----------
        name : str
            An absolute path on the machine.

        Returns
        -------
        bool
            True when it exists.
        """
        return os.path.exists(self.path(name))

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

    def realpath(self, name):
        """A machine path with its links resolved, within this root.

        Parameters
        ----------
        name : str
            An absolute machine path.

        Returns
        -------
        str
            The resolved machine path.
        """
        real = os.path.realpath(self.path(name))
        cut = len(os.path.realpath(self.root).rstrip("/"))
        return "/" + real[cut:].lstrip("/") if self.fake else real

    def run(self, argv, timeout=20, env=None):
        """A command's standard output, or None when it fails or is absent.

        Parameters
        ----------
        argv : list of str
            The command; on a fake root, ``_commands/<name>@<argv[1]>`` or
            else ``_commands/<name>`` is read.
        timeout : float
            Seconds before the command is abandoned.
        env : dict or None
            Extra environment variables (``LC_ALL=C`` is always set).

        Returns
        -------
        str or None
            The output, stripped.
        """
        name = os.path.basename(argv[0])
        if self.fake:
            if len(argv) > 1:
                text = self.read("/_commands/%s@%s" % (name, argv[1]))
                if text is not None:
                    return text
            return self.read("/_commands/" + name)
        full = dict(os.environ, LC_ALL="C", LANG="C")
        full.update(env or {})
        try:
            # From "/": nothing in the caller's folder can shadow a module
            # or a relative path of a probed program (root mode runs these).
            done = subprocess.run(argv, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=timeout,
                                  universal_newlines=True, cwd="/", env=full)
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

    def free_gib(self, name):
        """Free space under a machine path, in GiB, or None.

        Parameters
        ----------
        name : str
            An existing absolute machine path.

        Returns
        -------
        float or None
            What an unprivileged user may still write there.
        """
        if self.fake:
            return self._facts.get("free_gib", {}).get(name)
        try:
            stat = os.statvfs(name)
        except OSError:
            return None
        return round(stat.f_bavail * stat.f_frsize / float(1 << 30), 1)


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


def _how(facts, key, how, root=False, reliable=True, note=""):
    """Record where one fact came from.

    Parameters
    ----------
    facts : dict
        The facts being built; ``facts["how"]`` gains the entry.
    key : str
        The fact's dotted name (``"memory.modules"``).
    how : str
        Where it was read.
    root : bool
        Whether reading it needs root.
    reliable : bool
        False when this machine is known to report it wrongly (a VM).
    note : str
        Why, when it is not reliable or not known.
    """
    facts.setdefault("how", {})[key] = {"how": how, "root": root,
                                        "reliable": reliable, "note": note}


def detect_os(system):
    """The distribution, kernel, glibc, architecture and container.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``id``, ``like``, ``version``, ``codename``, ``pretty``,
        ``machine``, ``glibc``, ``kernel``, ``container``.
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
            "codename": fields.get("VERSION_CODENAME")
            or fields.get("UBUNTU_CODENAME", ""),
            "pretty": fields.get("PRETTY_NAME", "unknown Linux"),
            "machine": system.fact("machine", platform.machine),
            "glibc": system.fact("glibc", _glibc_live),
            "kernel": (system.read("/proc/sys/kernel/osrelease") or "?"),
            "container": container}


def detect_virtualization(system, cpu_flags):
    """Whether this is a virtual machine (and which), from what is readable.

    Parameters
    ----------
    system : System
        The machine.
    cpu_flags : set of str
        The CPU flags (``hypervisor`` is set in a VM).

    Returns
    -------
    dict
        ``vm`` (the hypervisor's name, or None on bare metal, ``"unknown"``
        when only the CPU flag says so), ``vendor``, ``product``.
    """
    vendor = system.read("/sys/class/dmi/id/sys_vendor") or ""
    product = system.read("/sys/class/dmi/id/product_name") or ""
    found = system.run(["systemd-detect-virt", "--vm"])
    if found and found != "none":
        name = found
    elif "hypervisor" in cpu_flags:
        known = [n for n in ("QEMU", "KVM", "VMware", "VirtualBox",
                             "Microsoft", "Xen", "Amazon EC2", "Google")
                 if n.lower() in (vendor + " " + product).lower()]
        name = known[0].lower() if known else "unknown"
    else:
        name = None
    return {"vm": name, "vendor": vendor, "product": product}


def _size_kib(text):
    """A sysfs cache size (``"36864K"``, ``"2M"``) in KiB, or None.

    Parameters
    ----------
    text : str or None
        The size.

    Returns
    -------
    int or None
        KiB.
    """
    match = re.match(r"\s*(\d+)\s*([KMG]?)", text or "")
    if not match:
        return None
    return int(match.group(1)) * {"": 1, "K": 1, "M": 1024,
                                  "G": 1 << 20}[match.group(2)]


def _cgroup_path(system):
    """The process's cgroup v2 path (``"/user.slice/x.scope"``), or None.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    str or None
        The path, or None on cgroup v1 or when unreadable.
    """
    groups = system.read("/proc/self/cgroup") or ""
    return next((line.split(":", 2)[2] for line in groups.splitlines()
                 if line.startswith("0::")), None)


def cgroup_cpu_quota(system):
    """The tightest cgroup v2 CPU quota on the process's path, in CPUs.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    float or None
        CPUs (``cpu.max`` quota / period), or None when no quota is set.
    """
    path = _cgroup_path(system)
    if path is None:
        return None
    parts = [p for p in path.split("/") if p]
    best = None
    for depth in range(len(parts), -1, -1):
        text = system.read(("/sys/fs/cgroup/" + "/".join(parts[:depth]))
                           .rstrip("/") + "/cpu.max") or ""
        fields = text.split()
        if len(fields) == 2 and fields[0].isdigit() and fields[1].isdigit() \
                and int(fields[1]):
            cpus = int(fields[0]) / float(fields[1])
            best = cpus if best is None else min(best, cpus)
    return None if best is None else round(best, 2)


def detect_cpu(system, facts=None):
    """The CPU: model, threads and cores, x86-64 level, caches, frequencies.

    Parameters
    ----------
    system : System
        The machine.
    facts : dict or None
        The facts being built (for ``facts["how"]``).

    Returns
    -------
    dict
        ``model``, ``threads``, ``usable_threads`` (this process's
        affinity), ``physical_cores``, ``sockets``, ``numa_nodes``,
        ``flags`` (the relevant ones), ``level`` (``x86-64-v1`` .. ``v4``),
        ``caches_kib`` (``L1d``, ``L2``, ``L3`` as cpu0 sees them),
        ``base_mhz`` / ``max_mhz`` (None when not exposed), ``quota_cpus``
        (a cgroup CPU quota, None when unset).
    """
    facts = {} if facts is None else facts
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
    wanted = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bw",
              "avx512vl", "avx512_vnni", "avx512_bf16", "amx_tile",
              "hypervisor")
    threads = threads or (os.cpu_count() or 1)
    # The CPUs this process may use (a taskset, a container's cpuset); the live
    # machine only -- a fake root describes another machine.
    usable = threads
    if not system.fake and hasattr(os, "sched_getaffinity"):
        usable = min(threads, len(os.sched_getaffinity(0))) or threads
    physical = re.findall(r"^physical id\s*:\s*(\d+)", text, re.M)
    cores = re.findall(r"^core id\s*:\s*(\d+)", text, re.M)
    pairs = set(zip(physical, cores)) if len(physical) == len(cores) else set()
    caches = {}
    for index in system.glob("/sys/devices/system/cpu/cpu0/cache/index*"):
        lvl = system.read(index + "/level")
        kind = system.read(index + "/type") or ""
        size = _size_kib(system.read(index + "/size"))
        if lvl and size and kind != "Instruction":
            caches["L%s%s" % (lvl, "d" if kind == "Data" else "")] = size
    freq = "/sys/devices/system/cpu/cpu0/cpufreq/"
    base = version_tuple(system.read(freq + "base_frequency"))
    top = version_tuple(system.read(freq + "cpuinfo_max_freq"))
    numa = len(system.glob("/sys/devices/system/node/node[0-9]*"))
    cpu = {"model": models[0] if models else "unknown", "threads": threads,
           "usable_threads": usable,
           "physical_cores": len(pairs) or None,
           "sockets": len(set(physical)) or None,
           "numa_nodes": numa or None,
           "flags": [f for f in wanted if f in flags], "level": level,
           "caches_kib": caches,
           "base_mhz": base[0] // 1000 if base else None,
           "max_mhz": top[0] // 1000 if top else None,
           "quota_cpus": cgroup_cpu_quota(system)}
    vm = "hypervisor" in flags
    _how(facts, "cpu.threads", "/proc/cpuinfo processor lines; this "
         "process's affinity (sched_getaffinity)")
    _how(facts, "cpu.physical_cores", "/proc/cpuinfo physical id + core id",
         reliable=not vm, note="a VM shows the virtual topology" if vm else "")
    _how(facts, "cpu.level", "/proc/cpuinfo flags")
    _how(facts, "cpu.caches_kib", "/sys/devices/system/cpu/cpu0/cache",
         reliable=not vm, note="a VM may report the host's or made-up sizes"
         if vm else "")
    _how(facts, "cpu.frequency", "/sys/devices/system/cpu/cpu0/cpufreq "
         "(base_frequency, cpuinfo_max_freq)",
         note="" if top else "not exposed here (no cpufreq driver; common "
         "in a VM or container)")
    _how(facts, "cpu.quota_cpus", "cgroup v2 cpu.max on this process's path")
    return cpu


def detect_memory(system, facts=None, euid=None, virtual=False):
    """Memory: total, available, the cgroup limit, huge pages, modules.

    Parameters
    ----------
    system : System
        The machine.
    facts : dict or None
        The facts being built (for ``facts["how"]``).
    euid : int or None
        The effective user (``dmidecode`` runs only as root, 0).
    virtual : bool
        A virtual machine: the module facts are emulated.

    Returns
    -------
    dict
        ``total_gib``, ``available_gib`` (0.0 when unknown) -- the machine's,
        from /proc/meminfo -- ``limit_gib`` (the memory this process's
        control group may still use: its limit minus its use, the tightest
        over the group and its parents; None when no limit is set),
        ``cgroup_max_gib`` (that tightest limit itself; None when none),
        ``hugepages`` (count, size in KiB, transparent huge pages mode),
        ``modules`` (``dmidecode -t 17`` as root: count, type, speed,
        channels; None when not readable).
    """
    facts = {} if facts is None else facts
    values = {}
    for line in (system.read("/proc/meminfo") or "").splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0])
    cap, limit = cgroup_memory(system)
    thp = re.search(r"\[(\w+)\]", system.read(
        "/sys/kernel/mm/transparent_hugepage/enabled") or "")
    modules = _memory_modules(system) if euid == 0 else None
    _how(facts, "memory.total_gib", "/proc/meminfo MemTotal, MemAvailable")
    _how(facts, "memory.limit_gib", "cgroup memory.max - memory.current "
         "(v2) or memory.limit_in_bytes - usage (v1)")
    _how(facts, "memory.hugepages", "/proc/meminfo HugePages_Total, "
         "Hugepagesize; /sys/kernel/mm/transparent_hugepage/enabled")
    _how(facts, "memory.modules", "dmidecode -t 17 (SMBIOS memory devices)",
         root=True, reliable=not virtual,
         note=("emulated by the hypervisor in a VM" if virtual else "")
         or ("unknown (needs root)" if modules is None else ""))
    return {"total_gib": round(values.get("MemTotal", 0) / float(1 << 20), 1),
            "available_gib": round(values.get("MemAvailable", 0)
                                   / float(1 << 20), 1),
            "limit_gib": None if limit is None
            else round(limit / float(1 << 30), 1),
            "cgroup_max_gib": None if cap is None
            else round(cap / float(1 << 30), 2),
            "hugepages": {"count": values.get("HugePages_Total"),
                          "size_kib": values.get("Hugepagesize"),
                          "transparent": thp.group(1) if thp else None},
            "modules": modules}


def _memory_modules(system):
    """The populated memory modules from ``dmidecode -t 17`` (root).

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict or None
        ``count``, ``type``, ``speed_mts`` (configured speed),
        ``rated_mts``, ``channels`` (distinct bank / channel locators), or
        None when dmidecode is absent or fails.
    """
    text = system.run(["dmidecode", "-t", "17"])
    if not text:
        return None
    count, types, speeds, rated, channels = 0, set(), set(), set(), set()
    for block in text.split("\n\n"):
        size = re.search(r"^\s*Size:\s*(.+)$", block, re.M)
        if not size or "No Module" in size.group(1) or \
                size.group(1).strip().startswith("0"):
            continue
        count += 1
        kind = re.search(r"^\s*Type:\s*(.+)$", block, re.M)
        types.add(kind.group(1).strip() if kind else "?")
        for pattern, bucket in ((r"Configured (?:Memory|Clock) Speed:\s*(\d+)",
                                 speeds), (r"^\s*Speed:\s*(\d+)", rated)):
            hit = re.search(pattern, block, re.M)
            if hit:
                bucket.add(int(hit.group(1)))
        bank = re.search(r"^\s*Bank Locator:\s*(.+)$", block, re.M)
        loc = re.search(r"^\s*Locator:\s*(.+)$", block, re.M)
        channel = re.search(r"(CHANNEL\s*\w+|Channel\s*\w+|BANK\s*\d+|"
                            r"\bCH\w+)", (bank.group(1) if bank else "")
                            + " " + (loc.group(1) if loc else ""))
        if channel:
            channels.add(channel.group(1).upper().replace(" ", ""))
    return {"count": count, "type": "/".join(sorted(types)) or None,
            "speed_mts": max(speeds) if speeds else None,
            "rated_mts": max(rated) if rated else None,
            "channels": len(channels) or None}


def cgroup_headroom(system):
    """Bytes this process's control group may still allocate, or None.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    int or None
        ``cgroup_memory(system)[1]``.
    """
    return cgroup_memory(system)[1]


def cgroup_memory(system):
    """The tightest memory limit on this process's control groups, and the room left.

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
    tuple of (int or None, int or None)
        The smallest limit in bytes and the smallest limit minus use (at
        least 0); (None, None) when no limit is found.
    """
    groups = system.read("/proc/self/cgroup") or ""
    v2 = _cgroup_path(system)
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
    best = tightest = None
    for limit_file in candidates:
        limit = (system.read(limit_file) or "").strip()
        if not limit.isdigit() or int(limit) >= 1 << 60:  # "max" or v1's "no limit" sentinel
            continue
        used_file = limit_file.replace("memory.max", "memory.current") \
            .replace("memory.limit_in_bytes", "memory.usage_in_bytes")
        used = (system.read(used_file) or "0").strip()
        room = max(0, int(limit) - (int(used) if used.isdigit() else 0))
        best = room if best is None else min(best, room)
        tightest = int(limit) if tightest is None else min(tightest, int(limit))
    return tightest, best


def _mounts(system):
    """The mount table: (mount point, ``major:minor``, fs type, source).

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    list of tuple
        Longest mount point first.
    """
    found = []
    for line in (system.read("/proc/self/mountinfo") or "").splitlines():
        left, _, right = line.partition(" - ")
        fields, tail = left.split(), right.split()
        if len(fields) < 5 or len(tail) < 2:
            continue
        point = re.sub(r"\\(\d{3})", lambda m: chr(int(m.group(1), 8)),
                       fields[4])
        found.append((point, fields[2], tail[0], tail[1]))
    return sorted(found, key=lambda m: -len(m[0]))


def _disk_of(system, devnum):
    """The whole disk behind a block device number, through partitions,
    device mapper and software RAID.

    Parameters
    ----------
    system : System
        The machine.
    devnum : str
        ``major:minor``.

    Returns
    -------
    list of str
        ``/sys/block/<disk>`` folders (several under a RAID or LVM span).
    """
    real = system.realpath("/sys/dev/block/" + devnum)
    if not system.exists(real):
        return []
    if system.exists(real + "/partition"):
        real = os.path.dirname(real)
    slaves = system.glob(real + "/slaves/*")
    if slaves:
        out = []
        for slave in slaves:
            number = (system.read(slave + "/dev") or "").strip()
            out += _disk_of(system, number) if number else []
        return out
    return ["/sys/block/" + os.path.basename(real)]


def _disk_kind(system, disk):
    """``NVMe SSD``, ``SSD``, ``HDD``, ``virtio disk`` ... for one disk.

    Parameters
    ----------
    system : System
        The machine.
    disk : str
        ``/sys/block/<disk>``.

    Returns
    -------
    tuple of (str, bool)
        The kind, and whether the rotational flag can be trusted.
    """
    name = os.path.basename(disk)
    rotational = (system.read(disk + "/queue/rotational") or "").strip()
    device = system.realpath(disk + "/device") if system.exists(
        disk + "/device") else ""
    if name.startswith("nvme"):
        return "NVMe SSD", True
    if name.startswith("vd") or "virtio" in device:
        return "virtio disk (the host's storage kind is not visible)", False
    if name.startswith(("zram", "ram", "loop")):
        return name.rstrip("0123456789") + " device", True
    bus = "USB " if "/usb" in device else "SATA/SAS " if "/ata" in device \
        or "/host" in device else ""
    if rotational == "0":
        return bus + "SSD", True
    if rotational == "1":
        return bus + "HDD", True
    return "unknown", False


def detect_storage(system, paths, facts=None, virtual=False):
    """The storage behind each install folder: device kind, file system, space.

    Parameters
    ----------
    system : System
        The machine.
    paths : dict
        Role (``prefix``, ``tmp``, ``home``) -> path; the nearest existing
        folder is measured.
    facts : dict or None
        The facts being built (for ``facts["how"]``).
    virtual : bool
        A virtual machine: a virtio disk's rotational flag is not the host's.

    Returns
    -------
    dict
        Role -> ``path``, ``mount``, ``fs``, ``kind``, ``free_gib``,
        ``reliable``.
    """
    facts = {} if facts is None else facts
    mounts = _mounts(system)
    out = {}
    for role, path in paths.items():
        here = path or "/"
        while here != "/" and not system.exists(here):
            here = os.path.dirname(here)
        point, devnum, fs, source = next(
            (m for m in mounts if here == m[0] or here.startswith(
                m[0].rstrip("/") + "/")), ("/", "", "?", "?"))
        reliable = True
        if fs in ("tmpfs", "ramfs"):
            kind = "RAM (tmpfs): what is written there takes memory"
        elif fs in NETWORK_FS or fs.startswith("fuse.") and ":" in source:
            kind = "network (%s)" % fs
        elif fs == "overlay":
            kind = "container layer (overlay)"
        else:
            kinds = [_disk_kind(system, d) for d in _disk_of(system, devnum)]
            kind = " + ".join(sorted(set(k for k, _ in kinds))) or "unknown"
            reliable = all(r for _, r in kinds) and bool(kinds)
            if virtual and kinds and not kind.startswith("virtio"):
                reliable = False
        out[role] = {"path": path, "mount": point, "fs": fs, "kind": kind,
                     "free_gib": system.free_gib(here), "reliable": reliable}
    _how(facts, "storage", "/proc/self/mountinfo; /sys/dev/block "
         "(partitions, slaves); /sys/block/<disk>/queue/rotational; statvfs",
         reliable=not virtual, note="a VM's virtual disk does not show the "
         "host's storage kind" if virtual else "")
    return out


def probe_storage(paths, megabytes=256, seconds=5.0):
    """Measure write and read throughput in each folder (opt-in, bounded).

    Writes one file of at most ``megabytes`` (and at most a tenth of the free
    space), syncs it, drops it from the page cache, reads it back and
    deletes it. Stops early after ``seconds``.

    Parameters
    ----------
    paths : dict
        Role -> folder (must exist and be writable).
    megabytes : int
        The most written per folder.
    seconds : float
        The most time spent writing per folder.

    Returns
    -------
    dict
        Role -> ``write_mbs``, ``read_mbs`` (MB/s, 10^6 bytes), ``bytes``,
        or ``error``.
    """
    out = {}
    chunk = b"\0" * (4 << 20)
    for role, folder in paths.items():
        target = os.path.join(folder, ".davinci-probe-%d" % os.getpid())
        try:
            stat = os.statvfs(folder)
            budget = min(megabytes << 20,
                         stat.f_bavail * stat.f_frsize // 10)
            start, written = time.time(), 0
            with open(target, "wb") as handle:
                while written < budget and time.time() - start < seconds:
                    handle.write(chunk)
                    written += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            wrote = time.time() - start
            descriptor = os.open(target, os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(descriptor, 0, 0,
                                     os.POSIX_FADV_DONTNEED)
                start = time.time()
                while os.read(descriptor, len(chunk)):
                    pass
                read = time.time() - start
            finally:
                os.close(descriptor)
            out[role] = {"bytes": written,
                         "write_mbs": round(written / max(wrote, 1e-6) / 1e6),
                         "read_mbs": round(written / max(read, 1e-6) / 1e6)}
        except OSError as error:
            out[role] = {"error": str(error)}
        finally:
            try:
                os.unlink(target)
            except OSError:
                pass
    return out


def detect_pythons(system):
    """System Pythons that could hold the environment (3.10 - 3.14).

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    list of dict
        ``path``, ``version``, ``venv`` (venv + ensurepip importable) and
        ``headers`` (``Python.h`` present), newest first; a fake root lists
        them in ``_commands/pythons``.
    """
    if system.fake:
        text = system.read("/_commands/pythons")
        found = json.loads(text) if text else []
        for entry in found:
            entry.setdefault("headers", True)
        return found
    found, seen = [], set()
    probe = ("import os, sys, sysconfig, venv, ensurepip; print('%d.%d' % "
             "sys.version_info[:2], os.path.exists(os.path.join("
             "sysconfig.get_paths()['include'], 'Python.h')))")
    for name in ["python" + v for v in PYTHONS] + ["python3"]:
        path = system.which(name)
        real = os.path.realpath(path) if path else None
        if real is None or real in seen:
            continue
        seen.add(real)
        out = system.run([path, "-I", "-c", probe])
        plain = out or system.run([path, "-I", "-c", probe.replace(
            "venv, ensurepip; ", "")])
        version, _, headers = (plain or "").partition(" ")
        if version in PYTHONS:
            found.append({"path": path, "version": version, "venv": bool(out),
                          "headers": headers == "True"})
    return found


def _compiler_major(system, cxx):
    """The major version of a C++ compiler, or None.

    Parameters
    ----------
    system : System
        The machine.
    cxx : str
        The compiler.

    Returns
    -------
    str or None
        Its ``-dumpfullversion`` output.
    """
    return system.run([cxx, "-dumpfullversion", "-dumpversion"])


def detect_build_tools(system):
    """The C++ compilers, zlib headers, package manager and fetchers.

    Parameters
    ----------
    system : System
        The machine.

    Returns
    -------
    dict
        ``cxx`` (path or None), ``cxx_version``, ``compilers`` (every
        ``g++``/``g++-N`` on PATH and the gcc-toolset ones: name, path,
        version), ``zlib_header`` (bool), ``package_manager`` (``apt`` /
        ``dnf`` / ``yum`` / ``zypper`` / ``pacman`` or None), ``fetch``
        (``curl`` / ``wget`` or None), ``python_tls`` (a Python with
        ``ssl``, for urllib).
    """
    cxx = system.which("g++") or system.which("c++")
    version = _compiler_major(system, cxx) if cxx else None
    compilers = []
    if cxx:
        compilers.append({"name": "g++", "path": cxx, "version": version})
    for major in range(20, 10, -1):
        path = system.which("g++-%d" % major)
        if path:
            compilers.append({"name": "g++-%d" % major, "path": path,
                              "version": _compiler_major(system, path)})
    for enable in system.glob("/opt/rh/gcc-toolset-*/enable"):
        root = os.path.dirname(enable)
        path = root + "/root/usr/bin/g++"
        if system.exists(path):
            compilers.append({"name": os.path.basename(root), "path": path,
                              "version": _compiler_major(system, path),
                              "enable": enable})
    managers = ("apt-get", "dnf", "yum", "zypper", "pacman")
    manager = next((m for m in managers if system.which(m)), None)
    return {"cxx": cxx, "cxx_version": version, "compilers": compilers,
            "zlib_header": os.path.exists(system.path("/usr/include/zlib.h")),
            "package_manager": {"apt-get": "apt"}.get(manager, manager),
            "fetch": system.which("curl") and "curl"
            or system.which("wget") and "wget"}


def _pci_kind(vendor, device, pci_class, driver):
    """``"gpu"``, ``"npu"``, ``"fpga"``, ``"accelerator"`` or None.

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
        The kind: a display controller of any vendor is a ``gpu``; class
        0x12 (processing accelerator) and 0x0b40 (co-processor) are
        ``accelerator`` unless known as an NPU; an AMD Xilinx or Intel
        (Altera) function that is not a bridge, network or serial bus is an
        ``fpga``.
    """
    if (vendor, device) in NPU_IDS or driver in NPU_DRIVERS:
        return "npu"
    if pci_class.startswith("0x03"):
        return "gpu"
    if vendor in FPGA_VENDORS and not pci_class.startswith(
            ("0x06", "0x02", "0x0c", "0x01")):
        return "fpga"
    if pci_class.startswith(("0x12", "0x0b40")):
        return "accelerator"
    return None


def _pci_entry(system, folder):
    """One PCI function as a dict, or None when it is no compute device.

    Parameters
    ----------
    system : System
        The machine.
    folder : str
        ``/sys/bus/pci/devices/<slot>``.

    Returns
    -------
    dict or None
        ``slot``, ``vendor``, ``device``, ``class``, ``kind``,
        ``vendor_name``, ``driver``, ``name``, ``integrated``,
        ``vram_gib`` (None when not known), ``nodes`` (its /dev nodes).
    """
    vendor = (system.read(folder + "/vendor") or "").lower()[2:]
    device = (system.read(folder + "/device") or "").lower()[2:]
    pci_class = (system.read(folder + "/class") or "").lower()
    driver = system.link_name(folder + "/driver")
    kind = _pci_kind(vendor, device, pci_class, driver)
    if kind is None:
        return None
    slot = os.path.basename(folder)
    integrated = kind == "gpu" and vendor == "8086" \
        and slot.endswith("00:02.0")
    vram = version_tuple(system.read(folder + "/mem_info_vram_total"))
    if vendor == "1002" and vram:
        integrated = vram[0] <= (2 << 30)
    nodes = ["/dev/accel/" + os.path.basename(p)
             for p in system.glob(folder + "/accel/accel*")]
    nodes += ["/dev/dri/" + os.path.basename(p)
              for p in system.glob(folder + "/drm/renderD*")]
    return {"slot": slot, "vendor": vendor, "device": device,
            "class": pci_class, "kind": kind,
            "vendor_name": PCI_VENDORS.get(vendor, "vendor " + vendor),
            "driver": driver, "integrated": integrated,
            "vram_gib": round(vram[0] / float(1 << 30), 1)
            if vram and not integrated else None,
            "compute": kind != "gpu" or vendor in COMPUTE_GPU_VENDORS,
            "nodes": nodes,
            "name": NPU_IDS.get((vendor, device), "")}


def detect_devices(system, nvidia=None):
    """Compute devices on the PCI bus with their drivers.

    Parameters
    ----------
    system : System
        The machine.
    nvidia : dict or None
        ``detect_nvidia`` output (its per-GPU memory gives the VRAM).

    Returns
    -------
    list of dict
        One entry per GPU / NPU / accelerator / FPGA (see ``_pci_entry``),
        named from ``lspci -mm`` when it is installed.
    """
    entries = [e for e in (_pci_entry(system, f) for f in
                           system.glob("/sys/bus/pci/devices/*")) if e]
    names = {}
    for line in (system.run(["lspci", "-mm", "-D"]) or "").splitlines():
        parts = shlex.split(line) if line.count('"') % 2 == 0 else []
        if len(parts) >= 4:
            names[parts[0]] = parts[2] + " " + parts[3]
    by_bus = {g.get("bus", "").lower()[-12:]: g
              for g in (nvidia or {}).get("gpus", []) if g.get("bus")}
    for entry in entries:
        entry["name"] = names.get(entry["slot"], entry["name"]) \
            or "%s device %s" % (entry["vendor_name"], entry["device"])
        smi = by_bus.get(entry["slot"].lower()[-12:])
        if smi and entry["vram_gib"] is None:
            mib = version_tuple(smi.get("memory"))
            entry["vram_gib"] = round(mib[0] / 1024.0, 1) if mib else None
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
        compute capability, PCI bus id per GPU).
    """
    text = system.read("/sys/module/nvidia/version") \
        or system.read("/proc/driver/nvidia/version")
    match = re.search(r"(\d+\.\d+(?:\.\d+)?)", text or "")
    gpus = []
    query = ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,"
             "pci.bus_id", "--format=csv,noheader"]
    for line in (system.run(query) or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "memory": parts[1],
                         "compute_cap": parts[2],
                         "bus": parts[3] if len(parts) > 3 else ""})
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
    """Where each compute run-time library is, if anywhere.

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


def detect(system, prefix=None, storage_paths=None):
    """Every fact the plan is decided from.

    Parameters
    ----------
    system : System
        The machine.
    prefix : str or None
        An existing davinci environment, if any.
    storage_paths : dict or None
        Role -> folder whose storage is described (default: the prefix,
        the temporary folder and the home folder).

    Returns
    -------
    dict
        ``os``, ``virtualization``, ``cpu``, ``memory``, ``storage``,
        ``pythons``, ``build``, ``devices``, ``nvidia``, ``libraries``,
        ``icds``, ``rocm``, ``accel_nodes``, ``euid``, ``how``.
    """
    facts = {"how": {}}
    rocm = system.read("/opt/rocm/.info/version")
    cpu = detect_cpu(system, facts)
    virtual = detect_virtualization(system, set(cpu["flags"]))
    euid = system.fact("euid", os.geteuid)
    nvidia = detect_nvidia(system)
    if storage_paths is None:
        storage_paths = {"prefix": prefix or os.path.expanduser("~/davinci"),
                         "tmp": os.environ.get("TMPDIR") or "/tmp",
                         "home": os.path.expanduser("~")}
    facts.update({
        "os": detect_os(system), "cpu": cpu,
        "virtualization": virtual,
        "memory": detect_memory(system, facts, euid, bool(virtual["vm"])),
        "storage": detect_storage(system, storage_paths, facts,
                                  bool(virtual["vm"])),
        "pythons": detect_pythons(system),
        "build": detect_build_tools(system),
        "devices": detect_devices(system, nvidia),
        "nvidia": nvidia,
        "libraries": detect_libraries(system, prefix),
        "icds": detect_icds(system),
        "rocm": {"version": rocm,
                 "kfd": os.path.exists(system.path("/dev/kfd"))},
        "accel_nodes": system.glob("/dev/accel/accel*"),
        "euid": euid})
    _how(facts, "virtualization", "systemd-detect-virt; /proc/cpuinfo "
         "hypervisor flag; /sys/class/dmi/id")
    _how(facts, "devices", "/sys/bus/pci/devices (class, vendor, driver), "
         "lspci -mm names, nvidia-smi, mem_info_vram_total")
    _how(facts, "libraries", "ldconfig -p; /etc/OpenCL/vendors; "
         "/usr/share/vulkan/icd.d; /opt/rocm")
    return facts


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
