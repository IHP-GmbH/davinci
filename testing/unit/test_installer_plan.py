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
"""install.sh's planner on fake machines: what it detects and decides.

Each machine is a small file tree (``/proc``, ``/sys``, ``/etc``) plus canned
command outputs, read through ``hwdetect.System(root=...)``: the package
managers' metadata (``apt-cache policy``, ``dnf repoquery``) are fixtures
too, so every distribution family is decided here without a network, a
package manager or a build.
"""

import importlib.util
import json
import os
import shlex

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
INSTALLER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "installer")


def _load(name):
    """Import one of the installer's modules by path (they are not a package).

    Parameters
    ----------
    name : str
        ``hwdetect``, ``packages`` or ``plan``.

    Returns
    -------
    module
        The module.
    """
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(INSTALLER, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hwdetect = _load("hwdetect")
pkgs = _load("packages")
plan = _load("plan")

LDCONFIG_LINE = "\t{0} (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/{0}"


def _write(root, path, text):
    """Write one file of a fake machine.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    path : str
        The machine path.
    text : str
        The content.
    """
    target = root / path.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)


def _pci(root, slot, vendor, device, pci_class, driver, files=None):
    """Add one PCI function to a fake machine.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    slot, vendor, device, pci_class : str
        The PCI address and ids (``"0x10de"``, ``"0x030000"`` ...).
    driver : str or None
        The bound driver.
    files : dict or None
        More files of the function's sysfs folder (name -> content).
    """
    folder = "/sys/bus/pci/devices/" + slot
    _write(root, folder + "/vendor", vendor)
    _write(root, folder + "/device", device)
    _write(root, folder + "/class", pci_class)
    for name, text in (files or {}).items():
        _write(root, folder + "/" + name, text)
    if driver:
        (root / "sys/bus/pci/drivers" / driver).mkdir(parents=True,
                                                      exist_ok=True)
        os.symlink("../../../bus/pci/drivers/" + driver,
                   str(root / folder.lstrip("/") / "driver"))


def _machine(root, glibc="2.39", libraries=(), pythons=None, tools=("curl",),
             os_release='ID=ubuntu\nVERSION_ID="24.04"\n'
             'VERSION_CODENAME=noble\nPRETTY_NAME="Ubuntu 24.04"\n',
             manager="apt-get", euid=1000):
    """A basic fake machine without GPUs.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    glibc : str
        Its glibc version.
    libraries : iterable of str
        Library names in the linker cache.
    pythons : list of dict or None
        ``detect_pythons`` entries (default: one 3.12 with venv).
    tools : iterable of str
        Commands that exist (besides the package manager).
    os_release : str
        /etc/os-release.
    manager : str
        The package manager's command.
    euid : int
        The effective user.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    _write(root, "/_facts.json", json.dumps(
        {"glibc": glibc, "machine": "x86_64", "euid": euid}))
    _write(root, "/etc/os-release", os_release)
    _write(root, "/proc/cpuinfo", "processor : 0\nprocessor : 1\n"
           "model name : Test CPU\nflags : sse4_2 popcnt avx avx2 fma bmi2\n")
    _write(root, "/proc/meminfo", "MemTotal: 16777216 kB\n"
           "MemAvailable: 8388608 kB\n")
    _write(root, "/_commands/ldconfig",
           "\n".join(LDCONFIG_LINE.format(n) for n in libraries))
    _write(root, "/_commands/pythons", json.dumps(
        pythons if pythons is not None else
        [{"path": "/usr/bin/python3.12", "version": "3.12", "venv": True}]))
    for tool in (manager,) + tuple(tools):
        _write(root, "/_commands/" + tool, "")
    return hwdetect.System(str(root))


def _laptop(root, libraries=()):
    """Intel iGPU + Intel NPU + an RTX 50 GPU with driver 615.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    libraries : iterable of str
        Library names in the linker cache.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    system = _machine(root, libraries=libraries)
    _pci(root, "0000:00:02.0", "0x8086", "0x7d67", "0x030000", "i915")
    _pci(root, "0000:00:0b.0", "0x8086", "0xad1d", "0x120000", "intel_vpu")
    _pci(root, "0000:02:00.0", "0x10de", "0x2d18", "0x030000", "nvidia")
    _write(root, "/sys/module/nvidia/version", "615.71.09")
    _write(root, "/_commands/nvidia-smi",
           "NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, 12.0, "
           "00000000:02:00.0")
    _write(root, "/etc/OpenCL/vendors/nvidia.icd", "libnvidia-opencl.so.1")
    _write(root, "/dev/accel/accel0", "")
    return system


def _options(**changes):
    """The planner's options with test defaults.

    Parameters
    ----------
    **changes
        Options to replace.

    Returns
    -------
    dict
        The options.
    """
    options = {"mode": "user", "prefix": "/home/u/davinci", "env": "auto",
               "python": None, "runtimes": {}, "route": None,
               "sources": None, "march": "native", "link_bin": None,
               "wheelhouse": "", "source": "", "answered": []}
    options.update(changes)
    return options


def _source(root):
    """A minimal engine checkout (``python/setup.py``) under a fake root.

    Parameters
    ----------
    root : pathlib.Path
        Where to make it.

    Returns
    -------
    str
        The checkout.
    """
    source = root / "engine"
    (source / "python").mkdir(parents=True, exist_ok=True)
    (source / "python" / "setup.py").write_text("")
    return str(source)


def _choices(result):
    """Run-time key -> choice of a plan.

    Parameters
    ----------
    result : dict
        A ``plan.decide`` output.

    Returns
    -------
    dict
        The choices.
    """
    return {e["key"]: e["choice"] for e in result["runtimes"]}


def _policy(entries):
    """``apt-cache policy`` output for packages.

    Parameters
    ----------
    entries : dict
        Name -> (installed or None, candidate or None, origin).

    Returns
    -------
    str
        The text, as apt-cache prints it in the C locale.
    """
    out = []
    for name, (installed, candidate, origin) in entries.items():
        out += ["%s:" % name, "  Installed: %s" % (installed or "(none)"),
                "  Candidate: %s" % (candidate or "(none)"),
                "  Version table:"]
        if candidate:
            out += ["     %s 500" % candidate, "        500 %s amd64 Packages"
                    % origin]
        if installed:
            out += ["        100 /var/lib/dpkg/status"]
    return "\n".join(out) + "\n"


NOBLE = "http://archive.ubuntu.com/ubuntu noble-updates/universe"
FOCAL = "http://archive.ubuntu.com/ubuntu focal/universe"


def _ubuntu_2404(root, **kw):
    """Ubuntu 24.04 with package lists: g++ 13, g++-14, Python 3.12.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    **kw
        Passed to ``_machine``.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    system = _machine(root, **kw)
    _write(root, "/var/lib/apt/lists/archive_noble_main_binary-amd64_Packages",
           "")
    _write(root, "/etc/apt/sources.list.d/ubuntu.sources",
           "Types: deb\nURIs: http://archive.ubuntu.com/ubuntu\n"
           "Suites: noble noble-updates\nComponents: main universe\n")
    _write(root, "/_commands/apt-cache@policy", _policy({
        "g++": (None, "4:13.2.0-7ubuntu1", NOBLE.replace("universe", "main")),
        "g++-12": (None, "12.3.0-1ubuntu1~24.04", NOBLE),
        "g++-14": (None, "14.2.0-4ubuntu2~24.04", NOBLE),
        "g++-16": (None, "16-20260322-1ubuntu1", NOBLE),
        "python3.12": ("3.12.3-1ubuntu0.8", "3.12.3-1ubuntu0.8", NOBLE),
        "python3.12-dev": (None, "3.12.3-1ubuntu0.8", NOBLE),
        "python3.12-venv": (None, "3.12.3-1ubuntu0.8", NOBLE),
        "python3.13": (None, "3.13.1-1", NOBLE),
        "zlib1g-dev": (None, "1:1.3.dfsg-3.1ubuntu2", NOBLE)}))
    return system


def _ubuntu_2004(root):
    """Ubuntu 20.04: GCC 10 and Python 3.9 at most in its own repositories.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    system = _machine(root, os_release='ID=ubuntu\nVERSION_ID="20.04"\n'
                      'VERSION_CODENAME=focal\nPRETTY_NAME="Ubuntu 20.04"\n')
    _write(root, "/var/lib/apt/lists/archive_focal_main_binary-amd64_Packages",
           "")
    _write(root, "/etc/apt/sources.list",
           "deb http://archive.ubuntu.com/ubuntu focal main universe\n")
    _write(root, "/_commands/apt-cache@policy", _policy({
        "g++": (None, "4:9.3.0-1ubuntu2", FOCAL),
        "g++-10": (None, "10.5.0-1ubuntu1~20.04", FOCAL),
        "python3.8": ("3.8.10-0ubuntu1", "3.8.10-0ubuntu1", FOCAL),
        "python3.9": (None, "3.9.5-3ubuntu0~20.04.1", FOCAL),
        "zlib1g-dev": (None, "1:1.2.11.dfsg-2ubuntu1", FOCAL)}))
    ppa = "https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu focal/main"
    _write(root, "/_commands/apt-cache@private", _policy({
        "g++-13": (None, "13.1.0-8ubuntu1~20.04.2", ppa.replace(
            "deadsnakes/ppa", "ubuntu-toolchain-r/test")),
        "python3.12": (None, "3.12.7-1+focal1", ppa),
        "python3.12-dev": (None, "3.12.7-1+focal1", ppa),
        "python3.12-venv": (None, "3.12.7-1+focal1", ppa)}))
    return system


def _dnf(root, os_release, query, installed="", repos=None):
    """A dnf machine with canned ``dnf repoquery`` and ``rpm -qa`` output.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    os_release : str
        /etc/os-release.
    query : list of tuple
        (name, version, repoid) rows.
    installed : str
        ``rpm -qa`` rows (``name|version``).
    repos : dict or None
        /etc/yum.repos.d file name -> content.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    system = _machine(root, os_release=os_release, manager="dnf",
                      pythons=[])
    _write(root, "/_commands/dnf@repoquery",
           "\n".join("%s|%s|%s" % row for row in query) + "\n")
    _write(root, "/_commands/rpm@-qa", installed)
    for name, text in (repos or {}).items():
        _write(root, "/etc/yum.repos.d/" + name, text)
    return system


ALMA9 = ('ID="almalinux"\nID_LIKE="rhel centos fedora"\nVERSION_ID="9.6"\n'
         'PRETTY_NAME="AlmaLinux 9.6"\n')


def test_the_laptop_is_seen_as_it_is(tmp_path):
    """Three devices, their drivers, the NVIDIA driver, the NPU and VRAM."""
    facts = hwdetect.detect(_laptop(tmp_path))
    kinds = sorted((d["kind"], d["vendor"], d["driver"], d["integrated"])
                   for d in facts["devices"])
    assert kinds == [("gpu", "10de", "nvidia", False),
                     ("gpu", "8086", "i915", True),
                     ("npu", "8086", "intel_vpu", False)]
    assert facts["nvidia"]["driver"] == "615.71.09"
    assert facts["nvidia"]["gpus"][0]["compute_cap"] == "12.0"
    nvidia = [d for d in facts["devices"] if d["vendor"] == "10de"][0]
    assert nvidia["vram_gib"] == 8.0
    assert facts["cpu"]["level"] == "x86-64-v3"
    assert facts["accel_nodes"] == ["/dev/accel/accel0"]


def test_a_user_install_puts_every_runtime_into_the_environment(tmp_path):
    """No root: each run-time the hardware can use is local, from conda."""
    facts = hwdetect.detect(_laptop(tmp_path))
    result = plan.decide(facts, _options(), hwdetect.System(str(tmp_path)))
    assert _choices(result) == {"opencl": "local"}
    assert result["system_packages"] == []
    for package in ("ocl-icd", "ocl-icd-system"):
        assert package in result["conda_packages"]
    for package in ("clblast", "openvino", "level-zero",
                    "intel-compute-runtime"):
        assert not any(package in p for p in result["conda_packages"])
    assert not any("npu" in d.lower() for d in result["drivers"])


def test_route_a_takes_the_loader_from_conda_even_as_root(tmp_path):
    """Root, --yes, route a: the loader from conda-forge too (W375 Q5)."""
    facts = hwdetect.detect(_laptop(tmp_path))
    result = plan.decide(facts, _options(mode="root", prefix="/opt/davinci"),
                         hwdetect.System(str(tmp_path)))
    assert result["route"] == "environment"
    assert _choices(result) == {"opencl": "local"}
    assert result["system_packages"] == []
    assert "ocl-icd" in result["conda_packages"]
    assert result["options"]["link_bin"] == "/usr/local/bin"
    # An explicit flag still decides.
    forced = plan.decide(facts, _options(mode="root", prefix="/opt/davinci",
                                         runtimes={"opencl": "system"}),
                         hwdetect.System(str(tmp_path)))
    assert "ocl-icd-libopencl1" in forced["system_packages"]


def test_present_libraries_are_not_installed_again(tmp_path):
    """A run-time already on the machine is reported, not reinstalled."""
    system = _laptop(tmp_path, libraries=("libOpenCL.so.1", "libclblast.so.1"))
    result = plan.decide(hwdetect.detect(system), _options(), system)
    assert _choices(result) == {"opencl": "present"}
    assert "ocl-icd" not in result["conda_packages"]


def test_flags_choose_per_runtime_and_for_all(tmp_path):
    """--runtimes sets every choice; --runtime NAME=CHOICE one of them."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)
    skipped = plan.decide(facts, _options(runtimes={"*": "skip"}), system)
    assert set(_choices(skipped).values()) == {"skip"}
    assert skipped["conda_packages"] == []
    mixed = plan.decide(facts, _options(runtimes={"*": "local",
                                                  "opencl": "skip"}), system)
    assert _choices(mixed) == {"opencl": "skip"}


def test_the_route_decides_where_an_included_runtime_comes_from(tmp_path):
    """"include" (the question's yes): conda in route a, the system in b/c."""
    system = _ubuntu_2404(tmp_path)
    _pci(tmp_path, "0000:02:00.0", "0x10de", "0x2d18", "0x030000", "nvidia")
    facts = hwdetect.detect(system)
    included = {"opencl": "include"}
    env = plan.decide(facts, _options(runtimes=included), system)
    assert _choices(env) == {"opencl": "local"}
    commands = plan.decide(facts, _options(route="commands",
                                           runtimes=included), system)
    assert _choices(commands) == {"opencl": "system"}


def test_every_compute_device_is_reported_with_its_use(tmp_path):
    """The NPU is shown, with its driver, as detected and not used."""
    facts = hwdetect.detect(_laptop(tmp_path))
    text = plan.render(facts, plan.decide(facts, _options(),
                                          hwdetect.System(str(tmp_path))))
    assert "GeForce RTX 5070" in text
    lines = text.splitlines()
    npu = [i for i, line in enumerate(lines) if line.startswith("npu")]
    assert npu and "intel_vpu" in lines[npu[0]]
    assert "detected; not used by this release" in lines[npu[0] + 1]
    gpu = [i for i, line in enumerate(lines) if "[10de:2d18]" in line
           and line.startswith("gpu")]
    assert "used by a GPU run" in lines[gpu[0] + 1]
    cpu = [i for i, line in enumerate(lines) if line.startswith("cpu ")]
    assert any("C++ route" in lines[i + 1] for i in cpu)


@pytest.mark.parametrize("name, pci, driver, kind, use", [
    ("intel npu", ("0x8086", "0x7d1d", "0x120000"), "intel_vpu", "npu",
     "not used by this release"),
    ("amd xdna", ("0x1022", "0x17f0", "0x118000"), "amdxdna", "npu",
     "not used by this release"),
    ("nvidia without driver", ("0x10de", "0x2d18", "0x030000"), None, "gpu",
     "no compute driver"),
    ("processing accelerator", ("0x1e52", "0x401e", "0x120000"), "tenstorrent",
     "accelerator", "not used by this release"),
    ("co-processor", ("0x8086", "0x4940", "0x0b4000"), "qat_4xxx",
     "accelerator", "not used by this release"),
    ("fpga", ("0x10ee", "0x5004", "0x058000"), "xclmgmt", "fpga",
     "not used by this release"),
    ("virtual display", ("0x1234", "0x1111", "0x030000"), "bochs-drm", "gpu",
     "a display controller only"),
])
def test_each_kind_of_device_is_detected(tmp_path, name, pci, driver, kind,
                                         use):
    """NPUs, accelerators, FPGAs and driverless GPUs: kind, driver, use."""
    system = _machine(tmp_path)
    _pci(tmp_path, "0000:03:00.0", *pci, driver)
    facts = hwdetect.detect(system)
    assert [d["kind"] for d in facts["devices"]] == [kind], name
    inventory = plan.device_inventory(facts)
    assert inventory[0]["kind"] == "cpu"
    assert use in inventory[1]["use"], name
    assert inventory[1]["driver"] == (driver or "")
    # Nothing is offered for a device this release does not use.
    assert plan.decide(facts, _options(), system)["runtimes"] == []


def test_an_integrated_gpu_alone_shares_system_memory(tmp_path):
    """An Intel iGPU: integrated, no VRAM figure, used by a GPU run."""
    system = _machine(tmp_path)
    _pci(tmp_path, "0000:00:02.0", "0x8086", "0x7d67", "0x030000", "i915",
         files={"drm/renderD128/dev": "226:128"})
    facts = hwdetect.detect(system)
    (gpu,) = facts["devices"]
    assert gpu["integrated"] and gpu["vram_gib"] is None
    assert gpu["nodes"] == ["/dev/dri/renderD128"]
    inventory = plan.device_inventory(facts)
    assert "shares system RAM" in inventory[1]["detail"]
    assert list(plan.needed_runtimes(facts)) == ["opencl"]


def test_an_amd_gpu_reports_its_vram(tmp_path):
    """mem_info_vram_total in bytes: 16 GiB, a discrete GPU."""
    system = _machine(tmp_path)
    _pci(tmp_path, "0000:03:00.0", "0x1002", "0x744c", "0x030000", "amdgpu",
         files={"mem_info_vram_total": str(16 << 30)})
    (gpu,) = hwdetect.detect(system)["devices"]
    assert gpu["vram_gib"] == 16.0 and not gpu["integrated"]


def test_a_machine_without_accelerators(tmp_path):
    """Nothing to accelerate: no run-time offered; the report says so."""
    system = _machine(tmp_path)
    facts = hwdetect.detect(system)
    result = plan.decide(facts, _options(), system)
    assert result["runtimes"] == []
    text = plan.render(facts, result)
    assert "runtime   none" in text
    assert "no GPU, NPU or accelerator on the PCI bus" in text


def test_the_cpu_topology_caches_and_quota_are_read(tmp_path):
    """Two sockets of two cores with two threads each; caches; a quota."""
    system = _machine(tmp_path)
    rows = []
    for number, (package, core) in enumerate(
            [(0, 0), (0, 0), (0, 1), (0, 1), (1, 0), (1, 0), (1, 1), (1, 1)]):
        rows.append("processor : %d\nphysical id : %d\ncore id : %d\n"
                    "model name : Xeon\nflags : avx512f avx512bw avx512vl "
                    "avx2 fma bmi2 sse4_2 popcnt hypervisor\n"
                    % (number, package, core))
    _write(tmp_path, "/proc/cpuinfo", "\n".join(rows))
    cache = "/sys/devices/system/cpu/cpu0/cache/"
    for index, (level, kind, size) in enumerate(
            [("1", "Data", "32K"), ("1", "Instruction", "32K"),
             ("2", "Unified", "4096K"), ("3", "Unified", "16384K")]):
        _write(tmp_path, cache + "index%d/level" % index, level)
        _write(tmp_path, cache + "index%d/type" % index, kind)
        _write(tmp_path, cache + "index%d/size" % index, size)
    _write(tmp_path, "/sys/devices/system/node/node0/cpulist", "0-3")
    _write(tmp_path, "/sys/devices/system/node/node1/cpulist", "4-7")
    _write(tmp_path, "/proc/self/cgroup", "0::/user.slice/job.scope\n")
    _write(tmp_path, "/sys/fs/cgroup/user.slice/job.scope/cpu.max",
           "400000 100000")
    _write(tmp_path, "/_commands/systemd-detect-virt", "kvm")
    facts = hwdetect.detect(system)
    cpu = facts["cpu"]
    assert (cpu["threads"], cpu["physical_cores"], cpu["sockets"]) == (8, 4, 2)
    assert cpu["numa_nodes"] == 2 and cpu["level"] == "x86-64-v4"
    assert cpu["caches_kib"] == {"L1d": 32, "L2": 4096, "L3": 16384}
    assert cpu["quota_cpus"] == 4.0 and cpu["max_mhz"] is None
    assert facts["virtualization"]["vm"] == "kvm"
    assert not facts["how"]["cpu.caches_kib"]["reliable"]
    assert "not exposed" in facts["how"]["cpu.frequency"]["note"]
    # The quota bounds the compilers like the affinity does.
    assert plan.build_jobs(facts) == 4


DMIDECODE = """Handle 0x0040, DMI type 17, 92 bytes
Memory Device
\tSize: 32 GB
\tLocator: DIMM 0
\tBank Locator: CHANNEL A
\tType: DDR5
\tSpeed: 5600 MT/s
\tConfigured Memory Speed: 5200 MT/s

Handle 0x0041, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tLocator: DIMM 1
\tBank Locator: CHANNEL A

Handle 0x0042, DMI type 17, 92 bytes
Memory Device
\tSize: 32 GB
\tLocator: DIMM 0
\tBank Locator: CHANNEL B
\tType: DDR5
\tSpeed: 5600 MT/s
\tConfigured Memory Speed: 5200 MT/s
"""


def test_memory_modules_need_root(tmp_path):
    """dmidecode is read as root only; as a user the modules are unknown."""
    root = _machine(tmp_path / "root", euid=0)
    _write(tmp_path / "root", "/_commands/dmidecode", DMIDECODE)
    _write(tmp_path / "root", "/proc/meminfo", "MemTotal: 67108864 kB\n"
           "MemAvailable: 60000000 kB\nHugePages_Total: 16\n"
           "Hugepagesize: 2048 kB\n")
    _write(tmp_path / "root", "/sys/kernel/mm/transparent_hugepage/enabled",
           "always [madvise] never")
    memory = hwdetect.detect(root)["memory"]
    assert memory["modules"] == {"count": 2, "type": "DDR5", "speed_mts": 5200,
                                 "rated_mts": 5600, "channels": 2}
    assert memory["hugepages"] == {"count": 16, "size_kib": 2048,
                                   "transparent": "madvise"}
    user = _machine(tmp_path / "user")
    _write(tmp_path / "user", "/_commands/dmidecode", DMIDECODE)
    facts = hwdetect.detect(user)
    assert facts["memory"]["modules"] is None
    assert facts["how"]["memory.modules"]["root"]
    assert "needs root" in facts["how"]["memory.modules"]["note"]


def _block(root, name, devnum, rotational, partition=None):
    """A block device (and optionally its partition) under /sys.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    name : str
        The disk (``nvme0n1``, ``sda``, ``vda``).
    devnum : str
        ``major:minor`` of the disk, or of the partition when given.
    rotational : str
        ``"0"`` or ``"1"``.
    partition : str or None
        The partition name.
    """
    disk = root / "sys/devices/pci0000:00/block" / name
    (disk / "queue").mkdir(parents=True, exist_ok=True)
    (disk / "queue" / "rotational").write_text(rotational)
    target = disk
    if partition:
        target = disk / partition
        target.mkdir()
        (target / "partition").write_text("1")
    (root / "sys/dev/block").mkdir(parents=True, exist_ok=True)
    os.symlink(str(target), str(root / "sys/dev/block" / devnum))
    (root / "sys/block").mkdir(parents=True, exist_ok=True)
    if not (root / "sys/block" / name).exists():
        os.symlink(str(disk), str(root / "sys/block" / name))


def test_the_storage_behind_each_folder(tmp_path):
    """NVMe root, a tmpfs /tmp, an NFS home; a virtio disk is unreliable."""
    system = _machine(tmp_path)
    _block(tmp_path, "nvme0n1", "259:1", "0", partition="nvme0n1p1")
    _write(tmp_path, "/proc/self/mountinfo", "\n".join([
        "1 0 259:1 / / rw - ext4 /dev/nvme0n1p1 rw",
        "2 1 0:30 / /tmp rw - tmpfs tmpfs rw",
        "3 1 0:40 / /home rw - nfs4 srv:/home rw"]))
    (tmp_path / "opt").mkdir()
    (tmp_path / "tmp").mkdir()
    (tmp_path / "home" / "u").mkdir(parents=True)
    storage = hwdetect.detect_storage(system, {
        "prefix": "/opt/davinci", "tmp": "/tmp", "home": "/home/u"})
    assert (storage["prefix"]["kind"], storage["prefix"]["fs"]) == \
        ("NVMe SSD", "ext4")
    assert storage["prefix"]["mount"] == "/"
    assert storage["tmp"]["kind"].startswith("RAM (tmpfs)")
    assert storage["home"]["kind"] == "network (nfs4)"
    vm = _machine(tmp_path / "vm")
    _block(tmp_path / "vm", "vda", "252:1", "1", partition="vda1")
    _write(tmp_path / "vm", "/proc/self/mountinfo",
           "1 0 252:1 / / rw - ext4 /dev/vda1 rw")
    (tmp_path / "vm" / "opt").mkdir()
    virtio = hwdetect.detect_storage(vm, {"prefix": "/opt"}, virtual=True)
    assert virtio["prefix"]["kind"].startswith("virtio disk")
    assert virtio["prefix"]["reliable"] is False


def test_the_storage_probe_is_bounded_and_cleans_up(tmp_path):
    """A few MB written, read back and deleted; numbers, not an error."""
    result = hwdetect.probe_storage({"here": str(tmp_path)}, megabytes=8,
                                    seconds=2.0)
    assert result["here"]["bytes"] <= 8 << 20
    assert result["here"]["write_mbs"] > 0 and result["here"]["read_mbs"] > 0
    assert os.listdir(str(tmp_path)) == []


def test_an_old_glibc_builds_from_source_or_says_why_not(tmp_path):
    """glibc 2.17 takes no manylinux_2_28 wheel."""
    system = _machine(tmp_path, glibc="2.17")
    facts = hwdetect.detect(system)
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    (wheelhouse / "davinci-1.0.0-cp312-cp312-manylinux_2_28_x86_64.whl"
     ).write_text("")
    without = plan.decide(facts, _options(wheelhouse=str(wheelhouse)), system)
    assert without["engine"]["kind"] == "source"
    assert without["problems"]
    built = plan.decide(facts, _options(wheelhouse=str(wheelhouse),
                                        source=_source(tmp_path)), system)
    assert built["problems"] == []
    assert "cxx-compiler" in built["conda_packages"]


def test_a_matching_wheel_is_taken(tmp_path):
    """glibc 2.39 and cp311 / cp312 wheels: the newest, Python 3.12."""
    system = _machine(tmp_path)
    facts = hwdetect.detect(system)
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    for tag in ("cp311", "cp312"):
        (wheelhouse / ("davinci-1.0.0-%s-%s-manylinux_2_28_x86_64.whl"
                       % (tag, tag))).write_text("")
    result = plan.decide(facts, _options(wheelhouse=str(wheelhouse)), system)
    assert result["environment"]["python_version"] == "3.12"
    assert result["engine"]["kind"] == "wheel"
    assert result["engine"]["path"].endswith("cp312-manylinux_2_28_x86_64.whl")
    assert "cxx-compiler" not in result["conda_packages"]


def test_route_a_takes_the_newest_python_the_engine_supports(tmp_path):
    """No wheel and no --python: 3.14, and conda-forge's compilers."""
    system = _machine(tmp_path)
    result = plan.decide(hwdetect.detect(system),
                         _options(source=_source(tmp_path)), system)
    assert result["environment"] == {"kind": "conda", "python_version": "3.14",
                                     "python_path": ""}
    assert result["conda_packages"][:2] == ["cxx-compiler", "zlib"]
    rows = {r["setting"]: r for r in result["decisions"]}
    assert rows["build target"]["value"] == "-march=native"
    assert "x86-64-v3" in rows["build target"]["fact"]
    assert "estimate" in rows["compilers at once"]["rule"]


def test_ubuntu_2404_takes_the_newest_released_compiler_and_python(tmp_path):
    """g++-14 over g++ 13 and the g++-16 snapshot; Python 3.12 whole."""
    system = _ubuntu_2404(tmp_path)
    result = plan.decide(hwdetect.detect(system),
                         _options(route="commands", source=_source(tmp_path)),
                         system)
    sysplan = result["system"]
    assert sysplan["choice"]["compiler"]["packages"] == ["g++-14"]
    assert sysplan["choice"]["compiler"]["cxx"] == "g++-14"
    # 3.13 has no -dev / -venv here, so 3.12 is the newest whole Python.
    assert sysplan["choice"]["python"]["packages"] == [
        "python3.12", "python3.12-dev", "python3.12-venv"]
    assert result["environment"]["python_path"] == "/usr/bin/python3.12"
    # python3.12 is installed; the rest is missing and named.
    assert sysplan["missing"] == ["g++-14", "zlib1g-dev", "python3.12-dev",
                                  "python3.12-venv"]
    assert sysplan["install"] == ("apt-get install -y --no-install-recommends "
                                  "g++-14 zlib1g-dev python3.12-dev "
                                  "python3.12-venv")
    assert result["problems"] == []
    assert result["options"]["prefix"] == "/home/u/davinci"
    variables = _shell(plan.shell_lines(result))
    assert variables["BUILD_CXX"] == "g++-14"
    assert variables["BUILD_CC"] == "gcc-14"
    assert variables["MISSING_PKGS"].split()[0] == "g++-14"


def test_route_b_installs_into_opt_with_links(tmp_path):
    """Route system: root, /opt/davinci, /usr/local/bin, wherever it runs."""
    system = _ubuntu_2404(tmp_path)
    result = plan.decide(hwdetect.detect(system), _options(
        route="system", prefix="", source=_source(tmp_path)), system)
    assert result["options"]["mode"] == "root"
    assert result["options"]["prefix"] == "/opt/davinci"
    assert result["options"]["link_bin"] == "/usr/local/bin"


def test_a_clone_in_the_home_folder_is_never_the_environment(
        tmp_path, monkeypatch):
    """~/davinci is the checkout: the environment goes to ~/davinci-env."""
    home = tmp_path / "home"
    checkout = home / "davinci"
    (checkout / "python").mkdir(parents=True)
    (checkout / "python" / "setup.py").write_text("")
    monkeypatch.setenv("HOME", str(home))
    system = _machine(tmp_path / "root")
    facts = hwdetect.detect(system)
    result = plan.decide(facts, _options(prefix="", source=str(checkout)),
                         system)
    assert result["options"]["prefix"] == str(home / "davinci-env")
    assert result["problems"] == []
    inside = plan.decide(facts, _options(prefix=str(checkout / "env"),
                                         source=str(checkout)), system)
    assert "is the engine checkout or inside it" in inside["problems"][0]


def test_without_package_lists_the_plan_says_what_it_cannot_know(tmp_path):
    """A fresh image: apt has no lists; nothing is guessed."""
    system = _machine(tmp_path)
    result = plan.decide(hwdetect.detect(system), _options(
        route="commands", source=_source(tmp_path)), system)
    sysplan = result["system"]
    assert sysplan["metadata"]["known"] is False
    assert "apt-get update" in sysplan["metadata"]["notes"][0]
    assert result["problems"] == []
    text = plan.render(hwdetect.detect(system), result)
    assert "UNKNOWN: apt has no package lists" in text
    variables = _shell(plan.shell_lines(result))
    assert variables["META_KNOWN"] == "0"
    assert variables["REFRESH_CMD"] == "apt-get update"


def test_an_old_ubuntu_says_what_is_missing_and_what_would_work(tmp_path):
    """20.04: GCC 10 and Python 3.9 at most; the PPAs give 13 and 3.12."""
    system = _ubuntu_2004(tmp_path)
    facts = hwdetect.detect(system)
    enabled = plan.decide(facts, _options(route="commands",
                                          source=_source(tmp_path)), system)
    problems = " ".join(enabled["problems"])
    assert "no C++20 compiler (GCC 11 or newer)" in problems
    assert "g++-10" in problems
    assert "no Python 3.10-3.14" in problems
    lines = []
    replies = iter(["a", "y"])
    plan.ask_questions(facts, _options(), system, ask=lambda _: next(replies),
                       say=lines.append)
    assert any("recommended: a" in line for line in lines)
    wider = plan.decide(facts, _options(route="commands", sources="thirdparty",
                                        source=_source(tmp_path)), system)
    assert wider["problems"] == []
    sysplan = wider["system"]
    assert sysplan["choice"]["compiler"]["packages"] == ["g++-13"]
    assert sysplan["choice"]["python"]["version"] == "3.12"
    names = [e["name"] for e in sysplan["extras"]]
    assert names == ["PPA deadsnakes/ppa (Python versions)",
                     "PPA ubuntu-toolchain-r/test (GCC versions)"]
    variables = _shell(plan.shell_lines(wider))
    assert "add-apt-repository -y ppa:deadsnakes/ppa" in variables["REPO_CMDS"]


def test_unreadable_extra_repositories_are_unknown_not_refused(tmp_path):
    """20.04 with the PPAs unreachable: their packages are unknown, so route
    c prints the commands to enable them and route b plans again after."""
    system = _ubuntu_2004(tmp_path)
    (tmp_path / "_commands" / "apt-cache@private").unlink()
    result = plan.decide(hwdetect.detect(system), _options(
        route="commands", sources="thirdparty", source=_source(tmp_path)),
        system)
    assert result["problems"] == []
    assert result["system"]["metadata"]["known"] is False
    assert "once they are enabled" in result["system"]["metadata"]["notes"][-1]
    variables = _shell(plan.shell_lines(result))
    assert variables["META_KNOWN"] == "0"
    assert "ppa:deadsnakes/ppa" in variables["REPO_CMDS"]
    enabled = plan.decide(hwdetect.detect(system), _options(
        route="commands", source=_source(tmp_path)), system)
    assert enabled["problems"], "the enabled level alone is still refused"


def test_the_report_shows_every_route_and_source(tmp_path):
    """--report: route a's conda packages and b/c per package source."""
    system = _ubuntu_2004(tmp_path)
    facts = hwdetect.detect(system)
    text = plan.render_report(facts, _options(source=_source(tmp_path)),
                              system)
    assert "(a) environment" in text and "cxx-compiler" in text
    assert "MISSING: no C++20 compiler" in text
    assert "adds PPA deadsnakes/ppa" in text
    assert "compiler g++-13 13.1.0" in text
    assert "== recorded, not used to decide anything in this release" in text


def test_debian_backports_are_third_party(tmp_path):
    """Debian: nothing official to add; backports at the third level."""
    system = _machine(tmp_path, os_release='ID=debian\nVERSION_ID="12"\n'
                      'VERSION_CODENAME=bookworm\nPRETTY_NAME="Debian 12"\n')
    dist = pkgs.distro(hwdetect.detect(system), system)
    assert pkgs.extra_repositories(dist, "official", system) == []
    (backports,) = pkgs.extra_repositories(dist, "thirdparty", system)
    assert backports["name"] == "Debian bookworm-backports"
    assert "bookworm-backports main" in backports["commands"][0]
    assert "/etc/apt/sources.list.d/davinci-backports.list" in \
        backports["commands"][0]


def test_an_archived_debian_takes_backports_from_its_own_mirror(tmp_path):
    """Debian 11 after its support: archive.debian.org, backports too."""
    system = _machine(tmp_path, os_release='ID=debian\nVERSION_ID="11"\n'
                      'VERSION_CODENAME=bullseye\nPRETTY_NAME="Debian 11"\n')
    _write(tmp_path, "/etc/apt/sources.list",
           "deb http://archive.debian.org/debian bullseye main\n"
           "deb http://archive.debian.org/debian-security bullseye-security "
           "main\n")
    dist = pkgs.distro(hwdetect.detect(system), system)
    (backports,) = pkgs.extra_repositories(dist, "thirdparty", system)
    assert "deb http://archive.debian.org/debian bullseye-backports main" \
        in backports["commands"][0]


def test_ubuntu_without_universe_enables_it_at_the_official_level(tmp_path):
    """universe is Ubuntu's official optional repository."""
    system = _machine(tmp_path)
    _write(tmp_path, "/etc/apt/sources.list",
           "deb http://archive.ubuntu.com/ubuntu noble main\n")
    dist = pkgs.distro(hwdetect.detect(system), system)
    (universe,) = pkgs.extra_repositories(dist, "official", system)
    assert universe["commands"][-1] == "add-apt-repository -y universe"


EL9_QUERY = [("gcc-c++", "11.5.0", "appstream"),
             ("gcc-toolset-13-gcc-c++", "13.3.1", "appstream"),
             ("gcc-toolset-14-gcc-c++", "14.2.1", "appstream"),
             ("python3", "3.9.21", "baseos"),
             ("python3-devel", "3.9.21", "appstream"),
             ("python3.11", "3.11.11", "appstream"),
             ("python3.11-devel", "3.11.11", "appstream"),
             ("python3.12", "3.12.9", "appstream"),
             ("python3.12-devel", "3.12.9", "appstream"),
             ("zlib-devel", "1.2.11", "appstream")]


def test_el9_takes_the_newest_gcc_toolset_and_python(tmp_path):
    """AlmaLinux 9: gcc-toolset-14 (enable script) and Python 3.12."""
    system = _dnf(tmp_path, ALMA9, EL9_QUERY,
                  installed="python3|3.9.21\ngcc-c++|11.5.0\n")
    result = plan.decide(hwdetect.detect(system), _options(
        route="commands", source=_source(tmp_path)), system)
    choice = result["system"]["choice"]
    assert choice["compiler"]["packages"] == ["gcc-toolset-14-gcc-c++"]
    assert choice["compiler"]["enable"] == "/opt/rh/gcc-toolset-14/enable"
    assert choice["python"]["packages"] == ["python3.12", "python3.12-devel"]
    assert result["system"]["install"] == (
        "dnf install -y gcc-toolset-14-gcc-c++ zlib-devel python3.12 "
        "python3.12-devel")
    assert _shell(plan.shell_lines(result))["TOOLSET_ENABLE"] == \
        "/opt/rh/gcc-toolset-14/enable"


def test_el_official_sources_enable_crb_and_epel(tmp_path):
    """Alma 9: crb + epel-release; Alma 8: powertools; OL8; UBI 9."""
    repos = {"almalinux-crb.repo": "[crb]\nname=CRB\nenabled=0\n"}
    system = _dnf(tmp_path / "a9", ALMA9, EL9_QUERY, repos=repos)
    dist = pkgs.distro(hwdetect.detect(system), system)
    extras = pkgs.extra_repositories(dist, "official", system)
    commands = [c for e in extras for c in e["commands"]]
    assert "dnf config-manager --set-enabled crb" in commands
    assert "dnf install -y epel-release" in commands
    assert pkgs.extra_repositories(dist, "thirdparty", system) == extras
    alma8 = _dnf(tmp_path / "a8", ALMA9.replace("9.6", "8.10"), EL9_QUERY)
    dist8 = pkgs.distro(hwdetect.detect(alma8), alma8)
    assert "powertools" in pkgs.extra_repositories(
        dist8, "official", alma8)[0]["commands"][1]
    ol8 = _dnf(tmp_path / "ol8", 'ID="ol"\nID_LIKE="fedora"\n'
               'VERSION_ID="8.10"\n', EL9_QUERY)
    commands = [c for e in pkgs.extra_repositories(
        pkgs.distro(hwdetect.detect(ol8), ol8), "official", ol8)
        for c in e["commands"]]
    assert "dnf config-manager --set-enabled ol8_codeready_builder" in commands
    assert "dnf install -y oracle-epel-release-el8" in commands
    ubi = _dnf(tmp_path / "ubi", 'ID="rhel"\nID_LIKE="fedora"\n'
               'VERSION_ID="9.6"\n', EL9_QUERY,
               repos={"ubi.repo": "[ubi-9-baseos-rpms]\nenabled=1\n"})
    (epel,) = pkgs.extra_repositories(pkgs.distro(hwdetect.detect(ubi), ubi),
                                      "official", ubi)
    assert "epel-release-latest-9.noarch.rpm" in epel["commands"][0]
    assert "--repofrompath=davinci-epel," in epel["dnf_args"][0]


def test_el8_with_its_own_gcc_and_python_only_is_refused(tmp_path):
    """GCC 8 and Python 3.6: route c says what is missing."""
    system = _dnf(tmp_path, ALMA9.replace("9.6", "8.10"), [
        ("gcc-c++", "8.5.0", "appstream"), ("python3", "3.6.8", "baseos"),
        ("python3-devel", "3.6.8", "appstream"),
        ("python39", "3.9.20", "appstream"),
        ("zlib-devel", "1.2.11", "baseos")])
    result = plan.decide(hwdetect.detect(system), _options(
        route="commands", source=_source(tmp_path)), system)
    assert any("gcc-c++ 8.5.0" in p for p in result["problems"])
    assert any("no Python 3.10-3.14" in p for p in result["problems"])


def test_fedora_takes_its_default_python_when_it_is_the_newest(tmp_path):
    """Fedora: python3 (3.14) + python3-devel, gcc-c++ 15."""
    system = _dnf(tmp_path, 'ID=fedora\nVERSION_ID=43\n', [
        ("gcc-c++", "15.2.1", "updates"), ("python3", "3.14.0", "fedora"),
        ("python3-devel", "3.14.0", "fedora"),
        ("python3.13", "3.13.9", "updates"),
        ("python3.13-devel", "3.13.9", "updates"),
        ("zlib-ng-compat-devel", "2.2.5", "fedora")])
    sysplan = plan.decide(hwdetect.detect(system), _options(
        route="system", source=_source(tmp_path)), system)["system"]
    choice = sysplan["choice"]
    assert choice["compiler"]["packages"] == ["gcc-c++"]
    assert choice["python"]["packages"] == ["python3", "python3-devel"]
    assert choice["python"]["exe"] == "python3.14"
    # zlib-devel is only provided there: the real package is named, so an
    # installed one is seen as installed.
    assert choice["zlib"] == ["zlib-ng-compat-devel"]
    assert "zlib-ng-compat-devel" in sysplan["install"]


def test_a_newer_default_python_than_supported_takes_the_newest_supported(
        tmp_path):
    """python3 is 3.15: the planner takes python3.14 + python3.14-devel."""
    system = _dnf(tmp_path, 'ID=fedora\nVERSION_ID=45\n', [
        ("gcc-c++", "16.1.1", "fedora"), ("python3", "3.15.0", "fedora"),
        ("python3-devel", "3.15.0", "fedora"),
        ("python3.14", "3.14.2", "fedora"),
        ("python3.14-devel", "3.14.2", "fedora")])
    choice = plan.decide(hwdetect.detect(system), _options(
        route="system", source=_source(tmp_path)), system)["system"]["choice"]
    assert choice["python"]["packages"] == ["python3.14", "python3.14-devel"]


def test_an_unsupported_package_manager_points_to_route_a(tmp_path):
    """zypper: routes b and c are not offered here."""
    system = _machine(tmp_path, manager="zypper")
    result = plan.decide(hwdetect.detect(system), _options(
        route="commands", source=_source(tmp_path)), system)
    assert "environment route" in result["problems"][0]


def test_the_apt_policy_parser_reads_installed_candidate_and_origin():
    """One package installed from the archive; one with no candidate."""
    text = _policy({"g++-14": ("14.2.0-4", "14.2.0-4", NOBLE),
                    "g++-15": (None, None, NOBLE)})
    parsed = pkgs.parse_apt_policy(text)
    assert parsed["g++-14"] == {
        "installed": "14.2.0-4", "candidate": "14.2.0-4",
        "origin": "archive.ubuntu.com/ubuntu noble-updates/universe"}
    assert parsed["g++-15"]["candidate"] is None


def test_the_dnf_parser_keeps_the_newest_and_the_installed():
    """Two versions of one package: the newer; rpm -qa sets installed."""
    parsed = pkgs.parse_dnf_query(
        "gcc-c++|11.4.1|appstream\ngcc-c++|11.5.0|appstream\n\n",
        "gcc-c++|11.4.1\nbash|5.1\n")
    assert parsed == {"gcc-c++": {"installed": "11.4.1",
                                  "candidate": "11.5.0",
                                  "origin": "appstream"}}


def test_a_config_round_trips_and_carries_the_devices(tmp_path):
    """Saved answers read back; the device inventory rides as comments."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)
    result = plan.decide(facts, _options(runtimes={"opencl": "skip"}), system)
    path = tmp_path / "conf" / "install.conf"
    plan.write_config(str(path), plan.answers_of(result), result["devices"])
    text = path.read_text()
    assert "# replay: ./install.sh --yes --config" in text
    assert "#   npu: Intel" in text
    answers = plan.read_config(str(path))
    assert answers == {"route": "environment", "opencl": "skip",
                       "prefix": "/home/u/davinci", "march": "native"}


@pytest.mark.parametrize("line, why", [
    ("colour = blue", "unknown key"),
    ("route = sideways", "must be one of"),
    ("prefix = $(touch /tmp/x)", "one word without"),
    ("prefix = /a b", "one word without"),
    ("route environment", "not 'key = value'"),
])
def test_a_bad_config_is_refused_and_never_run(tmp_path, line, why):
    """A config is parsed, never executed: every bad line names itself."""
    path = tmp_path / "bad.conf"
    path.write_text("# a comment\n\n%s\n" % line)
    with pytest.raises(plan.ConfigError, match=why) as caught:
        plan.read_config(str(path))
    assert "line 3" in str(caught.value)


def test_the_questions_force_a_route_and_ask_the_sources(tmp_path):
    """No default route: a blank is asked again; b as a user is refused."""
    system = _ubuntu_2404(tmp_path)
    _pci(tmp_path, "0000:02:00.0", "0x10de", "0x2d18", "0x030000", "nvidia")
    facts = hwdetect.detect(system)
    replies = iter(["", "b", "c", "", "n"])
    lines = []
    options = plan.ask_questions(facts, _options(), system,
                                 ask=lambda _: next(replies),
                                 say=lines.append)
    assert options["route"] == "commands"
    assert options["sources"] == "enabled"
    assert options["runtimes"] == {"opencl": "skip"}
    assert any("please answer one of" in line for line in lines)
    assert any("run it as root" in line for line in lines)
    assert any("g++-14" in line and "a, b and c all work" in line
               for line in lines)


def test_answered_questions_are_not_asked_again(tmp_path):
    """A config that fixes route, sources and the run-time asks nothing."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)

    def refuse(prompt):
        raise AssertionError("asked: " + prompt)

    options = plan.ask_questions(facts, _options(
        route="commands", sources="official", runtimes={"opencl": "include"},
        answered=["route", "sources", "opencl"]), system, ask=refuse,
        say=lambda _: None)
    assert options["route"] == "commands"


def _shell(text):
    """The variables of ``shell_lines`` as install.sh would read them.

    Parameters
    ----------
    text : str
        ``plan.shell_lines`` output.

    Returns
    -------
    dict
        Name -> value (an array's items joined by newlines).
    """
    values = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if value.startswith("(") and value.endswith(")"):
            values[key] = "\n".join(shlex.split(value[1:-1]))
        else:
            values[key] = shlex.split(value)[0] if value else ""
    return values


def test_the_shell_variables_read_back(tmp_path):
    """install.sh sources the variables: quoting survives every value."""
    system = _laptop(tmp_path)
    variables = _shell(plan.shell_lines(plan.decide(
        hwdetect.detect(system), _options(), system)))
    assert variables["ENV_KIND"] == "conda"
    assert variables["ROUTE"] == "environment"
    assert variables["MARCH"] == "native"
    assert "ocl-icd" in variables["CONDA_PKGS"].split()


def test_the_profile_records_devices_decisions_and_the_engine(tmp_path):
    """machine-profile.json: answers, devices, decisions, engine picks."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)
    result = plan.decide(facts, _options(source=_source(tmp_path)), system)
    path = tmp_path / "machine-profile.json"
    plan.write_profile(str(path), facts, result, {"threads": 14})
    profile = json.loads(path.read_text())
    assert profile["engine"] == {"threads": 14}
    assert [d["kind"] for d in profile["devices"]] == ["cpu", "gpu", "npu",
                                                       "gpu"]
    assert any(r["setting"] == "build target" for r in profile["decisions"])
    assert profile["facts"]["how"]["memory.modules"]["root"] is True


def test_no_accelerator_proposes_gpu_off_and_yes_only_records_it(tmp_path):
    """W375 Q3: without a GPU, DAVINCI_GPU=off is proposed; --yes applies
    nothing; an accepted answer (or the config key) applies it."""
    system = _machine(tmp_path)
    facts = hwdetect.detect(system)
    proposed = plan.decide(facts, _options(), system)
    (gpu,) = proposed["engine_defaults"]
    assert (gpu["env"], gpu["value"], gpu["applied"]) == \
        ("DAVINCI_GPU", "off", False)
    assert "proposed, not applied" in plan.render(facts, proposed)
    assert _shell(plan.shell_lines(proposed))["ENGINE_ENV"] == ""
    accepted = plan.decide(facts, _options(engine_gpu="off"), system)
    assert _shell(plan.shell_lines(accepted))["ENGINE_ENV"] == \
        "DAVINCI_GPU=off"
    assert plan.answers_of(accepted)["engine_gpu"] == "off"
    with_gpus = plan.decide(hwdetect.detect(_laptop(tmp_path / "l")),
                            _options(), hwdetect.System(str(tmp_path / "l")))
    assert with_gpus["engine_defaults"] == []


def test_a_ram_tmp_proposes_a_temporary_folder_on_disk(tmp_path):
    """W375 Q3: /tmp on tmpfs and the prefix on a disk: TMPDIR=<prefix>/tmp."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)
    facts["storage"] = {"tmp": {"path": "/tmp", "kind": "RAM (tmpfs): x"},
                        "prefix": {"path": "/home/u/davinci",
                                   "kind": "NVMe SSD"}}
    result = plan.decide(facts, _options(engine_tmp="/scratch/t"), system)
    (tmp,) = result["engine_defaults"]
    assert (tmp["env"], tmp["value"], tmp["applied"]) == \
        ("TMPDIR", "/scratch/t", True)
    default = plan.decide(facts, _options(), system)["engine_defaults"][0]
    assert default["value"] == "/home/u/davinci/tmp"
    assert not default["applied"]


def test_the_defaults_are_asked_one_by_one(tmp_path):
    """In a terminal each proposed default is asked; n keeps the engine's."""
    system = _machine(tmp_path)
    facts = hwdetect.detect(system)
    lines = []
    replies = iter(["a", ""])
    options = plan.ask_questions(facts, _options(), system,
                                 ask=lambda _: next(replies), say=lines.append)
    assert options["engine_gpu"] == "off"
    assert any("DAVINCI_GPU=off" in line for line in lines)
    replies = iter(["a", "n"])
    options = plan.ask_questions(facts, _options(), system,
                                 ask=lambda _: next(replies), say=lines.append)
    assert options["engine_gpu"] == "auto"
    replayed = plan.ask_questions(facts, _options(
        route="environment", engine_gpu="off",
        answered=["route", "engine_gpu"]), system,
        ask=lambda prompt: pytest.fail("asked: " + prompt), say=lines.append)
    assert replayed["engine_gpu"] == "off"


def test_the_preload_sets_the_accepted_defaults(tmp_path):
    """The defaults go in with os.environ.setdefault: the environment wins."""
    site = tmp_path / "site"
    site.mkdir()
    plan.write_preload(str(tmp_path / "env"), str(site),
                       ["DAVINCI_GPU=off", "TMPDIR=/scratch/t"])
    body = (site / "_davinci_runtime.py").read_text()
    assert "os.environ.setdefault(_name, _value)" in body
    assert "('DAVINCI_GPU', 'off')" in body and "('TMPDIR', '/scratch/t')" \
        in body


def test_a_config_with_engine_defaults_round_trips(tmp_path):
    """engine_gpu = off|auto and engine_tmp = a folder are config keys."""
    path = tmp_path / "c.conf"
    plan.write_config(str(path), {"route": "environment", "engine_gpu": "off",
                                  "engine_tmp": "/scratch/t"})
    assert plan.read_config(str(path))["engine_tmp"] == "/scratch/t"
    path.write_text("engine_gpu = maybe\n")
    with pytest.raises(plan.ConfigError, match="engine_gpu must be one of"):
        plan.read_config(str(path))


def test_route_b_names_its_repositories_and_their_undo(tmp_path):
    """W375 Q4: what route b would enable, by name, with the undo command."""
    system = _ubuntu_2004(tmp_path)
    result = plan.decide(hwdetect.detect(system), _options(
        route="system", sources="thirdparty", source=_source(tmp_path)),
        system)
    variables = _shell(plan.shell_lines(result))
    assert variables["REPO_NAMES"].splitlines() == [
        "PPA deadsnakes/ppa (Python versions)",
        "PPA ubuntu-toolchain-r/test (GCC versions)"]
    assert variables["REPO_UNDO"].splitlines() == [
        "add-apt-repository -y --remove ppa:deadsnakes/ppa",
        "add-apt-repository -y --remove ppa:ubuntu-toolchain-r/test"]
    alma = _dnf(tmp_path / "a9", ALMA9, EL9_QUERY,
                repos={"almalinux-crb.repo": "[crb]\nenabled=0\n"})
    extras = pkgs.extra_repositories(pkgs.distro(hwdetect.detect(alma), alma),
                                     "official", alma)
    assert [e["undo"] for e in extras] == [
        "dnf config-manager --set-disabled crb", "dnf remove -y epel-release"]


def _snapshot(path, files, packages):
    """Write a snapshot like install.sh's.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    files : dict
        Repository file -> sha256.
    packages : iterable of str
        Installed packages.

    Returns
    -------
    str
        The path.
    """
    path.write_text("".join("file %s %s\n" % (h, f) for f, h in files.items())
                    + "".join("pkg %s\n" % p for p in packages))
    return str(path)


def test_a_refused_route_b_says_what_it_changed_and_how_to_undo(tmp_path):
    """W375 Q4: added and changed repository files, the packages installed,
    the undo commands (the repositories', then the packages')."""
    system = _ubuntu_2004(tmp_path)
    result = plan.decide(hwdetect.detect(system), _options(
        route="system", sources="thirdparty", source=_source(tmp_path)),
        system)
    before = plan.read_snapshot(_snapshot(
        tmp_path / "b.txt", {"/etc/apt/sources.list": "aa"}, ["bash", "git"]))
    after = plan.read_snapshot(_snapshot(
        tmp_path / "a.txt", {"/etc/apt/sources.list": "ab",
                             "/etc/apt/sources.list.d/deadsnakes.list": "cc"},
        ["bash", "git", "software-properties-common", "python3-dbus"]))
    lines = plan.change_report(before, after, result)
    text = "\n".join(lines)
    assert "repository files added: /etc/apt/sources.list.d/deadsnakes.list" \
        in text
    assert "repository files changed: /etc/apt/sources.list" in text
    assert "packages installed: python3-dbus software-properties-common" in text
    assert lines[-4:] == [
        "  add-apt-repository -y --remove ppa:deadsnakes/ppa",
        "  add-apt-repository -y --remove ppa:ubuntu-toolchain-r/test",
        "  apt-get remove -y python3-dbus software-properties-common",
        "  apt-get update"]
    assert plan.change_report(before, before, result)[-1] == "  nothing"


def test_the_preload_lists_only_libraries_in_the_environment(tmp_path):
    """The start-up preload names the environment's libraries, no others."""
    lib = tmp_path / "env" / "lib"
    lib.mkdir(parents=True)
    (lib / "libOpenCL.so.1").write_text("")
    site = tmp_path / "site"
    site.mkdir()
    paths = plan.write_preload(str(tmp_path / "env"), str(site))
    assert paths == [str(lib / "libOpenCL.so.1")]
    assert (site / "davinci_runtime.pth").read_text() == \
        "import _davinci_runtime\n"
    preload = (site / "_davinci_runtime.py").read_text()
    assert str(lib / "libOpenCL.so.1") in preload


def _memory_machine(root, cgroup, files):
    """A fake machine with 64 GiB of which 60 are free, a cgroup line and cgroup files.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    cgroup : str
        The content of /proc/self/cgroup.
    files : dict
        Machine path -> content of the cgroup's memory files.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    _write(root, "/proc/meminfo", "MemTotal: 67108864 kB\nMemAvailable: 62914560 kB\n")
    _write(root, "/proc/self/cgroup", cgroup)
    for path, text in files.items():
        _write(root, path, text)
    return hwdetect.System(str(root))


def test_a_cgroup_v2_limit_bounds_the_memory_a_build_may_use(tmp_path):
    """A 12 GiB scope holding 2 GiB: 10 GiB left, the tightest of the group and its parents."""
    gib = 1 << 30
    system = _memory_machine(tmp_path, "0::/user.slice/job.scope\n", {
        "/sys/fs/cgroup/user.slice/job.scope/memory.max": str(12 * gib),
        "/sys/fs/cgroup/user.slice/job.scope/memory.current": str(2 * gib),
        "/sys/fs/cgroup/user.slice/memory.max": "max",
        "/sys/fs/cgroup/memory.max": "max"})
    memory = hwdetect.detect_memory(system)
    assert memory["available_gib"] == 60.0
    assert memory["limit_gib"] == 10.0
    facts = {"memory": memory, "cpu": {"threads": 48, "usable_threads": 48}}
    assert plan.build_jobs(facts) == 6
    # A 4 GiB container (3.5 GiB left): one compiler, not the two that were
    # OOM-killed there.
    small = {"memory": dict(memory, limit_gib=3.5), "cpu": {"threads": 4}}
    assert plan.build_jobs(small) == 1


def test_a_cgroup_v1_limit_bounds_the_memory_and_no_limit_reads_none(tmp_path):
    """v1: limit_in_bytes minus usage; a group with no limit (v2 'max' everywhere) gives None."""
    gib = 1 << 30
    v1 = _memory_machine(tmp_path / "v1", "4:memory:/docker/abc\n", {
        "/sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes": str(4 * gib),
        "/sys/fs/cgroup/memory/docker/abc/memory.usage_in_bytes": str(gib)})
    assert hwdetect.detect_memory(v1)["limit_gib"] == 3.0
    free = _memory_machine(tmp_path / "v2", "0::/\n", {"/sys/fs/cgroup/memory.max": "max"})
    memory = hwdetect.detect_memory(free)
    assert memory["limit_gib"] is None
    assert plan.build_jobs({"memory": memory, "cpu": {"threads": 8}}) == 8


def _sized(root, total_gib, cgroup_gib=None):
    """A fake machine with a memory total and, optionally, a cgroup limit.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    total_gib : float
        MemTotal.
    cgroup_gib : float or None
        The container's memory.max.

    Returns
    -------
    hwdetect.System
        The machine.
    """
    system = _machine(root)
    kib = int(total_gib * (1 << 20))
    _write(root, "/proc/meminfo", "MemTotal: %d kB\nMemAvailable: %d kB\n"
           % (kib, kib // 2))
    if cgroup_gib is not None:
        _write(root, "/proc/self/cgroup", "0::/docker/abc\n")
        _write(root, "/sys/fs/cgroup/docker/abc/memory.max",
               str(int(cgroup_gib * (1 << 30))))
        _write(root, "/sys/fs/cgroup/docker/abc/memory.current", str(1 << 28))
    return system


@pytest.mark.parametrize("total, cgroup, stops", [
    (4.0, None, True), (5.9, None, True), (6.0, None, False),
    (64.0, 4.0, True), (64.0, 6.0, False), (64.0, None, False)])
def test_a_source_build_stops_below_6_gib(tmp_path, total, cgroup, stops):
    """The machine's total or its cgroup limit, whichever is smaller: below
    6 GiB a source build stops before it starts (one compile of the kernel
    module was killed in 4 GiB); --report and --dry-run say the same."""
    system = _sized(tmp_path, total, cgroup)
    facts = hwdetect.detect(system)
    result = plan.decide(facts, _options(source=_source(tmp_path)), system)
    memory = [p for p in result["problems"] if "at least 6 GiB" in p]
    assert bool(memory) == stops
    if stops:
        assert "gets %.1f GiB here" % min(total, cgroup or total) in memory[0]
        assert "release bundle" in memory[0]
        if cgroup is not None:
            assert "container) allows %.1f GiB" % cgroup in memory[0]
        assert "PROBLEM   a source build needs at least 6 GiB" in \
            plan.render(facts, result)
        assert "PROBLEM   a source build needs at least 6 GiB" in \
            plan.render_report(facts, _options(source=_source(tmp_path)),
                               system)
        assert "at least 6 GiB" in _shell(plan.shell_lines(result))["PROBLEMS"]


def test_little_memory_suggests_the_bundled_wheel(tmp_path):
    """4 GiB with a bundle holding a cp311 wheel only: build for 3.14 stops
    and names --python 3.11; asking for 3.11 installs the wheel, no build."""
    system = _sized(tmp_path, 4.0)
    facts = hwdetect.detect(system)
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    (wheelhouse / "davinci-1.3.1-cp311-cp311-manylinux_2_28_x86_64.whl"
     ).write_text("")
    options = _options(source=_source(tmp_path), wheelhouse=str(wheelhouse),
                       python="3.14")
    stopped = plan.decide(facts, options, system)
    assert any("--python 3.11" in p for p in stopped["problems"])
    wheel = plan.decide(facts, dict(options, python="3.11"), system)
    assert wheel["engine"]["kind"] == "wheel" and wheel["problems"] == []


def test_the_build_uses_only_the_cpus_this_process_may_use():
    """Plenty of memory, 48 threads on the machine, 6 in the affinity: 6 compilers."""
    facts = {"memory": {"total_gib": 64.0, "available_gib": 60.0, "limit_gib": None},
             "cpu": {"threads": 48, "usable_threads": 6}}
    assert plan.build_jobs(facts) == 6


@pytest.mark.parametrize("script", ["install.sh", "install_pdk.sh"])
def test_the_install_scripts_are_executable(script):
    """`./install.sh` and `./install_pdk.sh` run as documented: both carry the executable bit."""
    path = os.path.join(os.path.dirname(INSTALLER), script)
    assert os.path.isfile(path)
    assert os.access(path, os.X_OK), f"{script} is not executable (git: 100755)"


def test_this_machine_can_be_detected():
    """The real machine: detection reads without failing."""
    facts = hwdetect.detect(hwdetect.System())
    assert facts["os"]["machine"]
    assert facts["cpu"]["threads"] >= 1
    plan.render(facts, plan.decide(facts, _options()))


def test_tune_reaches_the_build_the_plan_and_the_saved_answers(tmp_path):
    """--tune: TUNE=1 for install.sh, ", tuned" in the plan, tune = on saved; off by default."""
    system = _laptop(tmp_path)
    facts = hwdetect.detect(system)
    assert plan._parser().parse_args(["plan", "--tune"]).tune is True
    assert plan._parser().parse_args(["plan"]).tune is False
    plain = plan.decide(facts, _options(runtimes={"opencl": "skip"}), system)
    assert _shell(plan.shell_lines(plain))["TUNE"] == "0"
    assert "tune" not in plan.answers_of(plain)
    tuned = plan.decide(facts, _options(runtimes={"opencl": "skip"}, tune=True), system)
    assert _shell(plan.shell_lines(tuned))["TUNE"] == "1"
    assert plan.answers_of(tuned)["tune"] == "on"
    if tuned["engine"]["kind"] == "source":
        assert ", tuned" in plan.render(facts, tuned)
    path = tmp_path / "conf" / "tuned.conf"
    plan.write_config(str(path), plan.answers_of(tuned))
    assert plan.read_config(str(path))["tune"] == "on"
