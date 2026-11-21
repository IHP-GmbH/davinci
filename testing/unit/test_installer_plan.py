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

Each machine is a small file tree (``/proc``, ``/sys/bus/pci``, ``/etc``)
plus canned command outputs, read through ``hwdetect.System(root=...)``.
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
        ``hwdetect`` or ``plan``.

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


def _pci(root, slot, vendor, device, pci_class, driver):
    """Add one PCI function to a fake machine.

    Parameters
    ----------
    root : pathlib.Path
        The fake root.
    slot, vendor, device, pci_class : str
        The PCI address and ids (``"0x10de"``, ``"0x030000"`` ...).
    driver : str or None
        The bound driver.
    """
    folder = "/sys/bus/pci/devices/" + slot
    _write(root, folder + "/vendor", vendor)
    _write(root, folder + "/device", device)
    _write(root, folder + "/class", pci_class)
    if driver:
        (root / "sys/bus/pci/drivers" / driver).mkdir(parents=True,
                                                      exist_ok=True)
        os.symlink("../../../bus/pci/drivers/" + driver,
                   str(root / folder.lstrip("/") / "driver"))


def _machine(root, glibc="2.39", libraries=(), pythons=None, tools=("curl",)):
    """A basic Ubuntu-like fake machine without GPUs.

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
        Commands that exist (besides apt-get).

    Returns
    -------
    hwdetect.System
        The machine.
    """
    _write(root, "/_facts.json", json.dumps(
        {"glibc": glibc, "machine": "x86_64", "euid": 1000}))
    _write(root, "/etc/os-release", 'ID=ubuntu\nPRETTY_NAME="Ubuntu 24.04"\n')
    _write(root, "/proc/cpuinfo", "processor : 0\nprocessor : 1\n"
           "model name : Test CPU\nflags : sse4_2 popcnt avx avx2 fma bmi2\n")
    _write(root, "/proc/meminfo", "MemTotal: 16777216 kB\n"
           "MemAvailable: 8388608 kB\n")
    _write(root, "/_commands/ldconfig",
           "\n".join(LDCONFIG_LINE.format(n) for n in libraries))
    _write(root, "/_commands/pythons", json.dumps(
        pythons if pythons is not None else
        [{"path": "/usr/bin/python3.12", "version": "3.12", "venv": True}]))
    for tool in ("apt-get",) + tuple(tools):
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
           "NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, 12.0")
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
               "python": None, "runtimes": {},
               "wheelhouse": "", "source": ""}
    options.update(changes)
    return options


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


def test_the_laptop_is_seen_as_it_is(tmp_path):
    """Three devices, their drivers, the NVIDIA driver and the NPU."""
    facts = hwdetect.detect(_laptop(tmp_path))
    kinds = sorted((d["kind"], d["vendor"], d["driver"], d["integrated"])
                   for d in facts["devices"])
    assert kinds == [("gpu", "10de", "nvidia", False),
                     ("gpu", "8086", "i915", True),
                     ("npu", "8086", "intel_vpu", False)]
    assert facts["nvidia"]["driver"] == "615.71.09"
    assert facts["nvidia"]["gpus"][0]["compute_cap"] == "12.0"
    assert facts["cpu"]["level"] == "x86-64-v3"
    assert facts["accel_nodes"] == ["/dev/accel/accel0"]


def test_a_user_install_puts_every_runtime_into_the_environment(tmp_path):
    """No root: each run-time the hardware can use is local, from conda."""
    facts = hwdetect.detect(_laptop(tmp_path))
    result = plan.decide(facts, _options())
    assert _choices(result) == {"opencl": "local"}
    assert result["system_packages"] == []
    for package in ("ocl-icd", "ocl-icd-system"):
        assert package in result["conda_packages"]
    for package in ("clblast", "openvino", "level-zero",
                    "intel-compute-runtime"):
        assert not any(package in p for p in result["conda_packages"])
    assert not any("npu" in d.lower() for d in result["drivers"])


def test_a_root_install_takes_the_package_manager_where_it_can(tmp_path):
    """Root on apt: every run-time this laptop can use comes from apt."""
    facts = hwdetect.detect(_laptop(tmp_path))
    result = plan.decide(facts, _options(mode="root", prefix="/opt/davinci"))
    choices = _choices(result)
    assert choices == {"opencl": "system"}
    assert "ocl-icd-libopencl1" in result["system_packages"]
    for package in ("libze1", "libclblast1"):
        assert package not in result["system_packages"]
    assert result["conda_packages"] == []


def test_present_libraries_are_not_installed_again(tmp_path):
    """A run-time already on the machine is reported, not reinstalled."""
    system = _laptop(tmp_path, libraries=("libOpenCL.so.1", "libclblast.so.1"))
    result = plan.decide(hwdetect.detect(system), _options())
    choices = _choices(result)
    assert choices == {"opencl": "present"}
    assert "ocl-icd" not in result["conda_packages"]


def test_flags_choose_per_runtime_and_for_all(tmp_path):
    """--runtimes sets every choice; --runtime NAME=CHOICE one of them."""
    facts = hwdetect.detect(_laptop(tmp_path))
    skipped = plan.decide(facts, _options(runtimes={"*": "skip"}))
    assert set(_choices(skipped).values()) == {"skip"}
    assert skipped["conda_packages"] == []
    mixed = plan.decide(facts, _options(runtimes={"*": "local",
                                                  "opencl": "skip"}))
    assert _choices(mixed) == {"opencl": "skip"}


def test_the_report_names_no_npu(tmp_path):
    """An NPU is detected but nothing uses it: the report does not mention it.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The fake root of the laptop (an Intel NPU beside two GPUs).
    """
    facts = hwdetect.detect(_laptop(tmp_path))
    text = plan.render(facts, plan.decide(facts, _options()))
    for word in ("npu", "openvino", "level_zero", "intel_gpu", "vulkan",
                 "clblast"):
        assert word not in text.lower()
    assert "GeForce RTX 5070" in text


def test_the_questions_record_the_answers(tmp_path):
    """Interactive answers replace the defaults; a blank keeps the default."""
    facts = hwdetect.detect(_laptop(tmp_path))
    first = plan.decide(facts, _options())
    lines = []
    final = plan.ask_runtimes(first, facts, ask=lambda _: "skip",
                              say=lines.append)
    assert _choices(final) == {"opencl": "skip"}
    kept = plan.ask_runtimes(plan.decide(facts, _options()), facts,
                             ask=lambda _: "", say=lines.append)
    assert _choices(kept) == {"opencl": "local"}
    assert any("INSIDE the davinci environment" in line for line in lines)


def test_a_machine_without_gpus_gets_no_runtimes(tmp_path):
    """Nothing to accelerate: no optional run-time offered."""
    result = plan.decide(hwdetect.detect(_machine(tmp_path)), _options())
    assert result["runtimes"] == []
    assert "runtime   none" in plan.render(hwdetect.detect(
        _machine(tmp_path)), result)


def test_an_old_glibc_builds_from_source_or_says_why_not(tmp_path):
    """glibc 2.17 takes no manylinux_2_28 wheel."""
    facts = hwdetect.detect(_machine(tmp_path, glibc="2.17"))
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    (wheelhouse / "davinci-1.0.0-cp312-cp312-manylinux_2_28_x86_64.whl"
     ).write_text("")
    without = plan.decide(facts, _options(wheelhouse=str(wheelhouse)))
    assert without["engine"]["kind"] == "source"
    assert without["problems"]
    source = tmp_path / "engine"
    (source / "python").mkdir(parents=True)
    (source / "python" / "setup.py").write_text("")
    built = plan.decide(facts, _options(wheelhouse=str(wheelhouse),
                                        source=str(source)))
    assert built["problems"] == []
    assert "cxx-compiler" in built["conda_packages"]


def test_a_matching_wheel_is_taken(tmp_path):
    """glibc 2.39 and a cp312 wheel: the wheel, for a Python 3.12 env."""
    facts = hwdetect.detect(_machine(tmp_path))
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    for tag in ("cp311", "cp312"):
        (wheelhouse / ("davinci-1.0.0-%s-%s-manylinux_2_28_x86_64.whl"
                       % (tag, tag))).write_text("")
    result = plan.decide(facts, _options(wheelhouse=str(wheelhouse)))
    assert result["environment"]["python_version"] == "3.12"
    assert result["engine"]["kind"] == "wheel"
    assert result["engine"]["path"].endswith("cp312-manylinux_2_28_x86_64.whl")


def test_a_venv_needs_a_system_python(tmp_path):
    """--env=venv on a machine without Python 3.10+: a stated problem."""
    facts = hwdetect.detect(_machine(tmp_path, pythons=[]))
    result = plan.decide(facts, _options(env="venv"))
    assert any("--env=conda" in p for p in result["problems"])


def test_root_mode_installs_a_python_for_a_venv(tmp_path):
    """Root without Python 3.10+: the package manager provides one."""
    facts = hwdetect.detect(_machine(tmp_path, pythons=[]))
    result = plan.decide(facts, _options(env="venv", mode="root"))
    assert result["problems"] == []
    assert result["engine"]["kind"] == "pending"
    assert result["system_packages"][:2] == ["python3", "python3-venv"]


def test_the_shell_variables_read_back(tmp_path):
    """install.sh sources the variables: quoting survives every value."""
    facts = hwdetect.detect(_laptop(tmp_path))
    text = plan.shell_lines(plan.decide(facts, _options()))
    values = {key: shlex.split(value)[0] if value else "" for key, value in
              (line.split("=", 1) for line in text.splitlines())}
    assert values["ENV_KIND"] == "conda"
    assert "ocl-icd" in values["CONDA_PKGS"].split()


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
    assert plan.build_jobs(facts) == 9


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
