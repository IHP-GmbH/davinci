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
"""Device selectors, measured per-operation choices and persistent cache contracts.

Hardware assertions are conditional inside running tests: every platform still
checks the general CPU fallback and reporting invariants, without skips.
"""
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import pytest

from davinci import _kernel

ROOT = Path(__file__).resolve().parents[2]
CHILD = """
import json
from davinci import _kernel
options = json.loads(__import__('sys').argv[1])
ready, reason = _kernel.lane_configure(**options)
report = _kernel.lane_choice()
before = _kernel.lane_counters()
assert _kernel.lane_configure(**options) == (ready, reason)
assert _kernel.lane_counters() == before
print(json.dumps(dict(ready=ready, reason=reason, report=report,
    space=_kernel.lane_ready('space'), nets=_kernel.lane_ready('nets'),
    space_device=_kernel.lane_device('space'), nets_device=_kernel.lane_device('nets'),
    device=_kernel.lane_device())))
"""


#: Reduced inputs exercise the real calibration path; device speed policy uses supplied timings.
TEST_CALIBRATION_DIVISOR = "64"

#: Compilation and subprocess bounds detect hangs, never a performance regression.
HANG_GUARD_S = 600


def _environment(cache, recalibrate=False):
    """Isolate subprocess selectors while retaining the installed runtime paths."""
    env = dict(os.environ, DAVINCI_OPENCL_CACHE=str(cache), OMP_NUM_THREADS="1")
    for name in ("DAVINCI_OPENCL_DEVICE", "DAVINCI_OPENCL_ANY_DEVICE", "DAVINCI_OPENCL_RECALIBRATE",
                 "DAVINCI_LANE_KERNEL_FILE", "DAVINCI_LANE_FAIL_READ_BACK",
                 "DAVINCI_LANE_HAND_BACK", "DAVINCI_LANE_NET_HAND_BACK", "DAVINCI_LANE_CALIBRATION_DIVISOR"):
        env.pop(name, None)
    env["DAVINCI_LANE_CALIBRATION_DIVISOR"] = TEST_CALIBRATION_DIVISOR
    # the fake OpenCL runtime's devices only: a machine's CUDA cards stay out of these choices
    env["DAVINCI_GPU_ROUTE"] = "opencl"
    if recalibrate:
        env["DAVINCI_OPENCL_RECALIBRATE"] = "1"
    return env


def _configure(cache, selector="", allow_cpu_device=False, recalibrate=False):
    """Configure a fresh process and read only small booleans/description strings."""
    options = dict(selector=selector, allow_cpu_device=allow_cpu_device, threads=1)
    run = subprocess.run([sys.executable, "-c", CHILD, json.dumps(options)],
                         env=_environment(cache, recalibrate), capture_output=True, text=True,
                         timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def _invariants(result):
    """Descriptions and readiness agree even when no OpenCL device is installed."""
    assert result["ready"] == (result["space"] or result["nets"])
    assert len(result["report"].splitlines()) == 2
    for op in ("space", "nets"):
        assert result["report"].splitlines()[op == "nets"].startswith(op + ": ")
        assert (result[op + "_device"] != "cpu") == result[op]
    if result["space"] and result["nets"] and result["space_device"] == result["nets_device"]:
        assert result["device"] == result["space_device"]
    elif result["ready"]:
        assert result["device"] == "space: " + result["space_device"] + "; nets: " + result["nets_device"]
    else:
        assert result["device"] == "" and result["reason"]


def test_selector_language_without_hardware(tmp_path):
    """The production C++ parser accepts all selector forms and rejects partial keys."""
    source = tmp_path / "selectors.cpp"
    source.write_text(r'''
#include "checks/lane/choice.hpp"
#include <cassert>
using namespace davinci::checks::lane;
// Exercise selector syntax against a device with a stable PCI identity; O(test cases).
int main() {
    DeviceIdentity d;
    d.platform_index=2; d.device_index=3; d.platform="Example Platform";
    d.name="Example 5070 Device"; d.pci="0000:01:02.3";
    for (const char* text : {"", "2:3", "5070", "EXAMPLE PLATFORM / EXAMPLE", "pLaTfOrM",
                             "pci:0000:01:02.3", "PCI:0:1:2.3", "missing, 2:3", "missing, 5070 "})
        assert(selector_matches(text,d));
    for (const char* text : {"2:4", "2:3junk", "pci:0000:01:02.4", "pci:0000:01:02.3junk",
                             "pci:0:1:32.3", "pci:0:1:2.8", "missing", "missing,absent", ", ,"})
        assert(!selector_matches(text,d));
    d.pci.clear();
    assert(!selector_matches("pci:0000:01:02.3",d));
    DeviceIdentity graphics, cpu;
    graphics.platform="Intel OpenCL"; graphics.name="Intel Graphics";
    cpu.platform="Portable Computing Language"; cpu.name="cpu-Intel Core";
    assert(selector_matches("InTeL", graphics) && selector_matches("InTeL", cpu));
    assert(selector_matches("iNtEl GrApHiCs", graphics));
    assert(!selector_matches("iNtEl GrApHiCs", cpu));
}
''')
    binary = tmp_path / "selectors"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-ffunction-sections", "-fdata-sections",
                            "-I" + str(ROOT / "src/kernel"), str(source),
                            str(ROOT / "src/kernel/checks/lane/choice.cpp"), "-Wl,--gc-sections",
                            "-o", str(binary)], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    subprocess.run([str(binary)], check=True, timeout=HANG_GUARD_S)


def test_selector_matching_nothing_and_invalid_op(tmp_path):
    """A missing selector reports the original input and disables both operations."""
    selector = "no-device-has-this-name-7823"
    result = _configure(tmp_path, selector=selector, allow_cpu_device=True)
    _invariants(result)
    assert not result["ready"] and selector in result["reason"]
    for function in (_kernel.lane_ready, _kernel.lane_device):
        with pytest.raises(ValueError, match="op must"):
            function("unknown")


def test_test_mode_keeps_compatible_lanes(tmp_path):
    """Allow-CPU mode chooses compatible devices without a measured speed refusal."""
    result = _configure(tmp_path, allow_cpu_device=True)
    _invariants(result)
    if result["ready"]:
        assert "test mode" in result["report"] and "not calibrated" in result["report"]
        assert "no device faster" not in result["report"]
    assert not list(tmp_path.glob("lane-choice-*.txt"))


def test_measured_choice_cache_and_laptop_devices(choice_harness, tmp_path):
    """Cache reuse, forced remeasurement and corruption recovery preserve real choices.

    Real workloads check cache integrity; supplied timings check which device wins.
    """
    first = _configure(tmp_path)
    _invariants(first)
    files = list(tmp_path.glob("lane-choice-*.txt"))
    second = _configure(tmp_path)
    _invariants(second)
    if files:
        assert "calibrated" in first["report"] and "cached choice" in second["report"]
        # only the status word changes; "calibrated on 1/<n> of the workload" stays in both
        assert first["report"].replace("; calibrated;", "; cached choice;") == second["report"]
        before = {path: path.stat().st_mtime_ns for path in files}
        third = _configure(tmp_path, recalibrate=True)
        _invariants(third)
        assert "calibrated" in third["report"] and "cached choice" not in third["report"]
        assert all(path.stat().st_mtime_ns > before[path] for path in files)
        for path in files:
            path.write_text("lane-choice-1 0\ncorrupt measurements\n")
        repaired = _configure(tmp_path)
        assert "calibrated" in repaired["report"] and "cached choice" not in repaired["report"]
        assert all("corrupt measurements" not in path.read_text() for path in files)
    else:
        assert not first["ready"] and first["report"] == second["report"]
    if "5070" in first["report"] and "intel" in first["report"].lower():
        # The broad word can match graphics and CPU OpenCL devices with
        # different capabilities. Probe compatible matches in test mode, then
        # force one verified full description, independent of measured speed.
        compatible = _configure(tmp_path, selector="InTeL", allow_cpu_device=True)
        _invariants(compatible)
        assert compatible["space"] and compatible["nets"], compatible
        selector = compatible["space_device"].rsplit(" (", 1)[0]
        forced = _configure(tmp_path, selector=selector.swapcase())
        _invariants(forced)
        assert forced["space"] and forced["nets"], forced
        assert "intel" in forced["space_device"].lower()
        assert "intel" in forced["nets_device"].lower()
        assert selector.lower() in forced["space_device"].lower()
        assert selector.lower() in forced["nets_device"].lower()
        assert "explicitly selected" in forced["report"]
    # Stable observations cover the laptop policy on every host, including one with no GPU.
    for op in ("space", "nets"):
        _, report = _harness(choice_harness, tmp_path / op, "laptop", op)
        assert report.startswith(op + ": Test platform / NVIDIA 5070")
        assert "measured faster" in report
        _, forced = _harness(choice_harness, tmp_path / (op + "-forced"), "laptop_forced", op)
        assert forced.startswith(op + ": Test platform / Intel") and "explicitly selected" in forced


def test_empty_cache_remeasures():
    """Disabling the cache never returns a cached choice, on any hardware."""
    for _ in range(2):
        result = _configure("")
        _invariants(result)
        assert "cached choice" not in result["report"]
        if result["ready"]:
            assert "calibrated" in result["report"]


@pytest.fixture(scope="module")
def timed_sources(tmp_path_factory):
    """Inject observations into scratch copies; keep production policy and answer checks intact."""
    directory = tmp_path_factory.mktemp("supplied-timings")
    for relative in ("src/kernel/checks/lane/choice.cpp", "src/kernel/machine/isolated_call.hpp"):
        text = (ROOT / relative).read_text()
        text = text.replace("std::chrono::steady_clock::now()", "test_timing::now()")
        if relative.endswith("choice.cpp"):
            measured = "        seconds = std::chrono::duration<double>(test_timing::now() - began).count();"
            assert text.count(measured) == 2
            text = text.replace(measured, "        seconds = test_timing::seconds;")
        target = directory / ("choice.cpp" if relative.endswith("choice.cpp") else "machine/isolated_call.hpp")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('#include "test_timing.hpp"\n' + text)
    return directory


@pytest.fixture(scope="module")
def choice_harness(tmp_path_factory, timed_sources):
    """Build the production chooser against deterministic CPU/device entry substitutes."""
    binary = tmp_path_factory.mktemp("choice-harness") / "choice"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(ROOT / "src/kernel"),
                            "-I" + str(ROOT / "src/kernel/tests"),
                            str(ROOT / "src/kernel/tests/device_choice_harness.cpp"),
                            str(timed_sources / "choice.cpp"), "-ldl", "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    return binary


def _harness(binary, directory, scenario="normal", op="space", recalibrate=False):
    """Run the chooser policy independently of installed GPU hardware."""
    env = _environment(directory, recalibrate)
    if scenario in ("handback", "partial"):
        env["DAVINCI_LANE_HAND_BACK" if op == "space" else "DAVINCI_LANE_NET_HAND_BACK"] = (
            "1" if scenario == "handback" else "2")
    run = subprocess.run([str(binary), str(directory), scenario, op], env=env,
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    count, report = run.stdout.splitlines()
    return int(count), report


@pytest.mark.parametrize("op", ["space", "nets"])
def test_policy_cache_remeasure_and_corruption(choice_harness, tmp_path, op):
    """Both operation caches suppress real activation, then recover from corrupt records."""
    assert _harness(choice_harness, tmp_path, op=op)[0] == 2
    count, report = _harness(choice_harness, tmp_path, op=op)
    assert count == 0 and "cached choice" in report
    assert _harness(choice_harness, tmp_path, op=op, recalibrate=True)[0] == 2
    files = list(tmp_path.glob("lane-choice-*.txt"))
    assert len(files) == 1
    files[0].write_text("broken cache\n")
    assert _harness(choice_harness, tmp_path, op=op)[0] == 2
    assert _harness(choice_harness, tmp_path, op=op)[0] == 0
    assert not list(tmp_path.glob("*.part*"))


@pytest.mark.parametrize("scenario", ["slow", "wrong", "declined", "forced", "test"])
@pytest.mark.parametrize("op", ["space", "nets"])
def test_speed_exactness_and_test_policy(choice_harness, tmp_path, scenario, op):
    """Fast wrong answers, all-CPU fallbacks and slow devices cannot win calibration."""
    count, report = _harness(choice_harness, tmp_path, scenario, op)
    if scenario == "test":
        assert count == 0 and "not calibrated" in report
    elif scenario == "forced":
        assert count == 1 and "exact" in report and "explicitly selected" in report
    else:
        assert count == 2 and report.startswith(op + ": cpu;")
        assert _harness(choice_harness, tmp_path, scenario, op)[0] == 0
        if scenario in ("wrong", "declined"):
            assert "ineligible" in report


def test_concurrent_choice_cache_writers(choice_harness, tmp_path):
    """Two processes share one calibration and leave a readable complete choice."""
    command = [str(choice_harness), str(tmp_path), "normal", "space"]
    first = subprocess.Popen(command, env=_environment(tmp_path), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    second = subprocess.Popen(command, env=_environment(tmp_path), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
    first_out, first_err = first.communicate(timeout=HANG_GUARD_S)
    second_out, second_err = second.communicate(timeout=HANG_GUARD_S)
    assert first.returncode == second.returncode == 0, first_err + second_err
    assert sorted([int(first_out.splitlines()[0]), int(second_out.splitlines()[0])]) == [0, 2]
    assert _harness(choice_harness, tmp_path)[0] == 0


def test_choice_lock_timeout_measures_without_publishing(choice_harness, tmp_path):
    """A lock held throughout a forced deadline causes private calibration, never publication."""
    lock = tmp_path / "lane-choice.lock"
    lock.touch(mode=0o600)
    with lock.open("r+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = dict(_environment(tmp_path), TEST_CHOICE_LOCK_TIMEOUT="1")
        run = subprocess.run([str(choice_harness), str(tmp_path), "normal", "space"],
                             env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stdout + run.stderr
        assert run.stdout.startswith("2\n") and "calibrated" in run.stdout
        assert list(tmp_path.iterdir()) == [lock]


def test_helper_memory_policy_and_isolation(tmp_path):
    """Ordinary helpers bound memory; driver helpers allow reservations and isolate failures."""
    binary = tmp_path / "helper-data-limit"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(ROOT / "src/kernel"),
                            str(ROOT / "src/kernel/tests/helper_data_limit_harness.cpp"), "-ldl", "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "driver virtual reservation allowed; no memory ceiling" in run.stdout


@pytest.fixture(scope="module")
def slot_runtime(tmp_path_factory):
    """Build a configuration-only OpenCL loader that records slot/program allocations."""
    directory = tmp_path_factory.mktemp("slot-runtime")
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-shared", "-fPIC", "-I" + str(ROOT / "src/kernel"),
                            str(ROOT / "src/kernel/tests/device_slot_runtime.cpp"),
                            "-o", str(directory / "libOpenCL.so.1")], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    return directory


@pytest.mark.parametrize("selector,space,nets", [("0:0", True, True), ("PCI:0:2:0.0", False, True),
                                                 ("FULL", True, True), ("missing", False, False)])
def test_slots_and_minimal_programs(slot_runtime, tmp_path, selector, space, nets):
    """The real driver shares context/queue and can configure nets without FP64."""
    trace = tmp_path / "trace"
    env = _environment(tmp_path)
    env["LD_LIBRARY_PATH"] = str(slot_runtime) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["TEST_LANE_TRACE"] = str(trace)
    run = subprocess.run([sys.executable, "-c", CHILD,
                          json.dumps(dict(selector=selector, allow_cpu_device=True, threads=2))],
                         env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(run.stdout.strip().splitlines()[-1])
    _invariants(result)
    assert result["space"] == space and result["nets"] == nets
    records = trace.read_text().splitlines() if trace.exists() else []
    assert sum(line.startswith("context:") for line in records) == int(space or nets)
    assert records.count("queue") == int(space or nets)
    assert records.count("program:space") == int(space)
    assert records.count("program:nets") == int(nets)
    assert "program:invalid" not in records


_PROBE_KEYS = {"0": ["pci:0000:02:00.0"], "cuda:0": ["pci:0000:02:00.0"], "1": ["pci:0000:00:02.0"]}


@pytest.mark.parametrize("devices, expected", [
    (("5070",), "5070"),
    (("pci:0000:02:00.0", "Intel"), "pci:0000:02:00.0,Intel"),
    (("0:0",), "0:0"),
    (("0:0", "Intel"), "0:0,Intel"),
    (("opencl:1.0",), "1:0"),
    (("opencl:0:0", "nvidia"), "0:0,nvidia"),
    (("0",), "pci:0000:02:00.0"),
    (("cuda:0", "1"), "pci:0000:02:00.0,pci:0000:00:02.0"),
    (("7",), "unresolved:7"),
    (("level_zero:abc",), "unresolved:level_zero:abc"),
    (("", " "), None),
])
def test_gpu_devices_become_the_lane_selector(devices, expected):
    """settings.gpu_devices reaches the lane in the lane's own selector words.

    The lane's own platform:device indices, PCI keys and names pass as given;
    an OpenCL view becomes platform:device; a probe listing index and another
    API's view become the PCI keys the probe resolves them to (a bare digit
    passed on would match every device name holding it), and one nothing
    resolves becomes a selector that names no device -- a restriction is
    never widened into measuring every device.
    """
    from davinci import _cppgpu

    assert _cppgpu._lane_selector(devices, resolve=lambda t: _PROBE_KEYS.get(t, [])) == expected


def test_an_unresolved_restriction_keeps_the_lane_off(tmp_path):
    """The selector an unresolved token becomes names no OpenCL device: both lanes stay off."""
    result = _configure(tmp_path, selector="unresolved:7")
    _invariants(result)
    assert not result["ready"] and not result["space"] and not result["nets"]
    assert "unresolved:7" in result["report"]


@pytest.mark.parametrize("op", ["space", "nets"])
def test_forced_rejects_inexact_and_cached_rejection(choice_harness, tmp_path, op):
    """Explicit selection verifies exactness and respects an AUTO rejection."""
    assert _harness(choice_harness, tmp_path, "forced_wrong", op)[0] == 1
    assert _harness(choice_harness, tmp_path, "forced_wrong", op)[0] == 0
    auto = tmp_path / "auto"
    assert _harness(choice_harness, auto, "wrong", op)[0] == 2
    assert _harness(choice_harness, auto, "forced_wrong", op)[0] == 0


@pytest.mark.parametrize("op", ["space", "nets"])
def test_complete_handback_is_ineligible(choice_harness, tmp_path, op):
    """Correct combined answers need some decisions on the device each call."""
    count, report = _harness(choice_harness, tmp_path, "handback", op)
    assert count == 2 and "ineligible" in report and "handed back" in report
    assert _harness(choice_harness, tmp_path / "partial", "partial", op)[0] == 2


def test_reference_image_invalidates_choice(choice_harness, image_variants, tmp_path):
    """Replacing the CPU reference with a different build forces fresh verification."""
    installed = tmp_path / "installed"
    shutil.copy2(choice_harness, installed)
    cache = tmp_path / "cache"
    assert _harness(installed, cache)[0] == 2
    assert _harness(installed, cache)[0] == 0
    shutil.copy2(image_variants[0], tmp_path / "replacement")
    os.replace(tmp_path / "replacement", installed)
    count, report = _harness(installed, cache)
    assert count == 2 and "ineligible" in report


@pytest.mark.parametrize("mask", [0o002, 0o777])
def test_choice_cache_private_modes(choice_harness, tmp_path, mask):
    """Ambient group-friendly umasks do not broaden cache directory/file permissions."""
    previous = os.umask(mask)
    try:
        cache = tmp_path / "cache"
        assert _harness(choice_harness, cache)[0] == 2
    finally:
        os.umask(previous)
    assert cache.stat().st_mode & 0o777 == 0o700
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in cache.iterdir())


@pytest.mark.parametrize("unsafe_file", [False, True])
def test_choice_cache_refuses_writable_entries(choice_harness, tmp_path, unsafe_file):
    """Untrusted directories and files are neither read nor replaced."""
    assert _harness(choice_harness, tmp_path)[0] == 2
    entry = next(tmp_path.glob("lane-choice-*.txt")) if unsafe_file else tmp_path
    entry.chmod(0o770 if entry.is_dir() else 0o660)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    count, report = _harness(choice_harness, tmp_path)
    assert count == 2 and "untrusted cache" in report
    assert before == {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}


@pytest.mark.parametrize("parent_test", [True, False])
def test_fork_resets_configuration(slot_runtime, tmp_path, parent_test):
    """A child stays off after either completed test or production driver configuration."""
    script = """
import os, signal, threading, sys
from davinci import _kernel
parent_test = sys.argv[1] == "True"
worker = threading.Thread(target=lambda: _kernel.lane_configure(allow_cpu_device=parent_test, threads=2))
worker.start()
worker.join()
assert _kernel.lane_ready() == parent_test
open(os.environ["TEST_LANE_TRACE"], "w").close()
pid = os.fork()
if pid == 0:
    signal.alarm(int(sys.argv[2]))
    assert not _kernel.lane_ready()
    os.environ["DAVINCI_OPENCL_RECALIBRATE"] = "1"
    ready, reason = _kernel.lane_configure(threads=2)
    assert not ready and 'a forked child does not reopen it' in reason
    assert _kernel.lane_choice() == reason
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
assert "context:" not in open(os.environ["TEST_LANE_TRACE"]).read()
"""
    env = _environment(tmp_path)
    env["LD_LIBRARY_PATH"] = str(slot_runtime) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["TEST_LANE_TRACE"] = str(tmp_path / "trace")
    run = subprocess.run([sys.executable, "-c", script, str(parent_test), str(HANG_GUARD_S)], env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


def test_effective_kernel_invalidates_choice(slot_runtime, tmp_path):
    """The actual override text participates in the production choice cache key."""
    env = _environment(tmp_path)
    env["LD_LIBRARY_PATH"] = str(slot_runtime) + ":" + env.get("LD_LIBRARY_PATH", "")
    source = tmp_path / "override.cl"
    env["DAVINCI_LANE_KERNEL_FILE"] = str(source)
    for version in (1, 2):
        source.write_text("// deliberately refused source revision " + str(version))
        run = subprocess.run([sys.executable, "-c", CHILD, json.dumps(dict(threads=2))],
                             env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stderr
        assert "cached choice" not in json.loads(run.stdout.splitlines()[-1])["report"]
    assert len(list(tmp_path.glob("lane-choice-*.txt"))) == 4


@pytest.mark.parametrize("mode", ["host-shared", "host-stack",
                                  "host-admission-shared", "host-admission-stack"])
def test_helper_total_mapping_limit(tmp_path, mode):
    """Ordinary helpers refuse shared and grow-down mappings above their address ceiling."""
    binary = tmp_path / "mapping-limit"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(ROOT / "src/kernel"),
                            str(ROOT / "src/kernel/tests/helper_data_limit_harness.cpp"), "-ldl", "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary), mode], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("change", ["TEST_PLATFORM_VERSION", "TEST_NO_ATOMICS"])
def test_build_facts_invalidate_choice(slot_runtime, tmp_path, change):
    """Platform changes and effective compilation options require fresh verification."""
    env = _environment(tmp_path)
    env["LD_LIBRARY_PATH"] = str(slot_runtime) + ":" + env.get("LD_LIBRARY_PATH", "")
    for version in (None, "2"):
        if version:
            env[change] = version
        run = subprocess.run([sys.executable, "-c", CHILD, json.dumps(dict(threads=2))],
                             env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stderr
        assert "cached choice" not in json.loads(run.stdout.splitlines()[-1])["report"]


@pytest.mark.parametrize("unsafe", ["directory", "file", "private"])
def test_binary_cache_permissions(slot_runtime, tmp_path, unsafe):
    """Program binaries get private modes and unsafe entries never reach the runtime."""
    cache, trace = tmp_path / "cache", tmp_path / "trace"
    env = _environment(cache)
    env["LD_LIBRARY_PATH"] = str(slot_runtime) + ":" + env.get("LD_LIBRARY_PATH", "")
    env["TEST_LANE_TRACE"] = str(trace)
    command = [sys.executable, "-c", CHILD, json.dumps(dict(allow_cpu_device=True, threads=2))]
    previous = os.umask(0o002)
    try:
        first = subprocess.run(command, env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    finally:
        os.umask(previous)
    assert first.returncode == 0, first.stderr
    binaries = list(cache.glob("lane-*.bin"))
    assert len(binaries) == 2
    assert cache.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in binaries)
    if unsafe == "directory":
        cache.chmod(0o770)
    elif unsafe == "file":
        for binary in binaries:
            binary.chmod(0o660)
    before = {p.name: p.stat().st_mtime_ns for p in binaries}
    trace.write_text("")
    second = subprocess.run(command, env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert second.returncode == 0, second.stderr
    result = json.loads(second.stdout.splitlines()[-1])
    if unsafe == "private":
        assert trace.read_text().splitlines().count("binary") == 2
    else:
        assert "binary" not in trace.read_text() and "untrusted cache" in result["report"]
    assert before == {p.name: p.stat().st_mtime_ns for p in binaries}


def test_calibration_with_all_work_handed_back(tmp_path):
    """Installed devices also remain ineligible when the real hand-back switches cover all work."""
    env = _environment(tmp_path)
    env["DAVINCI_LANE_HAND_BACK"] = env["DAVINCI_LANE_NET_HAND_BACK"] = "1"
    run = subprocess.run([sys.executable, "-c", CHILD, json.dumps(dict(threads=2))],
                         env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout.splitlines()[-1])
    _invariants(result)
    assert not result["ready"], result["report"]
    if "calibrated" in result["report"]:
        assert "ineligible" in result["report"]


@pytest.fixture(scope="module")
def image_variants(tmp_path_factory, timed_sources):
    """Build distinct CPU images and a deliberately missing build-id image."""
    directory = tmp_path_factory.mktemp("reference-images")
    binaries = []
    for name, flag in (("changed", "-DTEST_WRONG_IMAGE"), ("no-id", "-Wl,--build-id=none")):
        binary = directory / name
        build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", flag,
                                "-I" + str(ROOT / "src/kernel"), "-I" + str(ROOT / "src/kernel/tests"),
                                str(ROOT / "src/kernel/tests/device_choice_harness.cpp"),
                                str(timed_sources / "choice.cpp"), "-ldl", "-o", str(binary)],
                               capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert build.returncode == 0, build.stderr
        binaries.append(binary)
    return binaries


def test_loaded_image_swap(choice_harness, image_variants, tmp_path):
    """A live old image publishes under its own build-id even after its pathname changes."""
    installed = tmp_path / "installed"
    shutil.copy2(choice_harness, installed)
    cache = tmp_path / "cache"
    env = dict(_environment(cache), TEST_IMAGE_WAIT="1")
    process = subprocess.Popen([str(installed), str(cache), "normal", "space"], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "loaded"
        shutil.copy2(image_variants[0], tmp_path / "replacement")
        os.replace(tmp_path / "replacement", installed)
        output, error = process.communicate("\n", timeout=HANG_GUARD_S)
        assert process.returncode == 0, output + error
        assert output.startswith("2\n")
        count, report = _harness(installed, cache)
        assert count == 2 and "ineligible" in report and "cached choice" not in report
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def test_identical_reinstall_reuses_choice(choice_harness, tmp_path):
    """New inode and timestamp with the same loaded build-id preserve evidence."""
    cache = tmp_path / "cache"
    assert _harness(choice_harness, cache)[0] == 2
    copied = tmp_path / "reinstalled"
    shutil.copyfile(choice_harness, copied)
    copied.chmod(0o700)
    assert copied.stat().st_ino != choice_harness.stat().st_ino
    assert _harness(copied, cache)[0] == 0


def test_exact_affinity_mask_keys_choice(choice_harness, tmp_path):
    """Only the same exact mask reuses timing, including equal-sized heterogeneous masks."""
    cpus = sorted(os.sched_getaffinity(0))
    masks = [str(cpus[0]), str(cpus[0]), str(cpus[-1]), str(cpus[-1])]
    expected = [2, 0, 2 if len(cpus) > 1 else 0, 0]
    if len(cpus) > 1:
        masks.append(",".join(map(str, cpus[:2])))
        expected.append(2)
    for mask, count in zip(masks, expected):
        run = subprocess.run(["taskset", "-c", mask, str(choice_harness), str(tmp_path), "normal", "space"],
                             env=_environment(tmp_path), capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stderr
        assert int(run.stdout.splitlines()[0]) == count, run.stdout


def test_missing_build_id_disables_reuse(image_variants, tmp_path):
    """Unidentified images measure each process and explain why no evidence is reused."""
    for _ in range(2):
        count, report = _harness(image_variants[1], tmp_path)
        assert count == 2 and "no GNU build-id" in report
    assert not list(tmp_path.glob("lane-*"))


@pytest.fixture(scope="module")
def driver_regressions(tmp_path_factory, timed_sources):
    """Link actual driver delivery and configuration with deterministic CPU substitutes."""
    directory = tmp_path_factory.mktemp("driver-regressions")
    common = ["g++", "-std=c++17", "-O1", "-pthread", "-fopenmp",
              "-I" + str(ROOT / "src/kernel"), "-I" + str(ROOT / "src/kernel"),
              "-I" + str(ROOT / "src/kernel/tests")]
    sources = [str(timed_sources / "choice.cpp")] + [
        str(ROOT / "src/kernel/checks/lane" / name)
        for name in ("kernel_source.cpp", "net_kernel_source.cpp")]
    harness = str(ROOT / "src/kernel/tests/device_choice_harness.cpp")
    commands = [common + ["-DTEST_REAL_DRIVER", harness] + sources + ["-ldl", "-o", str(directory / "readback")],
                common + ["-DTEST_REAL_DRIVER", "-Dmain=choice_main", "-c", harness, "-o", str(directory / "driver.o")],
                common + [str(ROOT / "src/kernel/tests/device_fork_harness.cpp"), str(directory / "driver.o")]
                + sources + ["-ldl", "-o", str(directory / "fork")]]
    for command in commands:
        build = subprocess.run(command, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert build.returncode == 0, build.stderr
    return directory


@pytest.mark.parametrize("scenario", ["forced_readback", "readback"])
def test_failed_row_delivery_is_ineligible(driver_regressions, tmp_path, scenario):
    """The real failed-read rollback invalidates forced and AUTO exactness evidence."""
    env = dict(_environment(tmp_path), DAVINCI_LANE_FAIL_READ_BACK="1")
    command = [str(driver_regressions / "readback"), str(tmp_path), scenario, "space"]
    for _ in range(2):
        run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "verified exact" not in run.stdout and "ineligible" in run.stdout


@pytest.mark.parametrize("loaded", [False, True])
def test_fork_during_enumeration(driver_regressions, slot_runtime, tmp_path, loaded):
    """A loaded driver's inherited lock is never entered; an unopened driver configures."""
    env = dict(_environment(tmp_path), LD_LIBRARY_PATH=str(slot_runtime))
    command = [str(driver_regressions / "fork")] + (["loaded"] if loaded else [])
    run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


def test_cache_directory_stays_pinned(tmp_path):
    """Renaming a validated directory cannot redirect publication through a symlink."""
    binary = tmp_path / "cache-swap"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-I" + str(ROOT / "src/kernel"),
                            str(ROOT / "src/kernel/tests/device_cache_harness.cpp"), "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary), str(tmp_path)], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("op", ["space", "nets"])
@pytest.mark.parametrize("scenario", ["normal", "forced", "wrong"])
def test_divisor_report_fresh_and_cached(choice_harness, tmp_path, op, scenario):
    """Every measured report exposes the reduced workload, including cache reuse."""
    for attempt in range(2):
        count, report = _harness(choice_harness, tmp_path, scenario, op)
        assert count == (0 if attempt else (1 if scenario == "forced" else 2))
        assert "calibrated on 1/64 of the workload" in report
        assert ("cached choice" in report) == bool(attempt)


def test_external_driver_fork(driver_regressions, slot_runtime, tmp_path):
    """A runtime entered by another caller also leaves child lanes off without hanging."""
    env = dict(_environment(tmp_path), LD_LIBRARY_PATH=str(slot_runtime))
    run = subprocess.run([str(driver_regressions / "fork"), "external"], env=env,
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


def test_driver_helper_deadline_kills_group(tmp_path, timed_sources):
    """The deadline kills the exec'd driver helper and its sleeping grandchild."""
    binary = tmp_path / "helper-group"
    build = subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I" + str(timed_sources), "-I" + str(ROOT / "src/kernel/tests"),
                            "-I" + str(ROOT / "src/kernel"),
                            str(ROOT / "src/kernel/tests/helper_group_harness.cpp"), "-ldl", "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary), str(tmp_path / "children")], capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


@pytest.fixture(scope="module")
def payback_harness(tmp_path_factory, timed_sources):
    """Build actual driver admission with deterministic timing and runtime stand-ins."""
    binary = tmp_path_factory.mktemp("payback") / "payback"
    command = ["g++", "-std=c++17", "-O1", "-pthread", "-fopenmp",
               "-I" + str(ROOT / "src/kernel"), "-I" + str(ROOT / "src/kernel"),
               "-I" + str(ROOT / "src/kernel/tests"),
               '-DTEST_CHOICE_SOURCE="' + str(timed_sources / "choice.cpp") + '"',
               str(ROOT / "src/kernel/tests/run_payback_harness.cpp")]
    command += [str(ROOT / "src/kernel/checks/lane" / name)
                for name in ("kernel_source.cpp", "net_kernel_source.cpp")]
    build = subprocess.run(command + ["-ldl", "-o", str(binary)],
                           capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("mode", ["short", "large", "cumulative", "mixed", "missing"])
def test_run_startup_payback(payback_harness, slot_runtime, tmp_path, mode):
    """Short runs never enter a driver; large and accumulated measured savings open it."""
    trace = tmp_path / "trace"
    env = dict(_environment(tmp_path / "cache"), LD_LIBRARY_PATH=str(slot_runtime), TEST_LANE_TRACE=str(trace))
    run = subprocess.run([str(payback_harness), mode], env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    records = trace.read_text() if trace.exists() else ""
    assert ("context:" in records) == (mode in {"large", "cumulative", "mixed"})
    assert ("program:nets" in records) == (mode in {"large", "cumulative", "mixed"})


def test_a_run_that_asks_for_the_device_takes_every_eligible_call(payback_harness, slot_runtime, tmp_path):
    """``settings.device = "gpu"`` (``lane::set_forced_device``): the payback no longer decides.

    The same cached costs that refuse a short run's calls admit every one of
    them when the run asks for the device; a measured loss, this process's or
    another's, stops nothing for it (the observation is kept for the report);
    the widened checks and the relations are not stopped either. Off again,
    the stops hold.
    """
    trace = tmp_path / "trace"
    env = dict(_environment(tmp_path / "cache"), LD_LIBRARY_PATH=str(slot_runtime), TEST_LANE_TRACE=str(trace))
    run = subprocess.run([str(payback_harness), "forced"], env=env, capture_output=True, text=True,
                         timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "forced: payback and driver assertions passed" in run.stdout
    assert "context:" in trace.read_text()


def test_several_processes_hold_one_card_and_share_its_room(payback_harness, tmp_path):
    """The card's slots (``hold_device``): as many holders as slots, the card's room shared.

    With two slots (``DAVINCI_LANE_DEVICE_SLOTS``, the machine's threads
    otherwise) two processes hold the card at once, each with half of its
    room, a third finds every slot held and answers on the CPU, a holder
    that exits gives its share back, and a holder keeps an eighth of its
    share between calls.
    """
    env = dict(_environment(tmp_path), DAVINCI_LANE_DEVICE_SLOTS="2")
    run = subprocess.run([str(payback_harness), "shared-slots"], env=env, capture_output=True, text=True,
                         timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "shared-slots: slot assertions passed" in run.stdout


@pytest.mark.parametrize("op", ["space", "nets"])
@pytest.mark.parametrize("scenario", ["normal", "wrong"])
def test_driver_free_cost_cache(choice_harness, tmp_path, op, scenario):
    """All fitted terms and startup survive cache reload with no device activation."""
    env = dict(_environment(tmp_path), TEST_OFFLINE_CACHE="1")
    command = [str(choice_harness), str(tmp_path), scenario, op]
    for expected in (2, 0):
        run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stdout + run.stderr
        assert int(run.stdout.splitlines()[0]) == expected


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """A real fixture disagreement must remain visible even after CPU recovery."""
    yield
    from davinci import _kernel
    assert _kernel.lane_counters()["rejected_answers"] == 0


def test_device_evidence_crosses_worker_teams_and_masks(payback_harness, slot_runtime, tmp_path):
    """Team-12 evidence opens in team 2; CPU fitting maps no OpenCL and is cached."""
    cpus = sorted(os.sched_getaffinity(0))
    cache = tmp_path / "cache"
    trace = tmp_path / "trace"
    env = dict(_environment(cache), LD_LIBRARY_PATH=str(slot_runtime), TEST_LANE_TRACE=str(trace))
    for mode, cpu, measured in (("publish", cpus[0], None),
                                ("worker", cpus[-1], 5), ("worker", cpus[-1], 0)):
        run = subprocess.run(["taskset", "-c", str(cpu), str(payback_harness), mode],
                             env=env, capture_output=True, text=True, timeout=HANG_GUARD_S)
        assert run.returncode == 0, run.stdout + run.stderr
        if measured is not None:
            assert f"cpu_calls={measured}" in run.stdout
        else:
            assert not trace.exists()
    records = trace.read_text()
    assert records.count("context:") == 2
    assert records.count("program:nets") == 1
    assert records.count("binary") == 1


def test_rejection_counter_and_warning_channel(payback_harness, tmp_path):
    """The real native logger emits once per event and sums both lane fault counters."""
    run = subprocess.run([str(payback_harness), "warnings"], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("WARNING: device answer rejected:") == 2
    assert "space on stand-in device: 7 device rows, 1 not produced" in run.stdout
    assert "isolated on stand-in device: 9 device rows, 2 not produced" in run.stdout
    assert run.stdout.count("recomputed on the CPU; please report this") == 2


@pytest.mark.parametrize("mode", ["marker-fit", "marker-history", "feedback", "marker-report"])
def test_marker_cost_and_run_feedback(payback_harness, tmp_path, mode):
    """Three measured terms, layer-specific density and a permanent measured-loss stop."""
    run = subprocess.run([str(payback_harness), mode], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr


def test_run_feedback_learns_the_cpu(payback_harness, tmp_path):
    """The run feedback judges a device call by the CPU cost its own host calls measured.

    Host calls of one kind teach a line (fixed + slope x the calibration's
    work); a device call over that line stops its group although it is under
    the calibration's prediction, one under it does not although it is over;
    relations, which have no calibration line, are judged only once learned;
    a stop reaches a forked worker of the run and the worker's back, and the
    next run in the mapping process starts clean (src/kernel/checks/lane/
    run_learning.hpp). Admission only: no answer is computed here.
    """
    run = subprocess.run([str(payback_harness), "learned-feedback"], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "learned-feedback: run learning assertions passed" in run.stdout


def test_relation_declines_before_its_host_work(payback_harness, tmp_path):
    """A card another process of the run holds refuses a relation before it builds anything.

    The relation path builds its polygon groups and an int32 copy of every
    vertex before the nets' admission; in a deck's table worker that does not
    hold the card that work is wasted on every large relation.
    ``nets_lane_refuses_now`` asks first: the device lock probed and released
    (a forked worker then takes it and the probe refuses), a lane open in the
    process or an explicit configuration left to the call's own admission,
    a measured loss refusing.
    """
    run = subprocess.run([str(payback_harness), "relation-early-decline"], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "relation-early-decline: early admission assertions passed" in run.stdout


def test_a_holder_child_dies_with_the_harness(payback_harness, tmp_path):
    """A forked holder of the card dies with the process that forked it.

    The admission harnesses fork children that hold a slot of the card and
    wait on a pipe; an assertion that aborted the parent left such a child
    behind, blocked, holding the test's output open until the hang guard.
    Here the parent exits on purpose without releasing its child, and the run
    ends at once (a child left behind would hold the output open until
    ``HANG_GUARD_S``, and this test would time out).
    """
    run = subprocess.run([str(payback_harness), "orphaned-holder"], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "orphaned-holder: a holder child" in run.stdout


def test_real_marker_calibration_density(tmp_path):
    """The actual third CPU workload produces at least four output markers per edge."""
    binary = tmp_path / "marker-workload"
    command = ["g++", "-std=c++20", "-O2", "-fopenmp", "-fwrapv", "-ffp-contract=off",
               "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
               "-I" + str(ROOT / "src/kernel"), "-I" + str(ROOT / "src/kernel"),
               str(ROOT / "src/kernel/tests/marker_workload_harness.cpp"),
               str(ROOT / "src/kernel/checks/pipeline.cpp"), str(ROOT / "src/kernel/checks/pair_rules.cpp"),
               "-ldl", "-o", str(binary)]
    build = subprocess.run(command, capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], env=_environment(tmp_path),
                         capture_output=True, text=True, timeout=HANG_GUARD_S)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "markers_per_edge=" in run.stdout
