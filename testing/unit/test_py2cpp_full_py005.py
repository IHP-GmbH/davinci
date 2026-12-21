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
"""Differential tests for machine probing, budget admission, router cache and memory limits."""

import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel, machine, placement
from davinci.settings import settings
from _deliberate import forking

GIB = 1 << 30


@pytest.fixture(autouse=True)
def cpu_settings(monkeypatch):
    for name, value in [("gpu", "off"), ("device", "cpu"), ("max_threads", None),
                        ("max_memory_gb", None), ("gpu_devices", None),
                        ("max_gpu_memory_gb", None), ("machine_probe", "skip")]:
        monkeypatch.setattr(settings, name, value)


def outcome(call):
    try:
        return call()
    except Exception as exc:
        return type(exc), str(exc)


def fixture_profile(path=""):
    data = {"schema": 2, "cpu": {"usable_threads": 4, "online_cpus": 8},
            "memory": {"usable_bytes": 5 * GIB + 1}, "cache_path": str(path)}
    return machine.MachineProfile(json.dumps(data), "[MACHINE] fixture")


def budget_model(data, gpu=None, gpu_devices=None, max_threads=None,
                 max_memory_gb=None, max_gpu_memory_gb=None):
    gpu = str(settings.gpu if gpu is None else gpu).strip().lower()
    if gpu not in ("on", "off", "auto"):
        raise ValueError(f'gpu must be "auto", "on" or "off", got {gpu!r}')
    if gpu_devices is None:
        devices = settings.gpu_devices or ()
    elif isinstance(gpu_devices, str):
        devices = tuple(p.strip() for p in gpu_devices.split(",") if p.strip())
    else:
        devices = tuple(str(p).strip() for p in gpu_devices if str(p).strip())
    if data.get("schema") != 2:
        raise ValueError("not a machine profile: a profile of another schema")
    threads = int((settings.max_threads if max_threads is None else max_threads) or 0)
    cap = float((settings.max_memory_gb if max_memory_gb is None else max_memory_gb) or 0)
    device_cap = float((settings.max_gpu_memory_gb if max_gpu_memory_gb is None else max_gpu_memory_gb) or 0)
    if not math.isfinite(cap) or not math.isfinite(device_cap):
        raise ValueError("memory cap must be finite")
    machine_threads = max(1, data["cpu"]["usable_threads"])
    machine_bytes = max(0, data["memory"]["usable_bytes"])
    warnings = []
    if threads > machine_threads:
        warnings.append(f"--max_threads={threads} is more than this process may use ({machine_threads}); lowered to it")
    if cap * GIB > machine_bytes:
        warnings.append(f"--max_memory_gb={cap:.6f} is more than this process may take "
                        f"({machine_bytes / GIB:.1f} GiB available); lowered to it")
    warnings.extend("--gpu_devices names no device: " + selector for selector in devices)
    if gpu == "on":
        warnings.append("--gpu on, but accelerators not probed: the plan uses the CPU only")
    host = min(int(cap * GIB), machine_bytes) if cap > 0 else machine_bytes
    reserve = min(max(host // 16, GIB // 2), host // 2)
    imposed = gpu == "off" or threads > 0 or cap > 0 or bool(devices) or device_cap > 0
    return {"mode": "impose" if imposed else "auto", "threads": min(threads, machine_threads)
            if threads > 0 else machine_threads, "host_bytes": host, "reserve_bytes": reserve,
            "plan_bytes": host - reserve, "gpu_on": False, "gpu_reason": "--gpu off" if gpu == "off"
            else "accelerators not probed", "devices": [], "warnings": warnings}


@pytest.mark.parametrize("switches", [
    {}, {"gpu": "  AuTo ", "max_memory_gb": 0, "max_threads": 0},
    {"gpu": " on ", "max_threads": 6, "max_memory_gb": 30, "gpu_devices": " a, ,a,b "},
    {"gpu": "off", "gpu_devices": [0, "  ", 2**31], "max_memory_gb": 1.25},
    {"gpu": "bad", "gpu_devices": 11, "max_threads": "wrong"},
    {"gpu_devices": 11, "max_threads": "wrong"},
    {"max_threads": "wrong", "max_memory_gb": "invalid"},
    {"max_memory_gb": float("nan"), "max_gpu_memory_gb": float("inf")},
])
def test_cpu_resources(switches):
    profile = fixture_profile()
    expected = outcome(lambda: budget_model(json.loads(profile.json), **switches))

    def plan():
        budget = machine.resources(profile, **switches)
        assert budget.warnings == budget.data["warnings"]
        return budget.data

    assert outcome(plan) == expected


@pytest.mark.parametrize("gpu,selectors", [("off", []), ("auto", ["0", "0"]), ("on", ["missing"])])
def test_opencl_selection_uses_only_the_supplied_record(gpu, selectors):
    physical = "pci:0000:01:00.0"
    view = "opencl:0:0"
    data = json.loads(fixture_profile().json)
    data.update(accelerators_probed=True,
                accelerators=[{"id": view, "api": "opencl", "pci_address": physical[4:],
                               "int64_ok": True}],
                devices=[{"key": physical, "kind": "dgpu", "name": "device", "views": [view],
                          "memory_bytes": 4 * GIB + 3}])
    profile = machine.MachineProfile(json.dumps(data), "")
    budget = machine.resources(profile, gpu=gpu, gpu_devices=selectors, max_gpu_memory_gb=2)
    selected = gpu != "off" and (not selectors or any(s in ("0", physical, view) for s in selectors))
    assert budget.gpu_on is selected
    assert [d["key"] for d in budget.usable_devices] == ([physical] if selected else [])
    device = budget.data["devices"][0]
    assert (device["route"], device["budget_bytes"]) == (view, min((4 * GIB + 3) // 4 * 3, 2 * GIB))
    warnings = ["--gpu_devices names no device: " + s for s in selectors if s not in ("0", physical, view)]
    if gpu == "on" and not selected:
        warnings.append("--gpu on, but no usable accelerator: the plan uses the CPU only")
    assert budget.warnings == warnings


def test_profile_refused_before_numeric_caps_after_selectors():
    profile = machine.MachineProfile("{}", "")
    for switches in ({"gpu_devices": 42}, {"max_threads": "wrong"}, {"gpu": "other"}):
        assert outcome(lambda: machine.resources(profile, **switches)) == outcome(
            lambda: budget_model({}, **switches))


@pytest.mark.parametrize("text", ['{"warnings":[]}', '{"warnings":["x","x","δ"]}', '{}', 'null'])
def test_manual_warnings_export(text):
    assert outcome(lambda: machine.ResourceBudget(text, "").warnings) == outcome(
        lambda: json.loads(text)["warnings"])


class CalibrationSize:
    def __init__(self):
        self.refused = True

    def __repr__(self):
        return "CalibrationSize()"

    def __int__(self):
        if self.refused:
            raise ValueError("invalid calibration size")
        return 0


def _child_probe(options, sender):
    result = outcome(lambda: machine.probe(**options).threads)
    sender.send(result)
    sender.close()


def _write_memory(root, available):
    (root / "proc").mkdir(exist_ok=True)
    (root / "proc/meminfo").write_text(f"MemTotal: 4096 kB\nMemAvailable: {available} kB\n")
    (root / "proc/self").mkdir(exist_ok=True)
    (root / "proc/self/status").write_text("VmRSS:  10 kB\n")


def test_failed_probe_refreshes_only_live_state(tmp_path):
    size = CalibrationSize()
    _write_memory(tmp_path, 100)
    options = {"affinity_override": 2, "calibration_bytes": size, "fs_root": str(tmp_path),
               "calibrate": False}
    refusal = outcome(lambda: int(size))
    assert outcome(lambda: machine.probe(**options)) == refusal
    size.refused = False
    old = machine.probe(**options)
    assert old.usable_bytes == (100 + 10) * 1024
    assert old.data["accelerators_probed"] is False
    size.refused = True
    _write_memory(tmp_path, 500)
    new = machine.probe(**dict(reversed(tuple(options.items()))))
    assert new.usable_bytes == (500 + 10) * 1024 and old.usable_bytes == (100 + 10) * 1024
    assert old.apis == new.apis and all(api["state"] == "skipped" for api in new.apis)
    assert new.data["fingerprint"] == old.data["fingerprint"]
    assert outcome(lambda: machine.probe(refresh=True, **options)) == refusal
    assert machine.probe(**options).usable_bytes == new.usable_bytes
    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_child_probe, args=(options, sender))
    with forking():
        child.start()
    sender.close()
    try:
        assert receiver.poll(10)
        assert receiver.recv() == refusal
    finally:
        receiver.close()
        child.join(timeout=5)
        if child.is_alive():
            child.kill()
            child.join()
    assert child.exitcode == 0


class CacheDirectory(str):
    def __repr__(self):
        return "CacheDirectory()"


@pytest.mark.parametrize("first,second", [(True, 1), (CacheDirectory("a"), CacheDirectory("b"))])
def test_option_cache_uses_argument_equality(tmp_path, first, second):
    size = CalibrationSize()
    size.refused = False
    options = {"fs_root": str(tmp_path), "calibrate": False, "affinity_override": 2,
               "calibration_bytes": size}
    _write_memory(tmp_path, 200)
    result = machine.probe(cache_dir=first, **options).usable_bytes
    size.refused = True
    expected = result if first == second else outcome(lambda: int(size))
    assert outcome(lambda: machine.probe(cache_dir=second, **options).usable_bytes) == expected


@pytest.mark.parametrize("populated", [False, True])
def test_forced_probe_admits_options_before_key_is_published(tmp_path, populated):
    size = CalibrationSize()
    testing = {"fs_root": str(tmp_path), "calibration_bytes": size}
    profiles = {}
    _kernel._clear_child_profiles()

    def reference(directory, refresh):
        key = (False, False, "skip", directory, tuple(sorted((k, repr(v)) for k, v in testing.items())))
        held = None if refresh else profiles.get(key)
        if held is None:
            int(size)
        profiles[key] = object()

    if populated:
        size.refused = False
        machine.probe(calibrate=False, cache_dir="", **testing)
        reference("", False)
    for refresh, refused in [(False, True), (True, True), (True, False)]:
        size.refused = refused
        directory = []
        actual = outcome(lambda: machine.probe(calibrate=False, cache_dir=directory, refresh=refresh, **testing))
        assert actual == outcome(lambda: reference(directory, refresh))


def router_cache(profile, threads, gpu, devices, scale):
    key = json.dumps([threads, gpu, [d["key"] for d in devices if d["usable"]], scale])
    return Path(profile.data["cache_path"].replace(
        ".json", "-forms-" + hashlib.sha1(key.encode()).hexdigest()[:12] + ".json"))


@pytest.mark.parametrize("mode,scale", [("measure", 1), ("measure", 1e-7), ("cached", 0.5), ("skip", 1.0)])
def test_router_cache_and_cpu_result(tmp_path, monkeypatch, mode, scale):
    monkeypatch.setattr(settings, "machine_probe", mode)
    monkeypatch.setattr(settings, "max_threads", 1)
    profile = fixture_profile(tmp_path / "profile.json")
    path = router_cache(profile, 1, settings.gpu, [], scale)
    path.write_text("old costs")
    router = machine.math_router(profile, calibrate=False, scale=scale)
    keys = np.array([2**31, 3, -2**31, 3, 2**60], dtype=np.int64)
    result, backend = router.sort_keys(keys)
    np.testing.assert_array_equal(result, np.sort(keys))
    assert result.dtype == keys.dtype and backend
    assert path.exists() == (mode != "measure")


def test_router_removes_exact_unicode_device_filename_before_scale_refusal(tmp_path, monkeypatch):
    # The invalid scale is refused before the router opens any backend.
    monkeypatch.setattr(settings, "machine_probe", "measure")
    monkeypatch.setattr(settings, "gpu", "auto")
    monkeypatch.setattr(settings, "max_threads", 1)
    key = 'uuid:β\x01"\\\n😀'
    view = "opencl:0:0"
    path = tmp_path / "parent.json" / "profile.json"
    data = json.loads(fixture_profile(path).json)
    data.update(accelerators_probed=True,
                accelerators=[{"id": view, "api": "opencl", "physical": key, "int64_ok": True}],
                devices=[{"key": key, "kind": "dgpu", "views": [view], "name": "device"}])
    profile = machine.MachineProfile(json.dumps(data), "")
    expected = router_cache(profile, 1, "auto", [{"key": key, "usable": True}], 2.0)
    expected.parent.mkdir(parents=True)
    expected.write_text("obsolete")
    refusal = (ValueError, "calibration scale must be finite and in (0,1]")
    assert outcome(lambda: machine.math_router(profile, calibrate=False, scale=2.0)) == refusal
    assert not expected.exists()


def test_profile_protocol_accepts_duck_and_modified_json():
    data = json.loads(fixture_profile().json)
    external = SimpleNamespace(json=json.dumps(data), data=data)
    assert machine.resources(external).data == budget_model(data)
    own = machine.MachineProfile(external.json, "")
    own.data["cpu"]["usable_threads"] = 10
    assert own.threads == 10
    assert machine.resources(own).data == budget_model(data)
    data["cpu"]["usable_threads"] = 3
    own.json = json.dumps(data)
    assert machine.resources(own).data == budget_model(data)
    assert own.threads == 10


def test_cached_probe_observes_client_replacement_of_profile_json(tmp_path):
    _write_memory(tmp_path, 250)
    options = dict(calibrate=False, affinity_override=2, fs_root=str(tmp_path))
    profile = machine.probe(**options)
    original = json.loads(profile.json)
    profile.json = "{}"
    assert outcome(lambda: machine.probe(**options)) == (
        ValueError, "not a machine profile: a profile of another schema")
    original["engine_version"] = "manual"
    profile.json = json.dumps(original)
    refreshed = machine.probe(**options)
    assert refreshed.data["engine_version"] == "manual"
    profile.json = "{}"
    assert machine.probe(**options).data["engine_version"] == "manual"


def box_model(limit, ceiling):
    box = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if limit is not None and limit != "max":
        try:
            box = min(box, int(limit))
        except ValueError:
            pass
    if ceiling is not None:
        box = min(box, int(ceiling * GIB))
    return box


@pytest.mark.parametrize("limit,ceiling", [
    (None, None), ("max", 1.5), ("0", None), ("  +2_147_483_648 ", 9),
    ("-5", None), ("bad", 1.125), ("", None)
])
def test_placement_box(tmp_path, monkeypatch, limit, ceiling):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(settings, "max_memory_gb", ceiling)
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text("3:cpu:/old\n0::/box\n")
    group = tmp_path / "sys/fs/cgroup/box"
    group.mkdir(parents=True)
    if limit is not None:
        (group / "memory.max").write_text(limit)
    assert placement._memory_box_bytes() == box_model(limit, ceiling)


def headroom_model(ceiling, statm):
    if ceiling is None:
        return None
    try:
        rss = int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, IndexError, OSError):
        return None
    return max(0, int(ceiling * GIB) - rss)


@pytest.mark.parametrize("ceiling,pages", [
    (None, "bad"), (1.125, None), (1e-7, "999"), (4, "0"),
    (2**60, "2"), (3, "-1"), (float("inf"), None), (float("inf"), "8")
])
def test_ceiling_headroom(tmp_path, monkeypatch, ceiling, pages):
    monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
    monkeypatch.setattr(settings, "max_memory_gb", ceiling)
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)
    if pages is not None:
        path.write_text("unused " + pages)
    assert outcome(settings.memory_headroom) == outcome(lambda: headroom_model(ceiling, path))


def test_changed_ceiling_applies_after_an_overridden_read(monkeypatch):
    from davinci.settings import Settings

    def reading():
        settings.max_memory_gb = 3
        return 2**31 + 1

    monkeypatch.setattr(settings, "max_memory_gb", 1)
    monkeypatch.setattr(Settings, "_rss_bytes", staticmethod(reading))
    assert settings.memory_headroom() == 3 * GIB - (2**31 + 1)
