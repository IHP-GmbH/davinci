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
"""Differential formatter scheduling, durable probes and lazy report calibration."""

import errno
import json
import os
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from davinci import _core, _kernel
from davinci.settings import settings
from davinci.writer import lyrdb_calibration as cal


pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cal.clear_cache()
    yield
    cal.clear_cache()


def availability_ref():
    process = getattr(os, "process_cpu_count", os.cpu_count)
    return max(1, min(os.cpu_count() or 1, process() or 1, len(os.sched_getaffinity(0)) or 1))


def free_ref(parent):
    s = os.statvfs(parent)
    return s.f_bavail * s.f_frsize


def widths_ref(cap):
    widths = []
    w = 1
    while w < cap:
        widths.append(w)
        w *= 2
    return tuple(widths + [cap])


def formatter_ref(widths, items, probe):
    probe(widths[0], min(1024, items))
    samples = {width: [] for width in widths}
    for order in (widths, widths[::-1], widths[::-1], widths):
        for width in order:
            elapsed, count = probe(width, items)
            samples[width].append(elapsed)
    medians = {}
    for width, values in samples.items():
        ordered = sorted(values)
        k = len(ordered) // 2
        medians[width] = (ordered[k - 1] + ordered[k]) // 2
    return {"items": items, "bytes": count, "median_ns": medians, "samples_ns": samples}


def calibrate_ref(path, user, runtime, items, probe, storage):
    if user < 0:
        raise ValueError("report threads must be zero or a positive integer")
    available = availability_ref()
    cap = max(1, min(available, user or max(1, int(runtime)), max(1, int(runtime))))
    f = formatter_ref(widths_ref(cap), items, probe)
    extra = f["bytes"] * 1_000_000_000 // max(1, storage["durable_bytes_s"]) if storage["ok"] else 0
    totals = {w: ns + extra for w, ns in f["median_ns"].items()}
    chosen = min(w for w, t in totals.items() if t * 100 <= min(totals.values()) * 105)
    return {"threads": chosen, "cap": cap, "available": available, "user_cap": user,
            "runtime_cap": int(runtime), "cache_hit": False, "cache_scope": "persistent",
            "storage": storage, "formatter": f, "tolerance_percent": 5}


def destination_ref(path, n, reserve, timings):
    parent = os.path.dirname(os.path.abspath(path))
    device = os.stat(parent).st_dev
    if n < 1 or free_ref(parent) < n + max(reserve, 4 * n):
        return {"ok": False, "reason": "low_space", "device": device}
    if isinstance(timings, OSError):
        return {"ok": False, "reason": f"io_error:{timings.errno}", "device": device}
    write, sync = timings
    return {"ok": True, "bytes": n, "write_ns": write, "sync_ns": sync,
            "durable_bytes_s": n * 10**9 // max(1, write + sync), "device": device}


class Formatter:
    def __init__(self):
        self.calls = []

    def __call__(self, width, items):
        self.calls.append((width, items))
        return 5_000_000 // width + len(self.calls), items * 257


def fail_sync(fd):
    assert os.fstat(fd).st_size > 0
    raise OSError(errno.EIO, os.strerror(errno.EIO))


def unexpected(*args):
    pytest.fail(f"unexpected probe {args!r}")


@pytest.mark.parametrize("user,runtime", [(0, 3), (1, 0), (3, 8), (True, 2**65), (2**65, -2)])
def test_calibrate_cold_memory_and_prior_process_shapes(tmp_path, user, runtime):
    actual, reference = Formatter(), Formatter()
    path = tmp_path / "output"
    result = cal.calibrate(path, user, runtime, 1097, _probe=actual, _sync=fail_sync)
    storage = destination_ref(path, 8 << 20, 64 << 20, OSError(errno.EIO, "sync"))
    want = calibrate_ref(path, user, runtime, 1097, reference, storage)
    assert result == want and actual.calls == reference.calls
    assert type(result["user_cap"]) is type(user)
    assert list(result) == list(want)
    assert list(result["formatter"]["median_ns"]) == list(want["formatter"]["median_ns"])
    cache, digest = cal._cache_path(cal.calibration_cache_key(path, user, runtime))
    assert Path(cache).read_bytes() == json.dumps(dict(want, _key=digest), sort_keys=True).encode()
    hit = cal.calibrate(path, user, runtime, object(), _probe=unexpected, _sync=unexpected)
    assert hit == dict(want, cache_hit=True)
    _kernel._sp10_clear_cache(memory_only=True)
    disk = cal.calibrate(path, user, runtime, object(), _probe=unexpected, _sync=unexpected)
    assert disk == dict(json.loads(json.dumps(want)), cache_hit=True)
    assert not list(tmp_path.glob(".davinci-lyrdb-probe-*"))


@pytest.mark.parametrize("widths", [(1,), (3, 1, 3, 2), (2**31 - 1, 1), (2**31, 2**33)])
def test_balanced_formatter_injected(widths):
    a, b = Formatter(), Formatter()
    assert cal.measure_formatter(widths, 4097, _probe=a) == formatter_ref(widths, 4097, b)
    assert a.calls == b.calls


def result_or_error(call):
    try:
        return call()
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize("args", [((), 0), ((0,), 0), ((1,), -1), ((1,), (1 << 20) + 1),
                                  ((2**31,), -1), ((1,), 1 << 80)])
def test_native_probe_refusals_and_order(args):
    widths, items = args
    # The former binding admits signed 64-bit items before it admits the width column.
    old = partial(_kernel.facade_calibration_measure, widths, items, _core.lyrdb_format_probe)
    want = result_or_error(old)
    assert isinstance(want, tuple) and issubclass(want[0], Exception)
    assert result_or_error(partial(cal.measure_formatter, *args)) == want


def test_first_error_and_failed_probe_do_not_publish(tmp_path):
    path = tmp_path / "absent" / "destination"
    assert result_or_error(partial(cal.calibrate, path, -1, "bad")) == (
        ValueError, "report threads must be zero or a positive integer")
    assert result_or_error(partial(cal.calibrate, path, 1, "bad")) == result_or_error(partial(int, "bad"))
    assert result_or_error(partial(cal.calibrate, path, 1, 1, object())) == result_or_error(
        partial(os.stat, str(path.parent)))
    path = tmp_path / "out"
    order = []

    def storage(fd):
        assert os.fstat(fd).st_size == 8 << 20
        order.append("storage")

    def refuse(width, items):
        order.append((width, items))
        raise RuntimeError("formatter stopped")

    assert result_or_error(partial(cal.calibrate, path, 1, 2, 13, _probe=refuse, _sync=storage)) == (
        RuntimeError, "formatter stopped")
    assert order == ["storage", (1, 13)]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("n,reserve", [(0, -1), (-7, 2**100), (1, 2**100), (2**75, 0), (1, 0), (4097, 0)])
def test_destination_and_free_space(tmp_path, n, reserve):
    path = tmp_path / "out"
    assert cal._free_bytes("/proc") == free_ref("/proc")
    assert isinstance(cal._free_bytes(tmp_path), int)
    assert cal.process_cpu_availability() == availability_ref()
    got = cal.measure_destination(path, n, reserve)
    assert got == destination_ref(path, n, reserve, (got.get("write_ns"), got.get("sync_ns")))
    assert not list(tmp_path.iterdir())


def test_bulk_bytes_and_sync_errno(tmp_path):
    for n in (0, 1, 256, (1 << 20) + 11):
        path = tmp_path / "bytes"
        with path.open("wb") as f:
            write, sync = cal._write_probe(f.fileno(), n)
        assert min(write, sync) >= 0
        assert path.read_bytes() == (bytes(range(256)) * ((n + 255) // 256))[:n]
    r, w = os.pipe()
    try:
        assert result_or_error(partial(cal._write_probe, w, 0))[1] == str(
            OSError(errno.EINVAL, os.strerror(errno.EINVAL)))
    finally:
        os.close(w)
        os.close(r)
    assert cal.measure_destination(tmp_path / "out", 1, 0, _sync=fail_sync) == destination_ref(
        tmp_path / "out", 1, 0, OSError(errno.EIO, "sync"))


def test_reports_use_pinned_width_and_preserve_bytes(opened, tmp_path, monkeypatch):
    core = opened("flat").core
    original = cal.calibrate
    calls = []

    def measured(path, user, runtime, *, _native):
        calls.append((user, _native))
        return original(path, user, runtime, 17, _native=_native, _probe=Formatter(), _sync=fail_sync)

    monkeypatch.setattr(cal, "calibrate", measured)
    results = []
    for cap in (1, 2, 3):
        path = tmp_path / f"report-{cap}"
        report = _core.Report(path, core, "same", cap)
        for n, dtype in [(0, np.int32), (1, np.int64), (1024, np.int32), (1031, np.int64)]:
            coords = np.resize(np.array([-(2**31), 2**31 - 1, 0, 0], dtype=dtype), n)
            assert report.add_output_edge_arrays("edges", "", cell_ids=np.zeros(n, np.uint32),
                                                 x1=coords, y1=coords, x2=coords, y2=coords) == n
            if n <= 1024:
                assert len(calls) == len(results)
        rings = np.array([(0, 0), (0, 20), (20, 20), (20, 0),
                          (5, 5), (15, 5), (15, 15), (5, 15)], dtype=np.int32)
        assert report.add_output_arrays("hole", "", [0], [0, 2], [0, 4, 8], rings[:, 0], rings[:, 1]) == 1
        assert report.threads == min(cap, report.calibration["cap"])
        assert (cap, True) == calls[-1]
        cal.clear_cache()
        assert report.calibration["threads"] == report.threads
        report.save(False)
        results.append(path.read_bytes())
    assert results[0] == results[1] == results[2]


def test_dynamic_cap_setting_survives_a_process_hit(tmp_path):
    path = tmp_path / "out"
    cap = np.int32(1)
    first = cal.calibrate(path, cap, 1, 17, _probe=Formatter(), _sync=fail_sync)
    hit = cal.calibrate(path, 1, 1, object(), _probe=unexpected, _sync=unexpected)
    assert first["user_cap"] is cap and hit["user_cap"] is cap
    assert hit == dict(first, cache_hit=True)
    assert not list(tmp_path.glob("*.json"))


def test_bytes_path_admission_after_space_and_cache(tmp_path):
    path = os.fsencode(tmp_path / "out")
    assert cal.measure_destination(path, 1, 1 << 100)["reason"] == "low_space"
    assert result_or_error(partial(cal.measure_destination, path, 1, 0)) == (
        TypeError, "Can't mix bytes and non-bytes in path components.")
    assert result_or_error(partial(cal.calibrate, path, 1, 1, object())) == (
        TypeError, "Can't mix bytes and non-bytes in path components.")
    cal.calibrate(os.fsdecode(path), 1, 1, 17, _probe=Formatter(), _sync=fail_sync)
    assert cal.calibrate(path, 1, 1, object())["cache_hit"]


def test_unexpected_legacy_record_error_precedes_probes(tmp_path):
    path = tmp_path / "out"
    key = cal.calibration_cache_key(path, 1, 1)
    cal._write_cache(key, {"threads": 1, "cap": float("inf")})
    assert result_or_error(partial(cal.calibrate, path, 1, 1, object(), _probe=unexpected,
                                   _sync=unexpected)) == result_or_error(partial(int, float("inf")))


@pytest.mark.parametrize("path", [-1, None, 0.5, "nonexistent-calibration-directory", "bad\0path"])
def test_filesystem_refusals(path):
    assert result_or_error(partial(cal._free_bytes, path)) == result_or_error(partial(free_ref, path))


def test_default_formatter_enters_no_python_sample_callback(monkeypatch):
    expected_bytes = _core.lyrdb_format_probe(1, 193)[1]
    monkeypatch.setattr(_core, "lyrdb_format_probe", unexpected)
    monkeypatch.setattr(_kernel, "facade_calibration_measure", unexpected)
    result = cal.measure_formatter((1, 2), 193)
    assert result["bytes"] == expected_bytes
    assert all(len(samples) == 4 and min(samples) > 0 for samples in result["samples_ns"].values())


def test_probe_close_error_precedes_sync_failure(tmp_path):
    def closed(fd):
        os.close(fd)
        raise OSError(errno.EIO, "injected")

    want = OSError(errno.EBADF, os.strerror(errno.EBADF))
    assert result_or_error(partial(cal.measure_destination, tmp_path / "out", 1, 0, _sync=closed)) == (
        type(want), str(want))
    assert not list(tmp_path.glob(".davinci-lyrdb-probe-*"))
