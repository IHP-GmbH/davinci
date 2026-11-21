# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Adaptive LYRDB formatter calibration and its failure boundaries."""
import errno
import tempfile

import numpy as np
import pytest

from davinci import _core
from davinci.writer import lyrdb_calibration as cal


@pytest.fixture(autouse=True)
def _empty_calibration_cache(monkeypatch, tmp_path):
    """Make cache-hit assertions independent of test order and of other runs.

    The persistent cache is a file in the temp folder named by the build, the device, the threads and the cap -- not
    by the test -- so a concurrent run of the same build can fill it between the clear and the first call. Each test
    gets its own temp folder for it (``tempfile.tempdir``, restored after the test).
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cal.clear_cache()
    yield
    cal.clear_cache()


@pytest.mark.parametrize("cap,want", [
    (1, (1,)), (2, (1, 2)), (3, (1, 2, 3)),
    (8, (1, 2, 4, 8)), (24, (1, 2, 4, 8, 16, 24)),
])
def test_candidate_widths_include_the_exact_cap(cap, want):
    assert cal.candidate_widths(cap) == want


def test_candidate_widths_refuse_a_nonpositive_cap():
    with pytest.raises(ValueError, match="positive"):
        cal.candidate_widths(0)


def test_orders_balance_forward_and_reverse_positions():
    widths = (1, 2, 4, 7)
    orders = cal.balanced_orders(widths)
    assert orders == (widths, widths[::-1], widths[::-1], widths)
    for width in widths:
        assert [order.index(width) for order in orders].count(
            len(widths) - 1 - widths.index(width)) == 2


def test_process_availability_takes_the_smallest_limit(monkeypatch):
    monkeypatch.setattr(cal.os, "cpu_count", lambda: 24)
    monkeypatch.setattr(cal.os, "process_cpu_count", lambda: 12,
                        raising=False)
    monkeypatch.setattr(cal.os, "sched_getaffinity", lambda _pid: set(range(6)))
    assert cal.process_cpu_availability() == 6


def test_selection_uses_smallest_width_inside_tolerance():
    formatted = {"bytes": 1000, "median_ns": {1: 110, 2: 103, 4: 100}}
    assert cal.select_width(formatted, {"ok": False}) == 2


def test_storage_binding_can_make_the_smallest_width_best_enough():
    formatted = {"bytes": 1000, "median_ns": {1: 110, 2: 103, 4: 100}}
    storage = {"ok": True, "durable_bytes_s": 1000}
    assert cal.select_width(formatted, storage) == 1


def test_cache_key_invalidates_runtime_device_and_build(monkeypatch, tmp_path):
    state = {"device": 7, "build": 1}
    monkeypatch.setattr(cal, "_parent_device",
                        lambda _path: (str(tmp_path), state["device"]))
    monkeypatch.setattr(cal, "_file_identity",
                        lambda path: (path, state["build"], 0))
    monkeypatch.setattr(cal, "process_cpu_availability", lambda: 8)
    first = cal.calibration_cache_key(str(tmp_path / "a"), 4, 8)
    assert first != cal.calibration_cache_key(str(tmp_path / "a"), 4, 4)
    state["device"] = 8
    assert first != cal.calibration_cache_key(str(tmp_path / "a"), 4, 8)
    state["device"], state["build"] = 7, 2
    assert first != cal.calibration_cache_key(str(tmp_path / "a"), 4, 8)


def test_destination_probe_is_durable_and_cleans_up(tmp_path):
    result = cal.measure_destination(str(tmp_path / "out.lyrdb"),
                                     byte_count=256 << 10, reserve=0)
    assert result["ok"] and result["write_ns"] > 0
    assert result["sync_ns"] >= 0 and result["durable_bytes_s"] > 0
    assert not list(tmp_path.glob(".davinci-lyrdb-probe-*"))


def test_low_space_skips_the_probe_without_creating_a_file(monkeypatch,
                                                           tmp_path):
    monkeypatch.setattr(cal, "_free_bytes", lambda _parent: 0)
    result = cal.measure_destination(str(tmp_path / "out.lyrdb"), 4096, 0)
    assert result["reason"] == "low_space"
    assert not list(tmp_path.glob(".davinci-lyrdb-probe-*"))


def test_probe_failure_still_cleans_up(monkeypatch, tmp_path):
    def fail_sync(_fd):
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(cal.os, "fdatasync", fail_sync)
    result = cal.measure_destination(str(tmp_path / "out.lyrdb"), 4096, 0)
    assert result["reason"] == f"io_error:{errno.EIO}"
    assert not list(tmp_path.glob(".davinci-lyrdb-probe-*"))


def test_native_probe_formats_identical_bytes_at_each_width():
    one_ns, one_bytes = _core.lyrdb_format_probe(1, 2048)
    two_ns, two_bytes = _core.lyrdb_format_probe(2, 2048)
    assert one_ns > 0 and two_ns > 0
    assert one_bytes == two_bytes and one_bytes > 2048


@pytest.mark.parametrize("threads,items", [(0, 10), (1, 0), (1, 1 << 21)])
def test_native_probe_refuses_invalid_bounds(threads, items):
    with pytest.raises((ValueError, OverflowError), match="probe"):
        _core.lyrdb_format_probe(threads, items)


def _fake_measurements(monkeypatch):
    """Install deterministic formatter and storage measurements."""
    calls = {"format": 0, "storage": 0}

    def formatted(widths, items):
        calls["format"] += 1
        return {"items": items, "bytes": items * 256,
                "median_ns": {width: 1_000_000 // width for width in widths},
                "samples_ns": {width: [1_000_000 // width] * 4
                               for width in widths}}

    def storage(path):
        calls["storage"] += 1
        return {"ok": False, "reason": "low_space", "device": 1}

    monkeypatch.setattr(cal, "measure_formatter", formatted)
    monkeypatch.setattr(cal, "measure_destination", storage)
    monkeypatch.setattr(cal, "process_cpu_availability", lambda: 8)
    return calls


def test_calibration_honours_user_cap_and_hits_cache(monkeypatch, tmp_path):
    calls = _fake_measurements(monkeypatch)
    path = str(tmp_path / "out.lyrdb")
    first = cal.calibrate(path, threads=3, runtime_cap=8)
    second = cal.calibrate(path, threads=3, runtime_cap=8)
    assert first["threads"] <= 3 and first["cap"] == 3
    assert not first["cache_hit"] and second["cache_hit"]
    assert calls == {"format": 1, "storage": 1}


def test_persistent_cache_survives_process_cache_clear(monkeypatch, tmp_path):
    calls = _fake_measurements(monkeypatch)
    path = str(tmp_path / "out.lyrdb")
    first = cal.calibrate(path, threads=4, runtime_cap=8)
    cal._CACHE.clear()
    second = cal.calibrate(path, threads=4, runtime_cap=8)
    assert not first["cache_hit"] and second["cache_hit"]
    assert second["threads"] == first["threads"]
    assert calls == {"format": 1, "storage": 1}


def test_cache_write_failure_removes_its_temporary(monkeypatch, tmp_path):
    final = tmp_path / "cache.json"
    monkeypatch.setattr(cal, "_cache_path",
                        lambda _key: (str(final), "digest"))

    def fail_replace(_source, _destination):
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(cal.os, "replace", fail_replace)
    cal._write_cache((1,), {"threads": 1, "cap": 1})
    assert not list(tmp_path.glob(".davinci-lyrdb-cache-*"))


def test_report_uses_selected_width_and_preserves_bytes(monkeypatch, opened,
                                                        tmp_path):
    _fake_measurements(monkeypatch)
    layout = opened("flat")
    layer = layout.read_layer(1, 0)
    paths = [tmp_path / "one.lyrdb", tmp_path / "three.lyrdb"]
    reports = [_core.report(str(path), layout.core, title="same", threads=n)
               for path, n in zip(paths, (1, 3))]
    for report in reports:
        report.add_output(layer, category="same")
        report.save(False)
    assert reports[0].threads == 1 and 1 <= reports[1].threads <= 3
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_python_report_surface_passes_the_user_cap(monkeypatch, opened,
                                                   tmp_path):
    import davinci.report as report_module
    _fake_measurements(monkeypatch)
    report = report_module.report(str(tmp_path / "wrapped.lyrdb"),
                                  opened("flat"), threads=2)
    assert 1 <= report.threads <= 2
    assert report.calibration["user_cap"] == 2


def _counting_calibrate(monkeypatch):
    """Count calibrations, with the deterministic measurements installed."""
    _fake_measurements(monkeypatch)
    real = cal.calibrate
    seen = []

    def counted(*args, **kwargs):
        seen.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(cal, "calibrate", counted)
    return seen


def _edges(report, count):
    """Write `count` edge items into `report`; return the item count."""
    values = np.arange(count, dtype=np.int32)
    return report.add_output_edge_arrays(
        "edges", "", cell_ids=np.zeros(count, dtype=np.uint32),
        x1=values, y1=values + 1, x2=values + 2, y2=values + 3)


def test_a_report_of_small_outputs_never_calibrates(monkeypatch, opened,
                                                    tmp_path):
    seen = _counting_calibrate(monkeypatch)
    report = _core.report(str(tmp_path / "small.lyrdb"),
                          opened("flat").core, title="small")
    assert _edges(report, 1024) == 1024
    report.save(False)
    assert seen == []


def test_a_larger_output_calibrates_once(monkeypatch, opened, tmp_path):
    seen = _counting_calibrate(monkeypatch)
    report = _core.report(str(tmp_path / "large.lyrdb"),
                          opened("flat").core, title="large", threads=3)
    assert _edges(report, 1025) == 1025
    assert _edges(report, 4096) == 4096
    report.save(False)
    assert len(seen) == 1 and 1 <= report.threads <= 3
    assert len(seen) == 1


def test_reading_the_width_calibrates(monkeypatch, opened, tmp_path):
    seen = _counting_calibrate(monkeypatch)
    report = _core.report(str(tmp_path / "read.lyrdb"),
                          opened("flat").core, title="read", threads=2)
    assert seen == []
    assert report.calibration["user_cap"] == 2 and len(seen) == 1
    assert 1 <= report.threads <= 2 and len(seen) == 1


def test_a_negative_cap_is_refused_at_declaration(opened, tmp_path):
    with pytest.raises(ValueError, match="zero or a positive"):
        _core.report(str(tmp_path / "bad.lyrdb"), opened("flat").core,
                     threads=-1)
