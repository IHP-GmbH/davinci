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
"""Exact native report-calibration policy and its callback boundaries."""

import errno

import pytest

import _gdsgen as G
from davinci import _core, _kernel
from davinci.layout import Layout
from davinci.writer import lyrdb_calibration as cal


@pytest.fixture(autouse=True)
def _isolated_process_cache(monkeypatch):
    monkeypatch.setattr(cal, "_CACHE", {})


@pytest.mark.parametrize("values,want", [
    ([1], 1), ([8, 3, 9], 8), ([7, 4, 0, 5], 4),
    ([-2, -1], -2), ([-3, 0], -2), ([-1, 0], -1),
    ([2**63 - 1, 2**63 - 1], 2**63 - 1),
    ([-2**63, -2**63 + 1], -2**63),
    ([10**100, 10**100 + 3], 10**100 + 1),
    ([-10**100, -10**100 + 3], -10**100 + 1),
])
def test_median_keeps_exact_signed_integer_midpoints(values, want):
    assert cal._median_int(values) == want


def test_median_empty_column_retains_its_error():
    with pytest.raises(IndexError):
        cal._median_int([])


def test_candidates_are_not_limited_to_machine_integers():
    cap = 2**130 + 1
    widths = cal.candidate_widths(cap)
    assert widths == tuple(2**power for power in range(131)) + (cap,)


@pytest.mark.parametrize("widths", [(), (1,), (1, 2, 7), (4, 1, 4)])
def test_native_order_preserves_the_argument_objects(widths):
    orders = cal.balanced_orders(widths)
    assert orders == (widths, widths[::-1], widths[::-1], widths)
    assert orders[0] is widths and orders[3] is widths


@pytest.mark.parametrize("durable", [False, True])
def test_selection_at_exact_tolerance_and_with_large_products(durable):
    scale = 10**90
    formatted = {"bytes": scale, "median_ns": {7: scale * 100, 3: scale * 105 + 1,
                                               5: scale * 105}}
    storage = {"ok": durable, "durable_bytes_s": 10**120}
    assert cal.select_width(formatted, storage) == 5
    assert cal.select_width(formatted, storage, 0) == 7


def test_empty_selection_and_negative_tolerance_keep_their_errors():
    with pytest.raises(ValueError, match="empty"):
        cal.select_width({"median_ns": {}}, {"ok": False})
    with pytest.raises(ValueError, match="empty"):
        cal.select_width({"median_ns": {1: 100}}, {"ok": False}, -1)


@pytest.mark.parametrize("values,want", [
    ((3, 0, 0), 3_000_000_000), ((10**100, 7, 6), 10**109 // 13),
    ((-5, 4, 2), -5_000_000_000 // 6), ((7, -5, 2), 7_000_000_000),
])
def test_native_durable_rate_uses_floor_division(values, want):
    assert _kernel.facade_calibration_rate(*values) == want


def test_metadata_policy_keeps_unbounded_limits():
    huge = 10**100
    assert _kernel.facade_calibration_availability([huge, 7, 8]) == 7
    assert _kernel.facade_calibration_cap(huge, 0, huge - 1) == huge - 1
    assert _kernel.facade_calibration_cap(8, 3, 7) == 3
    assert _kernel.facade_calibration_cap(8, 0, -1) == 1
    assert _kernel.facade_calibration_required(huge, 0) == 5 * huge
    assert _kernel.facade_calibration_required(5, 100) == 105


@pytest.mark.parametrize("widths", [(1,), (1, 2, 7), (4, 1, 4)])
def test_schedule_and_reductions_are_native(monkeypatch, widths):
    calls = []

    def probe(width, items):
        calls.append((width, items))
        return 2**63 - len(calls), items * 271

    def refuse(*_args):
        raise AssertionError("Python schedule or median executed")

    monkeypatch.setattr(_core, "lyrdb_format_probe", probe)
    monkeypatch.setattr(cal, "balanced_orders", refuse)
    monkeypatch.setattr(cal, "_median_int", refuse)
    result = cal.measure_formatter(widths, 17)
    schedule = [width for order in (widths, widths[::-1], widths[::-1], widths)
                for width in order]
    assert calls == [(widths[0], 17)] + [(width, 17) for width in schedule]
    assert result["items"] == 17 and result["bytes"] == 17 * 271
    expected = {width: [] for width in widths}
    for position, width in enumerate(schedule, 2):
        expected[width].append(2**63 - position)
    assert result["samples_ns"] == expected
    for width, values in expected.items():
        ordered = sorted(values)
        middle = len(ordered) // 2
        assert result["median_ns"][width] == (ordered[middle - 1] + ordered[middle]) // 2


@pytest.mark.parametrize("failure", [1, 4])
def test_native_schedule_stops_at_the_original_callback_error(failure):
    calls = []
    error = OSError(errno.EIO, "injected formatter failure")

    def probe(width, items):
        calls.append((width, items))
        if len(calls) == failure:
            raise error
        return 1, 19

    with pytest.raises(OSError) as caught:
        _kernel.facade_calibration_measure((1, 2), 3, probe)
    assert caught.value is error and len(calls) == failure


def test_native_schedule_refuses_empty_candidates():
    with pytest.raises(IndexError):
        cal.measure_formatter((), 10)


@pytest.mark.parametrize("deep", [False, True])
def test_report_bytes_match_before_and_after_native_calibration(monkeypatch, tmp_path, deep):
    shape = G.boundary(1, 0, [(0, 0), (10, 0), (10, 20), (0, 20)])
    cells = G.structure("LEAF", shape)
    if deep:
        cells += G.structure("MID", G.sref("LEAF", 30, 40, angle=90))
        cells += G.structure("INNER", G.sref("MID", 50, 60, reflect=True))
        placements = b"".join(G.sref("INNER", i * 100, 0, angle=angle, reflect=mirror)
                              for i, (angle, mirror) in enumerate(
                                  [(a, m) for a in (0, 90, 180, 270) for m in (False, True)]))
        cells += G.structure("TOP", placements + G.aref("INNER", 0, 0, 2, 2, 1000, 2000))
    path = tmp_path / "calibration.gds"
    path.write_bytes(G.library(cells))
    layout = Layout(path)
    layer = layout.read_layer(1, 0)
    seen = []
    real = _kernel.facade_calibration_measure

    def measured(widths, items, probe):
        seen.append((tuple(widths), items))
        return real(widths, items, probe)

    monkeypatch.setattr(_kernel, "facade_calibration_measure", measured)
    monkeypatch.setattr(cal, "measure_destination", lambda _path: {"ok": False})
    monkeypatch.setattr(cal, "_cached", lambda _key: None)
    monkeypatch.setattr(cal, "_write_cache", lambda *_args: None)
    original_calibrate = cal.calibrate

    def bounded_calibrate(path, threads, runtime_cap):
        if not native:
            return {"threads": 1}
        return original_calibrate(path, threads, runtime_cap, items=16)

    monkeypatch.setattr(cal, "calibrate", bounded_calibrate)
    first = tmp_path / "first.lyrdb"
    second = tmp_path / "second.lyrdb"
    for destination, native in ((first, False), (second, True)):
        report = _core.report(str(destination), layout.core, title="same", threads=1)
        if native:
            assert report.threads == 1
        report.add_output(layer, category="same")
        report.save(deep)
    assert seen == [((1,), 16)]
    assert first.read_bytes() == second.read_bytes()


def test_policy_wrappers_enter_each_native_boundary(monkeypatch):
    calls = []
    for name in ("widths", "orders", "median", "select", "availability", "cap", "required", "rate"):
        attribute = "facade_calibration_" + name
        original = getattr(_kernel, attribute)

        def traced(*args, _name=name, _original=original):
            calls.append(_name)
            return _original(*args)

        monkeypatch.setattr(_kernel, attribute, traced)
    cal.candidate_widths(3)
    cal.balanced_orders((1, 2))
    cal._median_int([1, 2])
    cal.select_width({"median_ns": {1: 1}}, {"ok": False})
    cal.process_cpu_availability()
    monkeypatch.setattr(cal, "_cached", lambda _key: None)
    monkeypatch.setattr(cal, "_write_cache", lambda *_args: None)
    monkeypatch.setattr(cal, "measure_destination", lambda _path: {"ok": False})
    monkeypatch.setattr(cal, "measure_formatter", lambda *_args: {"median_ns": {1: 1}})
    cal.calibrate("output.lyrdb", 1, 1)
    _kernel.facade_calibration_required(4, 0)
    _kernel.facade_calibration_rate(4, 1, 2)
    assert set(calls) == {"widths", "orders", "median", "select", "availability", "cap", "required", "rate"}


def test_native_integer_marshalling_accepts_booleans():
    assert cal.candidate_widths(True) == (1,)
    assert cal._median_int([False, True]) == 0
    assert cal.select_width({"median_ns": {True: True}}, {"ok": False}, False) == 1
    assert _kernel.facade_calibration_cap(8, True, 3) == 1


def test_native_integer_marshalling_has_no_decimal_digit_limit():
    huge = 1 << 20000
    assert cal._median_int([huge, huge + 3]) == huge + 1
    assert cal._median_int([-huge, -huge + 3]) == -huge + 1
    assert _kernel.facade_calibration_rate(huge, 7, 6) == huge * 1_000_000_000 // 13
    formatted = {"bytes": huge, "median_ns": {7: huge, 3: huge + 1}}
    assert cal.select_width(formatted, {"ok": True, "durable_bytes_s": huge}) == 3
