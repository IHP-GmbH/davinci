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
"""Compare measured region and host costs, command scopes and child route counters."""

import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _cpphier, _flatlog, _kernel, _runcontext, cmdscope, cpproute
from davinci.settings import settings
from _deliberate import forking


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(cpproute, "_ROUTED", _kernel._RouteCounts())
    monkeypatch.setattr(cpproute, "_FALLEN", _kernel._RouteCounts())
    monkeypatch.setattr(_flatlog, "_STATISTICS", _kernel._FlatStatistics())
    monkeypatch.setattr(_flatlog, "_ENABLED", True)


TICKET = ("3/5", "outer", "admitted", 21, 2, 4.25, 80.0)


@pytest.fixture
def measurements(monkeypatch):
    monkeypatch.setattr(_flatlog, "_flat_clock", lambda: 81.125)
    monkeypatch.setattr(_flatlog, "_rss_mib", lambda: 6.75)
    lines = []
    monkeypatch.setattr(_flatlog, "log", lines.append)
    return lines


def model_cost(ticket, source, host):
    if ticket is None:
        return None
    elapsed, after = 81.125 - ticket[6], 6.75
    if host:
        x, y, sizes = source.x, source.y, source.sizes
        size = sum(int(c.nbytes) for c in (x, y, sizes))
        rows, points = int(sizes.shape[0]), int(x.shape[0])
    else:
        counts = source.build_counts()
        rows, points = counts if counts is not None else (int(source.count()), int(source.vertex_count()))
        size = 16 * points + 64 * rows
    layer, name, why, stored, cells, before, _ = ticket
    message = (f"[FLAT] layer={layer} cmd={name} why={why} stored_rows={stored} cells={cells} "
               f"flat_rows={rows} flat_points={points} bytes={size} seconds={elapsed:.6f} "
               f"rss_mib={before:.3f}->{after:.3f} pid={os.getpid()}")
    return message, (1, size, elapsed)


def outcome(call):
    try:
        return call()
    except Exception as exc:
        return type(exc), str(exc)


def columns(rings, dtype):
    return (np.array([x for ring in rings for x, y in ring], dtype),
            np.array([y for ring in rings for x, y in ring], dtype),
            np.array([len(ring) for ring in rings], np.int64))


def box(left, width=12):
    return [(left, 0), (left, width), (left + width, width), (left + width, 0)]


@pytest.mark.parametrize("recorded", [False, True])
@pytest.mark.parametrize("dtype,left,kind", [
    (np.int32, 0, "empty"), (np.int32, -(1 << 31), "one"), (np.int32, (1 << 31) - 13, "one"),
    (np.int64, 1 << 34, "duplicates"), (np.int32, 0, "hole"), (np.int64, -(1 << 32), "hole")])
def test_native_region_counts(measurements, recorded, dtype, left, kind):
    hull = box(left)
    hole = [(left + 2, 2), (left + 8, 2), (left + 8, 8), (left + 2, 8)]
    rings = {"empty": [], "one": [hull], "duplicates": [hull, hull], "hole": [hull, hole]}[kind]
    if recorded:
        region = _kernel.Region.from_spans(0, *columns(rings, dtype), clockwise=True)
    elif kind == "hole":
        region = _kernel.Region.from_merged_rings(0, *columns(rings, np.int64))
    else:
        region = _kernel.Region.from_rings(0, *columns(rings, dtype), merge=False)
    rows = len(rings) - (kind == "hole" or (recorded and kind == "duplicates"))
    points = sum(map(len, rings)) - (4 if recorded and kind == "duplicates" else 0)
    source = SimpleNamespace(build_counts=lambda: (rows, points) if recorded else None,
                             count=lambda: rows, vertex_count=lambda: points)
    expected, costs = model_cost(TICKET, source, False)
    assert _flatlog.finish(TICKET, region) is None
    assert measurements == [expected] and _flatlog.totals() == costs


@pytest.mark.parametrize("x, y, sizes", [
    (np.array([], np.int32), np.array([], np.int64), np.array([], np.uint32)),
    (np.array([-2**31, 2**31 - 1], np.int32), np.zeros(2, np.int64), np.ones(2, np.uint32)),
    (np.arange(16, dtype=np.int64)[::2], np.zeros(8, np.int32), np.array([4, 4], np.int64)),
    (SimpleNamespace(nbytes=2**90, shape=(2**65,)), SimpleNamespace(nbytes="30"),
     SimpleNamespace(nbytes=3, shape=(2**32,))),
])
def test_host_columns_use_reported_widths_and_counts(measurements, x, y, sizes):
    source = SimpleNamespace(x=x, y=y, sizes=sizes)
    expected, costs = model_cost(TICKET, source, True)
    _flatlog.finish_host(TICKET, source)
    assert measurements == [expected] and _flatlog.totals() == costs


@pytest.mark.parametrize("counts", [(2**80, 3), None, (-3, 4), (), (1, 2, 3), (None, "bad")])
def test_region_protocol_and_refusals(measurements, counts):
    source = SimpleNamespace(build_counts=lambda: counts, count=lambda: "bad rows", vertex_count=lambda: "bad points")
    expected = outcome(lambda: model_cost(TICKET, source, False))
    actual = outcome(lambda: _flatlog.finish(TICKET, source))
    if actual is None:
        line, costs = expected
        assert measurements == [line] and _flatlog.totals() == costs
    else:
        assert actual == expected and not measurements and _flatlog.totals() == (0, 0, 0.0)


def test_uncached_region_reads_counts_once_in_order(measurements):
    trace = []

    def field(name, value):
        def read():
            trace.append(name)
            return value
        return read

    source = SimpleNamespace(build_counts=field("build", None), count=field("rows", "3"),
                             vertex_count=field("points", "24"))
    expected_line, costs = model_cost(TICKET, source, False)
    order = trace[:]
    trace.clear()
    _flatlog.finish(TICKET, source)
    assert trace == order == ["build", "rows", "points"]
    assert measurements == [expected_line] and _flatlog.totals() == costs


@pytest.mark.parametrize("ticket, source, host", [
    (None, object(), True), (None, object(), False), ((), object(), False),
    ((), object(), True), ((*TICKET[:6], "bad clock"), object(), False),
    (TICKET, SimpleNamespace(x=None, y=None), True),
    (TICKET, SimpleNamespace(x=SimpleNamespace(nbytes="bad x"), y=None, sizes=None), True),
    (TICKET, SimpleNamespace(x=SimpleNamespace(nbytes=2), y=SimpleNamespace(nbytes=3),
                             sizes=SimpleNamespace(nbytes=0, shape=("bad rows",))), True),
])
def test_first_measurement_error(measurements, ticket, source, host):
    call = _flatlog.finish_host if host else _flatlog.finish
    assert outcome(lambda: call(ticket, source)) == outcome(lambda: model_cost(ticket, source, host))
    assert measurements == [] and _flatlog.totals() == (0, 0, 0.0)


class ScopeModel(threading.local):
    def __init__(self):
        self.depth = 0
        self.readings = {}

    def enter(self):
        self.depth += 1
        return perf_counter()

    def leave(self, started):
        self.depth -= 1
        if self.depth == 0:
            self.readings.clear()

    def reading(self, name, read):
        if not self.depth:
            return read()
        try:
            return self.readings[name]
        except KeyError:
            value = self.readings[name] = read()
            return value


def scope_trace(api):
    calls = []
    trace = []

    def read():
        exc = sys.exc_info()[1]
        calls.append((type(exc), str(exc)))
        return [len(calls)]

    def emit(key, getter):
        return outcome(lambda: api.reading(key, getter))

    trace.append(emit([], read))
    outer = api.enter()
    inner = api.enter()
    try:
        value = emit("free", read)
        trace.append((value, emit("free", None) is value))
        trace.extend((emit([], None), emit("missing", None), emit("missing", read)))
        trace.extend((emit(1, read), emit(True, None)))
        trace.append(emit("reentered", lambda: (emit("reentered", read), "outer")))
        trace.append(emit("reentered", None))
    finally:
        api.leave(inner)
        trace.append(emit("free", None) is value)
        api.leave(outer)
    trace.append(emit("free", read))
    return trace, calls


def test_nested_readings_callback_identity_and_errors(monkeypatch):
    synced, closed = [], []
    monkeypatch.setattr(_runcontext, "sync", lambda: synced.append(True))
    monkeypatch.setattr(cmdscope, "after_command", closed.append)
    before = perf_counter()
    assert scope_trace(cmdscope) == scope_trace(ScopeModel())
    assert synced == [True] and len(closed) == 1
    assert before - .000001 <= closed[0] <= perf_counter() + .000001


def test_sync_and_close_failures_restore_depth(monkeypatch):
    def fail():
        raise ValueError("settings refused")

    def close(started):
        raise LookupError("heap after command")

    monkeypatch.setattr(_runcontext, "sync", fail)
    assert outcome(cmdscope.enter) == (ValueError, "settings refused")
    assert cmdscope.reading([], lambda: 7) == 7
    monkeypatch.setattr(_runcontext, "sync", lambda: None)
    monkeypatch.setattr(cmdscope, "after_command", close)
    started = cmdscope.enter()
    assert cmdscope.reading("x", lambda: 12) == 12
    assert outcome(lambda: cmdscope.leave(started)) == (LookupError, "heap after command")
    assert cmdscope.reading("x", lambda: 13) == 13


def test_threads_have_disjoint_readings(monkeypatch):
    monkeypatch.setattr(_runcontext, "sync", lambda: None)
    monkeypatch.setattr(cmdscope, "after_command", lambda start: None)

    def exercise(api):
        barrier = threading.Barrier(2)

        def worker(value):
            start = api.enter()
            try:
                first = api.reading("same", lambda: value)
                barrier.wait(timeout=10)
                return first, api.reading("same", lambda: -1)
            finally:
                api.leave(start)

        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(worker, [17, 19]))

    assert exercise(cmdscope) == exercise(ScopeModel()) == [(17, 17), (19, 19)]


def test_route_key_protocol_and_export_order():
    model = Counter()

    class Key(str):
        pass

    def record(name):
        model[name] += 1

    for name in ("a", "a", "b", "", "\ud800", Key("b"), -2**31, 2**70, True, 1, []):
        assert outcome(lambda: cpproute.count_route(name)) == outcome(lambda: record(name))
        report = cpproute.route_counts()
        assert list(report["cpp"].items()) == list(model.items())
        report["cpp"].clear()
    assert cpproute.route_counts() == {"cpp": dict(model), "fallback": {}}


def reset_model(routed, fallen, hier, context):
    routed.clear()
    fallen.clear()
    if hier is not None:
        hier._ANSWERED.clear()
        hier._REFUSED.clear()
    context.set(None)


@pytest.mark.parametrize("loaded", [False, True])
def test_worker_reset_only_clears_loaded_diagnostics(loaded, monkeypatch):
    import contextvars

    def hierarchy():
        return SimpleNamespace(_ANSWERED=Counter(area=4), _REFUSED=Counter(refused=3)) if loaded else None

    routed, fallen, hier = Counter(area=1), Counter(denied=1), hierarchy()
    live_hier = hierarchy()
    monkeypatch.setitem(sys.modules, "davinci._cpphier", live_hier)
    current = contextvars.ContextVar("model_context", default=None)
    current.set("outer")
    cpproute.count_route("area")
    cpproute._FALLEN["denied"] += 1
    reset_model(routed, fallen, hier, current)
    with _flatlog.command("outer", None):
        cpproute._after_fork()
        assert _flatlog._CURRENT.get() is current.get()
    assert cpproute.route_counts() == {"cpp": dict(routed), "fallback": dict(fallen)}
    if loaded:
        assert vars(live_hier) == vars(hier)


def test_fork_preserves_readings_and_admissions_only(measurements):
    class Read:
        pass

    read = Read()
    model = ScopeModel()
    parent = cmdscope.enter()
    expected_parent = model.enter()
    try:
        with _flatlog.command("parent", read):
            _flatlog.note(read, "admission", True)
            _flatlog.note(read, "parent refusal")
            cpproute.count_route("parent")
            cpproute._FALLEN["parent"] += 1
            _flatlog._finish(TICKET, 1, 4, 128, 1.125, 6.75)
            assert cmdscope.reading("free", lambda: 13) == model.reading("free", lambda: 13)
            with forking():
                pid = os.fork()
            if pid == 0:
                try:
                    assert cpproute.route_counts() == {"cpp": {}, "fallback": {}}
                    assert _cpphier.route_counts()["hier"] == _cpphier.route_counts()["refused"] == {}
                    assert _flatlog.totals() == (0, 0, 0.0)
                    assert _flatlog.start(read)[1:3] == ("unknown", "admission")
                    assert cmdscope.reading("free", lambda: 19) == model.reading("free", lambda: 19)
                    cpproute.count_route("child")
                    assert cpproute.route_counts()["cpp"] == {"child": 1}
                except BaseException:
                    os._exit(1)
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            assert os.waitstatus_to_exitcode(status) == 0
            assert cpproute.route_counts() == {"cpp": {"parent": 1}, "fallback": {"parent": 1}}
            assert _flatlog.start(read)[1:3] == ("parent", "parent refusal")
            assert _flatlog.totals() == (1, 128, 1.125)
    finally:
        cmdscope.leave(parent)
        model.leave(expected_parent)
