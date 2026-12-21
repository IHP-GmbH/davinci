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
"""Differential tests for command attribution, weak admissions and flatten totals."""

import contextlib
import contextvars
import gc
import os
import weakref
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

import davinci
from davinci import _flatlog, _kernel, cpproute
from davinci._cppcmds import CppCommandsMixin
from davinci.settings import settings


class Operand:
    pass


def slot(layer, name, default=None):
    try:
        return object.__getattribute__(layer, name)
    except AttributeError:
        return default


def base(layer):
    root = slot(layer, "_hbase")
    if root is not None:
        return root
    source = slot(layer, "_source")
    return layer if source is None else source


class FlatModel:
    """The outer context, weak table and process totals at the original interface."""

    def __init__(self):
        self.enabled = True
        self.current = contextvars.ContextVar("model_flat", default=None)
        self.admissions = {}
        self.cost = [os.getpid(), 0, 0, 0.0]
        self.lines = []

    @contextlib.contextmanager
    def command(self, name, receiver):
        if not self.enabled or self.current.get() is not None:
            yield
            return
        token = self.current.set((name, receiver, {}))
        try:
            yield
        finally:
            self.current.reset(token)

    def note(self, layer, reason, remember=False):
        if not self.enabled:
            return
        command = self.current.get()
        if layer is None and command is not None:
            layer = command[1]
        if layer is None:
            return
        read = base(layer)
        key = id(read)
        if command is not None:
            command[2][key] = reason
        if remember:
            def forget(ref):
                if self.admissions.get(key, (None,))[0] is ref:
                    del self.admissions[key]
            self.admissions[key] = weakref.ref(read, forget), reason

    def reason_for(self, layer):
        read = base(layer)
        command = self.current.get()
        if command is not None and id(read) in command[2]:
            return command[2][id(read)]
        entry = self.admissions.get(id(read))
        return entry[1] if entry is not None and entry[0]() is read else "unknown"

    def start(self, layer, why=None, stored_rows=None, cells=None, force_reason=False):
        if not self.enabled:
            return None
        read = base(layer)
        sizes, table = slot(read, "_sizes"), slot(read, "_ctable")
        if sizes is None and table is not None:
            sizes = table["sizes"]
        if stored_rows is None:
            stored_rows = 0 if sizes is None else int(sizes.shape[0])
        if cells is None:
            cells = int(getattr(slot(read, "_layout"), "cell_count", 0))
        identity = f"{slot(layer, '_layer', '?')}/{slot(layer, '_datatype', '?')}"
        current = self.current.get()
        name = "unknown" if current is None else current[0]
        reason = self.reason_for(layer)
        if force_reason or reason == "unknown":
            reason = why or "unknown"
        return identity, name, reason, stored_rows, cells, 12.125, 80.25

    def totals(self):
        if self.cost[0] != os.getpid():
            self.cost[:] = [os.getpid(), 0, 0, 0.0]
        return tuple(self.cost[1:])

    def finish(self, ticket, rows, points, size, elapsed, after):
        self.totals()
        self.cost[1] += 1
        self.cost[2] += size
        self.cost[3] += elapsed
        layer, name, why, stored, cells, before, _ = ticket
        self.lines.append(
            f"[FLAT] layer={layer} cmd={name} why={why} stored_rows={stored} cells={cells} "
            f"flat_rows={rows} flat_points={points} bytes={size} seconds={elapsed:.6f} "
            f"rss_mib={before:.3f}->{after:.3f} pid={os.getpid()}")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(_flatlog, "_STATISTICS", _kernel._FlatStatistics())
    monkeypatch.setattr(_flatlog, "_ENABLED", True)


@pytest.fixture
def measurements(monkeypatch):
    monkeypatch.setattr(_flatlog, "_rss_mib", lambda: 12.125)
    monkeypatch.setattr(_flatlog, "_flat_clock", lambda: 80.25)
    lines = []
    monkeypatch.setattr(_flatlog, "log", lines.append)
    return lines


def outcome(call):
    try:
        return call()
    except Exception as exc:
        return type(exc), str(exc)


def exercise(api, read, alias, view):
    other = Operand()
    api.note(read, "accepted", remember=True)
    trace = [api.start(alias, "unused"), api.reason_for(other)]
    with api.command("outside", view):
        api.note(None, "initial refusal")
        trace.append(api.start(alias))
        with pytest.raises(ValueError, match="nested refusal"), api.command("inside", other):
            api.note(None, "later refusal")
            api.note(other, "separate")
            trace.extend((api.start(alias), api.start(other, "forced", force_reason=True)))
            raise ValueError("nested refusal")
        trace.append(contextvars.Context().run(api.start, view))
        copied = contextvars.copy_context()
    trace.extend((api.start(view), copied.run(api.start, view)))
    return trace


@pytest.mark.parametrize("sizes", [None, np.array([], np.int32), np.array([4], np.int64),
                                   np.array([4, 4, 4], np.uint32)])
def test_context_admissions_and_stored_rows(sizes, measurements):
    read, alias, view = Operand(), Operand(), Operand()
    read._ctable = None if sizes is None else {"sizes": sizes}
    read._layout = SimpleNamespace(cell_count="17")
    alias._source = view._hbase = read
    view._source = Operand()
    alias._layer, alias._datatype = -(1 << 31), (1 << 31) - 1
    assert exercise(_flatlog, read, alias, view) == exercise(FlatModel(), read, alias, view)


def weak_lifetimes(api):
    reads = [Operand() for _ in range(3)]
    reason = Operand()
    gone = weakref.ref(reason)
    for read in reads:
        api.note(read, reason, remember=True)
    del read, reason
    previous = weakref.getweakrefs(reads[0])[0]
    api.note(reads[0], "new", remember=True)
    previous.__callback__(previous)  # a delayed callback for a superseded admission
    reads.pop(1)
    still_held = gone() is api.reason_for(reads[-1])
    reads.pop()
    gc.collect()
    return still_held, gone() is None, api.reason_for(reads[0]), api.reason_for(Operand())


def test_expired_and_replaced_admissions():
    assert weak_lifetimes(_flatlog) == weak_lifetimes(FlatModel()) == (True, True, "new", "unknown")


def test_refused_remember_keeps_local_note(measurements):
    # The weakref refusal follows the command-local write.
    read = []
    model = FlatModel()
    with model.command("test", read), _flatlog.command("test", read):
        assert outcome(lambda: _flatlog.note(None, "local", True)) == outcome(lambda: model.note(None, "local", True))
        assert _flatlog.reason_for(read) == model.reason_for(read) == "local"


def test_metadata_and_reason_error_order(measurements):
    model = FlatModel()
    read = Operand()
    read._ctable = {}
    read._layout = SimpleNamespace(cell_count="bad cells")
    for rows in (None, 44):
        assert outcome(lambda: _flatlog.start(read, stored_rows=rows)) == outcome(lambda: model.start(read, stored_rows=rows))
    read._ctable = {"sizes": SimpleNamespace(shape=("bad rows",))}
    assert outcome(lambda: _flatlog.start(read)) == outcome(lambda: model.start(read))
    assert outcome(lambda: _flatlog.start(read, stored_rows=1)) == outcome(lambda: model.start(read, stored_rows=1))

    class Reason:
        def __eq__(self, other):
            raise LookupError("reason comparison")

        def __bool__(self):
            raise TypeError("reason truth")

    reason = Reason()
    with _flatlog.command("a", read), model.command("a", read):
        _flatlog.note(read, reason)
        model.note(read, reason)
        for forced in (False, True, reason):
            def start(api):
                return api.start(read, reason, 2, 3, forced)
            assert outcome(lambda: start(_flatlog)) == outcome(lambda: start(model))


def test_silent_settings_do_not_read_arguments(monkeypatch):
    model = FlatModel()
    model.enabled = False
    monkeypatch.setattr(_flatlog, "_ENABLED", False)
    read = Operand()
    read._ctable = {}
    with _flatlog.command("a", read), model.command("a", read):
        assert _flatlog.start(read) == model.start(read) is None
        assert _flatlog.note([], "why", True) == model.note([], "why", True) is None
    assert _flatlog.reason_for(read) == model.reason_for(read)


@pytest.mark.parametrize("data", [None, b"", b"1", b"0 xx", b"1 0", b"0 +12_3\n", b"0 -2",
                                  b"0\x1c17", b"0 23 \xff", b"0 " + b"9" * 40])
def test_proc_rss_model(tmp_path, monkeypatch, data):
    path = tmp_path / "proc/self/statm"
    path.parent.mkdir(parents=True)
    if data is not None:
        path.write_bytes(data)
    monkeypatch.setattr(_kernel, "_resource_fs_root", os.fsencode(tmp_path))
    try:
        pages = int(path.read_text(encoding="ascii").split()[1])
        expected = pages * (os.sysconf("SC_PAGE_SIZE") / (1024 * 1024))
    except (OSError, ValueError, IndexError):
        expected = -1.0
    assert _flatlog._rss_mib() == expected


def test_count_before_unpack_format_or_arithmetic_error(measurements):
    model = FlatModel()
    ticket = model.start(None)
    for record, size, seconds in [(ticket, 100, .125), ((), 2**90, .25), (None, -4, .5),
                                  (ticket, "bad size", "bad elapsed"), (ticket, 3, "bad elapsed"),
                                  (ticket, -2**90, .75)]:
        args = record, 1, 8, size, seconds, .375
        assert outcome(lambda: _flatlog._finish(*args)) == outcome(lambda: model.finish(*args))
        assert _flatlog.totals() == model.totals()
        assert measurements == model.lines


class Interface:
    def _cpp_interface(self, name, *args, **kwargs):
        if kwargs:
            raise ValueError("command keywords")
        return name, args


def test_count_fallback_before_dispatch_or_refusal(monkeypatch):
    monkeypatch.setattr(cpproute, "_FALLEN", _kernel._RouteCounts())
    counts = Counter()
    receiver = Interface()

    def model(key, args, kwargs):
        counts[key] += 1
        return receiver._cpp_interface(key, *args, **kwargs)

    for key, args, kw in [("area", (), {}), ("area", (3,), {"bad": 2}),
                          ("", (1,), {}), ([], (), {"bad": 2}), (42, (), {})]:
        assert outcome(lambda: CppCommandsMixin._cpp_fallback(receiver, key, *args, **kw)) == outcome(
            lambda: model(key, args, kw))
        assert list(cpproute.route_counts()["fallback"].items()) == list(counts.items())


def test_nested_public_refusal_counts_once(layouts, monkeypatch, measurements):
    monkeypatch.setattr(settings, "mode", "deep")
    monkeypatch.setattr(cpproute, "_FALLEN", _kernel._RouteCounts())
    layout = davinci.Layout(layouts["flat"])
    read = layout.read_layer(1, 0)
    model = FlatModel()
    count = Counter()

    def refused():
        count["polygons"] += 1
        raise TypeError(f"polygons takes an edge-pair layer, got {read.lay_type!r}")

    with _flatlog.command("outer", read), model.command("outer", read):
        assert outcome(lambda: read.polygons("bad distance")) == outcome(refused)
        assert _flatlog.start(read)[1] == model.start(read)[1]
    assert cpproute.route_counts()["fallback"] == dict(count)
