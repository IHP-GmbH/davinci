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
"""Differential checks for device admission, selector resolution and hierarchical dispatch."""

import json
import multiprocessing
import re
import runpy

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, _runcontext, machine
from davinci.settings import settings
from _deliberate import forking

pytestmark = pytest.mark.host
NETS_ENV = "DAVINCI_GPU_NETS_MIN_RINGS"


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    # the lane policy's tests name the GPU path (a CPU session's switch is "off")
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "gpu", "on")
    monkeypatch.setattr(settings, "gpu_devices", None)
    monkeypatch.delenv(NETS_ENV, raising=False)


def outcome(call, *args):
    try:
        return call(*args)
    except Exception as exc:
        return type(exc), str(exc)


def box(left, bottom, right, top):
    return [(left, bottom), (left, top), (right, top), (right, bottom)]


def columns(rings, dtype):
    vertices = np.asarray([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return vertices[:, 0].copy(), vertices[:, 1].copy(), np.asarray(list(map(len, rings)), dtype=np.int64)


def operand_model(mine, theirs):
    edges = mine.vertex_count()
    if theirs is not None:
        edges += theirs.vertex_count()
    return edges


HULL = box(0, 0, 12, 8)
HOLE = box(2, 2, 7, 6)[::-1]
LOW = box(-(2**31), -3, -(2**31) + 5, 7)
HIGH = box(2**31 - 11, 7, 2**31 - 1, 11)
WIDE = box(2**32, 12, 2**32 + 5, 17)


@pytest.mark.parametrize("rings,other,merged", [
    ([], None, []), ([HULL], [], [HULL]), ([HULL, HULL], [WIDE], [HULL]),
    ([HULL, HOLE], [WIDE], [HULL, HOLE]), ([LOW, HIGH], [WIDE], [LOW, HIGH])])
def test_operand_edges(rings, other, merged):
    mine = _kernel.Region.from_spans(0, *columns(rings, np.int32), clockwise=True)
    theirs = None if other is None else _kernel.Region.from_spans(0, *columns(other, np.int64))
    holes = int(HOLE in merged)
    assert mine.count() == len(merged) - holes and mine.holes().count() == holes
    assert mine.vertex_count() == sum(map(len, merged))
    expected = operand_model(mine, theirs)
    actual = _cppgpu.operand_edges(mine, theirs)
    assert type(actual) is int and actual == expected == sum(map(len, merged + (other or [])))


def wants_model(device, threshold, mine, theirs, pool, ready, gpu="on"):
    # rulings 8 and 8b: "auto" may use the device like "gpu"; "cpu" or the switch "off" never does
    if threshold is None or device == "cpu" or gpu == "off" or operand_model(mine, theirs) < threshold:
        return False
    # ruling 8 (G2): the lane takes the distance pools -- two layers, a polygon's own edges, one
    # layer -- where they are taken (DAVINCI_GPU_ROUTE names them in test_wants_device) and asks
    # whether it is ready; any other pool is the host's
    if theirs is None and pool not in ("self", "intra"):
        return True
    return ready("space")


@pytest.mark.parametrize("gpu", ["on", "auto", "off"])
@pytest.mark.parametrize("device,threshold,other,pool,ready", [
    ("cpu", 0, False, "self", True), ("auto", 0, False, "self", True),
    ("auto", 5, False, "self", False), ("auto", 9, True, "self", False),
    ("gpu", None, False, "self", True), ("gpu", 2**100, False, "self", True),
    ("gpu", 5, False, "self", True), ("gpu", 4, False, "self", False),
    ("gpu", 4, False, "self", True), ("gpu", 8, True, "self", False),
    ("gpu", 9, True, "self", False), ("gpu", 4, False, "intra", False)])
def test_wants_device(monkeypatch, device, threshold, other, pool, ready, gpu):
    # the two-layer and own-polygon checks taken whatever this process's run setup (an automatic
    # run leaves the own-polygon ones on the host unless the route names them)
    monkeypatch.setenv("DAVINCI_GPU_ROUTE", "distance")
    monkeypatch.setattr(settings, "device", device)
    monkeypatch.setattr(settings, "gpu", gpu)
    monkeypatch.setattr(settings, "gpu_distance_min_edges", threshold)
    mine = _kernel.Region.from_spans(0, *columns([HULL], np.int32))
    theirs = _kernel.Region.from_spans(0, *columns([WIDE], np.int64)) if other else None
    expected_calls, actual_calls = [], []
    expected = wants_model(device, threshold, mine, theirs, pool, lambda op: expected_calls.append(op) or ready, gpu)
    monkeypatch.setattr(_cppgpu, "lane_ready", lambda op: actual_calls.append(op) or ready)
    assert _cppgpu.wants_device(mine, theirs, pool) is expected
    assert actual_calls == expected_calls


@pytest.mark.parametrize("device,threshold", [("gpu", 0), ("gpu", None), ("cpu", 0)])
def test_bad_operands_in_order(monkeypatch, device, threshold):
    monkeypatch.setattr(settings, "device", device)
    monkeypatch.setattr(settings, "gpu_distance_min_edges", threshold)
    for mine, theirs in ((object(), 7), (7, object()), (_kernel.Region.from_spans(0, *columns([], np.int32)), 7)):
        assert outcome(_cppgpu.operand_edges, mine, theirs) == outcome(operand_model, mine, theirs)
        assert outcome(_cppgpu.wants_device, mine, theirs) == outcome(
            wants_model, device, threshold, mine, theirs, "self", lambda op: False)


def selector_model(devices, resolve):
    kept = []
    for word in devices:
        token = str(word).strip()
        lower = token.lower()
        if not token:
            continue
        if re.fullmatch(r"\d+:\d+", token) or lower.startswith("pci:"):
            kept.append(token)
            continue
        match = re.fullmatch(r"opencl:(\d+)[.:](\d+)", lower)
        if match:
            kept.append(":".join(match.groups()))
        elif (token.isdigit() and len(token) <= 2) or ":" in lower:
            kept.extend(resolve(token) or ["unresolved:" + token])
        else:
            kept.append(token)
    return ",".join(kept) or None


@pytest.mark.parametrize("words", [
    [], [" ", "\t"], [" NonNumeric ", "", 3, 3, "PCI:ab", "5:6", "OPENCL:1.0"],
    ["１２:３", "OPENCL:١:۴", "²", "999", " OpenCL:1. ", "ß", "1", "1"],
    ["unresolved:view", None, "device", "0", "x:y", "0"], 7])
def test_selector_forms_and_resolver_order(words):
    keys = {"0": ["pci:a", "pci:a"], "1": ["pci:b", "pci:c"], "²": ["pci:d"]}
    expected_calls, actual_calls = [], []
    expected = outcome(selector_model, words, lambda token: expected_calls.append(token) or keys.get(token, []))
    actual = outcome(_cppgpu._lane_selector, words, lambda token: actual_calls.append(token) or keys.get(token, []))
    assert actual == expected
    assert actual_calls == expected_calls


@pytest.mark.parametrize("words", [("2",), ("2", "3"), ("x", "3", "2")])
def test_selector_error_order(words):
    def resolve(token):
        if token == "3":
            raise ValueError("cannot read second listing")
        return [1]
    assert outcome(_cppgpu._lane_selector, words, resolve) == outcome(selector_model, words, resolve)


def test_selector_observes_user_string_methods():
    class Word(str):
        def __str__(self):
            return self

        def strip(self):
            return self

        def lower(self):
            raise LookupError("selector normalization")

    def resolver(value):
        return []

    for token in (Word(""), Word("0:0")):
        assert outcome(_cppgpu._lane_selector, (token,), resolver) == outcome(selector_model, (token,), resolver)


def probe_model(token):
    try:
        budget = machine.resources(gpu="on", gpu_devices=(token,))
    except Exception:
        return []
    return [str(d["key"]) for d in budget.usable_devices if str(d.get("key", "")).startswith("pci:")]


def machine_profile(count):
    views = ["opencl:0:" + str(i) for i in range(count)]
    addresses = [f"0000:{i + 1:02x}:00.0" for i in range(count)]
    data = {"schema": 2, "cpu": {"usable_threads": 2, "online_cpus": 2},
            "memory": {"usable_bytes": 2**33}, "accelerators_probed": True,
            "accelerators": [{"api": "opencl", "id": view, "pci_address": addr, "int64_ok": True}
                             for view, addr in zip(views, addresses)],
            "devices": [{"key": "pci:" + addr, "name": "compute", "kind": "dgpu",
                         "views": [view], "memory_bytes": 2**30} for view, addr in zip(views, addresses)]}
    return machine.MachineProfile(json.dumps(data), "")


def test_probe_keys_from_budget(monkeypatch):
    for count in (0, 1, 3):
        profile = machine_profile(count)
        monkeypatch.setattr(machine, "probe", lambda **opts: profile)
        for token in ("0", "opencl:0:0", "1", "compute", "unresolved"):
            expected = probe_model(token)
            assert _cppgpu._probe_keys(token) == expected
            if token == "compute":
                assert len(expected) == count

    def unavailable(**opts):
        raise OSError("no probe")

    monkeypatch.setattr(machine, "probe", unavailable)
    assert _cppgpu._probe_keys("0") == probe_model("0") == []


def request_model(operation, device, threshold, count, ready, budget, gpu="on"):
    if device == "cpu" or gpu == "off":
        return 0, 0
    if operation == "nets":
        if threshold is not None:
            if threshold.strip().lower() == "none":
                return 0, 0
            if not threshold.strip().isdigit():
                raise ValueError(f"DAVINCI_GPU_NETS_MIN_RINGS must be a non-negative count or 'none', got {threshold!r}")
        threshold = 0 if threshold is None else int(threshold)
    if threshold is None or count < threshold or (operation == "nets" and count == 0):
        return 0, 0
    if not ready(operation):
        return 0, 0
    return budget(), max(int(threshold), 1)


@pytest.mark.parametrize("operation,threshold,count", [
    ("space", None, object()), ("space", 0, 0), ("space", 3, np.int32(2)),
    ("space", 3, np.int64(3)), ("space", 3, 2.5), ("space", 3, "bad"),
    ("space", 2**80, 2**81), ("nets", None, 0), ("nets", " 0 ", 1),
    ("nets", "3", 2), ("nets", "3", np.int64(3)), ("nets", "None", object()),
    ("nets", "٣", 3), ("nets", "50", "bad"), ("nets", "bad count", "bad operand")])
@pytest.mark.parametrize("device,ready,gpu", [
    ("cpu", True, "on"), ("auto", True, "on"), ("auto", True, "auto"), ("auto", False, "auto"),
    ("gpu", True, "on"), ("gpu", False, "on"), ("gpu", True, "off"), ("auto", True, "off")])
def test_request_options(monkeypatch, operation, threshold, count, device, ready, gpu):
    monkeypatch.setattr(settings, "device", device)
    monkeypatch.setattr(settings, "gpu", gpu)
    if operation == "space":
        monkeypatch.setattr(settings, "gpu_distance_min_edges", threshold)
    elif threshold is not None:
        monkeypatch.setenv(NETS_ENV, threshold)
    expected_calls, actual_calls = [], []
    expected = outcome(request_model, operation, device, threshold, count,
                       lambda op: expected_calls.append(op) or ready, lambda: expected_calls.append("budget") or 123456,
                       gpu)
    monkeypatch.setattr(_cppgpu, "lane_ready", lambda op: actual_calls.append(op) or ready)
    monkeypatch.setattr(_cppgpu, "_budget_bytes", lambda: actual_calls.append("budget") or 123456)
    request = _cppgpu.nets_request if operation == "nets" else _cppgpu.lane_request
    assert outcome(request, count) == expected
    assert actual_calls == expected_calls


def hierarchy_pass(dtype):
    placement_columns = ("s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y "
                         "a_cols a_rows a_cx a_cy a_rx a_ry").split()
    hier = dict.fromkeys(placement_columns, np.empty(0, dtype=np.int64))
    hier.update(cell_count=1, tops=[0])
    x, y, sizes = columns([box(0, 0, 8, 8), box(10, 0, 18, 8)], dtype)
    rows = dict(x=x, y=y, sizes=sizes, cell=np.zeros(2, dtype=np.int64))
    return _kernel.HierTwoLayer(hier, rows, {k: v[:0] for k, v in rows.items()}, 6, threads=1, partners=True)


def pass_model(hp, call, budget, floor):
    if not budget:
        return hp.space(*call)
    return hp.space(*call, lane_budget=budget, lane_min_edges=floor)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("budget", [0, 1, 1 << 26])
def test_pass_dispatch_rows_and_counter(monkeypatch, dtype, budget):
    hp = hierarchy_pass(dtype)
    floor = int(budget > 0)
    monkeypatch.setattr(settings, "device", "gpu" if budget else "cpu")
    monkeypatch.setattr(settings, "gpu_distance_min_edges", 1)
    monkeypatch.setattr(_cppgpu, "lane_ready", lambda op: True)
    monkeypatch.setattr(_cppgpu, "_budget_bytes", lambda: budget)
    before = _cppgpu.device_counts()
    call = (4.0, False, "euclidian", 90.0, "touching")
    expected = pass_model(hp, call, budget, floor)
    native_before = _kernel.lane_counters()["calls"]
    actual = _cppgpu.pass_space(hp, call, 8)
    if budget and _kernel.lane_counters()["calls"] > native_before:
        before["space"] = before.get("space", 0) + 1
    assert any(a[0] == a[2] == 8 and b[0] == b[2] == 10 for a, b in zip(*expected))
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        assert result.dtype == reference.dtype == np.int64
        np.testing.assert_array_equal(result, reference)
    for bad in (13, None, (7.0, False, "bad metric", 90.0, "bad zero")):
        assert outcome(_cppgpu.pass_space, hp, bad, 8) == outcome(pass_model, hp, bad, budget, floor)
    assert _cppgpu.device_counts() == before


def fork_result(call):
    context = multiprocessing.get_context("fork")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=lambda: send.send(call()))
    with forking():
        process.start()
    send.close()
    try:
        assert receive.poll(30)
        return receive.recv()
    finally:
        receive.close()
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0


def test_new_module_exports_independent_empty_counters():
    fresh = runpy.run_path(_cppgpu.__file__)
    reads = fresh["device_counts"], fresh["fallback_counts"]
    for read in reads:
        snapshot = read()
        assert snapshot == {}
        snapshot["unrelated"] = 1
        assert read() == {}


def ready_model(ops, configured):
    trace = []
    for op in ops:
        levels = [] if configured else ["WARNING"]
        configured = True
        answer = False if op in (None, "space", "nets") else (ValueError, "op must be 'space', 'nets' or None")
        trace.append((answer, levels))
    return trace


def test_fork_configures_once_before_validating_op(monkeypatch, caplog):
    monkeypatch.setattr(settings, "device", "gpu")
    # the GPU path named: with the switch "off" (a CPU session's) no lane is set up at all
    monkeypatch.setattr(settings, "gpu", "auto")
    monkeypatch.setattr(_cppgpu, "_POLICY", _kernel._LanePolicy())
    monkeypatch.setattr(_runcontext, "resolve_threads", lambda: 2)
    monkeypatch.setenv("DAVINCI_OPENCL_ANY_DEVICE", "0")
    monkeypatch.setenv("DAVINCI_OPENCL_RECALIBRATE", "0")
    monkeypatch.setattr(_kernel, "lane_choice", lambda: "space: cpu\nnets: cpu\n")
    ops = ("unknown", "space", "nets", None, "again")
    calls = []
    validate = _kernel.lane_ready

    def configure(allow, *, selector, threads, deferred):
        calls.append((allow, selector, threads, deferred))
        return False, "no test device"

    def unavailable(op):
        if op in (None, "space", "nets"):
            return False
        return validate(op)

    monkeypatch.setattr(_kernel, "lane_configure", configure)
    monkeypatch.setattr(_kernel, "lane_ready", unavailable)

    def observe():
        trace = []
        start = len(calls)
        for op in ops:
            before = len(caplog.records)
            answer = outcome(_cppgpu.lane_ready, op)
            levels = [r.levelname for r in caplog.records[before:] if "device lane is off" in r.getMessage()]
            trace.append((answer, levels))
        return trace, calls[start:]

    with caplog.at_level("DEBUG", logger="davinci"):
        first, child, again = observe(), fork_result(observe), observe()
    setup = [(False, None, 2, True)]
    assert first == child == (ready_model(ops, False), setup)
    assert again == (ready_model(ops, True), [])
