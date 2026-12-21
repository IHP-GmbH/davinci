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
"""CPU differential checks for lane completion, memory bounds and host scopes."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _cppgpu as gpu
from davinci import _kernel, cpproute, host
from davinci.settings import settings


@pytest.fixture(autouse=True)
def cpu_policy(monkeypatch):
    # the CPU path, named whole (decision 92): a --device=gpu session's "on" switch would
    # otherwise reach these models of the CPU policy
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "gpu", "off")
    monkeypatch.setattr(gpu, "_POLICY", _kernel._LanePolicy())


def outcome(callback):
    try:
        return callback()
    except Exception as exc:
        return type(exc), str(exc)


def note_model(stats, on_device):
    if stats.get("device_joins", 0):
        on_device["nets"] += 1


def budget_model(read):
    return max(1 << 26, int(read()) // 2)


@pytest.mark.parametrize("free", [0, -9, (1 << 27) - 1, (1 << 27) + 3, 8e9 + .5,
                                  "١٣٤٢١٧٧٣١", 1 << 80, None, "12x", np.inf])
def test_budget_reads_and_converts_in_order(monkeypatch, free):
    seen = []

    def read():
        seen.append(True)
        return free

    monkeypatch.setattr(host, "host_free_bytes", read)
    assert outcome(gpu._budget_bytes) == outcome(lambda: budget_model(lambda: free))
    assert seen == [True]


@pytest.mark.parametrize("stats", [{}, {"other": 1}, {"device_joins": 0}, {"device_joins": -2},
                                   {"device_joins": [0]}, {"device_joins": np.array([2, 3])}, None])
def test_net_note_uses_mapping_and_truth(stats):
    expected = Counter()
    result = outcome(lambda: note_model(stats, expected))
    assert outcome(lambda: gpu.note_nets(stats)) == result
    assert gpu.device_counts() == dict(expected)
    assert gpu.fallback_counts() == {}


@pytest.fixture(autouse=True)
def _distance_pools_taken(monkeypatch):
    """Every distance pool the lane takes, taken whatever this process's run setup has been."""
    monkeypatch.setenv("DAVINCI_GPU_ROUTE", "distance")


def pairs_model(where, plan, mine, theirs, wide, ready, budget, calls, used, fallback):
    # ruling 8 (G2): a two-layer check (theirs given) and an own-polygon one ("intra") are the
    # lane's like a self-pool one, where they are taken (_distance_pools_taken)
    takes = theirs is not None or plan.pool in ("self", "intra")
    if not takes or not ready("space"):
        fallback[where] += 1
        return None
    before = calls()
    columns = mine.distance_pairs(
        theirs, plan.subject_faces, plan.partner_faces, plan.pool, plan.d,
        False, plan.different_polygons, plan.metric, plan.angle,
        plan.zero_distance, plan.min_projection, plan.max_projection,
        plan.shielded, plan.whole_edges, wide,
        lane_budget=budget(), rect_modes=plan.rect_modes)
    if calls() > before:
        used[where] += 1
    else:
        fallback[where] += 1
    return columns


def plan(**fields):
    options = dict(pool="self", d=5, subject_faces="empty", partner_faces="empty", different_polygons=True,
                   metric="projection", angle=90.0, zero_distance="never", min_projection=1,
                   max_projection=-1, shielded=False, whole_edges=True, rect_modes=0, symmetric=True)
    return SimpleNamespace(**(options | fields))


def never(*args):
    raise AssertionError("unexpected lane call")


def test_fallback_key_identity_order_and_exact_errors(monkeypatch):
    used, fallback = Counter(), Counter()
    monkeypatch.setattr(gpu, "lane_ready", never)
    word = type("Command", (str,), {})("space")
    for key in ("notch", word, "space", 1, True, None, [], (3,)):
        expected = outcome(lambda: pairs_model(key, None, None, object(), False, never, never, never, used, fallback))
        assert outcome(lambda: gpu.device_pairs(key, None, None, object(), False)) == expected
        recorded = gpu.fallback_counts()
        assert list(recorded.items()) == list(fallback.items())
        assert all(a is b for a, b in zip(recorded, fallback))
        recorded.clear()
    assert gpu.device_counts() == {}


def test_counter_snapshot_preserves_a_published_keys_hash(monkeypatch):
    class Key:
        available = True

        def __hash__(self):
            if not self.available:
                raise ValueError("key has been retired")
            return 17

    def not_ready(op):
        return False

    where = Key()
    used, expected = Counter(), Counter()
    monkeypatch.setattr(gpu, "lane_ready", not_ready)
    pairs_model(where, None, None, True, False, not_ready, never, never, used, expected)
    gpu.device_pairs(where, None, None, True, False)
    where.available = False
    assert list(gpu.fallback_counts().items()) == list(dict(expected).items())


@pytest.mark.parametrize("other,pool,available", [(None, "intra", True), (None, "self", False),
                                                  (object(), None, True)])
def test_pair_admission_short_circuits(monkeypatch, other, pool, available):
    traces = [], []
    opts = SimpleNamespace(pool=pool) if other is None else None

    def readiness(log):
        return lambda op: log.append(op) or available

    used, fallback = Counter(), Counter()
    monkeypatch.setattr(gpu, "lane_ready", readiness(traces[1]))
    # a lane call reaches the receiver (None here: the same error both ways); the native call
    # count before it reads no Python
    expected = outcome(lambda: pairs_model("space", opts, None, other, False, readiness(traces[0]), never,
                                           lambda: 0, used, fallback))
    assert outcome(lambda: gpu.device_pairs("space", opts, None, other, False)) == expected
    assert traces[0] == traces[1]
    assert gpu.fallback_counts() == dict(fallback)


def box(x, y, w=10, h=20):
    return [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]


def region(rings, xdtype, ydtype):
    x = np.asarray([x for ring in rings for x, _ in ring], dtype=xdtype)
    y = np.asarray([y for ring in rings for _, y in ring], dtype=ydtype)
    sizes = np.asarray([len(ring) for ring in rings], np.int64)
    return _kernel.Region.from_rings(1, x, y, sizes)


def scene(kind, origin):
    if kind == "hole":
        return [box(origin, 0, 30, 5), box(origin, 25, 30, 5),
                box(origin, 5, 5, 20), box(origin + 25, 5, 5, 20)]
    boxes = [box(origin, 0), box(origin + 14, 0), box(origin, 0)]
    return boxes[:{"empty": 0, "one": 1, "two": 2, "duplicate": 3}[kind]]


@pytest.mark.parametrize("kind,origin,wide", [
    ("empty", 0, False), ("one", 0, True), ("two", -2**31, False), ("duplicate", 2**31 - 25, False),
    ("two", 2**31 + 12, True), ("hole", 0, True),
])
def test_real_pairs_preserve_rows_width_and_native_owner(monkeypatch, kind, origin, wide):
    monkeypatch.setattr(gpu, "lane_ready", lambda op: True)
    monkeypatch.setattr(gpu, "_budget_bytes", lambda: 1)
    dtype = np.int64 if wide else np.int32
    subject = region(scene(kind, origin), dtype, dtype)
    opts, used, fallback = plan(), Counter(), Counter()
    # The delegated CPU kernel supplies the original marker order. A one-byte
    # budget declines device execution even on a machine with a configured lane.
    expected = pairs_model("space", opts, subject, None, wide, lambda op: True, lambda: 1,
                           lambda: 0, used, fallback)
    result = gpu.device_pairs("space", opts, subject, None, wide)
    assert type(result) is np.ndarray and result.flags.writeable
    assert result.dtype == expected.dtype == np.dtype(np.int64 if wide else np.int32)
    np.testing.assert_array_equal(result, expected)
    owner = gpu._route_device_pairs("space", opts, subject, None, wide)
    assert isinstance(owner, _kernel.PairRows) and owner.dtype == result.dtype
    names = ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")
    assert owner.size == expected.shape[1]
    np.testing.assert_array_equal(np.stack([getattr(owner, name) for name in names]), expected)
    np.testing.assert_array_equal(owner.symmetric, np.ones(owner.size, bool))
    assert gpu.fallback_counts() == {"space": 2} and not gpu.device_counts()
    if kind in ("two", "duplicate"):
        left = (origin + 10, 20, origin + 10, 0)
        right = (origin + 14, 0, origin + 14, 20)
        assert result.shape == (8, 1)
        assert tuple(result[:, 0]) in (left + right, right + left)
    else:
        assert result.shape == (8, 0)


def test_layer_space_consumes_the_pair_owner(tmp_path, monkeypatch):
    body = b"".join(g.boundary(1, 0, ring) for ring in scene("two", 0))
    path = tmp_path / "pair.gds"
    path.write_bytes(g.library(g.structure("TOP", body)))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1, 0).merged()
    cpu = layer.space(.005, whole_edges=True)
    monkeypatch.setattr(gpu, "wants_device", lambda *args: True)
    monkeypatch.setattr(gpu, "lane_ready", lambda op: True)
    monkeypatch.setattr(gpu, "_budget_bytes", lambda: 1)
    routed = layer.space(.005, whole_edges=True)
    array = routed.edge_pair_array
    assert isinstance(array._native_pairs, _kernel.PairRows)
    assert gpu.fallback_counts() == {"space": 1} and not gpu.device_counts()
    assert cpu.size == routed.size and routed.size > 0
    for name in ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2", "symmetric"):
        np.testing.assert_array_equal(getattr(array, name), getattr(cpu.edge_pair_array, name))


@pytest.mark.parametrize("opts,budget_result", [
    (SimpleNamespace(pool="self"), 1), (plan(subject_faces="missing", partner_faces="also missing"), 1),
    (plan(rect_modes="invalid", metric="invalid"), 1), (plan(d=2**100, subject_faces="invalid"), 1),
    (SimpleNamespace(**{k: v for k, v in vars(plan()).items() if k != "rect_modes"}), None),
])
def test_refusals_and_first_error_before_count(monkeypatch, opts, budget_result):
    subject = region([], np.int32, np.int32)

    def budget():
        if budget_result is None:
            raise LookupError("host reading failed")
        return budget_result

    monkeypatch.setattr(gpu, "lane_ready", lambda op: True)
    monkeypatch.setattr(gpu, "_budget_bytes", budget)
    used, fallback = Counter(), Counter()
    expected = outcome(lambda: pairs_model("space", opts, subject, None, False,
                                           lambda op: True, budget, lambda: 0, used, fallback))
    assert isinstance(expected, tuple) and issubclass(expected[0], Exception)
    assert outcome(lambda: gpu.device_pairs("space", opts, subject, None, False)) == expected
    assert gpu.device_counts() == {} and gpu.fallback_counts() == {}


def scope_model(method, args, kwargs, state):
    layout = getattr(getattr(method, "__self__", None), "_layout", None)
    if layout is not None and getattr(layout, "coord_width", "int32").split(".")[-1] not in ("int32", "int64"):
        raise ValueError("coordinates must use int32 or int64")
    before, state[0] = state[0], False
    try:
        return method(*args, **kwargs)
    finally:
        state[0] = before


@pytest.mark.parametrize("initial,width,fail", [(False, "int32", False), (True, "numpy.int64", False),
                                                (True, "int64", True), (True, "float32", True)])
def test_nested_host_callbacks_and_restoration(initial, width, fail):
    def run(real):
        state, seen = [initial], []
        read = _kernel.run_context_accelerated if real else lambda: state[0]
        route = cpproute._on_route_host if real else lambda m, a, kw: scope_model(m, a, kw, state)

        class Bound:
            _layout = SimpleNamespace(coord_width=width)

            def enter(self, value, *, extra):
                seen.append(read())
                return route(self.leave, (value + extra,), {})

            def leave(self, value):
                seen.append(read())
                if real:
                    _kernel.run_context_accelerated(True)
                else:
                    state[0] = True
                if fail:
                    raise LookupError("route failed")
                return value

        result = outcome(lambda: route(Bound().enter, (2,), {"extra": 5}))
        return result, seen, read()

    before = _kernel.run_context_accelerated(initial)
    try:
        assert run(True) == run(False)
    finally:
        _kernel.run_context_accelerated(before)


@pytest.mark.parametrize("width,args,kwargs", [
    ("int64", None, {}), ("int32", (), []), ("int64", (), {7: 1}), ("invalid", None, [])
])
def test_host_width_precedes_argument_expansion(width, args, kwargs):
    class Owner:
        _layout = SimpleNamespace(coord_width=width)

        def method(self, *, scale):
            return scale

    method = Owner().method
    before = _kernel.run_context_accelerated(True)
    try:
        expected = outcome(lambda: scope_model(method, args, kwargs, [True]))
        assert outcome(lambda: cpproute._on_route_host(method, args, kwargs)) == expected
        assert _kernel.run_context_accelerated()
    finally:
        _kernel.run_context_accelerated(before)
