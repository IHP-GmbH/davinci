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
"""Differential traces of cache charges, payload lifetimes and release callbacks."""

from collections import OrderedDict
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from davinci import _cppheld as held
from davinci import _cpphier_parts as parts
from davinci import _kernel
from davinci import _port_p2_cmds as cuts


def region_price(region):
    return 16 * int(region.vertex_count()) + 64 * int(region.count())


def keep_cutters(key, entry, cutters):
    size, budget = int(cutters.nbytes()), cuts._cutter_budget()
    if size > budget:
        cuts.CUTTER_COUNTS["too_large"] += 1
        entry[1] = False
        return
    cuts.CUTTER_COUNTS["built"] += 1
    entry[1], entry[2] = cutters, size
    total = sum(record[2] for record in cuts._CUTTERS.values())
    for other in list(cuts._CUTTERS):
        if total <= budget:
            break
        if other == key or not cuts._CUTTERS[other][2]:
            continue
        total -= cuts._CUTTERS[other][2]
        cuts._CUTTERS[other][1:] = [None, 0]


class Payload:
    def __init__(self, name, size):
        self.name, self.size = name, size

    def nbytes(self):
        return self.size

    def count(self):
        return 0

    def vertex_count(self):
        return self.size


class Read:
    def __init__(self, name):
        self.name = name
        self._valid = True
        self._handle = self._mhandle = self._mview = self._rings = None


@pytest.mark.parametrize("n", [0, 1, 10, 100])
@pytest.mark.parametrize("merge", [True, False])
def test_native_region_bytes(n, merge):
    # Adjacent overlapping rectangles can have many fewer merged polygons.
    base = np.repeat(np.arange(n, dtype=np.int64), 4)
    x = base + np.tile([0, 0, 3, 3], n)
    y = np.tile([0, 3, 3, 0], n)
    region = _kernel.Region.from_rings(0, x, y, np.full(n, 4, dtype=np.int64), merge=merge)
    result = held.region_bytes(region)
    assert type(result) is int
    assert result == region_price(region)


@pytest.mark.parametrize("vertices,polygons", [
    ("5", 1.5), (-(1 << 91), 1 << 124), ("wrong", None), (7, None),
])
def test_foreign_region_counts_and_error_order(vertices, polygons):
    def outcome(fn):
        events = []

        def count(name, value):
            events.append(name)
            return value

        region = SimpleNamespace(vertex_count=lambda: count("vertices", vertices),
                                 count=lambda: count("polygons", polygons))
        try:
            result = fn(region)
        except (TypeError, ValueError) as exc:
            result = (type(exc), str(exc))
        return events, result

    assert outcome(held.region_bytes) == outcome(region_price)


def init_cutters(patch, budget):
    patch.setattr(cuts, "_CUTTERS", OrderedDict())
    patch.setattr(cuts, "CUTTER_COUNTS", dict.fromkeys(cuts.CUTTER_COUNTS, 0))
    patch.setattr(cuts, "_cutter_budget", lambda: budget)


def cutter_trace(patch, keep, budget, unit):
    init_cutters(patch, budget)
    patch.setattr(cuts, "_keep_cutters", keep)
    args = {name: Read(name) for name in "abcd"}
    names = {id(arg): name for name, arg in args.items()}
    sizes = dict(a=2 * unit, b=3 * unit, c=0)
    payloads, states = [], []
    peak = 0

    def make(name, material):
        nonlocal peak
        if name == "d":
            return None
        item = Payload(name, sizes[name])
        payloads.append(weakref.ref(item))
        peak = max(peak, sum(ref().size for ref in payloads if ref() is not None))
        return item

    patch.setattr(cuts, "_all_rows", lambda arg: arg.name)
    patch.setattr(_kernel, "port_p2_clip_cutters", make)
    for name in "abccdaabbdcaa":
        item = cuts._argument_cutters(args[name], None)
        states.append((None if item is None else item.name,
                       tuple((names[k], getattr(e[1], "name", e[1]), e[2]) for k, e in cuts._CUTTERS.items()),
                       dict(cuts.CUTTER_COUNTS)))
        del item
    del args["a"]
    return states, tuple(names[k] for k in cuts._CUTTERS), [ref() is not None for ref in payloads], peak


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("unit", [1, (1 << 63) - 1, 1 << 92])
def test_cutter_charges_recency_rebuild_and_peak(monkeypatch, budget, unit):
    with monkeypatch.context() as patch:
        want = cutter_trace(patch, keep_cutters, budget * unit, unit)
    assert cutter_trace(monkeypatch, cuts._keep_cutters, budget * unit, unit) == want


@pytest.mark.parametrize("action", ["resize", "remove", "reorder"])
@pytest.mark.parametrize("limit", [4, 8])
def test_cutter_finalizer_sees_each_release_before_next_lookup(monkeypatch, action, limit):
    def run(patch, keep):
        init_cutters(patch, limit)
        registry = cuts._CUTTERS
        events = []
        for key, size in enumerate([4, 3, 2, 0]):
            registry[key] = [None, Payload(key, size), size]

        def reenter():
            events.append(tuple(e[2] for e in registry.values()))
            if action == "resize":
                registry[1][2] = 1 << 90
            elif action == "remove":
                del registry[1]
            else:
                registry.move_to_end(1)

        weakref.finalize(registry[0][1], reenter)
        try:
            keep(3, registry[3], Payload(3, 3))
        except KeyError as exc:
            events.append((type(exc), exc.args))
        return events, [(k, e[2], e[1] is None) for k, e in registry.items()]

    with monkeypatch.context() as patch:
        want = run(patch, keep_cutters)
    assert run(monkeypatch, cuts._keep_cutters) == want


@pytest.mark.parametrize("limit", [-1, 31, 32, 79, 80, 81, 1 << 95])
def test_part_region_budget_order_and_weak_cleanup(monkeypatch, limit):
    monkeypatch.setattr(parts, "_PARTS", _kernel._KeptParts())
    monkeypatch.setattr(parts, "_part_budget", lambda: limit)
    audits = {name: Read(name) for name in "abc"}
    names = {id(a): name for name, a in audits.items()}
    expected = OrderedDict()
    for name, count in [("a", 2), ("b", 3), ("a", 1), ("c", 1 << 88)]:
        item = Payload(name, count)
        parts._keep_region(audits[name], item)
        expected[name] = region_price(item)
        expected.move_to_end(name)
        total = sum(expected.values())
        while total > limit and len(expected) > 1:
            total -= expected.popitem(last=False)[1]
        assert [(names[k], parts._PARTS.record(k)[1]) for k in parts._PARTS.keys()] == list(expected.items())
        assert {n for n, a in audits.items() if getattr(a, "part_region", None) is not None} == set(expected)
        if "a" in expected:
            assert parts._kept_region(audits["a"]) is audits["a"].part_region
            expected.move_to_end("a")
    key = id(audits["c"])
    del audits["c"]
    assert key not in parts._PARTS.keys()


def test_region_subclass_uses_overridden_counters():
    class Counts(_kernel.Region):
        def vertex_count(self):
            return "2"

        def count(self):
            return 1 << 80

    region = Counts()
    assert held.region_bytes(region) == region_price(region)


def test_part_eviction_reads_live_order_after_a_setter(monkeypatch):
    monkeypatch.setattr(parts, "_PARTS", _kernel._KeptParts())
    limit = [100]
    monkeypatch.setattr(parts, "_part_budget", lambda: limit[0])
    order = []

    class Audit:
        def __init__(self, name):
            self.name = name

        @property
        def part_region(self):
            return self.region

        @part_region.setter
        def part_region(self, region):
            self.region = region
            if region is None:
                order.append(self.name)
                if self.name == "a":
                    parts._kept_region(b)

    a, b, c, d = (Audit(name) for name in "abcd")
    for audit in (a, b, c):
        parts._keep_region(audit, Payload(audit.name, 1))
    limit[0] = 16
    parts._keep_region(d, Payload("d", 1))
    # The first setter touches b, leaving c and then the just-inserted d oldest.
    assert order == ["a", "c", "d"]
    assert parts._PARTS.keys() == [id(b)]


def test_protected_cutter_precedes_other_victims(monkeypatch):
    def run(patch, keep):
        init_cutters(patch, 5)
        registry = cuts._CUTTERS
        for k, size in enumerate([0, 0, 4, 2]):
            registry[k] = [None, Payload(k, size), size]
        # A build callback can touch another key after this argument was marked newest.
        keep(0, registry[0], Payload("new", 3))
        return [(getattr(e[1], "name", None), e[2]) for e in registry.values()]

    with monkeypatch.context() as patch:
        want = run(patch, keep_cutters)
    assert want == [("new", 3), (1, 0), (None, 0), (3, 2)]
    assert run(monkeypatch, cuts._keep_cutters) == want


def test_unbound_region_has_no_charge():
    with pytest.raises(ValueError, match="unbound region"):
        held.region_bytes(_kernel.Region())
