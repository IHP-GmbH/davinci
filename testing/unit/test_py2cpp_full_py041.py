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
"""The cutter keep walk and the argument-cutter flow, against the base bodies.

The base ``_keep_cutters`` (and the base ``_argument_cutters`` / ``_forget_cutters`` it runs under) are
written out below as the oracle, on an ordered dict. Each scenario plays on the oracle and on the shipped
module (once over the native book, once over an ordered dict) and compares the registry, the counts, the
events and the error. A payload's finaliser resizes, removes, reorders or replaces records in the middle
of a release.
"""

from collections import OrderedDict
import functools
import gc
import random
import weakref

import pytest

from davinci import _kernel
from davinci import _port_p2_cmds as cuts

SIZES = (0, 1, 3, 4, 7, (1 << 63) - 1, 1 << 63, 1 << 92)
ACTIONS = ("none", "none", "bigger", "zero", "text", "empty", "remove", "reorder", "replace", "reinsert")


@pytest.fixture(autouse=True)
def young_heap():
    """Each test's forced collections walk only the objects the test made.

    The scripts call ``gc.collect()`` so the payloads' finalisers run at fixed points. In a test worker
    that already holds the heap of thousands of earlier tests, a full collection walks all of it: about
    half a second each, and this module forces hundreds. Frozen for the test, the earlier objects are
    left out of the walk (they stay alive either way); what the test makes is collected exactly as
    before, at the same points.
    """
    gc.freeze()
    yield
    gc.unfreeze()


class Cutters:
    """A payload with a byte size; ``on_drop`` runs when the last reference goes."""

    def __init__(self, name, size=0, bad=None):
        self.name, self.size, self.bad = name, size, bad

    def nbytes(self):
        if self.bad is not None:
            raise self.bad
        return self.size


class BaseRegistry:
    """The 67173255 bodies of ``_keep_cutters``, ``_forget_cutters`` and ``_argument_cutters``."""

    def __init__(self, registry, budget, rows=None, find=None):
        self.registry, self.budget_value = registry, budget
        self.counts = {"first": 0, "built": 0, "held": 0, "too_large": 0, "refused": 0}
        self.rows, self.find = rows, find

    def budget(self):
        if isinstance(self.budget_value, BaseException):
            raise self.budget_value
        return self.budget_value

    def keep(self, key, entry, cutters):
        size, budget = int(cutters.nbytes()), self.budget()
        if size > budget:
            self.counts["too_large"] += 1
            entry[1] = False
            return
        self.counts["built"] += 1
        entry[1], entry[2] = cutters, size
        total = sum(e[2] for e in self.registry.values())
        for other in list(self.registry):
            if total <= budget:
                break
            if other == key or not self.registry[other][2]:
                continue
            total -= self.registry[other][2]
            self.registry[other][1:] = [None, 0]

    def forget(self, key, ref):
        if self.registry.get(key, (None,))[0] is ref:
            del self.registry[key]

    def argument(self, argument, material):
        key = id(argument)
        entry = self.registry.get(key)
        if entry is None or entry[0]() is not argument:
            self.registry[key] = [weakref.ref(argument, functools.partial(self.forget, key)), None, 0]
            self.counts["first"] += 1
            return None
        if entry[1] is False:
            return None
        self.registry.move_to_end(key)
        if entry[1] is not None:
            self.counts["held"] += 1
            return entry[1]
        try:
            rows = self.rows(argument)
        except NotImplementedError:
            rows = None
        cutters = None if rows is None else self.find(rows, material)
        del rows
        if cutters is None:
            self.counts["refused"] += 1
            entry[1] = False
            return None
        self.keep(key, entry, cutters)
        return cutters


class Shipped:
    """The shipped module's bodies over a registry of the given kind and a budget."""

    def __init__(self, patch, registry, budget, rows=None, find=None):
        self.registry, self.counts = registry, dict.fromkeys(cuts.CUTTER_COUNTS, 0)
        patch.setattr(cuts, "_CUTTERS", registry)
        patch.setattr(cuts, "CUTTER_COUNTS", self.counts)
        patch.setattr(cuts, "_cutter_budget", BaseRegistry(registry, budget).budget)
        if rows is not None:
            patch.setattr(cuts, "_all_rows", rows)
            patch.setattr(_kernel, "port_p2_clip_cutters", find)

    keep = staticmethod(lambda key, entry, cutters: cuts._keep_cutters(key, entry, cutters))
    argument = staticmethod(lambda argument, material: cuts._argument_cutters(argument, material))


def _state(registry, names):
    """Each record: its key's name, its bytes, and what it holds (a payload's name, False or None)."""
    return [(names.get(key, key), record[2], getattr(record[1], "name", record[1]))
            for key, record in registry.items()]


def _outcome(call):
    try:
        return "ok", call()
    except Exception as exc:  # the error class and text are the answer
        return type(exc).__name__, exc.args


def _fill(api, rng_seed, count, events):
    """``count`` records of seeded sizes whose payloads act when dropped; returns the keys (0..count-1)."""
    rng = random.Random(rng_seed)
    registry = api.registry
    plan = [(rng.choice(SIZES), rng.choice(ACTIONS), rng.randrange(count)) for _ in range(count)]
    for key, (size, _action, _target) in enumerate(plan):
        registry[key] = [None, Cutters(key, size), 0 if rng.random() < 0.2 else size]
    for key, (size, action, target) in enumerate(plan):
        payload = registry[key][1]

        def act(key=key, action=action, target=target):
            events.append(("drop", key, tuple(registry)))
            record = registry.get(target)
            if action == "bigger" and record is not None:
                record[2] = 1 << 90
            elif action == "zero" and record is not None:
                record[2] = 0
            elif action == "text" and record is not None:
                record[2] = "x"
            elif action == "empty" and record is not None:
                record[2] = None
            elif action == "remove" and record is not None:
                del registry[target]
            elif action == "reorder" and record is not None:
                registry.move_to_end(target)
            elif action == "replace" and record is not None:
                registry[target] = [None, Cutters(target, 2), 2]
            elif action == "reinsert" and record is not None:
                del registry[target]
                registry[target] = record

        weakref.finalize(payload, act)
    return list(range(count))


def _keep_run(kind, patch, seed):
    rng = random.Random(seed)
    count = rng.randrange(1, 9)
    budget = rng.choice([0, 1, 2, 3, 4, 5, 8, 9, 20, -1, 1 << 63, 1 << 92, 1 << 100])
    events = []
    if kind == "base":
        api = BaseRegistry(OrderedDict(), budget)
    else:
        api = Shipped(patch, OrderedDict() if kind == "ordered" else _kernel._CutterBook(), budget)
    _fill(api, seed, count, events)
    key = rng.choice([0, count - 1, count + 5])
    entry = api.registry.get(key) or [None, None, 0]
    size = rng.choice(SIZES)
    answer = _outcome(lambda: api.keep(key, entry, Cutters("new", size)))
    gc.collect()
    return (answer, tuple(events), _state(api.registry, {}), dict(api.counts), entry[2],
            getattr(entry[1], "name", entry[1]))


@pytest.mark.parametrize("kind", ["native", "ordered"])
@pytest.mark.parametrize("seed", range(150))
def test_keep_scripts_match_the_base(monkeypatch, kind, seed):
    with monkeypatch.context() as patch:
        want = _keep_run("base", patch, seed)
    got = _keep_run(kind, monkeypatch, seed)
    assert got == want


def test_keep_scripts_drop_and_keep_records(monkeypatch):
    """The scripts include releases (the payloads' finalisers ran), kept cutters and refused ones."""
    seen = set()
    for seed in range(150):
        with monkeypatch.context() as patch:
            answer, events, _records, counts, _bytes, _held = _keep_run("base", patch, seed)
        seen.add(answer[0])
        seen.update(("dropped",) if events else ())
        seen.update(name for name, value in counts.items() if value)
    assert {"ok", "dropped", "too_large", "built"} <= seen


@pytest.mark.parametrize("kind", ["native", "ordered"])
@pytest.mark.parametrize("action,error", [
    ("bigger", None), ("zero", None), ("text", "TypeError"), ("empty", None), ("remove", "KeyError"),
    ("reorder", None), ("replace", None), ("reinsert", None),
])
@pytest.mark.parametrize("limit", [4, 8])
def test_a_release_that_acts_before_the_next_victim(monkeypatch, kind, action, error, limit):
    """Records 4, 3, 2, 0 and a new 3 kept under ``limit``; dropping record 0's cutters acts on record 1."""
    def run(which, patch):
        api = (BaseRegistry(OrderedDict(), limit) if which == "base"
               else Shipped(patch, OrderedDict() if kind == "ordered" else _kernel._CutterBook(), limit))
        registry, events = api.registry, []
        for key, size in enumerate([4, 3, 2, 0]):
            registry[key] = [None, Cutters(key, size), size]

        def act():
            events.append(tuple((k, r[2]) for k, r in registry.items()))
            record = registry[1]
            if action == "bigger":
                record[2] = 1 << 90
            elif action == "zero":
                record[2] = 0
            elif action == "text":
                record[2] = "x"
            elif action == "empty":
                record[2] = None
            elif action == "remove":
                del registry[1]
            elif action == "reorder":
                registry.move_to_end(1)
            elif action == "replace":
                registry[1] = [None, Cutters(1, 2), 2]
            else:
                del registry[1]
                registry[1] = record

        weakref.finalize(registry[0][1], act)
        answer = _outcome(lambda: api.keep(3, registry[3], Cutters("new", 3)))
        gc.collect()
        return answer, tuple(events), _state(registry, {}), dict(api.counts)

    with monkeypatch.context() as patch:
        want = run("base", patch)
    got = run("shipped", monkeypatch)
    assert got == want
    assert len(got[1]) == 1
    # at limit 8 the walk ends after record 0, before the record the finaliser changed
    assert got[0][0] == (error if error and limit == 4 else "ok")


def _two(kind, patch, nbytes_error, budget_error, size=1, budget=8, registered=True):
    """One keep with a faulty ``nbytes`` and/or ``_cutter_budget``; what happened and what it left."""
    budget = budget_error if budget_error is not None else budget
    if kind == "base":
        api = BaseRegistry(OrderedDict(), budget)
    else:
        api = Shipped(patch, _kernel._CutterBook(), budget)
    entry = [None, None, 0]
    if registered:
        api.registry[1] = entry
    answer = _outcome(lambda: api.keep(1, entry, Cutters("c", size, nbytes_error)))
    return (answer, dict(api.counts), [getattr(entry[1], "name", entry[1]), entry[2]],
            _state(api.registry, {}))


@pytest.mark.parametrize("nbytes_error", [None, ValueError("nbytes")])
@pytest.mark.parametrize("budget_error", [None, KeyError("budget")])
@pytest.mark.parametrize("size", [1, 40])
@pytest.mark.parametrize("registered", [True, False])
def test_the_checks_run_in_the_base_order(monkeypatch, nbytes_error, budget_error, size, registered):
    """Both faults: ``nbytes`` first; a budget fault leaves the entry and the counts as they were."""
    with monkeypatch.context() as patch:
        want = _two("base", patch, nbytes_error, budget_error, size, registered=registered)
    got = _two("shipped", monkeypatch, nbytes_error, budget_error, size, registered=registered)
    assert got == want
    if nbytes_error is not None and budget_error is not None:
        assert got[0] == ("ValueError", ("nbytes",))
    if nbytes_error is None and budget_error is not None:
        assert got[0] == ("KeyError", ("budget",)) and got[1]["built"] == 0 and got[2] == [None, 0]


@pytest.mark.parametrize("bad", [None, "x", 1.5, 2.0])
def test_a_size_that_is_not_an_int_is_the_bases_error(monkeypatch, bad):
    def run(kind, patch):
        api = BaseRegistry(OrderedDict(), 4) if kind == "base" else Shipped(patch, _kernel._CutterBook(), 4)
        api.registry[0] = [None, Cutters(0, 3), 3]
        api.registry[1] = [None, None, 0]
        api.registry[2] = [None, Cutters(2, 3), bad]
        answer = _outcome(lambda: api.keep(1, api.registry[1], Cutters("n", 3)))
        return answer, dict(api.counts), _state(api.registry, {})

    with monkeypatch.context() as patch:
        want = run("base", patch)
    assert run("shipped", monkeypatch) == want


class Read:
    """A weakly referenceable read."""

    def __init__(self, name):
        self.name = name


def _flow(kind, patch, seed):
    """A seeded sequence of cuts, deaths and rebuilds of four reads; everything visible after each."""
    rng = random.Random(seed)
    budget = rng.choice([0, 1, 3, 5, 6, 9, 1 << 92])
    unit = rng.choice([1, 1 << 63])
    sizes = {name: rng.choice([0, 1, 2, 3]) * unit for name in "abcd"}
    refuse = rng.choice(["", "d", "bd"])
    loose = rng.choice(["", "c"])
    made = []

    def rows(argument):
        if argument.name in loose:
            raise NotImplementedError("projection")
        return argument.name

    def find(name, material):
        if name in refuse:
            return None
        item = Cutters(name, sizes[name])
        made.append(weakref.ref(item))
        return item

    if kind == "base":
        api = BaseRegistry(OrderedDict(), budget, rows, find)
    else:
        api = Shipped(patch, _kernel._CutterBook() if kind == "native" else OrderedDict(), budget, rows, find)
    reads = {name: Read(name) for name in "abcd"}
    states = []
    for _ in range(40):
        name = rng.choice("abcd")
        if rng.random() < 0.12:
            reads[name] = Read(name)
            gc.collect()
        item = api.argument(reads[name], None)
        names = {id(read): read.name for read in reads.values()}
        states.append((name, getattr(item, "name", item), _state(api.registry, names), dict(api.counts),
                       [ref() is not None for ref in made]))
        del item
    return states


@pytest.mark.parametrize("kind", ["native", "ordered"])
@pytest.mark.parametrize("seed", range(60))
def test_argument_flows_match_the_base(monkeypatch, kind, seed):
    with monkeypatch.context() as patch:
        want = _flow("base", patch, seed)
    assert _flow(kind, monkeypatch, seed) == want
    assert any(step[3]["built"] for step in want) or any(step[3]["too_large"] for step in want)


def test_the_walk_reads_the_budget_and_registry_from_the_module(monkeypatch):
    """A patched budget and a swapped registry are what the walk uses."""
    first, second = _kernel._CutterBook(), _kernel._CutterBook()
    for registry in (first, second):
        registry[0] = [None, Cutters(0, 5), 5]
        registry[1] = [None, None, 0]
    Shipped(monkeypatch, first, 5)
    monkeypatch.setattr(cuts, "_CUTTERS", second)
    cuts._keep_cutters(1, second[1], Cutters("n", 3))
    assert [(r[1] and r[1].name, r[2]) for r in second.values()] == [(None, 0), ("n", 3)]
    assert (first[0][1].name, first[0][2]) == (0, 5)
