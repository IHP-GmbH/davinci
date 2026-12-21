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
"""Lent regions, the release of a read's region and the kept merged parts, against the base bodies.

The base bodies are written out below as the oracle: ``release_region`` with its
reference-count baseline taken on a Python holder, and ``BaseParts`` with an ordered dict.
The lent-region registry is ``test_py2cpp_full_py038.BaseHeld``. Each test plays the same
scenario on the oracle and on the shipped module and compares what can be seen: the answers,
the errors, the order of the keys, the bytes, the payloads still alive, the finalisers and the
release calls, including a release, a finaliser or a setter that acts in the middle of a walk.
"""

from collections import OrderedDict
import gc
import itertools
import random
import sys
import weakref
from types import SimpleNamespace

import pytest

from davinci import _cppheld as held
from davinci import _cpphier_parts as parts
from davinci import _kernel, cpproute
from test_py2cpp_full_py038 import API, Payload, Read, World, _run

_SWITCH_OPS = ("_LEND_REGIONS", "_RELEASE_REGIONS")


@pytest.fixture
def world(monkeypatch):
    # Scripts hold reference cycles (an armed release closes over its pool); a collection at a
    # moment that differs between the two runs would only move when a dead read disappears.
    gc.disable()
    yield World(monkeypatch)
    gc.enable()


def _lend_script(seed, length=60):
    rng = random.Random(seed)
    names = "abcdef"
    sizes = [(0, 0), (1, 0), (2, 1), (5, 3), (1 << 70, 1)]
    ops = []
    for _ in range(length):
        name = rng.choice(names)
        kind = rng.choice(["lend"] * 5 + ["lent"] * 2 + ["take"] * 2 + ["release_lent"] * 2 + [
            "build", "past", "nested", "nested", "pin", "kill", "budget", "switch", "read"])
        if kind in ("lend", "build"):
            ops.append((kind, name, *rng.choice(sizes)))
        elif kind == "lent":
            ops.append((kind, name, rng.random() < 0.5))
        elif kind == "pin":
            ops.append((kind, name, rng.choice([True, False, "error"])))
        elif kind == "nested":
            ops.append((kind, name, rng.choice(["touch", "build", "lend", "kill"]), rng.choice(names)))
        elif kind == "budget":
            ops.append((kind, rng.choice([0, 16, 100, 1 << 20, 1 << 90])))
        elif kind == "switch":
            ops.append((kind, rng.choice(_SWITCH_OPS), rng.random() < 0.7))
        elif kind in ("take", "read"):
            ops.append((kind, name))
        elif kind == "kill":
            ops.append((kind, name))
        else:
            ops.append((kind,))
    return ops


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("budget", [0, 40, 1 << 20])
def test_lent_scripts_match_the_base(world, seed, budget):
    script = _lend_script(seed)
    want = _run(world, "base", script, budget)
    assert _run(world, "module", script, budget) == want
    assert any(step[0] == "lend" for step in want)


class Watched(Payload):
    """A lent region whose death is logged, and which can act when it dies."""

    def __init__(self, name, vertices, polygons, log, action=None):
        super().__init__(name, vertices, polygons)
        weakref.finalize(self, self._died, log, name, action)

    @staticmethod
    def _died(log, name, action):
        log.append(("died", name))
        if action is not None:
            action()


@pytest.mark.parametrize("act", [None, "release_lent", "lend"])
def test_release_lent_regions_frees_in_order_and_finalisers_may_re_enter(world, act):
    def run(kind):
        world.reset(1 << 20)
        api = API[kind]()
        reads = [Read(i) for i in range(6)]
        log = world.log

        def action():
            if act == "release_lent":
                log.append(("again", api.release_lent_regions()))
            elif act == "lend":
                api.lend_region(reads[5], Watched("late", 2, 0, log))

        for i, read in enumerate(reads[:5]):
            api.lend_region(read, Watched(i, i + 1, 0, log, action if i == 1 else None))
        api.put(id(reads[5]), weakref.ref(reads[5]), 7, None)  # a held (not lent) record stays
        released = api.release_lent_regions()
        names = {id(read): i for i, read in enumerate(reads)}
        return released, tuple(log), tuple(names.get(k, k) for k in api.keys())

    want = run("base")
    assert run("module") == want
    assert want[0] >= 16 and [e for e in want[1] if e[0] == "died"]


def _store(claims=(), reserved=()):
    claims, reserved = dict(claims), set(reserved)
    return SimpleNamespace(claims=lambda lay_id: claims.get(lay_id, 1), is_reserved=lambda lay_id: lay_id in reserved)


class Fake:
    """Stands for a route layer: the slots a release and its owner chain read."""

    def __init__(self, name, store=None, lay_id=None):
        self.name, self._lay_id = name, lay_id
        self._valid = True
        self._handle = self._mhandle = self._mview = self._rings = None
        self._layout = SimpleNamespace(store=store)


class _SlotHolder:
    __slots__ = ("value",)

    def __init__(self):
        self.value = object()


def _references(owner, name):
    value = object.__getattribute__(owner, name)
    return sys.getrefcount(value)


_SOLE = _references(_SlotHolder(), "value")


def _owner_unnamed(layer):
    from davinci.cpproute import CppLayer, _set_slot

    owner = _set_slot(layer, "_mview")
    if owner is None:
        return True
    if not isinstance(owner, CppLayer):
        return False
    lay_id = _set_slot(owner, "_lay_id")
    if lay_id is not None and owner._layout.store.claims(lay_id) > 1:
        return False
    return owner is layer or _owner_unnamed(owner)


def _owner_chain_references(layer, region):
    from davinci.cpproute import _set_slot

    count = 0
    link = layer
    while _set_slot(link, "_mview") is not None and _set_slot(link, "_mview") is not link \
            and _set_slot(link, "_mview") is not layer:
        if _references(link, "_mview") > _SOLE:
            return None
        link = _set_slot(link, "_mview")
        count += int(_set_slot(link, "_handle") is region) + int(_set_slot(link, "_mhandle") is region)
        lay_id = _set_slot(link, "_lay_id")
        if lay_id is not None and _set_slot(link, "_handle") is region \
                and object.__getattribute__(link, "_layout").store.is_reserved(lay_id):
            count += 1
    return count


def release_region(layer):
    """The base body of ``_release_region``."""
    get = object.__getattribute__
    if not get(layer, "_valid"):
        return True
    if get(layer, "_handle") is None:
        return True
    if get(layer, "_mhandle") is not None or not _owner_unnamed(layer):
        return False
    chain = _owner_chain_references(layer, get(layer, "_handle"))
    if chain is None:
        return False
    if _references(layer, "_handle") > _SOLE + chain:
        return False
    object.__setattr__(layer, "_mview", None)
    object.__setattr__(layer, "_handle", None)
    object.__setattr__(layer, "_rings", None)
    return True


def _scene(spec):
    """A read with the holders, owners and claims ``spec`` names; returns ``(layer, held_elsewhere)``."""
    valid, has_handle, mhandle, extra, depth, owner_holds, owner_held, claimed = spec
    elsewhere = []
    store = _store(claims={7: 2} if claimed else {}, reserved={7})
    layer = Fake("layer", store)
    layer._valid = valid
    region = Payload("region", 1, 1)
    if has_handle:
        layer._handle = region
    if mhandle:
        layer._mhandle = region if mhandle == 1 else Payload("other", 1, 1)
    elsewhere.extend([region] * extra)
    link = layer
    for level in range(depth):
        owner = Fake(f"owner{level}", store, lay_id=7 if level == depth - 1 else None)
        if owner_holds & 1:
            owner._handle = region
        if owner_holds & 2:
            owner._mhandle = region
        link._mview = owner
        if owner_held and level == 0:
            elsewhere.append(owner)
        link = owner
    return layer, elsewhere


_SPECS = list(itertools.product([True, False], [True, False], [0, 1, 2], [0, 1, 2], [0, 1, 2],
                                [0, 1, 2, 3], [False, True], [False, True]))


def test_release_region_matches_the_base_body(monkeypatch):
    monkeypatch.setattr(cpproute, "CppLayer", Fake)
    for spec in _SPECS:
        outcomes = []
        for release in (release_region, held._release_region):
            layer, elsewhere = _scene(spec)
            answer = release(layer)
            outcomes.append((answer, layer._handle is None, layer._mview is None, layer._rings is None,
                             len(elsewhere)))
            del layer, elsewhere
        assert outcomes[0] == outcomes[1], spec


def test_release_region_answers_both_ways_on_the_scenes(monkeypatch):
    monkeypatch.setattr(cpproute, "CppLayer", Fake)
    answers = set()
    for spec in _SPECS:
        layer, elsewhere = _scene(spec)
        answers.add(held._release_region(layer))
        del layer, elsewhere
    assert answers == {True, False}


@pytest.mark.parametrize("name", ["_release_region", "_owner_unnamed", "_owner_chain_references"])
def test_owner_helpers_stay_reachable_by_name(name):
    assert callable(getattr(held, name))


def test_owner_helpers_match_the_base_bodies(monkeypatch):
    monkeypatch.setattr(cpproute, "CppLayer", Fake)
    for spec in _SPECS:
        layer, elsewhere = _scene(spec)
        region = object.__getattribute__(layer, "_handle")
        assert held._owner_unnamed(layer) is _owner_unnamed(layer), spec
        assert held._owner_chain_references(layer, region) == _owner_chain_references(layer, region), spec
        del layer, elsewhere, region


_EVICTED = [None]


class Audit:
    """An audit whose ``part_region`` setter can act in the middle of an eviction."""

    def __init__(self, name):
        self.name, self._region = name, None

    @property
    def part_region(self):
        return self._region

    @part_region.setter
    def part_region(self, value):
        self._region = value
        if value is None and _EVICTED[0] is not None:
            _EVICTED[0](self.name)


class BaseParts:
    """The kept parts of the base revision: an ordered dict, a closure that forgets dead audits."""

    def __init__(self):
        self.kept = OrderedDict()

    def keys(self):
        return list(self.kept)

    def sizes(self):
        return [self.kept[k][1] for k in self.kept]

    def kept_region(self, audit):
        if audit is None:
            return None
        region = getattr(audit, "part_region", None)
        if region is not None and id(audit) in self.kept:
            self.kept.move_to_end(id(audit))
        return region

    def keep_region(self, audit, region):
        if audit is None:
            return
        key = id(audit)

        def forget(ref, key=key):
            if self.kept.get(key, (None,))[0] is ref:
                del self.kept[key]

        audit.part_region = region
        self.kept[key] = (weakref.ref(audit, forget), 16 * int(region.vertex_count()) + 64 * int(region.count()))
        self.kept.move_to_end(key)
        total = 0
        for entry in self.kept.values():
            total += entry[1]
        budget = parts._part_budget()
        while total > budget and len(self.kept) > 1:
            _, (ref, size) = self.kept.popitem(last=False)
            total -= size
            owner = ref()
            if owner is not None:
                owner.part_region = None


class ModuleParts:
    """The shipped module behind the same calls."""

    @staticmethod
    def keys():
        return parts._PARTS.keys()

    @staticmethod
    def sizes():
        return [parts._PARTS.record(k)[1] for k in parts._PARTS.keys()]

    kept_region = staticmethod(lambda audit: parts._kept_region(audit))
    keep_region = staticmethod(lambda audit, region: parts._keep_region(audit, region))


def _parts_script(seed, length=50):
    rng = random.Random(seed)
    ops = []
    for _ in range(length):
        name = rng.choice("abcde")
        kind = rng.choice(["keep"] * 5 + ["kept"] * 3 + ["arm", "arm", "kill", "budget"])
        if kind == "keep":
            ops.append((kind, name, rng.choice([(0, 0), (1, 0), (2, 1), (5, 3), (1 << 70, 1)])))
        elif kind == "arm":
            ops.append((kind, name, rng.choice(["touch", "keep", "raise", "kill"]), rng.choice("abcde")))
        elif kind == "budget":
            ops.append((kind, rng.choice([-1, 0, 16, 40, 100, 1 << 20, 1 << 90])))
        else:
            ops.append((kind, name))
    return ops


def _parts_run(monkeypatch, kind, script):
    if kind == "base":
        api = BaseParts()
    else:
        monkeypatch.setattr(parts, "_PARTS", _kernel._KeptParts())
        api = ModuleParts()
    limit = [100]
    monkeypatch.setattr(parts, "_part_budget", lambda: limit[0])
    pool = {name: Audit(name) for name in "abcde"}
    ids = {id(audit): name for name, audit in pool.items()}
    trace = []
    armed = {}
    _EVICTED[0] = lambda name: armed.pop(name, lambda: None)()
    for op, *args in script:
        try:
            audit = pool.get(args[0]) if op != "budget" else None
            answer = None
            if op == "budget":
                limit[0] = args[0]
            elif op == "kill":
                pool.pop(args[0], None)
            elif audit is None:
                pass
            elif op == "keep":
                api.keep_region(audit, Payload(args[0], *args[1]))
            elif op == "kept":
                got = api.kept_region(audit)
                answer = None if got is None else got.name
            else:  # arm: the next eviction of this audit acts
                what, other = args[1], args[2]

                def act(what=what, other=other):
                    target = pool.get(other)
                    if what == "raise":
                        raise ValueError("setter failed")
                    if what == "kill":
                        pool.pop(other, None)
                    elif target is not None and what == "touch":
                        api.kept_region(target)
                    elif target is not None:
                        api.keep_region(target, Payload(other, 1, 0))

                armed[args[0]] = act
        except KeyError as exc:
            answer = ("KeyError", ids.get(exc.args[0], exc.args[0]))
        except Exception as exc:  # pylint: disable=broad-except
            answer = (type(exc).__name__, str(exc))
        audit = None
        trace.append((op, answer, tuple(ids[k] for k in api.keys()), tuple(api.sizes()),
                      tuple(a.part_region is not None for a in pool.values())))
    _EVICTED[0] = None
    return trace


@pytest.mark.parametrize("seed", range(80))
def test_kept_parts_match_the_base(monkeypatch, seed):
    script = _parts_script(seed)
    want = _parts_run(monkeypatch, "base", script)
    assert _parts_run(monkeypatch, "module", script) == want
    assert any(step[0] == "keep" for step in want)


def test_kept_parts_book_basics(monkeypatch):
    book = _kernel._KeptParts()
    refs = [Read(i) for i in range(3)]
    for i, read in enumerate(refs):
        book.put(i, weakref.ref(read), i + 1)
    book.put(0, weakref.ref(refs[0]), 9)  # a key recorded again goes to the newest place
    assert book.keys() == [1, 2, 0] and book.total() == 2 + 3 + 9 and book.count() == 3
    assert book.pop_oldest()[1] == 2 and book.keys() == [2, 0]
    with pytest.raises(KeyError) as info:
        book.drop(1)
    assert info.value.args == (1,)
    book.drop(2)
    book.drop(0)
    with pytest.raises(KeyError, match="dictionary is empty"):
        book.pop_oldest()
