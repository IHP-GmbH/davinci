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
"""The recorded reads' regions and audit indexes held under byte budgets, against the base registry.

``BaseHeld`` is the registry of the base revision: ordered dicts, a snapshot of the
records at the start of each walk, plain integer arithmetic. Its region walk includes
the reviewed fix of commit 95afe4f4 (a record a release replaced or removed is skipped,
where 67173255 acted on the stale tuple); the index walk is the base's own. ``ModuleHeld`` drives the shipped module through the same
calls. Both read the same live limits and switches from ``davinci._cppheld`` and both
release a read through ``davinci._cppheld._release_region``, which a test replaces by one
that logs the call; so the trace of an operation script (the answers, the errors, the
order of the keys, the bytes held, the payloads still alive, the calls made) must match.
"""

from collections import OrderedDict
import random
import weakref

import pytest

from davinci import _cppheld as held

_REAL_RELEASE = held._release_region
_SWITCHES = ("_RELEASE_REGIONS", "_LEND_REGIONS", "_RELEASE_FORGOTTEN", "_RELEASE_INDEXES")


class BaseHeld:
    """The registries and walks of the base revision."""

    def __init__(self):
        self.regions = OrderedDict()
        self.forgot = OrderedDict()
        self.indexes = OrderedDict()

    def keys(self):
        return list(self.regions)

    def forgotten(self):
        return list(self.forgot)

    def built_indexes(self):
        return list(self.indexes)

    def put(self, key, ref, size, lent):
        self.regions[key] = (ref, size, lent)

    def touch(self, key):
        self.regions.move_to_end(key)

    def drop(self, key):
        del self.regions[key]

    def record(self, key):
        return self.regions.get(key)

    @staticmethod
    def region_bytes(region):
        return 16 * int(region.vertex_count()) + 64 * int(region.count())

    def held_bytes(self):
        total = 0
        for entry in self.regions.values():
            if entry[0]() is not None:
                total += entry[1]
        return total

    def region_read(self, layer):
        entry = self.regions.get(id(layer))
        if entry is not None and entry[0]() is layer:
            self.regions.move_to_end(id(layer))
            self.forgot.pop(id(layer), None)

    def read_forgotten(self, layer):
        key = id(layer)
        entry = self.regions.get(key)
        if entry is not None and entry[0]() is layer and held._RELEASE_FORGOTTEN[0]:
            self.forgot[key] = True
        self.release_forgotten()

    def release_forgotten(self):
        if not self.forgot or not held._RELEASE_REGIONS[0]:
            return
        for key in list(self.forgot):
            entry = self.regions.get(key)
            layer = None if entry is None else entry[0]()
            if layer is None:
                self.forgot.pop(key, None)
                if entry is not None:
                    del self.regions[key]
                continue
            if held._release_region(layer):
                self.forgot.pop(key, None)
                del self.regions[key]

    def region_built(self, layer):
        key = id(layer)
        self.regions.pop(key, None)
        self.forgot.pop(key, None)
        self.release_past_budget()
        self.regions[key] = (weakref.ref(layer), self.region_bytes(object.__getattribute__(layer, "_handle")), None)

    def release_past_budget(self):
        if not held._RELEASE_REGIONS[0]:
            return
        total = 0
        for other_key, record in reversed(list(self.regions.items())):
            if self.regions.get(other_key) is not record:
                continue
            ref, other_size, lent = record
            other = ref()
            if other is None:
                del self.regions[other_key]
                continue
            if not total + other_size > held.READ_REGION_BUDGET:
                total += other_size
                continue
            if lent is not None or held._release_region(other):
                if self.regions.get(other_key) is record:
                    del self.regions[other_key]
                continue
            total += other_size

    def forget_dead(self, key):
        def callback(ref):
            entry = self.regions.get(key)
            if entry is not None and entry[0] is ref:
                del self.regions[key]

        return callback

    def lend_region(self, layer, region):
        if not held._LEND_REGIONS[0]:
            return
        key = id(layer)
        self.regions.pop(key, None)
        self.forgot.pop(key, None)
        self.release_past_budget()
        self.regions[key] = (weakref.ref(layer, self.forget_dead(key)), self.region_bytes(region), region)

    def lent_region(self, layer, touch=True):
        entry = self.regions.get(id(layer))
        if entry is None or entry[2] is None or entry[0]() is not layer:
            return None
        if touch:
            self.regions.move_to_end(id(layer))
        return entry[2]

    def take_lent_region(self, layer):
        region = self.lent_region(layer, touch=False)
        if region is not None:
            del self.regions[id(layer)]
        return region

    def release_lent_regions(self):
        released = 0
        for key, (_ref, size, lent) in list(self.regions.items()):
            if lent is not None:
                del self.regions[key]
                released += size
        return released

    def index_used(self, audit):
        key = id(audit)
        self.indexes.pop(key, None)
        if not held._RELEASE_INDEXES[0]:
            self.indexes[key] = weakref.ref(audit)
            return
        total = 0
        for other_key, ref in reversed(list(self.indexes.items())):
            other = ref()
            if other is None or not other._impl.index_held:
                del self.indexes[other_key]
                continue
            size = other._impl.index_bytes()
            if total + size > held.INDEX_BUDGET and other._impl.release_index():
                del self.indexes[other_key]
                continue
            total += size
        self.indexes[key] = weakref.ref(audit)


class ModuleHeld:
    """The shipped module behind the same calls."""

    keys = staticmethod(lambda: held._CACHE.keys())
    forgotten = staticmethod(lambda: held._CACHE.forgotten_keys())
    built_indexes = staticmethod(lambda: held._CACHE.built_indexes())
    put = staticmethod(lambda key, ref, size, lent: held._CACHE.put(key, ref, size, lent))
    touch = staticmethod(lambda key: held._CACHE.touch(key))
    drop = staticmethod(lambda key: held._CACHE.drop(key))
    record = staticmethod(lambda key: held._CACHE.record(key))
    release_past_budget = staticmethod(lambda: held._release_past_budget())
    forget_dead = staticmethod(lambda key: held._forget_dead(key))

    def __getattr__(self, name):
        return getattr(held, name)


API = {"base": BaseHeld, "module": ModuleHeld}


class Payload:
    """A region stand-in: a name and the two counts."""

    def __init__(self, name, vertices, polygons):
        self.name, self.vertices, self.polygons = name, vertices, polygons

    def vertex_count(self):
        return self.vertices

    def count(self):
        return self.polygons


class Read:
    """A read as the registry sees it: weakly referenceable, with the slots a release touches."""

    def __init__(self, name):
        self.name = name
        self.pinned = False
        self.on_release = None
        self._valid = True
        self._handle = self._mhandle = self._mview = self._rings = None


class World:
    """Fresh registries and switches; a release that logs, keeps pinned reads, re-enters and fails on request."""

    def __init__(self, patch):
        self.patch = patch
        self.hook = None
        self.log = []
        patch.setattr(held, "_release_region", self.release)
        self.reset(0)

    def reset(self, budget, index_budget=0):
        self.log = []
        self.patch.setattr(held, "_CACHE", held._kernel._ReadCache(held.__dict__))
        for name in _SWITCHES:
            self.patch.setattr(held, name, [True])
        self.patch.setattr(held, "READ_REGION_BUDGET", budget)
        self.patch.setattr(held, "INDEX_BUDGET", index_budget)

    def release(self, read):
        self.log.append(("release", read.name))
        if self.hook is not None:
            return self.hook(read)
        if read.on_release is not None:
            action, read.on_release = read.on_release, None
            action()
        if read.pinned == "error":
            read.pinned = False
            raise ValueError(f"release {read.name} interrupted")
        if read.pinned:
            return False
        read._handle = None
        return True


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _run(world, kind, script, budget, names="abcdef"):
    """Play an operation script on one registry; return the trace of every step."""
    world.reset(budget)
    api = API[kind]()
    pool = {name: Read(name) for name in names}
    ids = {id(read): name for name, read in pool.items()}
    payloads = []
    trace = []

    def state():
        return (api.held_bytes(), tuple(ids[k] for k in api.keys()), tuple(ids[k] for k in api.forgotten()),
                tuple(ref() is not None for ref in payloads), tuple(world.log))

    def make(name, vertices, polygons):
        item = Payload(name, vertices, polygons)
        payloads.append(weakref.ref(item))
        return item

    def step(op, *args):
        if op == "kill":
            pool.pop(args[0], None)
            return None
        if op == "budget":
            held.READ_REGION_BUDGET = args[0]
            return None
        if op == "switch":
            getattr(held, args[0])[0] = args[1]
            return None
        if op == "release_forgotten":
            return api.release_forgotten()
        if op == "past":
            return api.release_past_budget()
        if op == "release_lent":
            return api.release_lent_regions()
        read = pool.get(args[0])
        if read is None:
            return None
        if op == "build":
            read._handle = make(args[0], args[1], args[2])
            return api.region_built(read)
        if op == "lend":
            return api.lend_region(read, make(args[0], args[1], args[2]))
        if op == "read":
            return api.region_read(read)
        if op == "forget":
            return api.read_forgotten(read)
        if op == "lent":
            got = api.lent_region(read, args[1])
            return None if got is None else got.name
        if op == "take":
            got = api.take_lent_region(read)
            if got is not None:
                read._handle = got
                api.region_built(read)
            return None if got is None else got.name
        if op == "pin":
            read.pinned = args[1]
            return None
        if op == "nested":  # the next release of this read acts on another read, inside the walk
            what, other = args[1], args[2]

            def action():
                if what == "kill":
                    pool.pop(other, None)
                    return
                target = pool.get(other)
                if target is None:
                    return
                if what == "touch":
                    api.region_read(target)
                elif what == "build":
                    target._handle = make(other, 3, 1)
                    api.region_built(target)
                else:
                    api.lend_region(target, make(other, 2, 1))

            read.on_release = action
            return None
        raise AssertionError(op)

    for op in script:
        try:
            answer = step(*op)
        except KeyError as exc:  # a key is an id: name the read, ids differ between runs
            answer = ("KeyError", ids.get(exc.args[0], exc.args[0]))
        except Exception as exc:  # pylint: disable=broad-except
            answer = (type(exc).__name__, str(exc))
        trace.append((op[0], answer) + state())
    return trace


def _script(seed, length=60):
    rng = random.Random(seed)
    names = "abcdef"
    sizes = [(0, 0), (1, 0), (2, 1), (5, 3), (40, 7), (1 << 70, 1), (3, 1 << 66)]
    ops = []
    for _ in range(length):
        name = rng.choice(names)
        kind = rng.choice(["build"] * 4 + ["lend"] * 3 + ["read"] * 2 + ["forget"] * 2 + [
            "lent", "take", "pin", "pin", "nested", "release_forgotten", "past", "release_lent",
            "budget", "budget", "kill", "switch"])
        if kind in ("build", "lend"):
            ops.append((kind, name, *rng.choice(sizes)))
        elif kind == "lent":
            ops.append((kind, name, rng.random() < 0.5))
        elif kind == "pin":
            ops.append((kind, name, rng.choice([True, False, False, "error"])))
        elif kind == "nested":
            ops.append((kind, name, rng.choice(["touch", "build", "lend", "kill"]), rng.choice(names)))
        elif kind == "budget":
            ops.append((kind, rng.choice([0, 16, 64, 100, 200, 1 << 20, 1 << 64, 1 << 90])))
        elif kind == "switch":
            ops.append((kind, rng.choice(["_RELEASE_REGIONS", "_LEND_REGIONS", "_RELEASE_FORGOTTEN"]),
                        rng.random() < 0.8))
        elif kind == "kill":
            ops.append((kind, name) if rng.random() < 0.3 else ("past",))
        elif kind in ("read", "forget", "take"):
            ops.append((kind, name))
        else:
            ops.append((kind,))
    return ops


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("budget", [0, 100, 1 << 20])
def test_region_scripts_match_the_base(world, seed, budget):
    script = _script(seed)
    want = _run(world, "base", script, budget)
    assert _run(world, "module", script, budget) == want
    assert any(step[0] == "build" for step in want)


def test_pins_lending_newest_and_dead_owners(world):
    """A read pinned by a second holder of its handle stays; lent and dead records go, the newest always stays."""
    world.hook = _REAL_RELEASE

    def trace(kind, limit):
        world.reset(limit)
        world.hook = _REAL_RELEASE
        api = API[kind]()
        reads = {name: Read(name) for name in "abcde"}
        names = {id(read): name for name, read in reads.items()}
        refs, states = [], []

        def payload(name, size):
            item = Payload(name, size, 0)
            refs.append(weakref.ref(item))
            return item

        def build(name, size):
            read = reads[name]
            read._handle = payload(name, size)
            api.region_built(read)

        def record():
            states.append((api.held_bytes(), tuple(names[k] for k in api.keys()),
                           tuple(read._handle is not None for read in reads.values()),
                           tuple(ref() is not None for ref in refs)))

        build("a", 2)
        pins = [reads["a"]._handle] * 2
        api.read_forgotten(reads["a"])
        api.lend_region(reads["b"], payload("b", 3))
        build("c", 1)
        record()
        api.region_read(reads["a"])
        if api.lent_region(reads["b"]) is not None:
            reads["b"]._handle = api.take_lent_region(reads["b"])
            api.region_built(reads["b"])
        api.read_forgotten(reads["a"])
        pins.pop()
        api.release_forgotten()
        record()
        pins.clear()
        api.release_forgotten()
        record()
        held._RELEASE_REGIONS[0] = False
        build("d", 2)
        api.lend_region(reads["e"], payload("e", 5))
        del reads["d"], reads["e"]
        record()
        held._RELEASE_REGIONS[0] = True
        api.release_past_budget()
        record()
        return states, api.release_lent_regions()

    for limit in (0, 31, 32, 47, 48, 63, 64, 80, 1 << 90):
        want = trace("base", limit)
        assert trace("module", limit) == want, limit


def test_unweakable_read_is_refused_after_the_release_walk(world):
    class Slotted:
        __slots__ = ("_handle",)

    def run(kind):
        world.reset(0)
        api = API[kind]()
        first, second, bad = Read("first"), Read("second"), Slotted()
        first._handle, second._handle, bad._handle = (Payload(n, 1, 0) for n in ("first", "second", "bad"))
        api.region_built(first)
        api.region_built(second)  # releases the first
        try:
            api.region_built(bad)
        except TypeError as exc:
            error = str(exc)
        return error, first._handle is None, second._handle is None, len(api.keys())

    want = run("base")
    assert run("module") == want
    assert want[0].startswith("cannot create weak reference")


def test_region_size_error_follows_the_release_walk(world):
    class Bad(Payload):
        def count(self):
            raise ValueError("no count")

    def run(kind):
        world.reset(0)
        api = API[kind]()
        first, second = Read("first"), Read("second")
        first._handle, second._handle = Payload("first", 1, 0), Bad("second", 1, 0)
        api.region_built(first)
        with pytest.raises(ValueError, match="^no count$"):
            api.region_built(second)
        return first._handle is None, api.keys() == [], api.forgotten()

    want = run("base")
    assert run("module") == want


@pytest.mark.parametrize("kind", ["base", "module"])
def test_put_replaces_in_place_and_drop_is_strict(world, kind):
    api = API[kind]()
    reads = [Read(i) for i in range(3)]
    for i, read in enumerate(reads):
        api.put(i, weakref.ref(read), i + 1, None)
    api.put(0, weakref.ref(reads[0]), 9, None)  # a key already recorded keeps its place
    assert api.keys() == [0, 1, 2]
    api.touch(0)
    assert api.keys() == [1, 2, 0]
    api.drop(1)
    with pytest.raises(KeyError) as info:
        api.drop(1)
    assert info.value.args == (1,)
    with pytest.raises(KeyError) as info:
        api.touch(1)
    assert info.value.args == (1,)
    assert api.record(0)[1] == 9


@pytest.mark.parametrize("kind", ["base", "module"])
def test_dead_callback_drops_only_its_own_record(world, kind):
    api = API[kind]()
    old, new = Read("old"), Read("new")
    api.put(7, weakref.ref(old, api.forget_dead(7)), 1, object())
    api.put(7, weakref.ref(new), 2, None)  # the key is reused by a newer read
    del old
    assert api.keys() == [7] and api.record(7)[1] == 2
    api.put(8, weakref.ref(new, api.forget_dead(8)), 1, object())
    del new
    assert api.keys() == [7]


@pytest.mark.parametrize("fail_once", [False, True])
def test_walk_follows_budget_and_order_changed_by_a_release(world, fail_once):
    def run(kind):
        world.reset(0)
        api = API[kind]()
        reads = [Read(i) for i in range(4)]
        for i, read in enumerate(reads):
            api.put(i, weakref.ref(read), 1 << 80 if i == 3 else i + 1, None)
        events = []

        def hook(read):
            events.append(read.name)
            if len(events) == 1:
                held.READ_REGION_BUDGET = 1 << 85
                api.touch(0)
                api.release_past_budget()
                held.READ_REGION_BUDGET = 3
                return False
            if fail_once and len(events) == 2:
                raise ValueError("release interrupted")
            return True

        world.hook = hook
        error = None
        try:
            api.release_past_budget()
        except ValueError as exc:
            error = str(exc)
        first = tuple(api.keys())
        api.release_past_budget()
        return error, first, tuple(api.keys()), tuple(events)

    want = run("base")
    assert run("module") == want
    assert (want[0] == "release interrupted") is fail_once


@pytest.mark.parametrize("kind", ["base", "module"])
def test_live_total_exact_across_machine_word_overflow(world, kind):
    api = API[kind]()
    reads = [Read(name) for name in "abcde"]
    for i, read in enumerate(reads):
        api.put(i, weakref.ref(read), (1 << 63) - 1, None)
    del reads[0]
    assert api.held_bytes() == 4 * ((1 << 63) - 1)


@pytest.mark.parametrize("kind", ["base", "module"])
def test_read_budget_lookup_follows_charge_callback(world, kind):
    api = API[kind]()
    read = Read(0)

    class Price:
        def __radd__(self, subtotal):
            held.READ_REGION_BUDGET = 8
            return subtotal + 8

    api.put(0, weakref.ref(read), Price(), object())
    api.release_past_budget()
    assert api.keys() == [0]


@pytest.mark.parametrize("kind", ["base", "module"])
def test_release_callback_replaces_held_record(world, kind):
    api = API[kind]()
    previous, current = Read(0), Read(1)
    api.put(0, weakref.ref(previous), 1, None)

    def hook(read):
        assert read is previous
        api.put(0, weakref.ref(current), 7, object())
        return True

    world.hook = hook
    api.release_past_budget()
    assert api.keys() == [0] and api.record(0)[1] == 7


@pytest.mark.parametrize("n", [10, 100])
def test_lent_retention_at_next_build(world, n):
    def run(kind):
        world.reset(0)
        api = API[kind]()
        reads = [Read(i) for i in range(n)]
        refs, live_at_price = [], []
        peak = 0

        class Lent(Payload):
            def vertex_count(self):
                live_at_price.append(sum(ref() is not None for ref in refs))
                return self.vertices

        for read in reads:
            item = Lent(read.name, 1, 0)
            refs.append(weakref.ref(item))
            peak = max(peak, sum(ref() is not None for ref in refs))
            api.lend_region(read, item)
            del item
        return peak, live_at_price, api.release_lent_regions(), [ref() is not None for ref in refs]

    want = run("base")
    assert want == (2, [1] * n, 16, [False] * n)
    assert run("module") == want


class Audit:
    """An audit as the index registry sees it: ``_impl`` with the three members it asks."""

    class Impl:
        def __init__(self, name, size, log):
            self.name, self.size, self.log = name, size, log
            self.index_held, self.pinned = True, False

        def index_bytes(self):
            self.log.append(("index_bytes", self.name))
            return self.size

        def release_index(self):
            self.log.append(("release_index", self.name))
            if self.pinned:
                return False
            self.index_held = False
            return True

    def __init__(self, name, size, log):
        self._impl = self.Impl(name, size, log)


def _index_script(seed, length=50):
    rng = random.Random(seed)
    ops = []
    for _ in range(length):
        name = rng.choice("abcde")
        kind = rng.choice(["use"] * 6 + ["kill", "hold", "pin", "size", "budget", "budget", "switch"])
        if kind == "hold" or kind == "pin":
            ops.append((kind, name, rng.random() < 0.5))
        elif kind == "size":
            ops.append((kind, name, rng.choice([0, 3, 10, 1 << 40, 1 << 70])))
        elif kind == "budget":
            ops.append((kind, rng.choice([0, 5, 10, 25, 1 << 41, 1 << 80])))
        elif kind == "switch":
            ops.append((kind, rng.random() < 0.8))
        else:
            ops.append((kind, name))
    return ops


def _index_run(world, kind, script):
    world.reset(0)
    api = API[kind]()
    pool = {name: Audit(name, 3 + i, world.log) for i, name in enumerate("abcde")}
    ids = {id(audit): name for name, audit in pool.items()}
    trace = []
    for op, *args in script:
        try:
            audit = pool.get(args[0]) if args and isinstance(args[0], str) else None
            if op == "kill":
                pool.pop(args[0], None)
            elif op == "budget":
                held.INDEX_BUDGET = args[0]
            elif op == "switch":
                held._RELEASE_INDEXES[0] = args[0]
            elif audit is not None:
                if op == "use":
                    api.index_used(audit)
                elif op == "hold":
                    audit._impl.index_held = args[1]
                elif op == "pin":
                    audit._impl.pinned = args[1]
                else:
                    audit._impl.size = args[1]
            answer = None
        except Exception as exc:  # pylint: disable=broad-except
            answer = (type(exc).__name__, str(exc))
        audit = None
        trace.append((op, answer, tuple(ids[k] for k in api.built_indexes()), tuple(world.log)))
    return trace


@pytest.mark.parametrize("seed", range(60))
def test_index_scripts_match_the_base(world, seed):
    script = _index_script(seed)
    want = _index_run(world, "base", script)
    assert _index_run(world, "module", script) == want
    assert any(step[0] == "use" for step in want)


def _midwalk(world, kind, action, budget, answer):
    """Build audits a, b, c; then ``index_used(d)`` while c's release does ``action`` and answers ``answer``."""
    world.reset(0, index_budget=1 << 60)
    api = API[kind]()
    pool = {name: Audit(name, size, world.log) for name, size in zip("abcd", (4, 3, 10, 1))}
    ids = {id(audit): name for name, audit in pool.items()}
    for name in "abc":
        api.index_used(pool[name])
    held.INDEX_BUDGET = budget
    done = []

    def release():
        world.log.append(("release_index", "c"))
        if done:
            return False
        done.append(True)
        if action == "reenter":
            api.index_used(pool["a"])
        elif action == "reenter_new":
            api.index_used(pool["d"])
        elif action == "bytes":
            pool["b"]._impl.size = 1 << 70
        elif action == "unheld":
            pool["b"]._impl.index_held = False
        elif action == "budget_up":
            held.INDEX_BUDGET = 1 << 60
        elif action == "budget_down":
            held.INDEX_BUDGET = 0
        elif action == "raise":
            raise ValueError("release interrupted")
        return answer

    pool["c"]._impl.release_index = release
    try:
        error = None
        api.index_used(pool["d"])
    except Exception as exc:  # pylint: disable=broad-except
        error = (type(exc).__name__, ids[exc.args[0]] if isinstance(exc, KeyError) else str(exc))
    first = (tuple(ids[k] for k in api.built_indexes()), tuple(world.log), error)
    api.index_used(pool["a"])
    return first, tuple(ids[k] for k in api.built_indexes()), tuple(world.log)


@pytest.mark.parametrize("answer", [True, False])
@pytest.mark.parametrize("budget", [0, 5, 9, 12, 1 << 60])
@pytest.mark.parametrize("action", ["reenter", "reenter_new", "bytes", "unheld", "budget_up", "budget_down", "raise"])
def test_index_walk_follows_what_a_release_changed(world, action, budget, answer):
    want = _midwalk(world, "base", action, budget, answer)
    assert _midwalk(world, "module", action, budget, answer) == want
    assert budget >= 10 or ("release_index", "c") in want[0][1]  # c, the first visited, is asked to go


@pytest.mark.parametrize("kind", ["base", "module"])
def test_audit_index_budget_is_read_after_price_addition(world, kind):
    api = API[kind]()
    held.INDEX_BUDGET = 10
    first, second = Audit("first", 0, world.log), Audit("second", 0, world.log)
    events = []
    answers = iter([False, True])

    class Price:
        def __radd__(self, subtotal):
            events.append(("add", subtotal))
            held.INDEX_BUDGET = 0
            return subtotal + 10

    def release():
        events.append("release")
        return next(answers)

    first._impl.index_bytes, first._impl.release_index = Price, release
    api.index_used(first)
    api.index_used(second)
    assert api.built_indexes() == [id(first), id(second)]
    assert events == [("add", 0), "release", ("add", 0)]
    api.index_used(second)
    assert api.built_indexes() == [id(second)]
    assert events[-2:] == [("add", 0), "release"]
