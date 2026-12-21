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
"""Registry operations compared with the original ordered dictionaries and queue."""

import gc
import weakref
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from davinci.store import LayerStore

pytestmark = pytest.mark.host
_MISSING = ("lay_id {} is not live in this layout -- either it was never "
            "registered here, or the layer it named has been released and "
            "every reference into it died with it")


class _Model:
    """The scalar id, original key, pending builder and lifetime model."""

    def __init__(self, drain=None):
        self.next = 0
        self.records = {}
        self.keys = {}
        self.pending = {}
        self.described = {}
        self.counts = {}
        self.queue = deque()
        self.drain = drain or SimpleNamespace(active=False, owed=[])

    def issue(self):
        ident = self.next
        self.next += 1
        return ident

    def register(self, layer, datatype, lay_type, x, y, sizes, offsets,
                 polygon_array, *, is_original=True, lay_id=None):
        if lay_id is None:
            lay_id = self.issue()
        elif lay_id in self.records or not 0 <= lay_id < self.next:
            raise ValueError(f"lay_id {lay_id} was not reserved here")
        self.pending.pop(lay_id, None)
        self.described.pop(lay_id, None)
        record = SimpleNamespace(lay_id=int(lay_id), layer=int(layer), datatype=int(datatype),
                                 lay_type=lay_type, x=x, y=y, sizes=sizes, offsets=offsets,
                                 is_original=bool(is_original))
        self.records[lay_id] = record
        if is_original:
            self.keys[(int(layer), int(datatype), lay_type)] = lay_id
        return lay_id

    def reserve(self, build, described=None):
        ident = self.issue()
        self.pending[ident] = build
        if described is not None:
            self.described[ident] = tuple(described)
        return ident

    def base(self, ident, build=False):
        ident = int(ident)
        desc = self.described.get(ident)
        if desc is not None and not build and ident in self.pending:
            return SimpleNamespace(lay_id=ident, layer=int(desc[0]), datatype=int(desc[1]),
                                   lay_type=desc[2], size=desc[3], is_original=False)
        builder = self.pending.pop(ident, None)
        if builder is not None:
            builder(self, ident)
        if ident not in self.records:
            raise KeyError(_MISSING.format(ident))
        return self.records[ident]

    def id_of(self, layer, datatype, lay_type):
        return self.keys.get((int(layer), int(datatype), lay_type))

    def originals(self, kind):
        return [self.records[i] for (*_, k), i in self.keys.items()
                if k == kind and i in self.records]

    def drop(self, layer, datatype, kind):
        ident = self.keys.pop((int(layer), int(datatype), kind), None)
        if ident is not None:
            self.records.pop(ident, None)

    def drop_generated(self, ident):
        rec = self.records.get(int(ident))
        if rec is not None and not rec.is_original:
            self.records.pop(int(ident), None)

    def claim(self, ident):
        self.change(int(ident), 1)

    def release(self, ident):
        self.change(int(ident), -1)

    def change(self, ident, step):
        self.queue.append((ident, step))
        if self.drain.active:
            self.drain.owed.append(self)
            return
        stores = [self]
        while stores:
            store = stores.pop()
            self.drain.active = True
            self.drain.owed = []
            try:
                while store.queue:
                    store.apply(*store.queue.popleft())
            finally:
                self.drain.active = False
            for other in self.drain.owed:
                if other not in stores:
                    stores.append(other)

    def apply(self, ident, step):
        left = self.counts.get(ident, 0) + step
        if left > 0:
            self.counts[ident] = left
            return
        self.counts.pop(ident, None)
        self.pending.pop(ident, None)
        self.described.pop(ident, None)
        self.drop_generated(ident)

    def is_read(self, ident):
        record = self.records.get(int(ident))
        return record is not None and record.is_original

    def is_live(self, ident):
        return int(ident) in self.records

    def is_reserved(self, ident):
        return int(ident) in self.pending

    def claims(self, ident):
        return self.counts.get(int(ident), 0)


def _state(store, ids):
    """Query the public predicates without consuming any reservation."""
    return [(store.is_read(i), store.is_live(i), store.is_reserved(i), store.claims(i))
            for i in ids]


def _result(method, *args, **kwargs):
    """Capture exception class, text and chaining-free public result."""
    try:
        got = method(*args, **kwargs)
    except Exception as exc:
        return type(exc), str(exc)
    return getattr(got, "lay_id", got)


def _register(store, layer, kind="polygon", original=True, lay_id=None):
    return store.register(layer, 0, kind, None, None, None, None, None,
                          is_original=original, lay_id=lay_id)


def _key_trace(store):
    ids = []
    for layer, kind in [(4, "polygon"), (-2**31, "edge"), (2**31, "polygon"),
                        (4, "polygon"), (4, "text")]:
        ids.append(_register(store, layer, kind))
    ids.append(_register(store, 4, original=False))
    snapshots = []

    def snap():
        snapshots.append((_state(store, ids),
                          [store.id_of(4, 0, k) for k in ("polygon", "edge", "text")],
                          [[r.lay_id for r in store.originals(k)]
                           for k in ("polygon", "edge", "text", "unknown")]))

    snap()
    store.drop_generated(ids[3])
    store.claim(ids[5])
    store.drop_generated(ids[5])
    snap()
    store.release(ids[5])
    store.base(ids[3]).is_original = False
    store.drop_generated(ids[3])
    snap()
    _register(store, 11, original=False, lay_id=ids[3])
    snap()
    store.drop(4, 0, "polygon")
    store.drop(4, 0, "polygon")
    ids.append(_register(store, 4))
    snap()
    return snapshots


def test_original_key_order_and_generated_lifetimes():
    """Replacement retains key position. Drop and reread appends the key."""
    assert _key_trace(LayerStore()) == _key_trace(_Model())


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("sizes", [[], [3], [3, 0, 8, 3]])
def test_lazy_build_with_mixed_column_widths_and_holes(dtype, sizes):
    """Describing, probing and claiming never materialize the streams."""
    streams = np.array([-2**31, 0, 2**31 - 1] * 6, dtype=dtype)[:sum(sizes)]
    counts = np.array(sizes, dtype=np.uint32)
    offsets = np.array([0, *np.cumsum(counts)], dtype=np.int64)

    def run(store):
        events = []

        def builder(owner, ident):
            events.append((ident, owner.is_reserved(ident), owner.claims(ident)))
            owner.register(9, 4, "polygon", streams, streams, counts, offsets, None,
                           is_original=False, lay_id=ident)

        ident = store.reserve(builder, (9, 4, "polygon", len(counts)))
        pre = _state(store, [ident])
        store.claim(ident)
        stand_in = store.base(ident)
        assert not events
        flags = (stand_in.lay_id, stand_in.size, stand_in.is_original)
        record = store.base(ident, build=True)
        assert store.base(ident) is record
        for name, want in [("x", streams), ("y", streams), ("sizes", counts), ("offsets", offsets)]:
            got = getattr(record, name)
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want)
        live = _state(store, [ident])
        store.release(ident)
        return pre, flags, events, live, _state(store, [ident]), _result(store.base, ident)

    assert run(LayerStore()) == run(_Model())


def _builder_failures(store):
    events = []

    def failure(owner, ident):
        events.append(_result(owner.base, ident))
        raise LookupError("builder could not finish")

    def published(owner, ident):
        _register(owner, 3, original=False, lay_id=ident)
        raise RuntimeError("builder failed after publication")

    for builder in (failure, published, None, 42):
        ident = store.reserve(builder)
        events += [_result(store.base, ident), _result(store.base, ident), _state(store, [ident])]
    # The builder is recorded before the failing conversion of described.
    events.append(_result(store.reserve, None, 2))
    events.append(_state(store, range(5)))
    events.append(_result(store.base, 4))
    return events


def test_builder_failure_consumes_one_call_and_preserves_publication():
    assert _builder_failures(LayerStore()) == _builder_failures(_Model())


class _BadInt:
    def __init__(self, label):
        self.label = label

    def __int__(self):
        raise ArithmeticError(self.label)


@pytest.mark.parametrize("key_state", ["empty", "original", "generated", "dropped"])
def test_conversion_order_and_refused_ids(key_state):
    """Check conversion order against dictionaries with and without original keys."""
    actual, model = LayerStore(), _Model()
    for store in (actual, model):
        if key_state != "empty":
            ident = _register(store, 2, original=key_state != "generated")
            store.claim(ident)
            store.reserve(None)
        if key_state == "dropped":
            store.drop(2, 0, "polygon")
    for name in ("id_of", "drop"):
        for args in [(_BadInt("layer"), _BadInt("dt"), []), (2, _BadInt("dt"), []), (2, 3, [])]:
            assert _result(getattr(actual, name), *args) == _result(getattr(model, name), *args)
    for name in ("base", "drop_generated", "is_reserved", "is_read", "is_live", "claims", "claim", "release"):
        for ident in ([], _BadInt("id"), -(2**100)):
            assert _result(getattr(actual, name), ident) == _result(getattr(model, name), ident)


@pytest.mark.parametrize("refuse_hash", [False, True])
def test_original_key_hash_callbacks_match_dict(refuse_hash):
    def trace(store):
        calls = []

        class Kind:
            def __hash__(self):
                calls.append(None)
                if refuse_hash:
                    raise TypeError("kind refused")
                return 17

        kind = Kind()
        outcomes = [_result(store.drop, 1, 0, kind), _result(store.id_of, 1, 0, kind)]
        _register(store, 0)
        outcomes.extend([_result(_register, store, 1, kind), _result(store.id_of, 1, 0, kind),
                         _result(store.drop, 1, 0, kind)])
        return outcomes, len(calls)

    assert trace(LayerStore()) == trace(_Model())


def _nested(stores):
    a, b = stores
    first = a.reserve(None)
    second = b.reserve(None)
    a.claim(first)
    b.claim(second)
    observations = []

    class Release:
        def __del__(self):
            a.release(first)
            b.release(second)
            observations.append((_state(a, [first]), _state(b, [second])))
            b.claim(second)

    trigger = a.reserve(Release())
    a.claim(trigger)
    a.release(trigger)
    return observations, _state(a, [first, trigger]), _state(b, [second])


def test_nested_finalizer_keeps_delta_order_across_stores():
    shared = SimpleNamespace(active=False, owed=[])
    assert _nested([LayerStore(), LayerStore()]) == _nested([_Model(shared), _Model(shared)])


@pytest.mark.parametrize("original", [False, True])
def test_builder_retirement_registers_before_last_release_inspects_record(original):
    """A finalizer can publish the id between dropping the claim and testing the record."""
    def run(store):
        seen = []

        class Publish:
            def __del__(self):
                seen.append((store.claims(ident), store.is_reserved(ident)))
                _register(store, 9, original=original, lay_id=ident)

        ident = store.reserve(Publish())
        store.claim(ident)
        store.release(ident)
        return seen, _state(store, [ident])

    assert run(LayerStore()) == run(_Model())


@pytest.mark.parametrize("ident", [-1, -(2**100), 2**100])
def test_claim_on_unissued_id(ident):
    def run(store):
        trace = []
        for operation in (store.release, store.claim, store.claim, store.release, store.release):
            operation(ident)
            trace.append(_state(store, [ident]))
        return trace

    assert run(LayerStore()) == run(_Model())


def test_unbuilt_callback_cycle_is_collected():
    """The collector can see a reservation whose callback refers to its store."""
    class Builder:
        def __init__(self, store):
            self.store = store

    def cycle(store):
        builder = Builder(store)
        store.reserve(builder, (1, 0, "edge", 0))
        return weakref.ref(builder)

    expected = cycle(_Model())
    actual = cycle(LayerStore())
    gc.collect()
    assert actual() is expected() is None


@pytest.mark.parametrize("mode", ["remove", "append", "decline", "replace", "drop_then_insert"])
def test_foreign_kind_comparison_observes_live_cursor(mode):
    """A comparator may change keys or replace a record before it is gathered."""
    def run(store):
        _register(store, 1, "polygon")
        _register(store, 2, "edge")
        seen = []

        class Kind:
            def __eq__(self, other):
                seen.append(other)
                if len(seen) == 1:
                    if mode in ("remove", "drop_then_insert"):
                        store.drop(1, 0, "polygon")
                    if mode in ("append", "drop_then_insert"):
                        _register(store, 3, "text")
                    if mode in ("decline", "replace"):
                        store.base(0).is_original = False
                        store.drop_generated(0)
                    if mode == "replace":
                        _register(store, 4, original=False, lay_id=0)
                return True

        out = _result(store.originals, Kind())
        return seen, [(r.lay_id, r.layer) for r in out] if isinstance(out, list) else out

    assert run(LayerStore()) == run(_Model())


def test_original_keys_keep_the_id_object_registered_under_each_key():
    class Id(int):
        pass

    def run(store):
        issued = store.reserve(None)
        first, second = Id(issued), np.int64(issued)
        _register(store, 1, lay_id=first)
        store.base(first).is_original = False
        store.drop_generated(first)
        _register(store, 2, lay_id=second)
        return (store.id_of(1, 0, "polygon") is first,
                store.id_of(2, 0, "polygon") is second,
                [(r.layer, r.lay_id) for r in store.originals("polygon")])

    assert run(LayerStore()) == run(_Model())


def test_hash_collisions_compare_kinds_only_within_matching_layer_keys():
    def run(store):
        events = []

        class Kind:
            def __init__(self, name):
                self.name = name

            def __hash__(self):
                return 11

            def __eq__(self, other):
                events.append((self.name, other.name))
                return self.name == other.name

        first, second = Kind("labels"), Kind("edges")
        _register(store, 1, kind=first)
        _register(store, 2, kind=second)
        ids = [store.id_of(1, 0, second), store.id_of(2, 0, first),
               store.id_of(1, 0, Kind("labels")), store.id_of(2, 0, second)]
        originals = [r.layer for r in store.originals(first)]
        return ids, originals, events

    assert run(LayerStore()) == run(_Model())


def test_mutated_origin_runs_truth_only_during_retirement():
    """A writable flag can refuse a release or reenter before deletion."""
    def run(store):
        ident = _register(store, 4)
        events = []

        class Flag:
            def __bool__(self):
                events.append(store.is_live(ident))
                raise ArithmeticError("truth failed")

        flag = Flag()
        rec = store.base(ident)
        rec.is_original = flag
        assert store.is_read(ident) is flag
        store.claim(ident)
        result = _result(store.release, ident)
        initial = store.is_live(ident), store.claims(ident)
        rec.is_original = []
        store.drop_generated(ident)
        return result, initial, events, store.is_live(ident)

    assert run(LayerStore()) == run(_Model())


@pytest.mark.parametrize("second_raises", [False, True])
def test_generated_drop_repeats_id_conversion_only_on_removal(second_raises):
    def run(store):
        first = _register(store, 1, original=False)
        second = _register(store, 2)
        conversions = []

        class Alternating:
            def __int__(self):
                conversions.append(None)
                if len(conversions) == 1:
                    return first
                if second_raises:
                    raise ArithmeticError("second conversion")
                return second

        result = _result(store.drop_generated, Alternating())
        return result, len(conversions), _state(store, [first, second])

    assert run(LayerStore()) == run(_Model())
