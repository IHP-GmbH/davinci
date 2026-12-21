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
"""Differential checks for the three layer claims and the registry lifetime."""

import copy
import gc
import weakref
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

import _gdsgen as gds
from davinci import Layout
from davinci.layer import Layer
from davinci.store import LayerStore


pytestmark = pytest.mark.host
_FIELDS = ("_lay_id", "_ref_base_id", "_edge_owner_id")
_UNKNOWN = object()


class _Registry:
    """The reference id, reservation, record and deferred claim maps."""

    def __init__(self):
        self.next_id = 0
        self.built = {}
        self.pending = {}
        self.keys = {}
        self.counts = {}
        self.changes = deque()
        self.applying = False

    def __len__(self):
        return len(self.built) + len(self.pending)

    def issue(self):
        lay_id = self.next_id
        self.next_id += 1
        return lay_id

    def reserve(self, build, described=None):
        lay_id = self.issue()
        self.pending[lay_id] = build
        return lay_id

    def register(self, layer, datatype, lay_type, x, y, sizes, offsets,
                 polygon_array, *, is_original, lay_id=None, **kwargs):
        if lay_id is None:
            lay_id = self.issue()
        elif lay_id in self.built or not 0 <= lay_id < self.next_id:
            raise ValueError(f"lay_id {lay_id} was not reserved here")
        self.pending.pop(lay_id, None)
        self.built[lay_id] = SimpleNamespace(x=x, y=y, sizes=sizes, offsets=offsets,
                                             polygon_array=polygon_array,
                                             is_original=bool(is_original))
        if is_original:
            self.keys[(int(layer), int(datatype), lay_type)] = lay_id
        return lay_id

    def claim(self, lay_id):
        self.change(int(lay_id), 1)

    def release(self, lay_id):
        self.change(int(lay_id), -1)

    def change(self, lay_id, step):
        self.changes.append((lay_id, step))
        if self.applying:
            return
        self.applying = True
        try:
            while self.changes:
                index, delta = self.changes.popleft()
                count = self.counts.get(index, 0) + delta
                if count > 0:
                    self.counts[index] = count
                else:
                    self.counts.pop(index, None)
                    self.pending.pop(index, None)
                    rec = self.built.get(index)
                    if rec is not None and not rec.is_original:
                        del self.built[index]
        finally:
            self.applying = False

    def claims(self, lay_id):
        return self.counts.get(int(lay_id), 0)

    def is_reserved(self, lay_id):
        return int(lay_id) in self.pending

    def is_live(self, lay_id):
        return int(lay_id) in self.built

    def id_of(self, *key):
        return self.keys.get(key)

    def base(self, lay_id):
        return self.built[lay_id]

    def drop_generated(self, lay_id):
        record = self.built.get(lay_id)
        if record is not None and not record.is_original:
            del self.built[lay_id]

    def clear(self):
        self.built.clear()
        self.keys.clear()
        self.pending.clear()
        self.counts.clear()


class _Layer:
    """Three independently published claims and their first resolved store."""

    def __init__(self, lay_type, layer, datatype, layout=None):
        self._lay_type, self._layer, self._datatype = lay_type, layer, datatype
        self._layout, self._store = layout, _UNKNOWN
        self._x = self._y = self._sizes = self._offsets = None
        self._ids = dict.fromkeys(_FIELDS)

    def __getattr__(self, name):
        if name in _FIELDS:
            return self._ids[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name not in _FIELDS:
            object.__setattr__(self, name, value)
            return
        old = self._ids[name]
        if value is None and old is None:
            return
        if self._store is _UNKNOWN:
            self._store = getattr(self._layout, "store", None)
        if value is not None:
            value = int(value)
            if self._store is not None:
                self._store.claim(value)
        self._ids[name] = value
        if old is not None and self._store is not None:
            self._store.release(old)

    def _register(self, store, is_original=True, lay_id=None):
        if self._store is _UNKNOWN:
            self._store = store
        self._lay_id = store.register(self._layer, self._datatype, self._lay_type,
                                      self._x, self._y, self._sizes, self._offsets,
                                      None, is_original=is_original, lay_id=lay_id)
        return self._lay_id

    def __copy__(self):
        out = type(self)(self._lay_type, self._layer, self._datatype, self._layout)
        out._store = self._store
        for field in _FIELDS:
            setattr(out, field, getattr(self, field))
        return out

    def __del__(self):
        if self._store is not _UNKNOWN and self._store is not None:
            for field in _FIELDS:
                lay_id = self._ids[field]
                if lay_id is not None:
                    try:
                        self._store.release(lay_id)
                    except Exception:
                        return


def _state(store, ids):
    return (len(store), store.id_of(3, 4, "polygon"),
            [(store.is_reserved(i), store.is_live(i), store.claims(i)) for i in ids])


def _lifetime(layer_type, store_type):
    store = store_type()
    layout = SimpleNamespace(store=store)
    owner = layer_type("polygon", 3, 4, layout=layout)
    ids = []
    snapshots = [_state(store, ids)]
    original = owner._register(store)
    ids.append(original)
    snapshots.append(_state(store, ids))
    pending = store.reserve(lambda *_: pytest.fail("cancelled reservation built"))
    ids.append(pending)
    owner._edge_owner_id = owner._ref_base_id = pending
    twin = copy.copy(owner)
    generated = owner._register(store, is_original=False)
    ids.append(generated)
    snapshots.append(_state(store, ids))
    owner._layout = None
    owner._lay_id = owner._lay_id
    owner._ref_base_id = owner._edge_owner_id = generated
    snapshots.append(_state(store, ids))
    del twin
    snapshots.append(_state(store, ids))
    store.clear()
    snapshots.append(_state(store, ids))
    ids.append(owner._register(store))
    del owner
    snapshots.append(_state(store, ids))
    return snapshots


def test_claims_clear_copy_and_final_release():
    assert _lifetime(Layer, LayerStore) == _lifetime(_Layer, _Registry)


def _failure(fn, *args):
    with pytest.raises(Exception) as caught:
        fn(*args)
    return type(caught.value), str(caught.value)


def _admission(layer_type, store_type):
    first, second = store_type(), store_type()
    first_id = first.reserve(None)
    second_id = second.reserve(None)
    owner = layer_type("polygon", 3, 4)

    class BadLayout:
        @property
        def store(self):
            raise LookupError("layout store unavailable")

    owner._layout = BadLayout()
    owner._ref_base_id = None
    errors = [_failure(setattr, owner, "_ref_base_id", "bad")]
    owner._layout = SimpleNamespace(store=first)
    errors.append(_failure(setattr, owner, "_ref_base_id", "bad"))
    owner._layout = SimpleNamespace(store=second)
    owner._ref_base_id = np.uint32(first_id)
    errors.append(_failure(setattr, owner, "_ref_base_id", "still bad"))
    counts = (owner._ref_base_id, first.claims(first_id), second.claims(second_id))

    orphan = layer_type("polygon", 3, 4)
    orphan._edge_owner_id = -(1 << 31)
    orphan._edge_owner_id = (1 << 31) - 1
    orphan._layout = SimpleNamespace(store=second)
    orphan._register(second, False, lay_id=second_id)
    errors.append(_failure(orphan._register, second, False, second_id))
    # Once bound, registering in a different store still claims in the first.
    new_id = owner._register(second, is_original=False)
    huge = (1 << 90) + 1
    owner._edge_owner_id = huge
    before = _state(first, [first_id, new_id, huge]), _state(second, [second_id, new_id])
    del owner, orphan
    after = _state(first, [first_id, new_id, huge]), _state(second, [second_id, new_id])
    return errors, counts, before, after


def test_first_error_and_store_resolution():
    assert _admission(Layer, LayerStore) == _admission(_Layer, _Registry)


def _nested(layer_type, store_type):
    store = store_type()
    other = store.reserve(None)
    store.claim(other)
    events = []

    class Builder:
        def __del__(self):
            events.append(("before", store.claims(other)))
            store.release(other)
            events.append(("queued", store.claims(other)))

    selected = store.reserve(Builder())
    owner = layer_type("polygon", 3, 4, layout=SimpleNamespace(store=store))
    owner._lay_id = owner._ref_base_id = owner._edge_owner_id = selected
    del owner
    return events, _state(store, [other, selected])


def test_nested_release_drains_after_outer_claim():
    assert _nested(Layer, LayerStore) == _nested(_Layer, _Registry)


def _changed_slot(layer_type, store_type):
    store = store_type()
    other = store.reserve(None)
    store.claim(other)
    owner = layer_type("polygon", 3, 4, layout=SimpleNamespace(store=store))
    current = weakref.ref(owner)
    events = []

    class ReleaseNext:
        def __del__(self):
            receiver = current()
            if receiver is not None:
                events.append(receiver._ref_base_id)
                receiver._ref_base_id = None

    owner._lay_id = store.reserve(ReleaseNext())
    owner._ref_base_id = other
    del owner
    return events, _state(store, [other])


def test_finalizer_reads_each_slot_after_releasing_the_previous_one():
    assert _changed_slot(Layer, LayerStore) == _changed_slot(_Layer, _Registry)


def _clear_order(store_type):
    store = store_type()
    events = []
    issued = []

    class Retire:
        def __init__(self, tag):
            self.tag = tag

        def __del__(self):
            events.append((self.tag, len(store), store.id_of(3, 4, "polygon")))
            if self.tag == "first record":
                issued.append(register(None, False))
            elif self.tag == "second record" and issued:
                store.drop_generated(issued[0])
                events.append(("dropped", store.is_live(issued[0])))
            elif self.tag == "first builder":
                issued.append(store.reserve(None))

    def register(signal, original):
        return store.register(3, 4, "polygon", None, None, None, None, signal,
                              is_original=original)

    register(Retire("first record"), True)
    register(Retire("second record"), False)
    store.reserve(Retire("first builder"))
    store.reserve(Retire("second builder"))
    store.clear()
    return events, issued, _state(store, issued)


def test_clear_allows_record_and_builder_finalizers_to_change_the_registry():
    assert _clear_order(LayerStore) == _clear_order(_Registry)


def _cyclic_builder(store_type):
    store = store_type()

    class Builder:
        def __init__(self):
            self.registry = store

    builder = Builder()
    store.reserve(builder)
    return weakref.ref(builder)


def test_unreachable_store_releases_its_cyclic_builder():
    expected = _cyclic_builder(_Registry)
    got = _cyclic_builder(LayerStore)
    gc.collect()
    assert expected() is None
    assert got() is expected()


def _registered_rows(layer_type, store_type, width):
    store = store_type()
    owner = layer_type("polygon", 3, 4)
    high = 2**31 - 1
    low = -(2**31)
    vertices = [(high - 9, low), (high, low), (high, low + 9), (high - 9, low + 9)]
    inner = [(high - 7, low + 2), (high - 5, low + 4), (high - 3, low + 2)]
    keyhole = vertices + vertices[:1] + inner + inner[:1]
    rings = vertices + keyhole + vertices
    owner._x, owner._y = (np.asarray(stream, dtype=width) for stream in zip(*rings))
    owner._sizes = np.array([4, 9, 4], dtype=np.uint32)
    owner._offsets = np.array([0, 4, 13, 17], dtype=np.int64)
    lay_id = owner._register(store, is_original=False)
    record = store.base(lay_id)
    arrays = [np.asarray(getattr(record, name)) for name in ("x", "y", "sizes", "offsets")]
    return [(a.dtype, a.tolist()) for a in arrays], _state(store, [lay_id])


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_register_forwards_dynamic_width_columns(width):
    assert _registered_rows(Layer, LayerStore, width) == _registered_rows(_Layer, _Registry, width)


def test_text_record_keeps_unmaterialized_labels_across_reread(tmp_path):
    names = ["pin", "pin", "bus"]
    geometry = b"".join(gds.text(3, 4, i, 2, name) for i, name in enumerate(names))
    path = tmp_path / "labels.gds"
    path.write_bytes(gds.library(gds.structure("TOP", geometry)))
    layout = Layout(str(path))
    read = layout.read_labels(3, 4)
    store = layout.core.store
    old_id = read.lay_id
    held = store.base(old_id)
    assert read.texts("pin").size == names.count("pin")
    assert layout.core._forget(3, 4, "text")
    assert not store.is_live(old_id)
    fresh = layout.read_labels(3, 4)
    assert fresh.lay_id != old_id
    # Materialize the old record only after a new table occupies the slot.
    assert held.text_array.text == names
    live = fresh.text_array.text
    live[0] = "bus"
    assert fresh.texts("pin").size == live.count("pin")
    assert held.text_array.text == names
