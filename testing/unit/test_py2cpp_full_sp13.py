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
"""Default netters, extraction invalidation and property checks on the CPU route."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

import _cmdnets as cn
import davinci
from davinci import checks
from davinci.connectivity import Connectivity, default_for

pytestmark = pytest.mark.host
NO_DEFAULT = ("nets: no connectivity exists for this layout -- create one with layout.connectivity(), "
              "declare its connect(a, b) pairs, then call nets on a layer that took part")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(davinci.settings, "device", "cpu")


def _error(call):
    try:
        call()
    except Exception as err:
        return type(err), str(err)
    return None


def _lookup(registry, layout):
    value = registry.get(id(layout.core))
    if value is None:
        raise RuntimeError(NO_DEFAULT)
    return value


def _require(where, props, me, other):
    bare = me if me.net_ids is None else other
    if bare is not None and bare.net_ids is None:
        raise TypeError(f"{where}: {props!r} needs net-carrying receivers, and "
                        f"layer {bare.layer}/{bare.datatype} carries no net "
                        "column -- take it from connectivity.nets(layer); a "
                        "boolean or a sizing drops the column, as the reference "
                        "erases properties there")


class _Declarations:
    """Registration and invalidation in declaration order, with known fixture net counts."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.layers, self.pairs, self.extracted = [], set(), None

    def register(self, layer):
        if not isinstance(layer, davinci.Layer):
            raise TypeError("connect takes polygon or text layers")
        for i, held in enumerate(self.layers):
            if held is layer:
                return i
        self.layers.append(layer)
        return len(self.layers) - 1

    def connect(self, a, b):
        left, right = self.register(a), self.register(b)
        self.pairs.add(tuple(sorted((left, right))))
        self.extracted = None

    def representation(self):
        state = "not extracted" if self.extracted is None else f"{self.extracted} nets"
        return f"<davinci.Connectivity layers={len(self.layers)} pairs={len(self.pairs)} {state}>"


def test_declarations_invalidation_and_rejected_second_argument(tmp_path):
    layout = cn.opened(str(tmp_path))
    a, _, single = cn.layers(layout)
    model, netter = _Declarations(), layout.connectivity()
    for first, second in [(single, single), (a, None), (None, a), (a, single), (single, a)]:
        assert _error(lambda: netter.connect(first, second)) == _error(lambda: model.connect(first, second))
        assert repr(netter) == model.representation()
        if first is single and second is single:
            netter.extract()
            model.extracted = 1
            assert repr(netter) == model.representation()
    model.clear()
    netter.clear_connections()
    assert repr(netter) == model.representation()


def test_default_identity_and_collection(tmp_path):
    roots = [tmp_path / sub for sub in ("a", "b")]
    for root in roots:
        root.mkdir()
    layouts = [cn.opened(str(root)) for root in roots]
    registry = weakref.WeakValueDictionary()
    saved = []
    for layout in layouts:
        assert _error(lambda: default_for(layout)) == _error(lambda: _lookup(registry, layout))
        old = layout.connectivity()
        registry[id(layout.core)] = old
        saved.append(old)
        assert default_for(layout.core) is _lookup(registry, layout)
    a, b = [cn.layers(layout)[0] for layout in layouts]
    assert (a.layer, a.datatype) == (b.layer, b.datatype)
    saved[0].connect(a, a)
    saved[1].connect(b, b)
    latest = Connectivity(layouts[0])
    registry[id(layouts[0].core)] = latest
    assert default_for(layouts[0]) is _lookup(registry, layouts[0])
    assert default_for(layouts[1]) is saved[1]
    ref = weakref.ref(latest)
    del latest
    gc.collect()
    assert ref() is None
    assert _error(a.nets) == _error(lambda: _lookup(registry, layouts[0])) == (RuntimeError, NO_DEFAULT)
    assert a.nets(saved[0]).size == b.nets().size


def test_net_presence_and_first_refusal(tmp_path):
    layout = cn.opened(str(tmp_path))
    a, b, _ = cn.layers(layout)
    c = layout.connectivity()
    c.connect(a, b)
    c.connect(b, a)
    net = c.nets(a)
    props = davinci.props_eq
    for first, second in [(a, b), (net, b), (a, net), (net, None), (net.merged(), None),
                          (net.select(np.array([], np.int64)), None)]:
        want = _error(lambda: _require("space", props, first, second))
        assert _error(lambda: checks._require_nets("space", props, first, second)) == want
        if second is None:
            assert _error(lambda: first.space(0.3, prop_constraint=props)) == want
    assert _error(lambda: a.separation(b, 0.3, prop_constraint=props)) == _error(
        lambda: _require("separation", props, a, b))
    c.clear_connections()
    assert _error(lambda: c.nets(a)) == (ValueError, "nets: this layer was not used in a "
                                         "connect statement of this connectivity")
    assert net.net_ids is not None


def test_default_read_during_retirement(tmp_path):
    layout = cn.opened(str(tmp_path))
    old = layout.connectivity()
    ready = Event()
    retired = Event()

    def read():
        assert default_for(layout) is old
        ready.set()
        retired.wait()
        return _error(lambda: default_for(layout))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(read)
        assert ready.wait(10)
        latest = Connectivity(layout)
        del latest
        retired.set()
        assert future.result(timeout=10) == (RuntimeError, NO_DEFAULT)


def test_extraction_read_concurrent_with_clear(tmp_path):
    layout = cn.opened(str(tmp_path))
    single = cn.layers(layout)[2]
    netter = layout.connectivity()
    gate = Barrier(2)

    def read():
        gate.wait(timeout=10)
        try:
            ids = netter.nets(single).net_ids
        except ValueError as exc:
            return str(exc)
        return tuple(ids.tolist())

    missing = "nets: this layer was not used in a connect statement of this connectivity"
    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(16):
            netter.connect(single, single)
            future = pool.submit(read)
            gate.wait(timeout=10)
            netter.clear_connections()
            assert future.result(timeout=10) in ((0,), missing)


def test_public_presence_descriptor_and_forgotten_receiver(tmp_path):
    from davinci import _kernel

    layout = cn.opened(str(tmp_path))
    layer = cn.layers(layout)[0]
    ref = layer.select(np.array([0]))
    ref.forget()
    assert _error(lambda: _kernel._connectivity_has_nets(ref, public=True)) == _error(lambda: ref.net_ids)
    bad = object()
    assert _error(lambda: _kernel._connectivity_has_nets(bad, public=True)) == _error(lambda: bad.net_ids)
