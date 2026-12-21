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
"""Registration order, default netters, global declarations and invalidation on CPU."""

import gc
import weakref

import numpy as np
import pytest

import _cmdnets as cn
import davinci
from davinci.connectivity import Connectivity, default_for

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(davinci.settings, "device", "cpu")


def _exception(call):
    try:
        call()
    except Exception as exc:
        return type(exc), str(exc)
    return None


class Declarations:
    def __init__(self):
        self.layers, self.hard, self.soft, self.names = [], set(), set(), {}

    def register(self, layer, where):
        if not isinstance(layer, davinci.Layer) or layer.lay_type.removesuffix("_ref") != "polygon":
            raise TypeError(f"{where} takes polygon or text layers")
        if all(held is not layer for held in self.layers):
            self.layers.append(layer)
        return next(i for i, held in enumerate(self.layers) if layer is held)

    def declare(self, where, first, second):
        if where == "connect_global":
            if not isinstance(second, str) or not second:
                raise TypeError(f"{where} needs a non-empty net name, got {second!r}")
            k = self.register(first, where)
            self.hard.add((k, k))
            self.names.setdefault(second, set()).add(k)
        else:
            a, b = self.register(first, where), self.register(second, where)
            self.hard.add(tuple(sorted((a, b))))
            if where == "soft_connect":
                self.soft.add((a, b))


def test_declarations_and_first_error(tmp_path):
    layout = cn.opened(str(tmp_path))
    a, b, v = cn.layers(layout)
    netter, ref = layout.connectivity(), Declarations()
    cases = [("connect", None, 3), ("connect", b, None), ("connect", b, v),
             ("soft_connect", v, b), ("soft_connect", b, v), ("soft_connect", b, a),
             ("connect", b, v), ("connect_global", None, ""), ("connect_global", None, "ok"),
             ("connect_global", a, "bus"), ("connect_global", a, "bus"), ("connect_global", v, "bus")]
    for method, first, second in cases:
        expected = _exception(lambda: ref.declare(method, first, second))
        assert _exception(lambda: getattr(netter, method)(first, second)) == expected
        assert all(x is y for x, y in zip(ref.layers, netter._layers, strict=True))
        assert netter._pairs == ref.hard and netter._soft_pairs == ref.soft
        assert {name: set(group) for name, group in netter._globals.items()} == ref.names
    assert _exception(lambda: netter.nets(a.select([0]))) == (
        ValueError, "nets: this layer was not used in a connect statement of this connectivity")


def test_default_lifetime_and_empty_receiver(tmp_path):
    roots = [tmp_path / key for key in ("first", "second")]
    for root in roots:
        root.mkdir()
    layouts = [cn.opened(str(root)) for root in roots]
    by_core = weakref.WeakValueDictionary()
    current = [layout.connectivity() for layout in layouts]
    for layout, netter in zip(layouts, current):
        by_core[id(layout.core)] = netter
        for interface in (layout, layout.core):
            assert default_for(interface) is by_core[id(layout.core)]
        netter.extract()
        assert netter._n_nets == len(netter._labels) == 0
    # The layout method holds its own result strongly. A separately created
    # netter replaces the weak default for that core without becoming its owner.
    latest = Connectivity(layouts[0])
    by_core[id(layouts[0].core)] = latest
    assert default_for(layouts[0]) is by_core[id(layouts[0].core)]
    del latest
    gc.collect()
    assert id(layouts[0].core) not in by_core
    assert _exception(lambda: default_for(layouts[0])) == (
        RuntimeError, "nets: no connectivity exists for this layout -- create one with layout.connectivity(), "
        "declare its connect(a, b) pairs, then call nets on a layer that took part")


def test_rejected_second_operand_preserves_previous_extraction(tmp_path):
    layout = cn.opened(str(tmp_path))
    a, b, single = cn.layers(layout)
    netter = layout.connectivity()
    netter.connect(single, single)
    answer = netter.nets(single)
    ids = np.array([0], dtype=np.int64)
    token = netter._extraction
    assert _exception(lambda: netter.connect(b, None)) == (TypeError, "connect takes polygon or text layers")
    assert netter._extraction is token and netter._layers[1] is b
    netter.soft_connect(a, b)
    assert netter._labels is None and netter._extraction is not token
    np.testing.assert_array_equal(answer.net_ids, ids)
    netter.connect_global(a, "G")
    np.testing.assert_array_equal(netter.nets(a).net_ids, np.full(a.size, netter.nets(a).net_ids[0], np.int64))
