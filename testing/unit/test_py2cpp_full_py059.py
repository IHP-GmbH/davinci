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
"""Global and name joins, remap composition and the deep extraction against the preserved bodies."""
from types import SimpleNamespace

import klayout.db as kdb
import numpy as np
import pytest

import _cmdantenna as ca
import _cmdconn as cc
import davinci
from davinci import _kernel
from davinci._port_p5_cmds import column as _column, columns as _columns, host
from davinci.connectivity import Connectivity
from davinci.settings import settings

pytestmark = pytest.mark.host
FIXTURE = ca.load("antenna_hier")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


# The preserved bodies, as the reference oracle.
def ref_remap(self, remap):
    self._net_remap = _column(remap if self._net_remap is None else
                              _kernel.port_p5_gather(remap, host(self._net_remap)))
    self._labels = [_kernel.port_p5_gather(remap, host(lab)) for lab in self._labels]
    if self._copies is not None:
        self._copies["_native_remap"] = self._net_remap


def ref_join_globals(self):
    if not self._globals or not self._labels:
        return
    groups = [[host(self._labels[k]) for k in sorted(members)]
              for _name, members in sorted(self._globals.items())]
    self._native_remap(_kernel.port_p5_join_columns(self._n_nets, groups))


def ref_join_names(self):
    if not (self._implicit or self._explicit) or not self._texts:
        return
    columns = [(strings, host(self._labels[k])) for k, strings in sorted(self._texts.items())]
    self._native_remap(_kernel.port_p5_name_remap(
        self._n_nets, columns, self._implicit, self._explicit, str(getattr(self._layout, "top_cell", "") or "")))


def ref_extract_deep(self):
    pairs = _kernel._stack_declarations(self)
    got = self._deep_cpp(pairs)
    self._labels, self._n_nets, self._copies = got
    self._cpp = "deep"
    bounds, torn = self._copies["bounds"], self._copies["torn"]
    self._torn = _kernel.port_p5_torn_layers(torn, bounds, len(self._layers))
    self._flat = list(self._layers)
    self._deep = True
    self._net_frame = self._copies["net_frame"]
    self._join_globals()
    self._join_names()
    self._labels = _columns(self._labels)


class Stub:
    """A receiver with only the state the join bodies touch."""

    def __init__(self, labels, n_nets, globals_=None, texts=None, implicit=(), explicit=(), copies=None,
                 remap=None):
        self._labels, self._n_nets, self._globals = labels, n_nets, globals_ or {}
        self._texts, self._implicit, self._explicit = texts or {}, list(implicit), list(explicit)
        self._copies, self._net_remap, self._layout = copies, remap, SimpleNamespace(top_cell="TOP")
        self.remaps = []

    def _native_remap(self, remap):
        self.remaps.append(np.asarray(host(remap)).copy())
        ref_remap(self, remap)


def state(stub):
    return ([np.asarray(host(lab)).copy() for lab in stub._labels],
            None if stub._net_remap is None else np.asarray(host(stub._net_remap)).copy(),
            stub._copies and dict(stub._copies))


def assert_state(got, want):
    assert len(got[0]) == len(want[0])
    for a, b in zip(got[0], want[0], strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    if want[1] is None:
        assert got[1] is None
    else:
        assert got[1].dtype == want[1].dtype
        np.testing.assert_array_equal(got[1], want[1])
    assert (got[2] is None) == (want[2] is None)
    if want[2] is not None:
        assert got[2].keys() == want[2].keys()


def labels(*cols):
    return [np.asarray(c, dtype=np.int64) for c in cols]


GLOBALS = [
    ({}, labels([0, 1, 2], [3, 4])),
    ({"A": {0, 1}}, labels([0, 1, 2], [3, 4])),
    ({"A": {0}, "B": {1}}, labels([0, 1, 2], [3, 4])),
    ({"B": {1, 0}, "A": {0}}, labels([0, 1, 2], [3, 4])),
    ({"A": {0}}, []),
    ({"A": {0}}, labels([])),
    ({"A": {0, 1}, "B": {1}}, labels([0, 0, 0, 1], [], [1, 2])),
]


@pytest.mark.parametrize("globals_, cols", GLOBALS)
@pytest.mark.parametrize("prior", [None, [0, 0, 2, 2, 4]])
@pytest.mark.parametrize("copies", [None, {"comp": 1}])
def test_join_globals_matches_the_preserved_body(globals_, cols, prior, copies):
    def make():
        remap = None if prior is None else _column(np.asarray(prior, dtype=np.int64))
        return Stub([c.copy() for c in cols], 5, globals_, copies=None if copies is None else dict(copies),
                    remap=remap)
    got, want = make(), make()
    _kernel._connect_join_globals(got)
    ref_join_globals(want)
    assert_state(state(got), state(want))
    assert len(got.remaps) == len(want.remaps)
    for a, b in zip(got.remaps, want.remaps, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("prior", [None, [1, 1, 2, 3, 4], [4, 3, 2, 1, 0]])
@pytest.mark.parametrize("copies", [None, {}])
def test_remap_composes_like_the_preserved_body(prior, copies):
    remap = _kernel.port_p5_join_columns(5, [[np.array([0, 1], dtype=np.int64), np.array([2], dtype=np.int64)]])

    def make():
        return Stub(labels([0, 1, 2], [3, 4], []), 5, copies=None if copies is None else {},
                    remap=None if prior is None else _column(np.asarray(prior, dtype=np.int64)))
    got, want = make(), make()
    _kernel._connect_remap(got, remap)
    ref_remap(want, remap)
    assert_state(state(got), state(want))
    if copies is not None:
        assert got._copies["_native_remap"] is got._net_remap


def test_name_join_gates_skip_without_rules_or_texts():
    cases = (({}, [("*", "V*")], []), ({0: ["A", "B", "C"]}, [], []), ({}, [], []))
    for texts, implicit, explicit in cases:
        stub = Stub(labels([0, 1, 2]), 3, texts=texts, implicit=implicit, explicit=explicit)
        _kernel._connect_join_names(stub)
        assert stub.remaps == [] and stub._net_remap is None


def _flat_layout(tmp_path, name, labelled=True):
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    lay, txt = layout.layer(1, 0), layout.layer(5, 0)
    for x0, label in ((0, "VDD"), (50000, "VDD"), (90000, "CLK"), (130000, "VDDA")):
        top.shapes(lay).insert(kdb.Box(x0, 0, x0 + 1000, 1000))
        if labelled:
            top.shapes(txt).insert(kdb.Text(label, kdb.Trans(kdb.Vector(x0 + 500, 500))))
    top.shapes(layout.layer(2, 0)).insert(kdb.Box(140000, 0, 141000, 1000))
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    opened = davinci.Layout(path)
    return opened, opened.read_layer(1, 0), opened.read_layer(2, 0), opened.read_labels(5, 0)


def extracted(build):
    conn = build()
    conn.extract()
    return conn


def flat_state(conn):
    return (conn._n_nets, [np.asarray(host(lab)).copy() for lab in conn._labels],
            None if conn._net_remap is None else np.asarray(host(conn._net_remap)).copy(), conn._cpp)


def assert_same_flat(got, want):
    assert got[0] == want[0] and got[3] == want[3]
    assert len(got[1]) == len(want[1])
    for a, b in zip(got[1], want[1], strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert (got[2] is None) == (want[2] is None)
    if want[2] is not None:
        np.testing.assert_array_equal(got[2], want[2])


def reference_patched(monkeypatch):
    monkeypatch.setattr(Connectivity, "_native_remap", ref_remap)
    monkeypatch.setattr(Connectivity, "_join_globals", ref_join_globals)
    monkeypatch.setattr(Connectivity, "_join_names", ref_join_names)
    monkeypatch.setattr(Connectivity, "_extract_native_deep", ref_extract_deep)


DECLARATIONS = {
    "implicit": lambda c, m, v, t: c.connect_implicit("VDD*"),
    "implicit_cell": lambda c, m, v, t: c.connect_implicit("TOP", "V*"),
    "explicit": lambda c, m, v, t: c.connect_explicit(["VDD", "CLK"]),
    "both": lambda c, m, v, t: (c.connect_implicit("VDD"), c.connect_explicit(["CLK", "VDDA"])),
    "global": lambda c, m, v, t: c.connect_global(m, "BULK"),
    "global_and_name": lambda c, m, v, t: (c.connect_global(m, "BULK"), c.connect_global(v, "BULK"),
                                           c.connect_implicit("VDD")),
    "none": lambda c, m, v, t: None,
}


@pytest.mark.parametrize("which", sorted(DECLARATIONS))
def test_flat_extraction_equals_the_preserved_bodies(tmp_path, monkeypatch, which):
    def build():
        layout, metal, via, texts = _flat_layout(tmp_path, f"flat_{which}_{id(object())}")
        conn = layout.netter()
        conn.connect(metal, texts)
        conn.connect(metal, via)
        DECLARATIONS[which](conn, metal, via, texts)
        return conn
    got = flat_state(extracted(build))
    reference_patched(monkeypatch)
    want = flat_state(extracted(build))
    assert_same_flat(got, want)


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("py059" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["layout"] = layout
    return found


@pytest.fixture()
def cpp_deep():
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def deep_state(conn):
    copies = conn._copies
    return (conn._n_nets, [np.asarray(host(lab)).copy() for lab in conn._labels],
            None if conn._net_remap is None else np.asarray(host(conn._net_remap)).copy(),
            np.asarray(copies["comp"]).copy(), np.asarray(copies["torn"]).copy(),
            np.asarray(copies["bounds"]).copy(), list(copies["cbounds"]), conn._cpp, conn._deep,
            np.asarray(host(conn._net_frame)).copy(), "_native_remap" in copies)


def assert_same_deep(got, want):
    assert_same_flat(got[:3] + (got[7],), want[:3] + (want[7],))
    for a, b in zip(got[3:6], want[3:6], strict=True):
        np.testing.assert_array_equal(a, b)
    assert got[6] == want[6] and got[8] == want[8] and got[10] == want[10] and got[7] == "deep"
    assert got[9].dtype == want[9].dtype
    np.testing.assert_array_equal(got[9], want[9])


@pytest.mark.parametrize("globalled", [False, True])
def test_deep_extraction_equals_the_preserved_bodies(opened, cpp_deep, monkeypatch, globalled):
    def build():
        conn = opened["layout"].connectivity()
        for a, b in (("p", "g"), ("p", "c"), ("c", "m1"), ("d1", "c")):
            conn.connect(opened[a], opened[b])
        if globalled:
            conn.connect_global(opened["d1"], "SUB")
        return conn
    got = deep_state(extracted(build))
    reference_patched(monkeypatch)
    want = deep_state(extracted(build))
    assert_same_deep(got, want)
    assert (got[10]) == globalled
