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
"""A deep antenna's per-net totals: measured only as far as they are read.

Three savings of the deep net extraction (``Connectivity._native_totals``
over ``_port_p5_cmds.component_totals``, the extension's
``cppnets._carried_totals``), each pinned against the form that does the
full work:

- a perimeter is measured only where it is read -- an antenna operand
  with a zero perimeter factor, a diode, an ``evaluate_nets`` program
  whose source never names ``perimeter`` -- and the answers equal the
  ones of a run that measures every perimeter;
- a layer's totals are kept on the extraction, so ``antenna_check(gate,
  a)`` then ``antenna_check(gate, b)`` with no ``connect`` between merge
  the gate once;
- a program that does read ``perimeter(name)`` still gets it, and one
  that reads areas only never has a secondary's perimeter measured.
"""

import numpy as np
import pytest

import _cmdantenna as ca
import davinci
from davinci import _port_p5_cmds as P5
from davinci.cppnets import _carried_totals
from davinci.settings import settings

FIXTURE = ca.load("antenna_hier")


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The case in one container, its layers read once per module."""
    import _cmdconn as cc

    root = tmp_path_factory.mktemp("kepttot" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["layout"] = layout
    return found


@pytest.fixture()
def deep():
    """Every layer of this case deep (its ratio is 0.43)."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


@pytest.fixture()
def every_perimeter(monkeypatch):
    """Measure every perimeter whatever the caller asks (the old work)."""
    real = P5.component_totals

    def full(copies, k, n_comp, comp, perimeter=True):
        """The real totals, perimeter always measured."""
        del perimeter
        return real(copies, k, n_comp, comp, perimeter=True)

    def apply():
        """Switch the full form on."""
        monkeypatch.setattr(P5, "component_totals", full)
    return apply


def _connected(opened):
    """The deck's first stack (gate, field poly, contact, diode)."""
    conn = opened["layout"].connectivity()
    for a, b in (("p", "g"), ("g", "c"), ("p", "c"), ("d1", "c"),
                 ("c", "m1")):                         # loop-ok: args
        conn.connect(opened[a], opened[b])
    conn.extract()
    assert conn._deep                                  # noqa: SLF001
    return conn


def _answer(layer):
    """A layer's rows and properties, comparable as plain arrays."""
    x, y, sizes, _off = layer.row_vertices()
    out = {"x": np.asarray(x),
           "y": np.asarray(y),
           "sizes": np.asarray(sizes)}
    props = layer._props                               # noqa: SLF001
    if props is not None:
        for name in props.names():                     # loop-ok: columns
            out["p:" + name] = np.asarray(props.column(name))
    return out


def _same(mine, theirs):
    """Two answers equal column for column."""
    assert sorted(mine) == sorted(theirs)
    for name, column in theirs.items():               # loop-ok: columns
        np.testing.assert_array_equal(mine[name], column, err_msg=name)


def _checks(opened):
    """Ant.a / Ant.c-like checks plus the perimeter and diode forms."""
    conn = _connected(opened)
    g, p, c, m1, d1 = (opened[k] for k in ("g", "p", "c", "m1", "d1"))
    return [_answer(hit) for hit in (                 # loop-ok: specs
        conn.antenna_check(g, p, 0.5),
        conn.antenna_check(g, c, 0.05),
        conn.antenna_check(g, davinci.perimeter_only(m1, 0.5), 0.5),
        conn.antenna_check(davinci.area_and_perimeter(g, 0.25), m1, 0.5),
        conn.antenna_check(g, m1, 0.5, [d1, 2.0]))]


def test_antenna_answers_equal_with_every_perimeter(
        opened, deep, every_perimeter):
    """Skipping the unread perimeters changes no marker and no value."""
    lean = _checks(opened)
    every_perimeter()
    full = _checks(opened)
    for mine, theirs in zip(lean, full):               # loop-ok: specs
        _same(mine, theirs)
    assert any(a["sizes"].size for a in full)


def test_a_layers_totals_are_merged_once_per_extraction(
        opened, deep, monkeypatch):
    """Ant.a then Ant.c over one extraction merge the gate once; a new
    extraction measures afresh."""
    asked = []
    real = P5.component_totals

    def counted(copies, k, n_comp, comp, perimeter=True):
        """The real totals, recorded per layer."""
        asked.append((k, perimeter))
        return real(copies, k, n_comp, comp, perimeter=perimeter)

    monkeypatch.setattr(P5, "component_totals", counted)
    conn = _connected(opened)
    g, p, c = opened["g"], opened["p"], opened["c"]
    gk = conn._index_of(g, "test")                     # noqa: SLF001
    conn.antenna_check(g, p, 0.5)
    conn.extract()
    conn.antenna_check(g, c, 0.05)
    assert [a for a in asked if a[0] == gk] == [(gk, False)]
    # a perimeter asked later is measured then, once
    conn.antenna_check(davinci.area_and_perimeter(g, 0.25), c, 0.05)
    conn.antenna_check(davinci.area_and_perimeter(g, 0.25), p, 0.05)
    assert [a for a in asked if a[0] == gk] == [(gk, False), (gk, True)]
    conn.connect(opened["p"], opened["m1"])
    conn.extract()
    # an extension of the stack (the C++ route) carries the gate's totals
    # into its nets; a fresh extraction measures them again
    carried = gk in conn._copies.get("kept_totals", {})  # noqa: SLF001
    conn.antenna_check(g, c, 0.05)
    if carried:
        assert len([a for a in asked if a[0] == gk]) == 2
    else:
        assert [a for a in asked if a[0] == gk][-1] == (gk, False)
        assert len([a for a in asked if a[0] == gk]) == 3


def test_carried_totals_drop_the_layers_not_carried():
    """Only the carried layers reach the new nets; the earlier dict empties."""
    kept = {0: (np.array([1, 2, 3], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64), True),
            1: (np.array([7, 8, 9], dtype=np.int64), None, False)}
    rename = np.array([0, 1, 0], dtype=np.int64)
    out = _carried_totals(kept, rename, 2, {1})
    assert kept == {}
    assert list(out) == [1]
    assert np.asarray(out[1][0]).tolist() == [16, 8] and out[1][1] is None
    both = _carried_totals(
        {0: (np.array([1, 2, 3], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64), True)},
        rename, 2, {0})
    assert np.asarray(both[0][0]).tolist() == [4, 2] and np.asarray(both[0][1]).tolist() == [10, 5]


def test_host_carried_totals_keep_a_none_perimeter_none():
    """A host entry measured without its perimeter carries None, not a column of zeros."""
    kept = {4: (np.array([1, 2, 3], dtype=np.int64), None, False),
            5: (np.array([1, 1, 1], dtype=np.int64), np.array([2, 2, 2], dtype=np.int64), True)}
    out = _carried_totals(kept, np.array([1, 0, 1], dtype=np.int64), 2, {4, 5})
    assert kept == {}
    assert np.asarray(out[4][0]).tolist() == [2, 4] and out[4][1] is None and out[4][2] is False
    assert np.asarray(out[5][0]).tolist() == [1, 2] and np.asarray(out[5][1]).tolist() == [2, 4]


def _evaluated(opened, program):
    """One evaluate_nets over the first stack, its columns."""
    conn = _connected(opened)
    got = conn.evaluate_nets(primary_layer=opened["g"],
                             secondary_layers={"s": opened["m1"]},
                             expression=program)
    return _answer(got)


@pytest.mark.parametrize("program", [
    "put('r', area(s) / area)",
    "put('pm', perimeter(s)); put('pg', perimeter); put('a', area(s))",
])
def test_evaluate_nets_answers_equal_with_every_perimeter(
        opened, deep, every_perimeter, program):
    """An area-only program and a perimeter-reading one answer what the
    always-measure form answers."""
    lean = _evaluated(opened, program)
    every_perimeter()
    _same(lean, _evaluated(opened, program))


def test_a_perimeter_program_gets_a_measured_perimeter(opened, deep):
    """``perimeter(s)`` reads a real, non-zero perimeter on the deep route."""
    got = _evaluated(opened, "put('pm', perimeter(s))")
    assert (got["p:pm"] > 0).any()


def test_an_area_program_never_measures_a_secondary_perimeter(
        opened, deep, monkeypatch):
    """The secondary's perimeter is deferred: an area-only program asks
    the metal's totals without it, a perimeter program with it."""
    asked = []
    real = P5.component_totals

    def counted(copies, k, n_comp, comp, perimeter=True):
        """The real totals, recorded per layer."""
        asked.append((k, perimeter))
        return real(copies, k, n_comp, comp, perimeter=perimeter)

    monkeypatch.setattr(P5, "component_totals", counted)
    conn = _connected(opened)
    mk = conn._index_of(opened["m1"], "t")             # noqa: SLF001
    conn.evaluate_nets(primary_layer=opened["g"],
                       secondary_layers={"s": opened["m1"]},
                       expression="put('r', area(s) / area)")
    assert [a for a in asked if a[0] == mk] == [(mk, False)]
    conn.evaluate_nets(primary_layer=opened["g"],
                       secondary_layers={"s": opened["m1"]},
                       expression="put('p', perimeter(s))")
    assert (mk, True) in asked


def test_net_totals_without_perimeter_keeps_the_area():
    """The net totals without perimeter: the same areas, zero perimeters (the native
    measure, ``_kernel.port_p5_net_geometry`` on host columns)."""
    from davinci import _kernel

    x = np.array([0, 10, 10, 0, 20, 23, 21], dtype=np.int32)
    y = np.array([0, 0, 10, 10, 0, 0, 7], dtype=np.int32)
    sizes = np.array([4, 3], dtype=np.int64)
    net = np.array([1, 0], dtype=np.int64)
    full = _kernel.port_p5_net_geometry(x, y, sizes, net, 3, True, geometry=False)[2:]
    lean = _kernel.port_p5_net_geometry(x, y, sizes, net, 3, False, geometry=False)[2:]
    assert np.asarray(full[0]).tolist() == np.asarray(lean[0]).tolist()
    assert int(np.asarray(full[1]).sum()) > 0
    assert int(np.abs(np.asarray(lean[1])).sum()) == 0
