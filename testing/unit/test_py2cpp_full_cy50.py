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
"""Exact antenna arithmetic, incremental labels and sparse graph admission."""

from fractions import Fraction

import numpy as np
import pytest

from davinci import _kernel as core
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def array_equal(actual, expected):
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def refusal(kind, message, call, *args, **kwargs):
    with pytest.raises(kind) as caught:
        call(*args, **kwargs)
    assert type(caught.value) is kind
    assert str(caught.value) == message


def verdict(ratio, gate, metal, diodes, dbu):
    def effective(operand, i):
        a, p, af, pf = operand
        return ((int(a[i]) * af if abs(af) > Fraction(1, 10**6) else 0)
                + (int(p[i]) * pf * dbu if abs(pf) > Fraction(1, 10**6) else 0))

    flags = []
    for i in range(len(gate[0])):
        bare = any(abs(f) < Fraction(1, 10**10) and a[i] > 0 for a, f in diodes)
        limit = ratio + sum(Fraction(int(a[i]), dbu**2) * f for a, f in diodes if abs(f) >= Fraction(1, 10**10))
        g = effective(gate, i)
        flags.append(not bare and g > 1 and effective(metal, i) > g * limit)
    return np.array(flags, bool)


def antenna_values(ratio, gate, metal, diodes, dbu, selected):
    ids = np.arange(len(gate[0])) if selected is None else np.array(selected, np.int64)
    unit = 1.0 / dbu
    present = np.ones(len(ids), bool)
    sides, values = [], {}
    for name, (a, p, af, pf) in zip(("gate", "metal"), (gate, metal)):
        area, length = np.asarray(a)[ids] * unit * unit, np.asarray(p)[ids] * unit
        eff = np.zeros(len(ids))
        if abs(af) > Fraction(1, 10**6):
            eff += area * float(af)
        if abs(pf) > Fraction(1, 10**6):
            eff += length * float(pf)
        sides.append(eff)
        if abs(af - 1) <= Fraction(1, 10**10) and abs(pf) <= Fraction(1, 10**10):
            values["a" + name] = eff
        else:
            for prefix, raw, factor in (("a", area, af), ("p", length, pf)):
                if abs(factor) > Fraction(1, 10**10):
                    values[prefix + name] = raw
                    values[prefix + name + "_factor"] = np.full(len(ids), float(factor))
            values["a" + name + "_eff"] = eff
    g, m = sides
    values = {"ratio": np.divide(m, g, out=np.full(len(ids), np.nan), where=g > 0), **values}
    limit = np.full(len(ids), float(ratio))

    def spelled(numbers):
        return "(" + ",".join(format(float(v), ".12g") for v in numbers) + ")"

    if diodes:
        values["adiodes"] = np.array([spelled(float(a[i]) * unit * unit for a, _ in diodes) for i in ids], object)
        values["diode_factors"] = np.full(len(ids), spelled(f for _, f in diodes), object)
        for a, f in diodes:
            if abs(f) >= Fraction(1, 10**10):
                limit += (np.asarray(a)[ids] * unit * unit) * float(f)
    if ratio > Fraction(1, 10**10):
        values["max_ratio_eff"], values["max_ratio"] = limit, np.full(len(ids), float(ratio))
    return {k: (v, np.abs(limit / float(ratio) - 1) >= 1e-10 if k == "max_ratio_eff" else present)
            for k, v in values.items()}


@pytest.mark.parametrize("size,selected", [(0, None), (1, [0]), (4, []), (4, [3, 0, 3, 1])])
def test_antenna(size, selected):
    gate = (np.array([2, 0, 9, 2**31-1], ">i4")[:size], np.arange(size, dtype=np.int16), 1, 0)
    metal = (np.array([6, -2**31, 31, 2**34], np.int64)[:size], gate[1], Fraction(5, 3), Fraction(1, 4))
    diodes = [(np.array([0, 1, 0, 0], bool)[:size], 0), (np.arange(size, dtype=np.uint32), Fraction(2, 7))]
    args = (Fraction(5 * 10**70 + 1, 10**70), gate, metal, diodes, 3)
    array_equal(core.port_p5_antenna_verdict(*args, threads=1), verdict(*args))
    got = core.port_p5_antenna_values(*args, selected)
    expected = antenna_values(*args, selected)
    assert list(got) == list(expected)
    for name in got:
        assert got[name][0].flags.owndata
        for actual, want in zip(got[name], expected[name]):
            array_equal(actual, want)


def test_operand_snapshot_and_first_refusal():
    a = np.array([3], np.int32)

    class Mutate:
        def __array__(self, dtype=None, copy=None):
            a[0] = 99
            return np.array([0])

    got = core.port_p5_antenna_verdict(2, (a, Mutate(), 1, 0), ([7], [0], 1, 0), [], 1, 1, _retain=True)
    array_equal(got.export(), np.array([True]))
    operand = ([1], [1], 1, 0)
    refusal(ValueError, "ring stream: graph column must be 1-D, not 2-D", core.port_p5_antenna_values,
            2, operand, operand, [([[2]], None)], 0, [-1])
    refusal(ValueError, "antenna: totals column lengths differ", core.port_p5_antenna_values,
            2, operand, ([], [], 1, 0), [([], 1)], 1, [-1])
    refusal(ValueError, "antenna: invalid dbu or thread count", core.port_p5_antenna_verdict,
            2, operand, ([], [], 1, 0), [], 0)


def test_incremental_labels_and_new_layer_holes():
    # The first two old IDs join through the same subcomponent. A fresh
    # independent layer contributes one new group per row in stream order.
    old = np.array([1, 0, 2, 1], np.int32)
    remap = np.array([0, 0, 1], np.int64)
    counts = [2, 2]
    sub = [0, 0, 1, 0]
    got = core.port_p5_extend_components(old, [0, 2, 4], 3, sub, [0, 2], [0, 2], counts, 1)
    expected = np.concatenate([remap[old], [2, 0], [3, 4]])
    array_equal(got[0], expected)
    array_equal(got[1], remap)
    assert got[2] == len(set(expected))
    empty = core.port_p5_extend_components([], [0], 0, [], [], [], [], 1)
    assert empty[2] == 0 and all(col.shape == (0,) for col in empty[:2])
    refusal(ValueError, "graph: invalid CSR offsets", core.port_p5_extend_components, [], [2], 0, [], [0], [], [])


@pytest.mark.parametrize("nodes,row,col", [(0, [], []), (1, [0], [0]), (4, [2, 0, 2, 2], [1, 3, 1, 0])])
def test_sparse_graph_offsets(nodes, row, col):
    graph = core.PortP5CellGraph(np.asarray(row, np.int32), np.asarray(col, np.int16), nodes)
    counts = [len({c for r, c in zip(row, col) if r == i}) for i in range(nodes)]
    ptr = np.cumsum([0, *counts], dtype=np.int64)
    saved = graph.indptr
    graph.__init__([0], [0], 1)
    array_equal(saved, ptr)
    refusal(ValueError, "graph: negative count", graph.__init__, [1], [], -1)
    array_equal(graph.indptr, np.array([0, 1], np.int64))
