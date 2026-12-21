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
"""Sparse exports, net joins, geometry and stable row selection on the CPU."""

from itertools import chain

import numpy as np
import pytest

from davinci import _kernel as core
from davinci.settings import settings
from test_py2cpp_full_cy50 import array_equal, refusal

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def roots(n, groups):
    labels = np.arange(n, dtype=np.int64)
    for group in groups:
        ids = np.asarray(group, np.int64)
        if len(ids):
            joined = np.isin(labels, labels[ids])
            labels[joined] = labels[joined].min()
    return labels


@pytest.mark.parametrize("n", [0, 1, 6])
def test_sparse_formats_and_comparison(n):
    r = np.array([0, 0, 4, 0, 4, 4], dtype=">i4")[:n]
    c = np.array([0, 1, 1, 0, 3, 1], dtype=np.uint8)[:n]
    graph = core.PortP5CellGraph(r, c, n)
    other = core.PortP5CellGraph(c, r, n)
    dense = np.zeros((n, n), np.int64)
    np.add.at(dense, (r, c), 1)
    rows, cols = dense.nonzero()
    array_equal(graph.indices, cols.astype(np.int64))
    array_equal(graph.data, dense[rows, cols])
    array_equal(graph.toarray(), dense)
    array_equal((graph != other).toarray(), (dense != dense.T).astype(np.int64))
    coo = graph.tocoo()
    assert graph.tocsr() is graph and coo.nnz == len(rows) and coo.shape == dense.shape
    array_equal(coo.row, rows.astype(np.int64))
    array_equal(coo.col, cols.astype(np.int64))
    if n:
        coo.data[0] += 7
        assert graph.toarray()[rows[0], cols[0]] == dense[rows[0], cols[0]] + 7
        graph.__init__([], [], 0)
        assert coo.data[0] == dense[rows[0], cols[0]] + 7
    refusal(ValueError, "CSR: shapes differ", graph.__ne__, core.PortP5CellGraph([], [], n + 1))


@pytest.mark.parametrize("groups,n", [([], 0), ([[[], [0]]], 1), ([[[5, 3], [], [2, 3]], [[4, 5]]], 7)])
def test_join_forms_and_mutable_declarations(groups, n):
    flat = [list(chain.from_iterable(group)) for group in groups]
    expected = roots(n, flat)
    array_equal(core.port_p5_net_remap(n, flat, threads=1), expected)
    array_equal(core.port_p5_join_columns(n, groups, threads=1, _retain=True).export(), expected)
    buffer = np.array([0, 1], dtype=np.int32)

    def declarations():
        yield [buffer]
        buffer[:] = [2, 3]
        yield [buffer]

    array_equal(core.port_p5_join_columns(4, declarations(), 1), roots(4, [[0, 1], [2, 3]]))


@pytest.mark.parametrize("n", [0, 1, 4])
def test_selection_and_box_order(n):
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    x = np.array([hi, lo, hi, lo], np.int32)[:n]
    frame = np.array([0, 1, 0, 1], ">i2")[:n]
    ids = np.array([n-1, 0, 0], np.uint32) if n else np.empty(0, np.uint32)
    array_equal(core.port_p5_gather(x, ids), x[ids].astype(np.int64))
    array_equal(core.port_p5_nonzero(frame), np.flatnonzero(frame).astype(np.int64))
    expected = sorted(range(n), key=lambda i: (frame[i], x[i], x[i]))
    array_equal(core.port_p5_ring_order(x, x, np.ones(n, bool), frame), np.array(expected, np.int64))


def rectangles(boxes, dtype=np.int32):
    x = [coord for a, b, c, d in boxes for coord in (a, a, c, c)]
    y = [coord for a, b, c, d in boxes for coord in (b, d, d, b)]
    return np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype), np.full(len(boxes), 4, dtype=np.int64)


def measured(boxes):
    occupied = {(x, y) for a, b, c, d in boxes for x in range(a, c) for y in range(b, d)}
    boundary = sum((x + dx, y + dy) not in occupied for x, y in occupied
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    return len(occupied), boundary


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("mask", [None, [False, True, True]])
def test_geometry_with_hole_and_empty_net(own, mask):
    boxes = [(0, 0, 6, 1), (0, 5, 6, 6), (0, 1, 1, 5), (5, 1, 6, 5), (0, 0, 2, 3)]
    nets = np.array([0, 0, 0, 0, 2], np.int16)
    rings, labels, area, boundary = core.port_p5_net_geometry(*rectangles(boxes), nets, 3, threads=1, own=own, wanted=mask)
    expected = [measured([b for b, k in zip(boxes, nets) if k == i and (mask is None or mask[k])]) for i in range(3)]
    array_equal(area, np.array(expected, np.int64)[:, 0])
    array_equal(boundary, np.array(expected, np.int64)[:, 1])
    array_equal(labels, np.flatnonzero(area).astype(np.int64))
    x, y, sizes = rings
    assert x.dtype == y.dtype == sizes.dtype == np.int64
    pos = 0
    for net, size in zip(labels, sizes):
        xx, yy = x[pos:pos+size], y[pos:pos+size]
        assert abs(xx @ np.roll(yy, -1) - yy @ np.roll(xx, -1)) == 2 * area[net]
        pos += size
    assert len(x) == len(y) == pos


def test_ordered_errors():
    refusal(ValueError, "nets: the wanted mask needs one flag a net", core.port_p5_net_geometry,
            [], [1], [], [], 2, wanted=[1])
    refusal(ValueError, "nets: negative count", core.port_p5_join_columns, -1, [[[99]]], 1)
    refusal(TypeError, "ring stream: graph column must hold integers, not float64",
            core.port_p5_net_remap, -1, [[9], [2.0]], 1)
    refusal(ValueError, "gather: index out of range", core.port_p5_gather, [0], [-1])
    refusal(ValueError, "rings: column sizes differ", core.port_p5_ring_order, [], [1], [5], [])
