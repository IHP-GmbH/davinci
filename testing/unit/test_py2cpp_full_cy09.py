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
"""Subtree envelopes and ordered descent on integer placement tables."""

import numpy as np
import pytest

from davinci import _core, _kernel

pytestmark = pytest.mark.host


def boxes(rows, dtype):
    return [np.ascontiguousarray(col) for col in np.asarray(rows, dtype=dtype).reshape(-1, 4).T]


def ids(*values):
    return np.array(values, np.int64)


def hierarchy(dtype, edges=(), cells=1, depth=1):
    values = list(zip(*edges)) if edges else [()] * 6
    table = {k: np.array(v, dtype=dtype if k in ("dx", "dy") else np.int64)
             for k, v in zip(("parent", "child", "c", "dx", "dy", "plevel"), values)}
    return dict(table, n_cells=cells, depth=depth)


def turn(c, x, y):
    if c & 1:
        y = -y
    return ((x, y), (-y, x), (-x, -y), (y, -x))[c // 2]


def compose(outer, inner):
    a, x, y = outer
    b, u, v = inner
    u, v = turn(a, u, v)
    rotation = (a // 2 + (-1 if a & 1 else 1) * (b // 2)) % 4
    return 2 * rotation + ((a ^ b) & 1), x + u, y + v


def inverse(t):
    c, dx, dy = t
    ci = c if c & 1 else (-c) % 8
    return (ci, *turn(ci, -dx, -dy))


def placed(t, b):
    c, dx, dy = t
    corners = [turn(c, int(x), int(y)) for x in (b[0], b[2]) for y in (b[1], b[3])]
    xs, ys = zip(*corners)
    return (min(xs) + dx, min(ys) + dy, max(xs) + dx, max(ys) + dy)


def transform(h, edge):
    return tuple(int(h[k][edge]) for k in ("c", "dx", "dy"))


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def fold_reference(h, sets, dtype):
    limits = np.iinfo(dtype)
    result = []
    has = []
    for columns, cells in sets:
        gathered = [[] for _ in range(h["n_cells"])]
        for cell, b in zip(cells, zip(*columns)):
            gathered[cell].append(b)
        for lv in reversed(range(h["depth"])):
            for e in np.flatnonzero(h["plevel"] == lv):
                gathered[h["parent"][e]].extend(placed(transform(h, e), b) for b in gathered[h["child"][e]])
        for cell in gathered:
            has.append(bool(cell))
            if cell:
                x, y, u, v = zip(*cell)
                result.append((min(x), min(y), max(u), max(v)))
            else:
                result.append((limits.max, limits.max, limits.min, limits.min))
    return boxes(result, dtype), np.array(has, dtype=bool)


def descent_reference(h, rb, rc, selected, reach, qb, qc, skip):
    frontier = [(i, c, (0, 0, 0), b, s) for i, (c, b, s) in enumerate(zip(qc, zip(*qb), skip))]
    hits = []
    for _ in range(h["depth"]):
        following = []
        for q, cell, t, b, omit in frontier:
            for i, (c, row) in enumerate(zip(rc, zip(*rb))):
                if c == cell and overlaps(b, row):
                    hits.append((q, i, *t))
            for e, extent in zip(selected, zip(*reach)):
                if h["parent"][e] == cell and e != omit and overlaps(b, extent):
                    child = transform(h, e)
                    following.append((q, h["child"][e], compose(t, child), placed(inverse(child), b), -1))
        frontier = following
    return tuple(np.array(col, np.int64 if k < 3 else rb[0].dtype)
                 for k, col in enumerate(zip(*hits) if hits else [()] * 5))


def match(cols, expected):
    assert len(cols) == len(expected)
    for actual, wanted in zip(cols, expected):
        assert actual.dtype == wanted.dtype
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("edges,cells,depth", [([], 0, 0), ([], 1, 1),
                         ([(0, 1, 3, 8, -1, 0), (0, 1, 0, 21, 13, 0),
                           (1, 2, 6, 4, 1, 1), (0, 1, 3, 8, -1, 0)], 4, 3)])
def test_fold_and_descend(dtype, edges, cells, depth):
    h = hierarchy(dtype, edges, cells, depth)
    r = [(0, 0, 8, 7)] * (cells > 0) + [(0, 0, 8, 7), (-1, 1, 9, 9)] * bool(edges)
    rc = ids(*([0] * (cells > 0) + [2, 2] * bool(edges)))
    rb = boxes(r, dtype)
    lim = np.iinfo(np.int32)
    b = boxes([(lim.min, 1, lim.max, 2)] * bool(cells), dtype)
    bc = ids(*([0] * bool(cells)))
    got, has = _core.lift_fold(h, rb, rc, b, bc)
    expected, present = fold_reference(h, [(rb, rc), (b, bc)], dtype)
    match(got + [has], expected + [present])
    selected = ids(*reversed(range(len(edges))))
    extent = boxes([(-100, -100, 100, 100)] * len(edges), dtype)
    q = boxes(([(-30, -30, 50, 50), (8, 0, 9, 2)] if edges else [(0, 0, 8, 7)]) if cells else [], dtype)
    qc = np.zeros(len(q[0]), np.int64)
    skip = ids(-1, 0) if edges else ids(*([-1] * bool(cells)))
    args = (h, rb, rc, selected, extent, q, qc, skip)
    match(_core.lift_descend(*args), descent_reference(*args))


def test_handle_and_temporary_buffer_lifetimes():
    class TemporarySides:
        def __getitem__(self, i):
            return np.full(1, (10, 20, 30, 40)[i], np.int32)

    h = hierarchy(np.int32)
    rc = _kernel.facade_column(ids(0), "int64", _native=True)
    b = TemporarySides()
    got, has = _core.lift_fold(h, b, rc, b, rc)
    match(got + [has], [np.full(2, v, np.int32) for v in (10, 20, 30, 40)] + [np.ones(2, bool)])


def test_admission_order():
    h = hierarchy(np.int32)
    b = boxes([], np.int32)
    h["parent"] = np.array([], dtype=np.int32)
    with pytest.raises(ValueError) as got:
        _core.lift_fold(h, b, object(), b, object())
    assert str(got.value) == "Buffer dtype mismatch, expected 'const int64_t' but got 'int'"
    del h["parent"]
    with pytest.raises(KeyError) as got:
        _core.lift_descend(h, b, object(), ids(), b, b, ids(), ids())
    assert str(got.value) == "'parent'"
    with pytest.raises(ValueError) as got:
        _core.lift_fold({"n_cells": -1}, b, object(), b, object())
    assert str(got.value) == "negative dimensions are not allowed"


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_fold_wraps_at_the_run_width(dtype):
    lo, hi = int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)
    h = hierarchy(dtype, [(0, 1, 0, 10, 0, 0)], 2, 2)
    b = boxes([(hi - 2, 0, hi, 2)], dtype)
    sides, has = _core.lift_fold(h, b, ids(1), boxes([], dtype), ids())
    expected = boxes([(lo + 7, 0, lo + 9, 2), (hi - 2, 0, hi, 2)] + [(hi, hi, lo, lo)] * 2, dtype)
    match(sides + [has], expected + [np.array([1, 1, 0, 0], bool)])


def test_mixed_width_is_checked_before_later_box_fields():
    h = hierarchy(np.int32)
    bad = boxes([], np.int32)
    bad[1] = np.array([], np.float64)
    bad[2] = object()
    for call in (lambda: _core.lift_fold(h, bad, ids(), bad, ids()),
                 lambda: _core.lift_descend(h, bad, ids(), ids(), bad, bad, ids(), ids())):
        with pytest.raises(ValueError) as got:
            call()
        assert str(got.value) == "Buffer dtype mismatch, expected 'const int32_t' but got 'double'"
