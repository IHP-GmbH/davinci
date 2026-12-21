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
"""Selection, provenance, grid area and ring labels of a CPU region."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy19 import KEY, refused, same
from _deliberate import set_header


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def box(x, y, u, v):
    return [(x, y), (x, v), (u, v), (u, y)]


def columns(rings, dtype=np.int32):
    points = np.array([p for ring in rings for p in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.array(list(map(len, rings)), dtype=np.uint32)


def merged(rings, dtype=np.int32):
    return kernel.Region.from_merged_rings(KEY, *columns(rings, dtype))


def bounds(ring):
    xs, ys = zip(*ring)
    return min(xs), min(ys), max(xs), max(ys)


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def _grid(hulls, holes, origin, count, size, step):
    out = np.empty(count, np.int64)
    for i, j in np.ndindex(*count):
        x = origin[0] + i * step[0]
        y = origin[1] + j * step[1]
        area = (x, y, x + size[0], y + size[1])
        out[i, j] = 2 * (sum(overlap(area, bounds(h)) for h in hulls)
                         - sum(overlap(area, bounds(h)) for h in holes))
    return out


@pytest.mark.parametrize("offset", [0, -(2**31), 2**31 - 37, 2**34])
def test_area_grid_and_cached_counts(offset):
    outer, extra = box(offset, -3, offset + 14, 12), box(offset + 22, 1, offset + 36, 9)
    void = box(offset + 4, 0, offset + 8, 5)[::-1]
    hulls, holes = [outer, extra], [void]
    rings = [outer, void, extra]
    region = merged(rings, np.int64)
    span = kernel.Region.from_spans(KEY, *columns(rings, np.int64), clockwise=True)
    assert span.build_counts() == (len(hulls), sum(map(len, rings)))
    assert span.build_counts() is span.build_counts()
    assert region.build_counts() is None
    grid = (offset - 2, -5), (6, 3), (9, 10), (6, 6)
    want = _grid(hulls, holes, *grid)
    same(region.window_areas(*grid), want)
    same(region.window_areas(*grid, _native=True).export(), want.ravel())
    assert region.window_areas((0, 0), (0, 1), (1, 1), (1, 1)) is None


def _positions(source, subset):
    used = set()
    result = []
    for ring in subset:
        index = next((i for i, r in enumerate(source) if i not in used and r == ring), -1)
        result.append(index)
        used.add(index)
    return np.array(result, dtype=np.int64)


def test_selection_and_provenance():
    a, b, c = box(3, 0, 6, 5), box(8, 0, 19, 1), box(21, 0, 31, 2)
    source = [a, b, a, c]

    def raw(rings):
        return kernel.Region.from_rings(KEY, *columns(rings), merge=False)

    whole = raw(source)
    for subset in [[], [a], [c, a, b, a], [b, c, c, a]]:
        ids = _positions(source, subset)
        got = raw(subset)
        same(whole.rows_of(got), ids)
        named = whole.selection_rows(got, _native=True)
        if np.any(ids < 0):
            assert named is None
        else:
            same(named.export(), np.sort(ids))
            chosen = whole.select(named)
            expected = [ring for i, ring in enumerate(source) if i in ids]
            for col, want in zip(chosen.rings(), columns(expected, np.int64)):
                same(col, want.astype(np.int64))
    rows = whole.select(np.array([3, 1, 3], dtype=">i4"))
    same(whole.rows_of(rows, _native=True).export(), _positions(source, [b, c]))
    handle = kernel.facade_column(np.array([0, 2], np.int64), _native=True)
    set_header(handle.export(), shape=(1, 2))
    refused(ValueError, "Buffer has wrong number of dimensions (expected 1, got 2)", whole.select, handle)
    refused(IndexError, "bridge: select row 9 is outside the layer", whole.select, [9, -1])


@pytest.mark.parametrize("inclusive,negate", [(False, False), (True, False), (True, True)])
def test_extent_rows(inclusive, negate):
    hulls = [box(-5, 2, 1, 6), box(8, 7, 13, 15)]
    region = merged([hulls[0], box(-4, 3, -2, 5)[::-1], hulls[1]])
    for which in ["min", "max", "width", "height"]:
        values = []
        for h in hulls:
            a, b, c, d = bounds(h)
            w, y = c - a, d - b
            values.append({"min": min(w, y), "max": max(w, y), "width": w, "height": y}[which])
        for lo, hi in [(None, 6), (5, 6), (7, None)]:
            ids = [i for i, v in enumerate(values)
                   if ((lo is None or lo <= v) and (hi is None or (v <= hi if inclusive else v < hi))) != negate]
            same(region.extent_rows(which, lo, hi, inclusive, negate), np.array(ids, np.int64))
    refused(ValueError, "extent_rows: which is one of ['height', 'max', 'min', 'width'], not 'diagonal'",
            region.extent_rows, "diagonal", 2**70, [], False, False)


def _meet(a, b, grow=0):
    return all(a[i] <= b[i + 2] + grow and b[i] <= a[i + 2] + grow for i in (0, 1))


def _reached(hulls, partner, reach, most, clusters):
    bb = list(map(bounds, hulls))
    ends = [bounds([p, q]) for r in partner for p, q in zip(r, r[1:] + r[:1])]
    found = {i for i, b in enumerate(bb) if any(_meet(b, e, reach) for e in ends)}
    if most >= 0 and len(found) > most:
        return np.arange(len(bb), dtype=np.int64)
    if clusters:
        while True:
            joined = {i for i, b in enumerate(bb) if any(_meet(b, bb[j]) for j in found)}
            if joined == found:
                break
            found = joined
    return np.array(sorted(found), dtype=np.int64)


def test_near_and_reach():
    hulls = [box(0, 0, 9, 7), box(20, 1, 24, 3), box(24, 1, 28, 3), box(70, 0, 75, 8)]
    hole = box(2, 2, 6, 5)[::-1]
    region = merged([hulls[0], hole, *hulls[1:]])
    raw = kernel.Region.from_rings(KEY, *columns(hulls), merge=False)
    for partners in [[box(19, 0, 20, 3)], [box(48, 2, 50, 3)]]:
        part = merged(partners)
        want = [i for i, h in enumerate(hulls) if i == 0 or any(_meet(bounds(h), bounds(p)) for p in partners)]
        same(region.rows_near(part), np.array(want, np.int64))
        for reach, most, clusters in [(0, -1, False), (0, -1, True), (1, 0, True), (30, -1, False)]:
            same(raw.rows_in_reach(part, reach, most, clusters), _reached(hulls, partners, reach, most, clusters))
    same(raw.rows_in_reach(merged([]), 100), np.empty(0, np.int64))
    refused(ValueError, "bridge: a negative reach", raw.rows_in_reach, merged([]), -1)


def test_label_admission_and_source_order():
    a, b = box(-9, -2, -1, 7), box(15, 5, 25, 8)
    region = merged([a, b])
    x, y, sizes = columns([b, a, a], dtype=np.int32)
    ids = np.array([5, -2, -2], dtype=">i2")
    expected = {tuple(r): int(v) for r, v in zip([b, a, a], ids)}
    want = np.array([expected[tuple(r)] for r in [a, b]], np.int64)
    same(region.labels_from_rings(x, y, sizes, ids), want)
    pins = [kernel.facade_column(col, _native=True) for col in (x, y, sizes, ids.astype(np.int32))]
    same(region.labels_from_rings(*pins, _native=True).export(), want)
    refused(TypeError, "ring stream: x and y share one width, not int32 and int64",
            region.labels_from_rings, x, y[:-1].astype(np.int64), [-1], [])
    refused(ValueError, "ring stream: a ring size is negative", region.labels_from_rings, x, y, [-1], [])
    refused(ValueError, "labels_from_rings: one label per ring", region.labels_from_rings, x, y, sizes, [])
    readonly = sizes.astype(np.int64)
    readonly.flags.writeable = False
    refused(ValueError, "buffer source array is read-only", region.labels_from_rings, x, y, readonly, [])
    refused(ArithmeticError, "polygon labels: a merged polygon none of whose vertices lies on its rings",
            region.labels_from_rings, *columns([box(50, 50, 55, 55)]), [9])
    same(merged([]).labels_from_rings([], [], [], []), np.empty(0, np.int64))
