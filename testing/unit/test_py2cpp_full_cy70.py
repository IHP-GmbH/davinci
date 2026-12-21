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
"""Component split flags and selected merged measures on native and external columns."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _box(x, y, w=4, h=4):
    return [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]


def _stream(rings, dtype):
    points = np.array([p for ring in rings for p in ring], dtype).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.array([len(ring) for ring in rings], dtype=">i2")


def _split(rings, ids, take):
    def bounds_of(ring):
        if not ring:
            return None
        x, y = zip(*ring)
        return min(x), min(y), max(x), max(y)

    bounds = list(map(bounds_of, rings))
    slope = np.array([bool(t) and any(x != u and y != v for (x, y), (u, v) in zip(r, r[1:] + r[:1]))
                      for t, r in zip(take, rings)], np.uint8)

    def near(i, b):
        if not b or not take[i] or slope[i]:
            return False
        return any(ids[i] == ids[j] and b[0] <= a[2] + 1 and a[0] <= b[2] + 1
                   and b[1] <= a[3] + 1 and a[1] <= b[3] + 1
                   for j, a in enumerate(bounds) if slope[j])

    return slope, np.array([near(i, box) for i, box in enumerate(bounds)], np.uint8)


def _merged(rings, ids, take, count, perimeter):
    # Orthogonal cells may occur in either winding, including both lobes of a crossing.
    cells = [set() for _ in range(count)]
    for ring, label, flag in zip(rings, ids, take):
        if not ring or not flag:
            continue
        xs, ys = zip(*ring)
        edges = list(zip(ring, ring[1:] + ring[:1]))
        for x in range(min(xs), max(xs)):
            for y in range(min(ys), max(ys)):
                winding = sum((b[1] > a[1]) - (a[1] > b[1]) for a, b in edges
                              if a[0] == b[0] > x and min(a[1], b[1]) <= y < max(a[1], b[1]))
                if winding:
                    cells[label].add((x, y))
    boundary = [sum((x + dx, y + dy) not in c for x, y in c
                    for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0))) if perimeter else 0 for c in cells]
    return np.array(list(map(len, cells)), np.int64), np.array(boundary, np.int64)


@pytest.mark.parametrize("k", [0, 1, 9])
@pytest.mark.parametrize("selected", [False, True])
def test_closing_slopes_and_touching_closed_boxes(k, selected):
    low = -(1 << 31)
    tri = [(low, 0), (low + 4, 0), (low + 4, 3)]
    rings = [tri, tri, _box(low + 5, 4), _box(low + 6, 0), _box(low + 4, 0),
             _box(low + 5, 4), [], _box(100, 2), _box(low, 0)][:k]
    ids = [-1, 3, -1, -1, 3, 4, 8, -1, 3][:k]
    take = [1, 0, 1, 1, 1, 0, 1, 1, 1][:k] if selected else [1] * k
    got = kernel.component_ring_split(*_stream(rings, np.int32), ids, take=take if selected else None, threads=1)
    for col, want in zip(got, _split(rings, ids, take)):
        np.testing.assert_array_equal(col, want, strict=True)


@pytest.mark.parametrize("perimeter", [False, True])
@pytest.mark.parametrize("k", [0, 1, 8])
def test_merged_selected_rings_form_a_frame_and_fill_crossing_lobes(k, perimeter):
    offset = 1 << 33
    rings = [_box(0, 0, 7, 1), _box(0, 6, 7, 1), _box(0, 1, 1, 5), _box(6, 1, 1, 5),
             _box(0, 0, 7, 1), _box(0, 1, 7, 5), [(0, 1), (3, 1), (3, 0), (2, 0), (2, 3), (0, 3)],
             _box(offset, 0)][:k]
    ids = np.array([0, 0, 0, 0, 0, 0, 2, 3][:k], np.int16)
    flags = np.array([1, 1, 1, 1, 7, 0, 2, 1][:k], np.uint8)
    count = 4 if k else 0
    stream = tuple(kernel.facade_column(v, _native=True) for v in _stream(rings, np.int64))
    labels = kernel.facade_column(ids, _native=True)
    mask = kernel.facade_column(flags, _native=True)
    got = kernel.component_merged_totals(*stream, labels, count, perimeter, take=mask, threads=1, _native=True)
    del stream, labels, mask
    for col, want in zip(got, _merged(rings, ids, flags, count, perimeter)):
        np.testing.assert_array_equal(col.export(), want, strict=True)


def test_split_handles_feed_the_merge_and_flags_remain_independent():
    rings = [[(4, 0), (7, 0), (4, 4)], _box(8, 2), _box(30, 2)]
    take = [1, 1, 1]
    stream = _stream(rings, np.int32)
    slope, near = kernel.component_ring_split(*stream, [0] * 3, take, 1, _native=True)
    for col, want in zip((slope, near), _split(rings, [0] * 3, take)):
        np.testing.assert_array_equal(col.export(), want, strict=True)
    # A 3-4-5 triangle has integer area and an exact integer boundary length.
    area, length = kernel.component_merged_totals(*stream, [0] * 3, 1, True, take=slope, threads=1)
    np.testing.assert_array_equal(area, np.array([6], np.int64), strict=True)
    np.testing.assert_array_equal(length, np.array([12], np.int64), strict=True)
    near.export()[:] = 0
    np.testing.assert_array_equal(slope.export(), np.array([1, 0, 0], np.uint8), strict=True)


@pytest.mark.parametrize("name", ["component_ring_split", "component_merged_totals"])
def test_bad_columns_before_take_and_exact_refusals(name):
    op = getattr(kernel, name)
    stream = _stream([_box(0, 0)], np.int64)

    def refuse(columns, labels, count, take, message, error=ValueError):
        args = (count, False) if name == "component_merged_totals" else ()
        with pytest.raises(error) as exc:
            op(*columns, labels, *args, take=take, threads=1)
        assert type(exc.value) is error and str(exc.value) == message

    refuse((stream[0], stream[1].astype(np.int32), [-1]), [], -1, [],
           "ring stream: x and y share one width, not int64 and int32", TypeError)
    refuse((stream[0], stream[1], [-1]), [], -1, [], "ring stream: a ring size is negative")
    refuse(stream, [], -1, [0, 1], name + ": 0 components for 1 rings")
    if name == "component_merged_totals":
        refuse(stream, [-1], -1, [], name + ": a negative component count")
        refuse(stream, [1], 1, [], name + ": a component out of range")
    refuse(stream, [0], 1, [], name + ": 0 take flags for 1 rings")
    ro = np.ones(1, np.uint8)
    ro.flags.writeable = False
    refuse(stream, [0], 1, ro, "buffer source array is read-only")
