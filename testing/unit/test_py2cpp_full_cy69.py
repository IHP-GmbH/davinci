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
"""Net labels and Manhattan union measures through the CPU command interface."""

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _box(x, y, w=4, h=3):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def _stream(rings, dtype):
    xy = np.array([p for ring in rings for p in ring], dtype).reshape(-1, 2)
    return xy[:, 0], xy[:, 1], np.array(list(map(len, rings)), np.uint32)


def _pixels(ring):
    # Unit cells whose centres have nonzero winding in these orthogonal rings.
    if not ring:
        return set()
    xs, ys = zip(*ring)
    edges = list(zip(ring, ring[1:] + ring[:1]))
    return {(x, y) for x in range(min(xs), max(xs)) for y in range(min(ys), max(ys))
            if sum((b[1] > a[1]) - (b[1] < a[1]) for a, b in edges
                   if a[0] == b[0] and a[0] > x and min(a[1], b[1]) <= y < max(a[1], b[1]))}


def _net_labels(layers, links):
    vertices, layer_ids = [], []
    for k, rings in enumerate(layers):
        for ring in rings:
            vertices.append({(x + dx, y + dy) for x, y in _pixels(ring)
                             for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))})
            layer_ids.append(k)
    ids = list(range(len(vertices)))
    for i, points in enumerate(vertices):
        for j in range(i):
            k, m = layer_ids[i], layer_ids[j]
            if ((k, m) in links or (m, k) in links) and points & vertices[j]:
                old, new = ids[i], ids[j]
                ids = [new if label == old else label for label in ids]
    dense = list(dict.fromkeys(ids))
    return np.array([dense.index(i) for i in ids], np.int64), len(dense)


def _totals(rings, labels, count, take, perimeter):
    groups = [set() for _ in range(count)]
    for ring, label, selected in zip(rings, labels, take):
        if selected:
            groups[label].update(_pixels(ring))
    area = [len(group) for group in groups]
    length = [sum((x + dx, y + dy) not in group for x, y in group
                  for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0))) if perimeter else 0 for group in groups]
    return np.array(area, np.int64), np.array(length, np.int64)


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("native", [False, True])
def test_dense_labels_in_first_global_ring_order(count, native):
    frame = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7),
             (7, 7), (7, 3), (3, 3), (3, 5), (0, 5)]
    layers = [[frame, _box(4, 4, 1, 1), _box(-(1 << 31), 0)], [],
              [_box(10, 10), _box(10, 10), _box(14, 11), _box(1 << 33, 0)]]
    if count < 3:
        layers = [[_box(4, 5)][:count]]
    links = [(0, 0)] if count < 3 else [(2, 0), (2, 2), (0, 2), (0, 0), (2, 2)]
    streams = [_stream(r, np.int32 if i == 0 else np.dtype(">i8")) for i, r in enumerate(layers)]
    if native:
        streams = [tuple(kernel.facade_column(a, _native=True) for a in stream) for stream in streams]
    want, nets = _net_labels(layers, links)
    labels, stats = kernel.net_components(iter(streams), iter(links), 1, _native=native)
    np.testing.assert_array_equal(labels.export() if native else labels, want, strict=True)
    assert stats["nets"] == nets and stats["device_joins"] == 0


@pytest.mark.parametrize("count", [0, 1, 7])
@pytest.mark.parametrize("perimeter", [False, True])
def test_sweep_unions_with_duplicates_empty_components_and_a_hole(count, perimeter):
    hi = (1 << 31) - 1
    rings = [_box(hi - 5, 2), _box(hi - 5, 2)[::-1], _box(0, 0, 8, 1), _box(0, 7, 8, 1),
             _box(0, 1, 1, 6), _box(7, 1, 1, 6), _box(2, 2, 2, 2)][:count]
    ids = np.array([3, 3, 0, 0, 0, 0, 2][:count], dtype=">i2")
    take = np.array([1, 2, 1, 1, 1, 1, 0][:count], dtype=np.uint8)
    n_comp = 4 if count else 0
    want = _totals(rings, ids, n_comp, take, perimeter)
    got = kernel.component_totals(*_stream(rings, np.int32), ids, n_comp, perimeter, threads=1,
                                  batch_vertices=12, band_vertices=8, take=take)
    for result, expected in zip(got, want):
        np.testing.assert_array_equal(result, expected, strict=True)


def test_core_columns_label_and_measure_after_source_release(tmp_path):
    ring = _box(-2, 6)
    path = tmp_path / "rect.gds"
    path.write_bytes(gds.library(gds.structure("T", gds.boundary(1, 0, ring))))
    layout = davinci.Layout(str(path))
    layout.read_layer(1)
    stream = tuple(layout._column_token(1, 0, k) for k in ("x", "y", "sizes"))
    ids, stats = kernel.net_components([stream], [], 1, _native=True)
    area, length = kernel.component_totals(*stream, ids, stats["nets"], True, threads=1, _native=True)
    assert layout._forget(1, 0, "polygon")
    for a, expected in zip((area, length), _totals([ring], [0], 1, [1], True)):
        np.testing.assert_array_equal(a.export(), expected, strict=True)
    with pytest.raises(RuntimeError) as stale:
        kernel.net_components([stream], [(5, 8)], 1)
    assert str(stale.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                "that is now released. Read it again to get a live layer.")


@pytest.mark.parametrize("stream,pairs,error,message", [
    (([1, 2], np.array([0], np.int32), [-1]), [(1, 1)], ValueError, "ring stream: x and y have 2 and 1 vertices"),
    (([1], np.array([0], np.int32), [2]), [], TypeError, "ring stream: x and y share one width, not int64 and int32"),
    (([2**60 + 1], [2**60 + 2], [0.5]), [], OverflowError,
     "net_components: a x coordinate beyond +-2**60, the geometry core's range"),
    (([1], [0], [9, -1]), [(2, 0)], ValueError, "ring stream: a negative ring size"),
    (([1], [0], [4, 3]), [], ValueError, "ring stream: a ring of 4 vertices, the columns hold 1"),
    (([1], [0], []), [], ValueError, "ring stream: the sizes add up to 0 vertices, the columns hold 1"),
    (([], [], []), [(-1, 0)], IndexError, "net_components: the pair (-1, 0) names a layer past the 1 given"),
])
def test_net_first_refusal(stream, pairs, error, message):
    with pytest.raises(error) as exc:
        kernel.net_components([stream], pairs, 1)
    assert type(exc.value) is error and str(exc.value) == message


@pytest.mark.parametrize("ids,count,take,reason", [
    ([], -1, [], "0 components for 1 rings"), ([0], -1, [], "a negative component count"),
    ([1], 1, [], "a component out of range"), ([0], 1, [], "0 take flags for 1 rings"),
])
def test_component_refusal_order(ids, count, take, reason):
    with pytest.raises(ValueError) as exc:
        kernel.component_totals(*_stream([_box(0, 0)], np.int64), ids, count, True, take=take, threads=1)
    assert type(exc.value) is ValueError and str(exc.value) == "component_totals: " + reason


@pytest.mark.parametrize("ring,reason", [
    ([(0, 0), (3, 0), (0, 4)], "sloped edge"),
    ([(0, 1), (3, 1), (3, 0), (2, 0), (2, 3), (0, 3)], "ring crosses itself"),
])
def test_sweep_declines_and_take_can_exclude_refused_geometry(ring, reason):
    stream = _stream([ring], np.int32)
    assert kernel.component_totals(*stream, [0], 1, True, threads=1) == reason
    for col in kernel.component_totals(*stream, [0], 1, True, take=[0], threads=1):
        np.testing.assert_array_equal(col, np.zeros(1, np.int64), strict=True)


def test_pair_iterator_runs_after_each_layer_has_admitted_its_sizes_and_width():
    left, right = _box(0, 0), _box(4, 0)
    moved = _box(100, 0)
    # Narrow coordinates are live. Wide coordinates and sizes were validated together.
    first = tuple(np.ascontiguousarray(c) for c in _stream([left], np.int32))
    second = tuple(np.ascontiguousarray(c) for c in _stream([right], np.int64))

    def links():
        first[0][:] = [x for x, y in moved]
        second[0][:] += 96
        second[2][:] = 0
        yield 0, 1

    labels, stats = kernel.net_components([first, second], links(), 1)
    want, count = _net_labels([[moved], [right]], [(0, 1)])
    np.testing.assert_array_equal(labels, want, strict=True)
    assert stats["nets"] == count
