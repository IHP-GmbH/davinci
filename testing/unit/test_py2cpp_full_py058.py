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
"""Flat label partitions, text placement and deferred ring readers on the CPU route."""

import numpy as np
import pytest

import _cmdnets as cn
import _gdsgen as g
import davinci
from davinci import cppnets

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(davinci.settings, "device", "cpu")
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _columns(rings, dtype):
    points = np.asarray([pt for ring in rings for pt in ring], dtype=dtype).reshape(-1, 2)
    return points[:, 0].copy(), points[:, 1].copy(), np.asarray([len(ring) for ring in rings], np.int64)


def _generated(number, rings, dtype, like=None):
    layout = None if like is None else like._layout
    return davinci.Layer.from_vertices(number, 0, *_columns(rings, dtype), layout=layout)


def _flat_reference(streams, pairs):
    # The fixtures contain axis-aligned rectangles. Boundary contact and
    # containment both conduct, independently of the winding of either ring.
    boxes, owners = [], []
    for layer, rings in enumerate(streams):
        for ring in rings:
            xs, ys = zip(*ring) if ring else ([], [])
            boxes.append((min(xs), max(xs), min(ys), max(ys)) if xs else None)
            owners.append(layer)
    labels = list(range(len(boxes)))
    for i, box in enumerate(boxes):
        for j, other in enumerate(boxes[:i]):
            if not box or not other or (owners[i] != owners[j] and tuple(sorted((owners[i], owners[j]))) not in pairs):
                continue
            if box[1] >= other[0] and other[1] >= box[0] and box[3] >= other[2] and other[3] >= box[2]:
                left, right = labels[i], labels[j]
                labels[:] = [min(left, right) if k in (left, right) else k for k in labels]
    dense = {value: i for i, value in enumerate(dict.fromkeys(labels))}
    labels = np.asarray([dense[k] for k in labels], dtype=np.int64)
    return np.split(labels, np.cumsum([len(rows) for rows in streams], dtype=np.int64)[:-1]), len(dense)


def test_partition_at_both_widths_and_int32_limits(tmp_path):
    layout = cn.opened(str(tmp_path))
    box = cn.box
    bound = 2**31
    streams = [[], [box(-bound, 0, -bound + 4, 4), box(bound - 5, 0, bound - 1, 4)] * 2,
               [box(-bound + 1, 1, -bound + 2, 2)[::-1], box(bound - 1, 4, bound + 5, 6), []]]
    layers = [_generated(i, rings, dtype) for i, (rings, dtype) in
              enumerate(zip(streams, (np.int32, np.int32, np.int64)), 1)]
    conn = layout.connectivity()
    conn.connect(layers[0], layers[1])
    conn.connect(layers[1], layers[2])
    conn.connect(layers[2], layers[1])
    expected, groups = _flat_reference(streams, {(0, 1), (1, 2)})
    conn.extract()
    assert conn._cpp == "flat" and conn._n_nets == groups
    for data, want in zip(conn._labels, expected, strict=True):
        np.testing.assert_array_equal(data, want, strict=True)


def test_answer_rows_aliases_and_deferred_empty_query(tmp_path):
    layout = cn.opened(str(tmp_path))
    like = cn.layers(layout)[0]
    box = cn.box
    streams = [[], [box(0, 0, 8, 8), box(2, 2, 4, 4)[::-1], box(30, 20, 31, 21)]]
    empty, layer = [_generated(i, rings, np.int32, like) for i, rings in enumerate(streams, 1)]
    conn = layout.connectivity()
    conn.connect(empty, layer)
    early = conn.nets(empty)
    assert conn._labels is None and cppnets.net_region(early) is None and early._net_frame is None
    np.testing.assert_array_equal(early.net_ids, np.empty(0, np.int64), strict=True)
    expected, _ = _flat_reference(streams, {(0, 1)})
    answer = conn.nets(layer)
    reader = conn._answer_rings(1)
    again = conn.nets(layer)
    assert np.shares_memory(answer.net_ids, again.net_ids)
    np.testing.assert_array_equal(answer.index_ref, np.arange(len(expected[1]), dtype=np.int64))
    np.testing.assert_array_equal(answer.net_ids, expected[1], strict=True)
    assert cppnets.net_region(conn.nets(empty)) is not None
    conn.clear_connections()
    assert layer.forget()
    for got, wanted in zip(reader(), (*_columns(streams[1], np.int32), expected[1]), strict=True):
        np.testing.assert_array_equal(np.asarray(got), wanted, strict=True)


def test_text_markers_and_text_identity(tmp_path):
    body = g.boundary(1, 0, cn.box(-5, -5, 50, 5))
    points = [(0, 0, "VDD"), (12, 0, "VDD"), (30, 1, "CLK")]
    body += b"".join(g.text(5, 0, x, y, name) for x, y, name in points)
    path = tmp_path / "labels.gds"
    path.write_bytes(g.library(g.structure("TOP", body)))
    layout = davinci.Layout(str(path))
    layer, labels = layout.read_layer(1, 0), layout.read_labels(5, 0)
    table = labels.text_array
    expected = [[(x - 1, y - 1), (x - 1, y + 1), (x + 1, y + 1), (x + 1, y - 1)]
                for x, y in zip(map(int, table.x), map(int, table.y))]
    conn = layout.connectivity()
    conn.connect(layer, labels)
    conn.connect(layer, labels)
    assert len(conn._layers) == 2
    for actual, want in zip(conn._layers[1].row_vertices()[:3], _columns(expected, table.x.dtype), strict=True):
        np.testing.assert_array_equal(actual, want, strict=True)
    assert list(conn._texts[1]) == table.text
    with pytest.raises(ValueError) as error:
        conn.nets(labels)
    assert str(error.value) == "nets: this layer was not used in a connect statement of this connectivity"
    np.testing.assert_array_equal(conn.nets(layer).net_ids, [0])


@pytest.mark.parametrize("rect", [(4, 4, 6, 6), (5, 5, 7, 6), (8, 8, 9, 9), (10, 10, 12, 12)])
def test_keyhole_rim_and_interior(tmp_path, rect):
    layout = cn.opened(str(tmp_path))
    shell = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7),
             (7, 7), (7, 3), (3, 3), (3, 5), (0, 5)]
    outer = _generated(1, [shell], np.int32)
    query = _generated(2, [cn.box(*rect)], np.int64)
    x0, y0, x1, y1 = rect
    inside_hole = 3 < x0 <= x1 < 7 and 3 < y0 <= y1 < 7
    overlaps_shell = x0 <= 10 and y0 <= 10 and x1 >= 0 and y1 >= 0
    expected = 0 if overlaps_shell and not inside_hole else 1
    conn = layout.connectivity()
    conn.connect(outer, query)
    conn.extract()
    np.testing.assert_array_equal(conn._labels[1], [expected])


def test_deep_reader_captures_copy_slice_and_remap(tmp_path, monkeypatch):
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.999999)
    path = tmp_path / "copies.gds"
    box = cn.box(0, 0, 4, 4)
    path.write_bytes(g.library(g.structure("LEAF", g.boundary(1, 0, box))
                               + g.structure("TOP", g.sref("LEAF", 0, 0) + g.sref("LEAF", 20, 0))))
    layout = davinci.Layout(str(path), top_cell="TOP")
    layer = layout.read_layer(1, 0)
    conn = layout.connectivity()
    conn.connect(layer, layer)
    first = conn.nets(layer)
    assert conn._deep and conn._is_torn(0)
    original = conn._answer_rings(0)
    conn.connect_global(layer, "G")
    grouped = conn.nets(layer)
    joined = conn._answer_rings(0)
    conn.clear_connections()
    np.testing.assert_array_equal(first.net_ids, [0, 1])
    np.testing.assert_array_equal(grouped.net_ids, [0, 0])
    for read, want in ((original, [0, 1]), (joined, [0, 0])):
        x, y, sizes, net = map(np.asarray, read())
        np.testing.assert_array_equal(sizes, [4, 4])
        assert sorted(x.reshape(2, 4).min(axis=1).tolist()) == [0, 20]
        assert y.min() == 0 and y.max() == 4
        np.testing.assert_array_equal(net, np.asarray(want, dtype=np.int64), strict=True)


@pytest.mark.parametrize("first_x,y,kind,message", [
    ([2**60 + 1], [], ValueError, "ring stream: x and y have 1 and 0 vertices"),
    ([2**60 + 1], [0], OverflowError, "net_components: a x coordinate beyond +-2**60, the geometry core's range; "
     "the coordinates also exceed the 2**29 layout safety limit")])
def test_first_bad_stream(tmp_path, first_x, y, kind, message):
    class ForeignRows(davinci.Layer):
        def _host_row_vertices(self):
            return np.asarray(first_x, np.int64), np.asarray(y, np.int64), np.array([-1]), np.array([0, 1])

    layer = ForeignRows.from_vertices(1, 0, *_columns([cn.box(0, 0, 1, 1)], np.int32))
    conn = cn.opened(str(tmp_path)).connectivity()
    conn.connect(layer, layer)
    with pytest.raises(kind) as error:
        conn.extract()
    assert type(error.value) is kind and str(error.value) == message
    assert conn._labels is None
