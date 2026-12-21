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
"""Predicate row images, property copies and polygon/edge column commands."""

import copy

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _core, _kernel
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def array(value):
    return value.export() if isinstance(value, _kernel._PinnedColumn) else value


def same(actual, expected):
    got = array(actual)
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)


def outcome(fn, *args):
    try:
        return fn(*args)
    except Exception as error:
        return type(error), str(error)


def image_model(values, original, threshold, rejected):
    values = np.asarray(values, dtype=float)
    idx = np.asarray(original, dtype=np.int64)
    if np.any((idx < 0) | (idx >= len(values))):
        raise IndexError("expression image source row outside variable column")
    return np.flatnonzero((values[idx] > threshold) != rejected).astype(np.int64)


def boxes(n):
    x = (np.arange(n, dtype=np.int32)[:, None]*4 + np.array([0, 0, 2, 2], np.int32)).ravel()
    return _kernel.Region.from_rings(1, x, np.tile([0, 2, 2, 0], n).astype(x.dtype),
                                     np.full(n, 4, np.int64), merge=False)


@pytest.mark.parametrize("ids", [[], [0], [2, 0, 2, 1, 0]])
@pytest.mark.parametrize("rejected", [False, True])
def test_image_rows(ids, rejected):
    region = boxes(len(ids))
    threshold = np.arange(len(ids), dtype=float)
    props = _kernel.P2Props(len(ids))
    props.put("cut", threshold)
    values = np.array([2**31-1, 0, 3], dtype=np.int32)
    tree = ("bin", ">", ("name", "v"), ("call", "value", [("str", "cut")]))
    indices = np.array(ids, np.int16)
    expected = image_model(values, indices, threshold, rejected)
    for idx in (indices, _kernel.facade_column(indices, _native=True)):
        got = _kernel.port_p2_expression_rows(region, tree, props, {"v": values}, 1, rejected, idx, 3, owned=True)
        assert isinstance(got, _kernel._PinnedColumn)
        same(got, expected)


@pytest.mark.parametrize("magnification", [None, 1., 2.])
def test_split_command_preserves_image_properties(tmp_path, magnification):
    polygons = b"".join(gds.boundary(1, 0, [(x, 0), (x, 3), (x+3, 3), (x+3, 0)]) for x in (0, 10))
    if magnification is None:
        body, copies = gds.structure("TOP", polygons), 1
    else:
        instances = gds.sref("LEAF", 0, 0) + gds.sref("LEAF", 50, 20, mag=magnification)
        body, copies = gds.structure("LEAF", polygons) + gds.structure("TOP", instances), 2
    path = tmp_path / "predicates.gds"
    path.write_bytes(gds.library(body))
    layer = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    tags = np.array([17., 23.])
    flags = np.array([1, 0], np.int16)
    layer._props = _kernel.P2Props(len(tags))
    layer._props.put("tag", tags)
    yes, no = layer.split_if("shape.area > 0 && flag > 0", {"flag": flags})
    for actual, mask in ((yes, flags > 0), (no, flags == 0)):
        expected = np.tile(tags[mask], copies)
        assert actual.count() == len(expected)
        np.testing.assert_array_equal(actual.props["tag"], expected)


def test_property_snapshot_precedes_variable_conversion():
    region, props = boxes(2), _kernel.P2Props(2)
    props.put("p", np.array([1.0, 0.0]))  # the base admits arrays and scalars, not lists

    class Argument:
        def __array__(self, dtype=None, copy=None):
            props.put("p", np.array([0.0, 1.0]))
            return np.ones(2)

    rows = _kernel.port_p2_expression_rows(region, ("name", "p"), props, {"v": Argument()}, 1)
    same(rows, np.flatnonzero([1, 0]).astype(np.int64))
    same(props.column("p"), np.array([0., 1.]))


def test_image_ids_follow_current_export_header():
    pin = _kernel.facade_column(np.array([1 << 32], np.int64), _native=True)
    words = pin.export()
    set_header(words, dtype=np.int32)
    expected = image_model([0, 1], words, 0, False)
    got = _kernel.port_p2_expression_rows(boxes(2), ("name", "v"), None, {"v": [0, 1]}, 1,
                                          original=pin, stored_rows=2)
    same(got, expected)


def test_image_error_before_syntax_or_dbu():
    expected = outcome(image_model, [1], [1], 0, False)
    actual = outcome(_kernel.port_p2_expression_rows, boxes(1), ("bad",), None, {"v": [1]}, 0, False, [1], 1)
    assert actual == expected
    actual = outcome(_kernel.port_p2_expression_rows, boxes(1), ("num", 1), None, {"v": [1]}, 0, False, [0], 1)
    assert actual == (ValueError, "dbu must be positive")


def test_keyhole_shape_and_property_selection():
    points = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0), (0, 4),
              (4, 4), (16, 4), (16, 16), (4, 16), (4, 4), (0, 4)]
    a = np.array(points, np.int64)
    region = _kernel.Region.from_rings(1, a[:, 0], a[:, 1], [len(a)], merge=False)
    area = abs(sum(x*y1-x1*y for (x, y), (x1, y1) in zip(points, points[1:] + points[:1]))) / 2
    tree = ("bin", "&&", ("bin", "==", ("attr", ("name", "shape"), "holes"), ("num", 1)),
            ("bin", "==", ("attr", ("name", "shape"), "area"), ("num", area)))
    same(_kernel.port_p2_expression_rows(region, tree, None, None, 1), np.array([0], np.int64))


def clone(cols, rows=None):
    return {key: values.copy() if rows is None else values[rows].copy() for key, values in cols.items()}


@pytest.mark.parametrize("rows", [[], [2], [1, 1, 0]])
def test_copy_deepcopy_and_selected_store(rows):
    base = {"n": np.array([1., np.nan, -0.]), "s": np.array(["雪", None, ""], object)}
    store = _kernel.P2Props(3)
    for k, v in base.items():
        store.put(k, v)
    idx = np.array(rows, np.int64)
    memo = {}
    direct, deep, selected = store.copy(), copy.deepcopy(store, memo), store.select(idx)
    assert memo[id(store)] is deep
    store.drop("s")
    store.put("n", 99.)
    for got, want in ((direct, clone(base)), (deep, clone(base)), (selected, clone(base, idx))):
        assert type(got) is _kernel.P2Props and got.names() == sorted(want)
        for key, col in want.items():
            same(got.column(key), col)


def test_deepcopy_delegates_to_override_before_memo():
    sentinel = object()

    class Store(_kernel.P2Props):
        def copy(self):
            return sentinel

    store, memo = Store(0), {}
    assert store.__deepcopy__(memo) is sentinel and memo == {id(store): sentinel}


def windows(x, y, sizes, starts):
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("C++ bridge x/y must be equal one-dimensional columns")
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("C++ bridge x/y must share dynamic int32 or int64 width")
    allowed = ("uint8", "int8", "int16", "int32", "int64", "uint16", "uint32")
    if sizes.dtype not in allowed or starts.dtype not in allowed:
        raise TypeError("polygon sizes/starts must be integer index/count columns")
    if sizes.ndim != 1 or starts.ndim != 1 or len(starts) != len(sizes):
        raise ValueError("polygon sizes/starts must be equal 1-D columns")
    pairs = list(zip(map(int, starts), map(int, sizes)))
    if any(start < 0 or size < 0 for start, size in pairs):
        raise ValueError("polygon sizes/starts cannot be negative")
    if any(start + size > len(x) for start, size in pairs):
        raise ValueError("polygon window lies outside the vertex columns")
    if any(b < a + n for (a, n), (b, _) in zip(pairs, pairs[1:])):
        raise ValueError("polygon windows must be ordered and non-overlapping")


@pytest.mark.parametrize("size,start", [([], []), ([0], [3]), ([1, 0, 2], [0, 1, 1]), ([4, -1], [1, 0]),
                                        ([2, 4], [0, 0]), ([2, 1], [0, 1]), ([1], []), ([2**63-1], [1])])
def test_window_precedence(size, start):
    x = np.array([-(2**31), 0, 2**31-1], dtype=np.int32)
    s, t = np.array(size, np.int64), np.array(start, np.int16)
    for args in ((x, x, s, t), (x, x.astype("i8"), s.astype(float), t), (x, x[:-1], s.astype(float), t)):
        expected = outcome(windows, *args)
        assert outcome(_kernel.port_p2_check_windows, *args) == expected
        pins = tuple(_kernel.facade_column(v, _native=True) for v in args)
        assert outcome(_kernel.port_p2_check_windows, *pins) == expected


def compose(parent, within):
    parent, within = (np.ascontiguousarray(v, dtype=np.int64) for v in (parent, within))
    if np.any((within < 0) | (within >= len(parent))):
        raise IndexError("row position outside its owner")
    return parent[within]


@pytest.mark.parametrize("rows", [[], [1], [1, 2, 1], [-1], [1, 9]])
def test_gather_and_join(rows):
    a = np.array([-(2**31), 0, 2**31-1], np.int32)[::-1]
    idx = np.array(rows, np.int16)
    expected = outcome(compose, a, idx)
    got = outcome(_kernel.port_p2_compose_rows, a, idx)
    if isinstance(expected, tuple):
        assert got == expected
    else:
        same(got, expected)
    for keep in (False, True):
        expected = np.concatenate([a, idx]).astype("i8") if keep else np.zeros(len(a)+len(idx), "i8")
        same(_kernel.port_p2_join_column(a, idx, keep), expected)
        same(_kernel.port_p2_join_column(a, idx, keep, owned=True), expected)


def layout(tmp_path):
    body = gds.structure("LEAF", gds.boundary(1, 0, [(0, 0), (0, 3), (3, 3), (3, 0)]))
    body += gds.structure("TOP", gds.sref("LEAF", 12, -3, reflect=True))
    path = tmp_path / "edges.gds"
    path.write_bytes(gds.library(body))
    core = _core.Layout(str(path))
    layer = core.read_layer(1)
    return core, layer


def test_stale_pin_wins_before_syntax_and_frame_errors(tmp_path):
    core, live = layout(tmp_path)
    old = core._column_token(1, 0, "x")
    assert live.size == 1
    assert core._forget(1, 0, "polygon")
    message = ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
               "that is now released. Read it again to get a live layer.")
    assert outcome(_kernel.port_p2_expression_rows, boxes(1), ("bad",), None, {"v": old}, 0) == (RuntimeError, message)
    assert outcome(_kernel.sized_per_frame, 0, old, [[0]], [-1], [0], 1, 1, 9) == (RuntimeError, message)


def test_registry_ids_use_uint32_cast():
    values = np.array([-1, 0, 2**31, 2**32 + 1, 2**63-1], np.int64)
    joined = _kernel.port_p2_join_column(values[:1], values[1:], owned=True)
    same(_kernel._p2_registry_ids(joined), values.astype(np.uint32))


def test_packed_edges_and_projection(tmp_path):
    core, layer = layout(tmp_path)
    variant = int(layer.polygon_array.cell_trans_id[0])
    for coords in ([], [(1, 2, 4, 5)], [(1, 2, 4, 5), (1, 2, 4, 5), (0, 3, 2, 1)]):
        table = np.array(coords, np.int64).reshape(-1, 4)
        inputs = tuple(col.astype("i4" if k % 2 else "i8") for k, col in enumerate(table.T))
        same(_kernel.port_p2_edge_columns(*inputs), np.column_stack(inputs).astype("i8"))
        packed = _kernel.port_p2_edge_columns(*inputs, owned=True)
        ids = _kernel.facade_column(np.full(len(table), variant, np.uint32), _native=True)
        placed, source = _kernel.port_p2_project_edges(core, packed, ids)
        reflected = table[:, [2, 3, 0, 1]] * [1, -1, 1, -1] + [12, -3, 12, -3]
        same(placed, reflected)
        same(source, np.arange(len(table), dtype=np.int64))
    assert outcome(_kernel.port_p2_edge_columns, [], [1], [], []) == (ValueError, "edge column length mismatch")
