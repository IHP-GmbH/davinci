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
"""Stored and placed label columns, row identity and weighted counts on CPU."""

from collections import Counter
from fnmatch import fnmatchcase

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
I32 = np.iinfo(np.int32)
MAX = (1 << 63) - 1
WINDOW = 1 << 29


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device, settings.flat_ratio_force_flattening
    settings.device, settings.flat_ratio_force_flattening = "cpu", 0.0
    try:
        yield
    finally:
        settings.device, settings.flat_ratio_force_flattening = before


def _column(values):
    arr = np.ascontiguousarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {arr.ndim})")
    return arr


def _constant(size, value):
    if size < 0:
        raise RuntimeError("cannot create std::vector larger than max_size()")
    return np.full(size, value, np.int64)


def _occurrences(rows, stride):
    if stride < 0:
        raise ValueError("negative identity stride")
    prior = Counter()
    result = []
    for row in map(int, rows):
        if not 0 <= row < stride:
            raise ValueError("placed identity row out of range")
        identity = row + stride * prior[row]
        if identity > MAX:
            raise OverflowError("placed identity exceeds int64")
        result.append(identity)
        prior[row] += 1
    return np.asarray(result, np.int64)


def _indexed(offsets, owners, rows):
    offsets = np.array(offsets, np.int64)
    if (len(offsets) != len(owners) + 1 or offsets[0] != 0
            or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("implicit edge owner windows are invalid")
    rows = np.arange(offsets[-1]) if rows is None else np.asarray(rows, np.int64)
    if np.any((rows < 0) | (rows >= offsets[-1])):
        raise IndexError("implicit edge row outside owner")
    return np.asarray(owners, np.int64)[np.searchsorted(offsets[1:], rows, side="right")]


def _matching(texts, pattern=None, glob=True, negate=False):
    if glob and pattern is not None and ("{" in pattern or "}" in pattern):
        raise ValueError("texts: brace alternation is unsupported")
    words = [word.encode("utf8").decode("utf8") for word in texts]
    pattern = None if pattern is None else pattern.encode("utf8").decode("utf8")
    hits = [pattern is None or (fnmatchcase(word, pattern) if glob else word == pattern) for word in words]
    return np.flatnonzero(np.asarray(hits, bool) != negate).astype(np.int64)


def _gather(source, rows):
    values, selected = _column(source), _column(rows)
    if np.any((selected < 0) | (selected >= len(values))):
        raise ValueError("row index outside column")
    return values[selected].astype(np.asarray(source).dtype, copy=False)


def _points(x, y, owners, rows):
    starts = np.arange(len(_column(rows)), dtype=np.int64)
    return _gather(x, rows), _gather(y, rows), starts, np.ones_like(starts), _gather(owners, rows)


def _boxes(x, y, grow):
    px, py = _column(x), _column(y)
    if len(px) != len(py):
        raise ValueError("label columns differ in length")
    if not 0 <= grow <= WINDOW:
        raise OverflowError("texts: box enlargement outside coordinate window")
    if any(abs(int(v)) > WINDOW - grow for col in (px, py) for v in col):
        raise OverflowError("texts: point or box outside coordinate window")
    box_x = np.column_stack((px - grow, px + grow, px + grow, px - grow)).ravel()
    box_y = np.column_stack((py + grow, py + grow, py - grow, py - grow)).ravel()
    return box_x.astype(np.asarray(x).dtype), box_y.astype(np.asarray(y).dtype), np.full(len(px), 4, np.int64)


def _weighted(owners, cells, multiplicity):
    owners, cells, weights = map(_column, (owners, cells, multiplicity))
    total = 0
    for variant in owners:
        if not 0 <= variant < len(cells):
            raise ValueError("count: owner is no variant")
        cell = cells[variant]
        if not 0 <= cell < len(weights):
            raise ValueError("count: variant is no cell")
        weight = int(weights[cell])
        if weight < 0 or total + weight > MAX:
            raise OverflowError("count exceeds int64")
        total += weight
    return total


def _check_value(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for column, reference in zip(actual, expected):
            _check_value(column, reference)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        assert actual.flags.c_contiguous and actual.flags.writeable
        np.testing.assert_array_equal(actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected


def _compare(call, reference, *args):
    try:
        want = reference(*args)
    except (TypeError, ValueError, IndexError, RuntimeError, OverflowError, AttributeError) as expected:
        with pytest.raises(type(expected)) as got:
            call(*args)
        assert type(got.value) is type(expected)
        assert str(got.value) == str(expected)
    else:
        _check_value(call(*args), want)


@pytest.mark.parametrize("size,value", [(0, MAX), (1, -MAX - 1), (5, I32.min), (-1, 0)])
def test_constant(size, value):
    _compare(_kernel.port_p3_constant, _constant, size, value)


@pytest.mark.parametrize("rows,stride", [
    ([], 0), ([0], 1), ([2, 0, 2, 1, 0, 2], 3),
    (np.array([I32.max, 0, I32.max], np.uint32), 1 << 32),
    ([-1], -1), ([-1], 0), ([1, 1, -1], MAX), ([-1, 1, 1], MAX),
    ([0, 0, 0], MAX), ([0, 0], MAX),
])
def test_occurrence_ids(rows, stride):
    _compare(_kernel.port_p3_occurrence_ids, _occurrences, rows, stride)


@pytest.mark.parametrize("offsets,owners,rows", [
    ([0], [], None), ([0, 1], [-1], [0]),
    ([0, 0, 3, 3, 5], [8, I32.min, 9, I32.max], None),
    ([0, 0, 3, 3, 5], np.array([8, 1, 9, 2], np.uint32), [4, 0, 4, 2]),
    ([0, 1 << 34], [5], [1 << 33]), ([0], [], [0]),
    ([], [], [-1]), ([1, 2], [0], [2]), ([0, 2, 1], [0, 1], [-1]),
    ([0, 1], [4], [-1, 1]),
])
def test_indexed_owners(offsets, owners, rows):
    _compare(_kernel.port_p3_indexed_owners, _indexed, offsets, owners, rows)


@pytest.mark.parametrize("words,pattern,glob,negate", [
    ([], None, True, False), ([""], "", False, False), (["x", "x"], None, True, True),
    (["\n1", "ä2", "a1", "ab1", "ä2"], "?[12]", True, False),
    (["x2", "x1", "X1", "x]"], "x[!2]", True, True),
    (["{a}", "A", "{a}"], "{a}", False, False), (["a", "a", "b"], "a", False, True),
    ([None, "\ud800"], "{", True, False), (["\ud800", None], None, True, False),
    ([None], "\ud800", False, False), (["x"], "\ud800", False, True),
])
def test_matching(words, pattern, glob, negate):
    _compare(_kernel.port_p3_matching, _matching, words, pattern, glob, negate)


@pytest.mark.parametrize("source,rows", [
    (np.empty(0, np.int32), []), (np.array([I32.min], np.int32), [0]),
    (np.array([I32.min, I32.max, 3], np.int64)[::-1], [2, 0, 2, 1]),
    (np.array([1.25, -2.75], np.float32), [1, 0]), (np.array([True], dtype=bool), [0, 0]),
    (np.array([0, 1 << 63, (1 << 64) - 1], dtype=np.uint64), [2, 1]),
    (np.array([1, 4], dtype=">i4"), [0.75]), ([[1]], ["bad"]), ([0, 2], [-1, 5]),
])
def test_gather(source, rows):
    _compare(_kernel.port_p3_gather, _gather, source, rows)


@pytest.mark.parametrize("x,y,owners,rows", [
    ([], [], [], []), ([8], [-5], [9], [0]),
    (np.array([I32.max, I32.min], np.int32), np.array([1 << 49, 2], np.int64),
     np.array([(1 << 32) - 1, 3], np.uint32), [1, 0, 1]),
    ([[1]], ["bad"], [-1], [[2]]), ([], ["bad"], [[0]], [0]),
    ([1], [], ["bad"], [0]), ([1], [2], [], [0]),
])
def test_points(x, y, owners, rows):
    _compare(_kernel.port_p3_points, _points, x, y, owners, rows)


def test_point_inputs_are_sampled_in_argument_order():
    class Rows:
        def __init__(self):
            self.samples = iter(([0, 1], [1], [0, 0], [1, 0]))

        def __array__(self, dtype=None, copy=None):
            return np.array(next(self.samples), dtype=dtype)

    cols = (np.array([-9, 4], np.int32), np.array([3, 8], np.int64), np.array([1, 7], np.uint32))
    _check_value(_kernel.port_p3_points(*cols, Rows()), _points(*cols, Rows()))


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.uint16, np.int32, np.int64, np.uint32, np.uint64])
def test_gather_export_owns_its_values(dtype):
    limits = np.iinfo(dtype)
    source = np.array([limits.min, 24, limits.max], dtype)
    rows = np.array([0, 2, 0], np.int64)
    expected = _gather(source, rows)
    actual = _kernel.port_p3_gather(source, rows)
    source[:] = 55
    rows[:] = 1
    _check_value(actual, expected)
    assert actual.flags.owndata
    actual[:] = 7  # valid for every dtype; the write must not reach the source
    np.testing.assert_array_equal(source, [55, 55, 55])


def test_gather_reads_rows_before_public_allocation(monkeypatch):
    source = np.array([13, 24], np.int32)
    rows = np.array([1, 0], np.int64)
    expected = _gather(source, rows)
    empty = np.empty

    def allocate(*args, **kwargs):
        rows[:] = 0
        return empty(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", allocate)
        actual = _kernel.port_p3_gather(source, rows)
    _check_value(actual, expected)
    np.testing.assert_array_equal(rows, [0, 0])


@pytest.mark.parametrize("x,y,grow", [
    (np.empty(0, np.int32), np.empty(0, np.int64), 2),
    ([0], [0], WINDOW), ([WINDOW], [-WINDOW], 0),
    (np.array([-WINDOW + 1, 4, 4], np.int32), np.array([WINDOW - 1, 5, 5], np.int64), 1),
    ([[1]], ["bad"], -1), ([I32.min], [], -1), ([I32.max], [0], -1),
    ([], [], WINDOW + 1), ([I32.min], [I32.max], 1), ([0], [WINDOW], 1),
])
def test_boxes(x, y, grow):
    _compare(_kernel.port_p3_boxes, _boxes, x, y, grow)


@pytest.mark.parametrize("owners,cells,weights", [
    ([], [], []), ([0], [0], [MAX]), ([1, 0, 1, 1], [2, 0], [3, -1, 0]),
    ([I32.max], [0], [-1]), ([0, -1], [-1], []), ([1, 0], [-1], []),
    ([0, 4], [0], [-1]), ([0, 0, -1], [0], [MAX]),
    ([1, 0, 2], [0, 1, -1], [4, MAX - 2]), ([[4]], ["bad"], [[-1]]),
    (np.array([1, 2, 1, 2], np.uint32)[::2], np.array([0, 2], np.int16), [0, -1, I32.max]),
])
def test_weighted_count(owners, cells, weights):
    _compare(_kernel.port_p3_weighted_count, _weighted, owners, cells, weights)


def test_unaligned_weight_lookup_at_each_step():
    def misaligned(values):
        col = np.ndarray(len(values), dtype=np.int64, buffer=bytearray(8 * len(values) + 1), offset=1)
        col[:] = values
        return col

    for owners in ([0, 0, 0], [2, 0, 1], [1, 1, -1]):
        _compare(_kernel.port_p3_weighted_count, _weighted,
                 misaligned(owners), misaligned([1, 2, 2]), misaligned([4, 7, MAX]))


def test_native_column_chain_and_generation(tmp_path):
    shell_and_hole = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0),
                      (5, 5), (15, 5), (15, 15), (5, 15), (5, 5)]
    path = tmp_path / "windows.gds"
    path.write_bytes(gds.library(gds.structure("TOP", 2 * gds.boundary(7, 2, shell_and_hole))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(7, 2)
    x, y = (layout._column_token(7, 2, name) for name in ("x", "y"))
    rows = _kernel.port_p3_matching(["KEEP", "skip", "KEEP"], "KEEP", False, _owned=True)
    owners = _kernel.port_p3_constant(len(layer.x), 2, _owned=True)
    points = _kernel.port_p3_points(x, y, owners, rows, _owned=True)
    expected = _points(layer.x, layer.y, np.full(len(layer.x), 2, np.int64), [0, 2])
    boxes = _kernel.port_p3_boxes(*points[:2], 2, _owned=True)
    counts = _kernel.port_p3_occurrence_ids(points[-1], 3, _owned=True)
    positions = _kernel.port_p3_gather(x, rows, _owned=True)
    indexed = _kernel.port_p3_indexed_owners([0, 1, 3], counts, rows, _owned=True)
    assert _kernel.port_p3_weighted_count(indexed, [0, 0, 1, 0, 0, 0], [1, 7]) == 8
    assert layout._forget(7, 2, "polygon")
    with pytest.raises(RuntimeError) as got:
        _kernel.port_p3_gather(x, rows, _owned=True)
    assert str(got.value) == ("layer 7/2 has been forgotten -- its arrays viewed engine memory "
                              "that is now released. Read it again to get a live layer.")
    del x, y, layout, layer, rows, owners
    _check_value(tuple(p.export() for p in points), expected)
    _check_value(tuple(b.export() for b in boxes), _boxes(*expected[:2], 2))
    _check_value(positions.export(), expected[0])
    _check_value(indexed.export(), np.array([2, 5], np.int64))


def test_placed_label_commands(tmp_path):
    labels = ["KEEP", "drop", "KEEP"]
    x, y = np.array([12, 18, 25], np.int32), np.array([-9, 3, 40], np.int32)
    body = b"".join(gds.text(1, 0, int(xx), int(yy), word) for xx, yy, word in zip(x, y, labels))
    places = [(0, 0), (200, -50)]
    top = b"".join(gds.sref("LEAF", dx, dy) for dx, dy in places)
    path = tmp_path / "placed.gds"
    path.write_bytes(gds.library(gds.structure("LEAF", body) + gds.structure("TOP", top)))
    layout = davinci.Layout(str(path))
    texts = layout.read_labels(1, 0)
    selected = texts.texts("K*")
    ids = _matching(labels, "K*")
    assert selected.count() == _weighted([0] * len(ids), [0], [len(places)])
    assert selected.texts_not("KEEP").count() == 0
    result = selected.texts("KEEP", davinci.as_boxes)
    bx, by, size, offsets = result.as_flat()._host_row_vertices()
    actual = sorted(sorted(zip(bx[a:a+n], by[a:a+n])) for a, n in zip(offsets, size))
    expected = []
    for dx, dy in places:
        xx, yy, sizes = _boxes(x[ids] + dx, y[ids] + dy, 1)
        expected.extend(sorted(zip(px, py)) for px, py in zip(xx.reshape(-1, 4), yy.reshape(-1, 4)))
        assert len(sizes) == len(ids)
    assert actual == sorted(expected)


def test_flat_label_with_unsigned_coordinate_overrides(tmp_path):
    path = tmp_path / "unsigned.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.text(1, 0, 12, 23, "KEEP"))))
    layout = davinci.Layout(str(path))
    labels = layout.read_labels(1, 0)
    labels.text_array.x = np.array([14], dtype=np.uint64)
    labels.text_array.y = np.array([27], dtype=np.uint64)
    result = labels.texts("KEEP", davinci.as_boxes)
    x, y, sizes, _ = result._host_row_vertices()
    bx, by, expected_sizes = _boxes(labels.text_array.x, labels.text_array.y, 1)
    np.testing.assert_array_equal(sizes, expected_sizes)
    assert sorted(zip(x, y)) == sorted(zip(bx, by))
