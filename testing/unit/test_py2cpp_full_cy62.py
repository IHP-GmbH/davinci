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
"""Differential tests for native column copies, reductions, flags and cell boxes."""

import numpy as np
import pytest

import _gdsgen as gds
from davinci import _core, _kernel
from davinci.layer import _facts_of_columns
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
KINDS = ("bool", "uint8", "int32", "uint32", "int64", "uint64", "float64",
         "int8", "int16", "uint16")
I32 = np.iinfo(np.int32)
I64 = np.iinfo(np.int64)
VARIANTS = ("cell", "angle", "mag", "mirror")
OVERFLOW = {"int32": "coordinate does not fit int32", "uint32": "integer does not fit uint32",
            "uint64": "negative unsigned value"}


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _admit(value):
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    col = np.asarray(value)
    if col.ndim != 1 or col.dtype.name not in KINDS:
        raise TypeError("expected a one-dimensional numeric column")
    return col


def _kind(dtype):
    kind = np.dtype(dtype).name
    if kind not in KINDS:
        raise KeyError(kind)
    return kind


def _integer(value):
    if isinstance(value, np.floating):
        raise ValueError("expected an integer column")
    if value.dtype == np.uint64 and int(value) > I64.max:
        raise OverflowError("integer exceeds int64")
    return int(value)


def _check_width(value, kind):
    if kind not in ("bool", "float64") and not np.iinfo(kind).min <= value <= np.iinfo(kind).max:
        raise OverflowError(OVERFLOW.get(kind, f"integer exceeds {kind}"))
    return value


def _copy(value, dtype=None, rows=None):
    col = _admit(value)
    idx = None if rows is None else _admit(rows)
    kind = col.dtype.name if dtype is None else _kind(dtype)
    values = []
    for index in range(col.size) if idx is None else map(_integer, idx):
        if not 0 <= index < col.size:
            raise IndexError("column row outside bounds")
        value = col[index]
        if kind != col.dtype.name and kind != "float64":
            value = _check_width(_integer(value), kind)
        values.append(value)
    return np.asarray(values, dtype=kind)


def _sequence(n, dtype="int64", value=0, increment=False):
    kind = _kind(dtype)
    if n < 0:
        raise OverflowError("buffer size overflow")
    if increment and n and value > I64.max - (n - 1):
        raise OverflowError("sequence overflow")
    return np.asarray([_check_width(value + (i if increment else 0), kind) for i in range(n)], dtype=kind)


def _offsets(sizes):
    result = [0]
    for size in map(_integer, _admit(sizes)):
        if size < 0:
            raise ValueError("negative polygon size")
        if size > I64.max - result[-1]:
            raise OverflowError("vertex count overflow")
        result.append(result[-1] + size)
    return np.array(result, np.int64)


def _reduce(col, unique=False):
    values = list(map(_integer, _admit(col)))
    if unique:
        return len(set(values))
    total = sum(values)
    if not I64.min <= total <= I64.max:
        raise OverflowError("sum overflow")
    return total


def _fits(col, dtype):
    col = _admit(col)
    return _kind(dtype) == "int64" or all(I32.min <= x <= I32.max for x in map(_integer, col))


def _facts(x, y, sizes):
    x, y, sizes = map(_admit, (x, y, sizes))
    if len(x) != len(y):
        raise ValueError("column lengths differ")
    if x.dtype not in (np.int32, np.int64) or y.dtype != x.dtype:
        raise ValueError("coordinates must share int32 or int64")
    off = _offsets(sizes)
    if off[-1] != len(x):
        raise ValueError("polygon sizes do not span vertices")
    ortho, repeats = [], []
    for lo, hi in zip(off[:-1], off[1:]):
        points = list(zip(x[lo:hi], y[lo:hi]))
        ortho.append(all(a == c or b == d for (a, b), (c, d) in zip(points, points[1:] + points[:1])))
        repeats.append(len(set(points)) != len(points))
    return np.array(ortho, bool), np.array(repeats, bool)


def _seed(boxes, transforms):
    boxes = [_admit(v) for v in boxes]
    cell, angle, mag, mirror = [_admit(transforms[k]) for k in VARIANTS]
    if len(boxes) != 5:
        raise ValueError("invalid cell box schema")
    ncell, nvar = boxes[0].size, cell.size
    if any(len(col) != ncell for col in boxes) or any(len(col) != nvar for col in (angle, mag, mirror)):
        raise ValueError("column lengths differ")
    if any(not np.isfinite(a) or a % 90 or m != 1 for a, m in zip(angle, mag)):
        return ()
    n = nvar + ncell
    coords = [np.full(n, sentinel, np.int64) for sentinel in (I64.max, I64.max, I64.min, I64.min)]
    has = np.zeros(n, np.uint8)
    ids = np.arange(nvar, n, dtype=np.int64)
    owner = np.asarray(list(cell) + list(range(ncell)), np.int64)
    matrix = np.tile([1, 0, 0, 1], (n, 1)).astype(np.int64)
    for row, (c, a, m) in enumerate(zip(cell, angle, mirror)):
        if not 0 <= c < ncell:
            raise IndexError("variant cell outside bounds")
        if a == 0 and not m:
            ids[c] = row
        cosine, sine = ((1, 0), (0, 1), (-1, 0), (0, -1))[int(a // 90) % 4]
        sign = -1 if m else 1
        matrix[row] = cosine, -sine * sign, sine, cosine * sign
    for c, dest in enumerate(ids):
        if _integer(boxes[0][c]):
            has[dest] = 1
            for col, side in zip(coords, boxes[1:]):
                col[dest] = _integer(side[c])
    return (*coords, has, ids, owner, *matrix.T)


def _same(got, want):
    if isinstance(want, tuple):
        assert isinstance(got, tuple) and len(got) == len(want)
        for actual, expected in zip(got, want):
            _same(actual, expected)
    elif isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.flags.writeable and got.flags.c_contiguous and not got.flags.owndata
        np.testing.assert_array_equal(got, want)
    else:
        assert type(got) is type(want) and got == want


def _compare(call, reference, *args):
    try:
        want = reference(*args)
    except (ValueError, TypeError, KeyError, OverflowError, IndexError) as err:
        with pytest.raises(type(err)) as caught:
            call(*args)
        assert type(caught.value) is type(err) and str(caught.value) == str(err)
    else:
        _same(call(*args), want)


class TensorInput:
    """Model the public cpu().numpy() input protocol."""

    def __init__(self, col):
        self.col = col

    def cpu(self):
        return self

    def numpy(self):
        return self.col


@pytest.mark.parametrize("dtype", KINDS)
def test_column_views_and_lifetime(dtype):
    col = np.arange(7).astype(dtype)
    for view in (col[:0], col[:1], col[::-2], np.broadcast_to(col[1], (4,))):
        _compare(_kernel.facade_column, _copy, TensorInput(view))
    rows = np.array([2, 0, 2], np.uint16)
    got = _kernel.facade_column(col, rows=rows)
    expected = _copy(col, rows=rows)
    col[...] = 0
    _same(got, expected)
    got[0] = 0
    expected[0] = 0
    _same(_kernel.facade_column(got, "float64", rows[::-1]), _copy(expected, "float64", rows[::-1]))


@pytest.mark.parametrize("kind", ["int16", "uint16", "int32", "uint32", "int64", "uint64", "float64"])
def test_foreign_order_strides(kind):
    dtype = np.dtype(kind).newbyteorder("S")
    values = np.arange(17).astype(dtype)
    for col in (values[::-2], np.broadcast_to(values[1:2], (4,)), values[:0]):
        _same(_kernel.facade_column(col), np.array(col, dtype=kind))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [0, 5])
def test_native_sequence_and_gather_then_export(kind, n):
    src = _kernel.facade_sequence(n, kind, 0, True, _native=True)
    expected = _sequence(n, kind, increment=True)
    indices = np.array([n - 1, 0, n - 1] if n else [], dtype=np.int64)
    ids = _kernel.facade_column(indices, _native=True)
    gathered = _kernel.facade_column(src, rows=ids, _native=True)
    want = _copy(expected, rows=indices)
    del src, ids
    view = gathered.export()
    _same(view, want)
    if n:
        view[1] = 1
        want[1] = 1
    _same(_kernel.facade_column(gathered), want)
    del gathered
    _same(view, want)


@pytest.mark.parametrize("value,dtype,rows", [
    ([I32.min, I32.max], "int32", None), ([2, 3], "uint8", np.array([], np.int8)),
    (np.array([2**64 - 1], np.uint64), "float64", [0]),
    (np.array([2**64 - 1], np.uint64), None, [0, 0]),
    (np.array([2**64 - 1], np.uint64), "int32", [0]),
    ([300], "uint8", [0, 4]), ([300], "uint8", [-1, 0]),
    ([0.1], "int32", [0]), ([1], "int64", np.array([0.], np.float64)),
    ([1], "float32", [5]), ([1], "float32", [[2]]), ([[1]], "float32", [2]),
    ([3], "int32", np.array([2**63], np.uint64)), ([0], np.dtype("float32"), None),
    (np.array(["1"]), None, None), (np.zeros(1, np.float32), None, None),
])
def test_copy_and_gather_errors_in_argument_and_row_order(value, dtype, rows):
    _compare(_kernel.facade_column, _copy, value, dtype, rows)


@pytest.mark.parametrize("args", [
    (0,), (1, "int32", I32.min), (3, "int32", I32.max - 2, True), (5, "float64", -2, True),
    (4, "bool", -1, True), (2, "int64", I64.max, True), (2, "int32", I32.max, True),
    (-1, "int16"), (-1, "float32"), (1, "uint64", -1), (3, "int8", -130),
])
def test_sequences(args):
    _compare(_kernel.facade_sequence, _sequence, *args)


@pytest.mark.parametrize("sizes", [
    [], [0], np.array([3, 0, 2, 3], np.uint32)[::-1], [I32.max, 1], [-2, I64.max],
    [I64.max, 1, -1], [0.5], [[2]], np.array([2**63], np.uint64),
])
def test_offsets(sizes):
    _compare(_kernel.facade_offsets, _offsets, sizes)


@pytest.mark.parametrize("col", [
    [], [0], [I32.min, 0, I32.max, 0], [I32.max + 1], [I64.min, -1], [I64.max, 1],
    np.array([0, 2**63], np.uint64), [1.5], np.ones((2, 1), np.int16),
])
def test_reductions_and_fits(col):
    for unique in (False, True):
        _compare(_kernel.facade_reduce, _reduce, col, unique)
    for dtype in ("int32", "int64", "uint8", "float32"):
        _compare(_kernel.facade_fits, _fits, col, dtype)


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_facts_through_layer_command(width):
    ring = [(0, 0), (0, 9), (9, 9), (9, 0), (0, 0),
            (2, 2), (4, 2), (4, 4), (2, 4), (2, 2), (0, 0)]
    for rings in ([], [[]], [[(I32.min, I32.max)]], [[], ring, [(1, 1), (4, 3)], ring]):
        x = np.array([x for p in rings for x, _ in p], width)
        y = np.array([y for p in rings for _, y in p], width)
        sizes = np.array(list(map(len, rings)), np.uint32)
        _same(_facts_of_columns(x, y, sizes, None), _facts(x, y, sizes))


@pytest.mark.parametrize("args", [
    ([1], [], [-1]), (np.array([0], np.int32), [0], [-1]), ([1], [0], [-1]),
    ([0], [1], [0]), (["1"], [0], [-1]), ([[0]], [], [[1]]),
])
def test_polygon_refusals(args):
    _compare(_kernel.facade_polygon_facts, _facts, *args)


def _seed_args(ncell, cells, angles=None):
    n = len(cells)
    has = np.arange(ncell) % 2 == 0
    coords = np.arange(ncell, dtype=np.int32)
    boxes = (has, -10 - coords, coords, 4 + coords, 20 + coords)
    variants = dict(cell=np.array(cells, np.int32), angle=np.zeros(n) if angles is None else angles,
                    mag=np.ones(n), mirror=np.arange(n, dtype=np.uint32) % 3 == 1)
    return boxes, variants


@pytest.mark.parametrize("args", [
    (0, []), (1, [0]), (4, [0, 2, 0, 0, 1], [0., -90., 0., 90., 270.]),
    (1, [11], [45.]), (1, [2]), (1, [2], [np.nan]),
])
def test_seed_identity_fallback_order_and_matrix(args):
    boxes, variants = _seed_args(*args)
    _compare(_kernel.facade_cell_box_seed, _seed, boxes, variants)


def test_native_seed_and_polygon_results():
    boxes, variants = _seed_args(3, [0, 1, 1], [90., 0., 0.])
    sealed = tuple(_kernel.facade_column(side, _native=True) for side in boxes)
    raw = _kernel.facade_cell_box_seed(sealed, variants, _native=True)
    _same(tuple(handle.export() for handle in raw), _seed(boxes, variants))
    x, y, sizes = [0, 1, 0], [1, 0, 1], [3, 0]
    raw = _kernel.facade_polygon_facts(x, y, sizes, _native=True)
    _same(tuple(handle.export() for handle in raw), _facts(x, y, sizes))
    offsets = _kernel.facade_offsets(sizes, _native=True)
    assert _kernel.facade_reduce(offsets) == _reduce(_offsets(sizes))
    assert _kernel.facade_fits(offsets, "int32") == _fits(_offsets(sizes), "int32")


def test_seed_schema_errors():
    boxes, transforms = _seed_args(1, [3])
    _compare(_kernel.facade_cell_box_seed, _seed, boxes[:4], transforms)
    _compare(_kernel.facade_cell_box_seed, _seed, boxes[:4], {})
    _compare(_kernel.facade_cell_box_seed, _seed, ([[1]],), {})
    _compare(_kernel.facade_cell_box_seed, _seed, boxes, {**transforms, "mag": [1, 2]})


@pytest.mark.parametrize("has", [np.array([False, False]), np.array([False, True]), np.array([0., 1.])])
def test_only_active_box_coordinates_are_read(has):
    boxes, variants = _seed_args(2, [0, 1])
    high = np.full(2, 2**63, dtype=np.uint64)
    for sides in ((high, np.ones(2)), (np.ones(2), high)):
        _compare(_kernel.facade_cell_box_seed, _seed, (has, *sides, *boxes[3:]), variants)


def test_unaligned_i64_ring_facts():
    xy = np.ndarray(5, dtype=np.int64, buffer=bytearray(41), offset=1)
    xy[:] = [0, 3, 8, 3, 0]
    sizes = np.array([0, 5], np.int32)
    _compare(_kernel.facade_polygon_facts, _facts, xy, xy, sizes)


def test_core_pin_then_forget(tmp_path):
    path = tmp_path / "columns.gds"
    points = [(1, 3), (7, 3), (7, 8), (1, 8)]
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, points))))
    core = _core.Layout(str(path))
    layer = core.read_layer(1)
    x, y, sizes = (core._column_token(1, 0, k) for k in ("x", "y", "sizes"))
    _same(_kernel.facade_polygon_facts(x, y, sizes), _facts(layer.x, layer.y, layer.sizes))
    _same(_kernel.facade_offsets(sizes), _offsets(layer.sizes))
    copied = _kernel.facade_column(x)
    expected = _copy(layer.x)
    assert core._forget(1, 0, "polygon")
    with pytest.raises(RuntimeError) as caught:
        _kernel.facade_column(x, "float32", [[1]])
    assert type(caught.value) is RuntimeError
    assert str(caught.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
                                 "that is now released. Read it again to get a live layer.")
    _same(copied, expected)


def test_exported_coordinate_shape_is_observed_by_deferred_facts(tmp_path):
    path = tmp_path / "shape.gds"
    ring = [(1, 3), (7, 3), (7, 8), (1, 8)]
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, ring))))
    core = _core.Layout(str(path))
    layer = core.read_layer(1)
    x = layer.x
    set_header(x, shape=(1, x.size))
    with pytest.raises(TypeError) as caught:
        _ = layer.polygon_array.ortho
    assert str(caught.value) == "expected a one-dimensional numeric column"


@pytest.mark.parametrize("occupied,angle", [(False, 90.0), (True, 90.0), (True, 30.0)])
def test_layout_extent_uses_native_seed_through_sweep(tmp_path, monkeypatch, occupied, angle):
    from davinci.layout import Layout

    shape = [(2, 3), (2, 7), (10, 7), (10, 3)]
    label = (11, -5)
    content = (gds.boundary(1, 0, shape) + gds.text(2, 0, *label, "p")) if occupied else b""
    child = gds.structure("LEAF", content)
    top = gds.structure("TOP", gds.sref("LEAF", 100, -20, angle=angle))
    path = tmp_path / "rotated.gds"
    path.write_bytes(gds.library(child + top))
    layout = Layout(str(path))
    seed_call = _kernel.facade_cell_box_seed

    def check_seed(boxes, variants, **kwargs):
        assert all(isinstance(v, _kernel._PinnedColumn) for v in (*boxes, *variants.values()))
        result = seed_call(boxes, variants, **kwargs)
        assert all(isinstance(v, _kernel._PinnedColumn) for v in result)
        return result

    def unexpected(*args, **kwargs):
        raise AssertionError("the extent command must pass pins through the placement sweep")

    with monkeypatch.context() as patch:
        patch.setattr(_kernel, "facade_cell_box_seed", check_seed)
        for name in ("empty", "asarray", "ascontiguousarray"):
            patch.setattr(np, name, unexpected)
        result = layout._extent_from_cell_boxes()
    if angle != 90:
        assert result is False
    elif not occupied:
        assert result is None
    else:
        points = [(100 - y, -20 + x) for x, y in (*shape, label)]
        x, y = zip(*points)
        assert result == (min(x), min(y), max(x), max(y))
