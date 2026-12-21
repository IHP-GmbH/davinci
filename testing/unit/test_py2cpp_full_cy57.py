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
"""Differential tests for stored ring, grid and audit row columns."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import ceil, floor

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _pin(values):
    return kernel.facade_column(np.asarray(values).ravel(), _native=True)


def _equal(got, expected, native=False):
    if isinstance(expected, dict):
        assert list(got) == list(expected)
        for key, column in expected.items():
            _equal(got[key], column, native)
    elif isinstance(expected, tuple):
        assert type(got) is tuple and len(got) == len(expected)
        for column, ref in zip(got, expected):
            _equal(column, ref, native)
    elif isinstance(expected, np.ndarray):
        if native:
            got, expected = got.export(), expected.ravel()
        np.testing.assert_array_equal(got, expected, strict=True)
    else:
        assert type(got) is type(expected) and got == expected


def _refusal(cls, message, fn, *args):
    with pytest.raises(cls) as exc:
        fn(*args)
    assert type(exc.value) is cls and str(exc.value) == message


def _rings(boxes):
    b = np.asarray(boxes, np.int64).reshape(-1, 4)
    return b[:, [0, 0, 2, 2]].ravel(), b[:, [1, 3, 3, 1]].ravel(), np.full(len(b), 4, np.int64)


def _parts(x, y, sizes):
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    return [list(zip(x[start:start+size].tolist(), y[start:start+size].tolist())) for start, size in zip(starts, sizes)]


def _bounds(x, y, sizes, cover):
    rings = _parts(x, y, sizes)
    if not cover:
        boxes = [(min(xs), min(ys), max(xs), max(ys)) for xs, ys in map(lambda r: zip(*r), rings)]
        return np.array(boxes, np.int64).reshape(-1, 4)
    edges = [sorted([a, b], key=lambda pt: pt[1]) for ring in rings for a, b in zip(ring, ring[1:]+ring[:1])
             if a[1] != b[1]]
    levels = sorted(set(y.tolist()))
    boxes = []
    for low, high in zip(levels[:-1], levels[1:]):
        crossings = []
        for (x0, y0), (x1, y1) in edges:
            if y0 <= low < high <= y1:
                cuts = [x0 + Fraction((x1-x0)*(v-y0), y1-y0) for v in (low, high)]
                crossings.append(cuts)
        crossings.sort(key=sum)
        for left, right in zip(crossings[::2], crossings[1::2]):
            boxes.append((floor(min(left)), low, ceil(max(right)), high))
    return np.asarray(boxes, np.int64).reshape(-1, 4)


def _tiles(boxes, xs, ys, halo):
    ids, off = [], [0]
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            ids.extend(i for i, (x, y, u, v) in enumerate(boxes)
                       if x <= b+halo and u >= a-halo and y <= d+halo and v >= c-halo)
            off.append(len(ids))
    return np.array(off, np.int64), np.array(ids, np.int64)


def _reached(boxes, tile, halo, grow, cell_halos, grid):
    a, b, c, d = (int(v) + sign*halo for v, sign in zip(tile, (-1, -1, 1, 1)))
    side = max(1, cell_halos*halo, (c-a+grid)//grid, (d-b+grid)//grid)
    paint = np.zeros(((d-b)//side+1, (c-a)//side+1), bool)
    for x, y, u, v in boxes.tolist():
        left, right = max(a, x-grow), min(c, u+grow)
        low, high = max(b, y-grow), min(d, v+grow)
        if left <= right and low <= high:
            paint[(low-b)//side:(high-b)//side+1, (left-a)//side:(right-a)//side+1] = True
    if paint.all():
        return np.array([[a, b, c, d]], np.int64)
    out = []
    for iy, row in enumerate(paint):
        changes = np.flatnonzero(np.diff(np.r_[False, row, False]))
        out.extend((a+i*side, b+iy*side, min(a+j*side, c), min(b+(iy+1)*side, d))
                   for i, j in changes.reshape(-1, 2))
    return np.array(out, np.int64).reshape(-1, 4)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("boxes", [[], [[-2**31, 0, 2**31-1, 5]], [[-4, -2, 6, 4], [0, 0, 2, 1]],
                                   [[1, 1, 3, 4]] * 2, [[-1, -2, 9, 10]]])
def test_box_roundtrip_and_grid(boxes, native):
    boxes = np.array(boxes, np.int32).reshape(-1, 4)
    arg = _pin(boxes) if native else boxes
    x, y, sizes = _rings(boxes)
    rings = kernel.p7_box_rings(arg, _native=native)
    _equal(rings, (x, y, sizes), native)
    for cover in (False, True):
        _equal(kernel.p7_ring_boxes(*rings, cover, _native=native), _bounds(x, y, sizes, cover), native)
    xs, ys, tile = [-4, 0, 0, 8], [-2, 2, 9], [-3, 0, 7, 9]
    _equal(kernel.p7_boxes_by_tile(arg, xs, ys, 1, _native=native), _tiles(boxes.tolist(), xs, ys, 1), native)
    _equal(kernel.p7_reached_cells(arg, tile, 1, 0, 2, 6, _native=native),
           _reached(boxes, tile, 1, 0, 2, 6), native)


def test_fractional_slab_endpoints_and_winding():
    x = np.array([-9, 4, 7, -1, 1, 0], dtype=">i4")
    y = np.array([0, 0, 9, 2, 2, 4], np.int32)
    s = np.array([3, 3], np.uint32)
    _equal(kernel.p7_ring_boxes(x, y, s, True), _bounds(x, y, s, True))


def _gather(table, rows):
    rows = np.asarray(rows, np.int64)
    result = {}
    for key in ("x", "y"):
        source = table[key]
        parts = [source[f:f+n] for f, n in zip(table["starts"][rows], table["sizes"][rows])]
        dtype = np.int64 if table["x"].dtype == np.int64 else np.int32
        result[key] = np.asarray([v for part in parts for v in part], dtype=dtype)
    sizes = table["sizes"][rows].astype(np.int64)
    result.update(sizes=sizes, starts=np.cumsum(sizes)-sizes, cell=table["cell"][rows].astype(np.int64),
                  owner=table["owner"][rows].astype(np.int64))
    return result


@pytest.mark.parametrize("dtype", [np.int32, np.int64, ">i8"])
@pytest.mark.parametrize("rows", [[], [2], [2, 0, 2, 1]])
def test_gather_holes_mixed_widths_and_sparse_starts(dtype, rows):
    x, y, _ = _rings([[-2**31, 2, -2**31+20, 25], [-2**31+3, 5, -2**31+8, 12]])
    x[4:], y[4:] = x[4:][::-1].copy(), y[4:][::-1].copy()
    table = dict(x=x.astype(dtype), y=y.astype(np.int16), sizes=np.array([4, 0, 4], np.uint32),
                 starts=np.array([0, 8, 4], np.int16), cell=np.array([1, 0, 1]), owner=np.array([-1, -1, 0]))
    _equal(kernel.p7_gather(table, rows), _gather(table, rows))
    if np.dtype(dtype).isnative:
        _equal(kernel.p7_gather({k: _pin(v) for k, v in table.items()}, _pin(np.array(rows, np.int64)),
                                _native=True), _gather(table, rows), True)


def _audit(boxes, cells=None):
    fields = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    h = dict.fromkeys(fields.split(), ()) | {"cell_count": 2, "tops": [0]}
    x, y, sizes = _rings(boxes)
    if cells is None:
        cells = np.zeros(len(sizes), np.int64)
    audit = kernel.HierMergeAudit(h, dict(x=x, y=y, sizes=sizes, cell=cells), threads=1)
    return audit, kernel.P7Rows(audit, _pin(cells))


@pytest.mark.parametrize("boxes,rows", [([], []), ([[0, 0, 4, 2]], [0]), ([[0, 0, 4, 2]]*2, [1, 1, 0])])
def test_audit_membership_measures_and_counts(boxes, rows):
    b = np.asarray(boxes, np.int64).reshape(-1, 4)
    audit, consumer = _audit(b)
    audit.release_index()
    del audit
    rows = np.asarray(rows, np.int64)
    ids = _pin(rows)
    _equal(consumer.clean(_native=True), np.arange(len(b), dtype=np.int64), True)
    _equal(consumer.clean(True), np.empty(0, np.int64))
    _equal(consumer.present(ids, _native=True), rows, True)
    _equal(consumer.mask(ids, _native=True), np.isin(np.arange(len(b)), rows), True)
    dims = b[rows, 2:]-b[rows, :2]
    _equal(consumer.measures(ids, _native=True), (dims[:, 0], dims[:, 1]), True)
    _equal(consumer.images(ids), len(rows))
    _equal(consumer.has_images(ids), bool(len(rows)))


def test_release_racing_box_reads():
    b = np.array([[0, 0, 3, 8], [25, 0, 28, 8]], np.int64)
    audit, consumer = _audit(b)
    ids = _pin(np.zeros(65536, np.int64))
    with ThreadPoolExecutor(2) as pool:
        for _ in range(8):
            audit.image_box()
            future = pool.submit(consumer.measures, ids, _native=True)
            audit.release_index()
            got = future.result()
            _equal(got, (np.full(len(ids), 3, np.int64), np.full(len(ids), 8, np.int64)), True)


def test_first_input_refusals():
    audit, consumer = _audit([[0, 0, 1, 1]])
    _refusal(ValueError, "hier column must be one-dimensional", kernel.P7Rows, None, [[0]])
    _refusal(TypeError, "audit must be a HierMergeAudit", kernel.P7Rows, None, [])
    _refusal(ValueError, "hier rows: cell count differs from audit", kernel.P7Rows, audit, [-1, 0])
    _refusal(ValueError, "hier rows: cell outside audit", kernel.P7Rows, audit, [-1])
    for fn in (consumer.present, consumer.measures, consumer.mask, consumer.images, consumer.has_images):
        _refusal(IndexError, "hier rows: row outside audit", fn, [1])
    _refusal(ValueError, "hier boxes must have four columns", kernel.p7_boxes_by_tile, [1], [[1]], [], 0)
    _refusal(ValueError, "tile borders must be sorted and nonempty", kernel.p7_boxes_by_tile, [[0]*4], [], [0], 0)
    _refusal(ValueError, "tile must have four coordinates", kernel.p7_reached_cells, [[0]*4], [], -1, 0, 0, 0)
    _refusal(ValueError, "hier column must be one-dimensional", kernel.p7_ring_boxes, [1], [], [[-1]])
    _refusal(ValueError, "ring x/y counts differ", kernel.p7_ring_boxes, [1], [], [-1])
    _refusal(ValueError, "ring stream: invalid size", kernel.p7_ring_boxes, [1], [2], [-1])
    t = dict(x=[0], y=[0], sizes=[2], starts=[0], cell=[0], owner=[-1])
    _refusal(IndexError, "ring outside vertices", kernel.p7_gather, t, [0, -1])
    _refusal(IndexError, "ring outside table", kernel.p7_gather, t, [-1, 0])
    _refusal(KeyError, "'sizes'", kernel.p7_gather, {"x": [], "y": [1]}, [[1]])


def test_unaligned_coordinate_observes_later_converter_write():
    x = np.ndarray(3, dtype=np.int64, buffer=bytearray(25), offset=1)
    x[:] = [1, 3, 2]

    class Sizes:
        def __array__(self, dtype=None, copy=None):
            x[:] += 20
            return np.array([3], dtype=dtype)

    y = np.array([1, 4, 2], np.int32)
    _equal(kernel.p7_ring_boxes(x, y, Sizes()), _bounds(x, y, np.array([3]), False))


def test_core_read_tokens_promotion_release_and_box_rings(tmp_path):
    from test_py2cpp_full_f0 import _open, STALE

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    x, y, sizes = (np.array(col) for col in (layer.x, layer.y, layer.sizes))
    expected = _bounds(x, y, sizes, False)
    pins = [layout._column_token(1, 0, k) for k in ("x", "y", "sizes")]
    boxes = kernel.p7_ring_boxes(*pins, _native=True)
    layout.read_layer(2)
    wide = [layout._column_token(1, 0, k) for k in ("x", "y", "sizes")]
    _equal(kernel.p7_ring_boxes(*wide, _native=True), expected, True)
    assert layout._forget(1, 0, "polygon")
    _refusal(RuntimeError, STALE, kernel.p7_ring_boxes, pins[0], [[0]], [-1])
    _equal(kernel.p7_box_rings(boxes, _native=True), _rings(expected), True)


def test_disconnected_cell_and_dirty_zero_area_row():
    boxes = [[-20, 0, -10, 5], [100, 0, 105, 5], [0, 0, 0, 10]]
    cells = np.array([0, 1, 0], np.int32)
    _, consumer = _audit(boxes, cells)
    ids = np.array([2, 1, 0, 1, 0], np.int64)
    area = np.prod(np.array(boxes)[:, 2:]-np.array(boxes)[:, :2], axis=1)
    _equal(consumer.present(ids), ids[area[ids] > 0])
    _equal(consumer.clean(True), np.flatnonzero(area == 0).astype(np.int64))
    _equal(consumer.images(ids), int(np.count_nonzero(cells[ids] == 0)))
    _equal(consumer.has_images([1]), False)


def test_row_owner_retains_the_public_audit_handle():
    class Audit(kernel.HierMergeAudit):
        pass

    fields = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    hier = dict.fromkeys(fields.split(), ()) | dict(cell_count=1, tops=[0])
    x, y, sizes = _rings([[1, 2, 4, 7]])
    audit = Audit(hier, dict(x=x, y=y, sizes=sizes, cell=[0]), threads=1)
    ref = weakref.ref(audit)
    rows = kernel.P7Rows(audit, [0])
    del audit
    gc.collect()
    assert ref() is not None and rows.images([0]) == 1
    del rows
    gc.collect()
    assert ref() is None
