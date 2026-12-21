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
"""Tile streams, frame columns, signed regions and deferred join lifetimes."""

import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import ceil, sqrt
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci._cppchecks import plan_distance_check
from davinci.settings import settings
from test_py2cpp_full_cy57 import _audit, _equal, _pin, _refusal
from _deliberate import set_header

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _ring(box, dtype=np.int32):
    x0, y0, x1, y1 = box
    return np.array([x0, x0, x1, x1], dtype), np.array([y0, y1, y1, y0], dtype)


def _region(box):
    return kernel.Region.from_rings(0, *_ring(box), [4])


def _touch(boxes, bounds):
    return ((boxes[:, 0] <= bounds[2]) & (boxes[:, 1] <= bounds[3])
            & (boxes[:, 2] >= bounds[0]) & (boxes[:, 3] >= bounds[1]))


def _tiles(boxes, partners, cap, keep):
    low, high = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)+1
    width, height = high-low
    target = max(1, ceil(2*len(boxes)/cap))
    nx = min(target, max(1, round(sqrt(target*width/height))))
    ny = ceil(target/nx)
    xs, ys = low[0]+width*np.arange(nx+1)//nx, low[1]+height*np.arange(ny+1)//ny
    stack = [(a, b, c, d) for a, c in zip(xs, xs[1:]) for b, d in zip(ys, ys[1:]) if a < c and b < d]
    while stack:
        bounds = stack.pop()
        near = None if partners is None else np.flatnonzero(_touch(partners, bounds))
        if near is not None and not len(near):
            continue
        found = boxes[_touch(boxes, bounds) & keep]
        a, b, c, d = bounds
        if len(found) > cap and max(c-a, d-b) > 2:
            if c-a >= d-b:
                mid = (a+c)//2
                stack.extend(((a, b, mid, d), (mid, b, c, d)))
            else:
                mid = (b+d)//2
                stack.extend(((a, b, c, mid), (a, mid, c, d)))
        elif len(found):
            yield tuple(map(int, bounds)), found, near


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("partners", [None, [], [[4, 0, 5, 1], [8, 0, 9, 1]]])
@pytest.mark.parametrize("cap", [1, 3])
def test_interrupt_cursor_and_gather_remaining(cap, partners, native):
    boxes = np.array([[0, 0, 1, 1], [4, 0, 5, 1], [8, 0, 9, 1]], np.int64)
    boxes[:, (0, 2)] += 2**31-12
    keep = np.ones(len(boxes), bool)
    if partners is not None:
        partners = np.asarray(partners, np.int64).reshape(-1, 4)
        partners[:, (0, 2)] += 2**31-12
    expected = list(_tiles(boxes, partners, cap, keep))
    audit, rows = _audit(boxes)
    p = _pin(partners) if native and partners is not None else partners
    cursor = kernel.P7TileCursor(audit, _pin(keep) if native else keep, len(boxes), 0, p, cap=cap, _native=native)
    audit.release_index()
    del rows, audit, p
    keep[:] = False
    if partners is not None:
        partners.fill(0)
    if expected:
        tile, held, near = next(cursor)
        _equal(tile, expected[0][0])
        _equal(held, expected[0][1], native)
        _equal(near, expected[0][2], native)
    remaining = [tuple(b) for _, batch, _ in expected[1:] for b in batch]
    _equal(cursor.gather(), np.asarray(sorted(set(remaining)), np.int64).reshape(-1, 4), native)
    with pytest.raises(StopIteration):
        next(cursor)
    del cursor
    if expected:
        _equal(held, expected[0][1], native)


@pytest.mark.parametrize("native", [False, True])
def test_tile_check_order_and_directed_pair(native):
    box = (0, 0, 10, 10)
    partner_box = (12, 0, 20, 10)
    audit, _ = _audit([box])
    cursor = kernel.P7TileCursor(audit, [1], 1, 16, _native=native)
    partner = _region(partner_box)
    plan = plan_distance_check(SimpleNamespace(_dbu=lambda: Fraction(1, 1)), "separation", (5,), {})
    _refusal(ValueError, "one partner box per polygon required", cursor.check, partner, 0, plan, True, 6, 6, 16, True)
    first, second, tiles = cursor.check(partner, 0, plan, False, 6, 6, 16, True)
    # The two facing vertical edges face opposite ways over their common projection.
    a = first.export().reshape(-1, 4) if native else first
    b = second.export().reshape(-1, 4) if native else second
    assert tiles == 1
    x1, x2 = box[2], partner_box[0]
    low, high = max(box[1], partner_box[1]), min(box[3], partner_box[3])
    assert a.shape == b.shape == (1, 4)
    _equal(a, np.array([[x1, high, x1, low]], np.int64))
    _equal(b, np.array([[x2, low, x2, high]], np.int64))
    _equal(cursor.check(partner, 0, plan, False, 6, 6, 16, True),
           (np.empty((0, 4), np.int64), np.empty((0, 4), np.int64), 0), native)


def _ccw(x, y, starts, sizes):
    flags = np.zeros(len(sizes), np.uint8)
    for r, (i, size) in enumerate(zip(starts, sizes)):
        if size:
            xx = (x[i:i+size] - x[i]).astype(np.float64)
            yy = (y[i:i+size] - y[i]).astype(np.float64)
            flags[r] = (xx*np.roll(yy, -1) - yy*np.roll(xx, -1)).sum() > 0
    return flags


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_ccw_limits_hole_empty_and_coordinate_ranges(dtype):
    x, y = _ring((-(2**31)+1, -7, 2**31-1, 3), dtype)
    x = np.r_[x, x[::-1]]
    y = np.r_[y, y[::-1]]
    start, sizes = np.array([0, 4, 8]), np.array([4, 4, 0], np.uint32)
    pins = tuple(map(_pin, (x, y, start, sizes)))
    _equal(kernel.p7_counter_clockwise(*pins, _native=True), _ccw(x, y, start, sizes), True)
    _equal(kernel.p7_counter_clockwise(x[:0], y[:0], [], []), np.array([], np.uint8))
    for lo, hi in ((-2**31, 2**31-1), (-7, 100)):
        assert kernel.p7_coordinates_fit(*pins[:2], lo, hi) == np.all((lo <= x) & (x <= hi) & (lo <= y) & (y <= hi))


def _check_ring(x, y, box, dtype):
    rx, ry = _ring(box, dtype)
    assert x.dtype == y.dtype == rx.dtype
    assert any(np.array_equal(np.roll(x, k), rx) and np.array_equal(np.roll(y, k), ry) for k in range(4))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_frame_merge_resolve_and_unchanged(native, dtype):
    boxes = [(0, 0, 20, 20), (10, 0, 30, 20), (-9, 4, -4, 9)]
    spans = [_ring(box, dtype) for box in boxes]
    x, y = (np.concatenate(axis) for axis in zip(*spans))
    sizes = np.full(3, 4, np.int16)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    owners = np.array([1, 1, 0], np.uint32)
    convert = _pin if native else np.asarray
    args = tuple(map(convert, (x, y, starts, sizes, owners)))
    ids = np.array([0, 1, 0], np.int64)
    cells = np.zeros(len(ids), np.int16)
    merged = kernel.p7_merge_frames(*args, convert(ids), convert(cells), 64, 1000, _native=native)
    merged = tuple(p.export() for p in merged) if native else merged
    union = (min(boxes[i][0] for i in ids), 0, max(boxes[i][2] for i in ids), 20)
    _check_ring(*merged[:2], union, np.int64)
    _equal(merged[2:], (np.array([4], np.int64), owners[:1], np.zeros(1, np.uint8)))
    assert kernel.p7_merge_frames(*args, [], [], 64, 0) is None
    assert kernel.p7_merge_frames(*args, ids, cells, 64, 1) is None
    chosen, mapping = np.array([False, True]), np.array([0, 1], np.int16)
    got = kernel.p7_resolve_frames(*args, convert(chosen), convert(mapping), 64, 1000, _native=native)
    got = tuple(p.export() for p in got) if native else got
    _equal(got[0][:len(x)], x)
    _equal(got[1][:len(y)], y)
    _check_ring(got[0][len(x):], got[1][len(y):], union, dtype)
    kept = np.flatnonzero(~chosen[mapping[owners]])
    _equal(got[2:], (np.r_[starts[kept], len(x)], np.array([4, 4], np.int64),
                     np.r_[owners[kept], owners[:1]], np.zeros(2, np.uint8)))
    assert kernel.p7_resolve_frames(*args, [False, False], mapping, 64, 1000) is None
    assert native or got[4].flags.owndata


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_later_converter_edits_unaligned_frame_coordinates(dtype):
    width = np.dtype(dtype).itemsize
    x = np.ndarray(4, dtype, buffer=bytearray(4*width+1), offset=1)
    x[:] = 0
    _, y = _ring((2, 3, 11, 12), dtype)

    class Picks:
        def __array__(self, dtype=None, copy=None):
            x[:] = [2, 2, 11, 11]
            return np.asarray([0], dtype=dtype)

    got = kernel.p7_merge_frames(x, y, [0], [4], [-1], Picks(), [0], 32, 1000)
    _check_ring(*got[:2], (2, 3, 11, 12), np.int64)
    _equal(got[3], np.array([2**32-1], np.uint32))


def test_frame_and_tile_first_errors():
    audit, _ = _audit([[0, 0, 2, 2]])
    _refusal(ValueError, "hier boxes must have four columns", kernel.P7TileCursor, audit, [], -1, -1, [[0]])
    _refusal(ValueError, "tile cursor: one keep value per row", kernel.P7TileCursor, audit, [], -1, -1)
    x = np.array([0], np.int32)
    _refusal(ValueError, "frame coordinate dimensions or widths differ", kernel._P7FrameInput, x, x.astype(np.int64), [], [[0]])
    _refusal(ValueError, "frame coordinates require int32 or int64", kernel._P7FrameInput, [1.], [2.], [[0]], [])
    _refusal(ValueError, "frame ring column counts differ", kernel._P7FrameInput, x, x, [0], [1], [])
    _refusal(ValueError, "one cell per picked frame ring required", kernel.p7_merge_frames, x, x, [-1], [1], [0],
             [9], [], 0, -1)
    _refusal(ValueError, "frame ring outside vertex columns", kernel.p7_merge_frames, x, x, [-1], [1], [0],
             [9], [0], 0, -1)
    _refusal(ValueError, "frame variant or cell outside mapping", kernel.p7_resolve_frames, x, x, [0], [1], [9],
             [], [], 0, -1)
    _refusal(ValueError, "coordinate columns differ", kernel.p7_coordinates_fit, [0], [], 7, -3)
    _refusal(ValueError, "invalid coordinate range", kernel.p7_coordinates_fit, [], [], 7, -3)


def test_native_join_lifetime_and_stream():
    boxes = np.array([[0, 0, 10, 10], [100, 0, 110, 10], [200, 0, 210, 10]], np.int64)
    partner_box = (11, 0, 20, 10)
    reach = 1
    audit, rows = _audit(boxes)
    partner = _region(partner_box)
    join = kernel.P7NearJoin(audit, _pin(np.ones(len(boxes), np.uint8)), len(boxes), partner, 0, reach, reach,
                             3, True, 8, 32, 32)
    del partner, rows, audit
    _refusal(ValueError, "hier column must be one-dimensional", join.add, [0], [], [[1]])
    _refusal(ValueError, "join coordinate columns differ", join.add, [0], [], [1])
    operand = (19, 2, 22, 7)
    # A nearby operand and a far operand increase the denominator independently.
    for box in (operand, (1000, 0, 1010, 10)):
        x, y = _ring(box)
        join.add(_pin(x), _pin(y), _pin([4]))
    reached = _touch(boxes, np.asarray(partner_box) + np.array([-reach, -reach, reach, reach]))
    assert join.prepare() == int(2*(reached.sum()+1) <= len(boxes)+2)
    selected, merged, images, operands = join.finish()
    assert (images, operands) == (int(reached.sum()), 1)
    assert selected.count() == merged.count() == int(reached.sum()+1)
    _refusal(ValueError, "join is not ready", join.finish)


def _window_reference(boxes, signs, origin, count, size, step):
    result = np.zeros(count, np.int64)
    for ix, iy in np.ndindex(tuple(count)):
        x = origin[0] + ix*step[0]
        y = origin[1] + iy*step[1]
        for (a, b, c, d), sign in zip(boxes, signs):
            w = max(0, min(x+size[0], c) - max(x, a))
            h = max(0, min(y+size[1], d) - max(y, b))
            result[ix, iy] += 2*sign*w*h
    return result


def test_signed_region_bundle_and_windows():
    boxes = [(0, 0, 10, 14), (4, 5, 7, 9), (-3, 0, 3, 8)]
    regions = list(map(_region, boxes))
    signs = [1, -1, 1]
    references = sys.getrefcount(regions[0])
    parts = kernel._P7SignedRegions(zip(regions, signs))
    assert sys.getrefcount(regions[0]) == references
    del regions
    grid = ((-4, -3), (5, 4), (6, 7), (4, 5))
    expected = _window_reference(boxes, signs, *grid)
    _equal(kernel.p7_signed_windows(parts, *grid), expected)
    _equal(kernel.p7_signed_windows(parts, *grid, _native=True), expected, True)
    assert kernel.p7_signed_area(parts) == sum(s*(c-a)*(d-b) for s, (a, b, c, d) in zip(signs, boxes))
    assert kernel.p7_signed_windows([], *grid) is None
    assert kernel.p7_signed_area([]) == 0


def test_signed_argument_error_order():
    region = _region((0, 0, 2, 2))

    def broken():
        yield (None, 1)
        raise LookupError("interrupted terms")

    _refusal(LookupError, "interrupted terms", kernel._P7SignedRegions, broken())
    _refusal(TypeError, "signed parts require region handles", kernel.p7_signed_windows, [(None, None)], (), (), (), ())
    parts = kernel._P7SignedRegions([(region, 3)])
    _refusal(IndexError, "tuple index out of range", kernel.p7_signed_windows, parts, (), (), (), ())
    _refusal(ValueError, "signed regions require a handle and a unit sign", kernel.p7_signed_windows,
             parts, (0, 0), (1, 1), (2, 2), (2, 2))


def test_core_columns_stay_live_during_frame_read(tmp_path):
    from test_py2cpp_full_f0 import _open, STALE

    layout = _open(tmp_path)
    layer = layout.read_layer(1)
    x, y, sizes = (np.array(a) for a in (layer.x, layer.y, layer.sizes))
    px, py = (layout._column_token(1, 0, name) for name in ("x", "y"))
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    layout.read_layer(2)

    class RingSizes:
        def __array__(self, dtype=None, copy=None):
            assert layout._forget(1, 0, "polygon")
            return np.asarray(sizes, dtype=dtype)

    result = kernel.p7_counter_clockwise(px, py, _pin(starts), RingSizes(), _native=True)
    del layer
    layout = None
    _equal(result, _ccw(x, y, starts, sizes), True)
    _refusal(RuntimeError, STALE, kernel.p7_counter_clockwise, px, py, [], [])


def test_sizes_converter_can_reshape_the_admitted_starts():
    x, y = _ring((1, 2, 3, 4), np.int64)
    starts = np.array([0], np.int64)

    class Sizes:
        def __array__(self, dtype=None, copy=None):
            set_header(starts, shape=(1, 1))
            return np.array([4], dtype=dtype)

    got = kernel.p7_merge_frames(x, y, starts, Sizes(), [1], [0], [3], 10, 100)
    _equal(got, (x, y, np.array([4], np.int64), np.array([1], np.uint32), np.zeros(1, np.uint8)))


def test_concurrent_next_preserves_pending_tiles():
    boxes = np.array([[0, 0, 1, 1], [4, 0, 5, 1], [8, 0, 9, 1]], np.int64)
    keep = np.ones(len(boxes), np.uint8)
    audit, _ = _audit(boxes)
    cursor = kernel.P7TileCursor(audit, _pin(keep), len(boxes), 0, cap=1, _native=True)
    expected = [tile for tile, _, _ in _tiles(boxes, None, 1, keep.astype(bool))]
    gate = Barrier(2)

    def step():
        gate.wait()
        try:
            return next(cursor)[0]
        except ValueError as error:
            assert type(error) is ValueError and str(error) == "tile cursor is already executing"
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(step) for _ in range(2)]
        emitted = [tile for call in calls if (tile := call.result()) is not None]
    remaining = [tile for tile, _, _ in cursor]
    assert sorted(emitted) == sorted(expected[:len(emitted)])
    assert remaining == expected[len(emitted):]


def test_empty_cursor_join_and_window_refusal():
    audit, _ = _audit([])
    keep = _pin(np.empty(0, np.uint8))
    region = kernel.Region.empty(0)
    cursor = kernel.P7TileCursor(audit, keep, 0, 0, _native=True)
    assert list(cursor) == []
    _equal(cursor.gather(), np.empty((0, 4), np.int64), True)
    join = kernel.P7NearJoin(audit, keep, 0, region, 0, 1, 1, 3, True, 8, 32, 32)
    join.add(keep, keep, keep)
    assert join.prepare() == 1
    picked, merged, images, operands = join.finish()
    assert picked.is_empty() and merged.is_empty() and images == operands == 0
    parts = kernel._P7SignedRegions([(region, 1)])
    assert kernel.p7_signed_windows(parts, (0, 0), (0, 1), (2, 2), (2, 2), _native=True) is None
