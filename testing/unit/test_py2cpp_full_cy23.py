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
"""Differential tests for the CPU frame, extension and ring stream interfaces."""

from collections import Counter
from math import isqrt

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
I32 = np.iinfo(np.int32)
I64 = np.iinfo(np.int64)
L_SHAPE = [(0, 0), (0, 30), (30, 30), (30, 10), (10, 10), (10, 0)]


@pytest.fixture(autouse=True)
def cpu():
    previous = settings.device
    try:
        settings.device = "cpu"
        yield
    finally:
        settings.device = previous


def _same(got, want):
    if isinstance(want, tuple):
        assert type(got) is tuple and len(got) == len(want)
        for value, expected in zip(got, want):
            _same(value, expected)
    elif isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray) and got.dtype == want.dtype
        assert got.flags.c_contiguous and got.flags.writeable
        np.testing.assert_array_equal(got, want)
    else:
        assert type(got) is type(want) and got == want


def _compare(command, reference, *args):
    try:
        want = reference(*args)
    except (TypeError, ValueError, OverflowError) as expected:
        with pytest.raises(type(expected)) as error:
            command(*args)
        assert type(error.value) is type(expected) and str(error.value) == str(expected)
    else:
        _same(command(*args), want)


def _require_column(a, writable=False):
    if writable and not a.flags.writeable:
        raise ValueError("buffer source array is read-only")
    if a.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {a.ndim})")


def _rings(rows, dtype):
    points = [p for row in rows for p in row]
    x = np.asarray([p[0] for p in points], dtype)
    y = np.asarray([p[1] for p in points], dtype)
    return x, y, np.asarray([len(row) for row in rows], np.int64)


def _area2(ring):
    return sum(a * d - b * c for (a, b), (c, d) in zip(ring, ring[1:] + ring[:1]))


def _corner_ref(key, x, y, sizes, frames, angles, half=1):
    """Each fixture frame contains one simple polygon, optionally repeated."""
    if half < 0 or half > (1 << 40):
        raise ValueError(f"corner_marks_per_frame: half {half} is outside 0 .. 2**40")
    wanted = set()
    for angle in angles:
        if float(angle) not in range(-180, 181, 45):
            raise ValueError(f"corner_marks_per_frame: {angle} is not an exact turn")
        wanted.add(float(angle))
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    sizes, frames = (np.ascontiguousarray(col, np.int64) for col in (sizes, frames))
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("corner_marks_per_frame: x and y must be int32 or int64, one width")
    if x.shape[0] != y.shape[0] or sizes.shape[0] != frames.shape[0]:
        raise ValueError("corner_marks_per_frame: columns of two lengths")
    if (sizes < 0).any() or int(sizes.sum()) != len(x):
        raise ValueError("corner_marks_per_frame: the sizes do not tile the vertices")
    if len(sizes):
        for col in (sizes, frames, x, y):
            _require_column(col)
    rings, frame_ids, at = [], [], 0
    by_frame = {}
    for frame, n in zip(frames, sizes):
        row = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        at += n
        if any(abs(value) > 2**60 for p in row for value in p):
            raise OverflowError("bridge: a ring coordinate is beyond +-2^60, the geometry core's range")
        if row:
            assert by_frame.setdefault(frame, row) == row
    for frame, row in sorted(by_frame.items()):
        if _area2(row) > 0:
            row = row[::-1]
        marked = _corner_centers(row, wanted)
        if len(marked) > 1:
            # A lone rectangle visits its vertices in the merge's counter-clockwise order.
            assert len(row) == len(marked) == 4
            marked.reverse()
        for a, b in marked:
            if half:
                rings.append([(a - half, b - half), (a - half, b + half),
                              (a + half, b + half), (a + half, b - half)])
                frame_ids.append(frame)
    return _rings(rings, np.int64), np.asarray(frame_ids, np.int64), 0


def _corner_centers(row, wanted):
    marked = []
    for i, (x, y) in enumerate(row):
        prev, nxt = row[i - 1], row[(i + 1) % len(row)]
        dx, dy = x - prev[0], y - prev[1]
        ex, ey = nxt[0] - x, nxt[1] - y
        cross, dot = dx * ey - dy * ex, dx * ex + dy * ey
        if cross == 0:
            keep = dot < 0 and bool(wanted & {-180, 180})
        elif dot == 0 or abs(cross) == abs(dot):
            angle = 90 if dot == 0 else (45 if dot > 0 else 135)
            keep = (angle if cross > 0 else -angle) in wanted
        else:
            keep = False
        if keep:
            marked.append((x, y))
    return marked


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("half", [0, 1, 1 << 40])
def test_corner_mark_stream_order(dtype, half):
    near_limit = [(I32.max - x, I32.min + y) for x, y in L_SHAPE]
    x, y, sizes = _rings([near_limit, L_SHAPE, near_limit], dtype)
    x.flags.writeable = False
    _compare(_kernel.corner_marks_per_frame, _corner_ref,
             1 << 16, x, y, sizes.astype(np.uint32), [11, -3, 11], [90, 90.0], half)


def test_diagonal_corner_and_empty_gather():
    # The unique right angle of a sloped triangle is at (10, 10).
    xy = _rings([[(0, 0), (10, 10), (20, 0)]], np.int64)
    _compare(_kernel.corner_marks_per_frame, _corner_ref, 0, *xy, [5], [-90])
    _compare(_kernel.corner_marks_per_frame, _corner_ref, 0, *xy, [5], [])
    for size in ([3.75], ["3"], np.array(["3"], object)):
        _compare(_kernel.corner_marks_per_frame, _corner_ref, 0, *xy[:2], size, [5], [-90])
    empty = _rings([], np.int32)
    want = _corner_ref(0, *empty, [], [])
    answer = _kernel.corner_marks_per_frame(0, *empty, [], [])
    _same(answer, want)
    assert len({id(col) for col in (*answer[0], answer[1])}) == 4
    _same(_kernel.corner_marks_per_frame(0, *empty[:2], [0], [9], []), want)


def test_rectangular_corner_order():
    row = [(11, 29), (11, 4), (-7, 4), (-7, 29)]
    _compare(_kernel.corner_marks_per_frame, _corner_ref, 0, *_rings([row], np.int32), [31], [-90])


def test_hole_corners_of_four_joined_bars():
    def box(left, bottom, right, top):
        return [(left, bottom), (left, top), (right, top), (right, bottom)]

    bars = [box(0, 0, 40, 10), box(0, 30, 40, 40), box(0, 10, 10, 30), box(30, 10, 40, 30)]
    (x, y, sizes), frame, code = _kernel.corner_marks_per_frame(0, *_rings(bars, np.int32), [9] * 4, [90])
    _same((sizes, frame, code), (np.full(4, 4, np.int64), np.full(4, 9, np.int64), 0))
    assert x.dtype == y.dtype == np.int64
    markers = sorted(list(zip(px, py)) for px, py in zip(x.reshape(-1, 4).tolist(), y.reshape(-1, 4).tolist()))
    expected = [box(a - 1, b - 1, a + 1, b + 1) for a in (10, 30) for b in (10, 30)]
    assert markers == sorted(expected)


def _round_component(value, length):
    magnitude = (2 * abs(value) + length) // (2 * length)
    return -magnitude if value < 0 else magnitude


def _outside(values, limits):
    return any(v < limits.min or v > limits.max for v in values)


def _extension_corners(edge, values, limits):
    x1, y1, x2, y2 = map(int, edge)
    dx, dy = x2 - x1, y2 - y1
    if _outside([dx, dy], limits) or max(abs(dx), abs(dy)) > 1 << 31:
        return None
    if not (dx or dy):
        dx = 1
    length = max(1, isqrt(dx * dx + dy * dy))
    products = [(d * dx, d * dy) for d in values]
    if any(_outside(pair, I64) for pair in products):
        return None
    components = [(_round_component(a, length), _round_component(b, length)) for a, b in products]
    if any(_outside(pair, limits) for pair in components):
        return None
    (bx, by), (fx, fy), (ox, oy), (ix, iy) = components
    offsets = [(-bx - oy, -by + ox), (fx - oy, fy + ox), (fx + iy, fy - ix), (-bx + iy, -by - ix)]
    if any(_outside(pair, limits) for pair in offsets):
        return None
    corners = [(x + a, y + b) for (x, y), (a, b) in zip([(x1, y1), (x2, y2), (x2, y2), (x1, y1)], offsets)]
    return None if any(_outside(pair, limits) for pair in corners) else corners


def _extend_ref(x1, y1, x2, y2, before, after, outside, inside, threads=0):
    cols = [np.ascontiguousarray(col) for col in (x1, y1, x2, y2)]
    dtype = cols[0].dtype
    if dtype not in (np.int32, np.int64) or any(c.dtype != dtype for c in cols):
        raise TypeError("extend_edges: endpoints must be int32 or int64, one width")
    rows = []
    if cols[0].shape[0]:
        for col in cols:
            _require_column(col, writable=True)
        for edge in zip(*cols):
            corners = _extension_corners(edge, (before, after, outside, inside), np.iinfo(dtype))
            if corners is None:
                return None
            rows.append(corners)
    return _rings(rows, dtype)[:2]


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("edges", [
    [], [(4, 5, 4, 5)], [(0, 1, -6, 5)] * 2, [(0, 2, 11, 14), (0, 2, -11, -10), (7, 20, 7, 10)],
    [(I32.max - 1, 4, I32.max - 1, 8)], [(I32.min, 3, I32.max, 4)],
])
@pytest.mark.parametrize("values", [(2, 7, -3, 4), (0, 0, 0, 0)])
def test_extend_corners(dtype, edges, values):
    cols = np.array(edges, dtype=dtype).reshape(-1, 4).T
    _compare(_kernel.extend_edges, _extend_ref, *cols, *values, 1)


def _tidy_row(row, dtype, compress, orient):
    if row and compress:
        points = np.asarray(row, dtype=dtype)
        back = (points - np.roll(points, 1, axis=0)).astype(np.int64)
        fore = np.roll(back, -1, axis=0)
        cross = back[:, 0] * fore[:, 1] - back[:, 1] * fore[:, 0]
        dot = back[:, 0] * fore[:, 0] + back[:, 1] * fore[:, 1]
        counts = Counter(row)
        kept = [p for p, straight in zip(row, (cross == 0) & (dot > 0)) if not straight or counts[p] > 1]
        if len(kept) >= 3:
            row = kept
    return row[::-1] if orient and _area2(row) > 0 else row


def _tidy_ref(x, y, sizes, compress=True, orient=True, threads=0):
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    sizes = np.ascontiguousarray(sizes, np.int64)
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("tidy_rings: x and y must be int32 or int64, one width")
    if int(sizes.sum()) != x.shape[0] or x.shape[0] != y.shape[0]:
        raise ValueError("tidy_rings: the sizes must add up to the vertices")
    for col in (sizes, x, y):
        _require_column(col, writable=True)
    at, rows = 0, []
    for n in sizes:
        row = list(zip(x[at:at + n].tolist(), y[at:at + n].tolist()))
        rows.append(_tidy_row(row, x.dtype, compress, orient))
        at += n
    return _rings(rows, x.dtype)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("compress,orient", [(False, False), (False, True), (True, False), (True, True)])
def test_tidy_keyhole_and_wrapping_differences(dtype, compress, orient):
    keyhole = [(0, 0), (20, 0), (20, 20), (0, 20), (0, 5), (4, 5),
               (4, 12), (8, 12), (8, 5), (4, 5), (0, 5)]
    rows = [[], keyhole, [(1, 1)], [(I32.min, 1), (0, 1), (I32.max, 1), (I32.max, 3)], keyhole[::-1]]
    _compare(_kernel.tidy_rings, _tidy_ref, *_rings(rows, dtype), compress, orient, 1)
    _compare(_kernel.tidy_rings, _tidy_ref, *_rings([], dtype), compress, orient, 1)


@pytest.mark.parametrize("x,y,sizes,frame,angles,half", [
    (np.ones(3, "i4"), np.ones(2, "i8"), [-2], [], [31], -1),
    (np.ones(3, "i4"), np.ones(2, "i8"), [-2], [], [31], 0),
    (np.ones(3, "i4"), np.ones(2, "i8"), [-2], [], [], 0),
    (np.ones(3, "i4"), np.ones(2, "i4"), [-2], [], [], 1),
    (np.ones(3, "i4"), np.ones(3, "i4"), [-1, 4], [1, 2], [], 1),
    (np.ones((1, 2), "i4"), np.ones((1, 2), "i4"), [[5]], [1], [], 1),
    (np.ones((1, 2), "i4"), np.ones((1, 2), "i4"), [[1]], [1], [], 1),
    (np.ones(2, "i8") * (2**60 + 1), np.ones(2, "i8"), [2], [1], [], 1),
])
def test_corner_first_error(x, y, sizes, frame, angles, half):
    _compare(_kernel.corner_marks_per_frame, _corner_ref, 0, x, y, sizes, frame, angles, half)


def test_tidy_and_extension_first_error():
    x = np.ones((1, 2), np.int32)
    y = np.ones(3, np.int64)
    _compare(_kernel.tidy_rings, _tidy_ref, x, y, [9])
    _compare(_kernel.tidy_rings, _tidy_ref, x, x, [[9]])
    _compare(_kernel.tidy_rings, _tidy_ref, x, x, [[1]])
    _compare(_kernel.extend_edges, _extend_ref, x, y, y, x, 1, 2, 3, 4)
    _compare(_kernel.extend_edges, _extend_ref, x, x, x, x, 1, 2, 3, 4)
    _compare(_kernel.extend_edges, _extend_ref, x[:0], x, x, x, 1, 2, 3, 4)
    y.flags.writeable = False
    _compare(_kernel.extend_edges, _extend_ref, y, y, y, y, 1, 2, 3, 4)
    _compare(_kernel.tidy_rings, _tidy_ref, y, y, [3])


@pytest.mark.parametrize("operation", ["tidy", "corner", "extend"])
@pytest.mark.parametrize("mutation", ["matrix", "scalar", "dtype"])
def test_later_converter_changes_an_earlier_contiguous_input(operation, mutation):
    def arguments():
        count = 1 if mutation == "scalar" else 3
        x = np.arange(count, dtype=np.int32)

        class Y:
            def __array__(self, dtype=None, copy=None):
                if mutation == "dtype":
                    set_header(x, dtype=np.float32)
                else:
                    set_header(x, shape=() if mutation == "scalar" else (count, 1))
                return np.arange(count, dtype=np.int32)

        if operation == "tidy":
            return x, Y(), [count]
        if operation == "corner":
            return 0, x, Y(), [count], [0], [90]
        return x, Y(), x, x, 1, 2, 3, 4

    command, reference = {"tidy": (_kernel.tidy_rings, _tidy_ref),
                          "corner": (_kernel.corner_marks_per_frame, _corner_ref),
                          "extend": (_kernel.extend_edges, _extend_ref)}[operation]
    with pytest.raises((ValueError, IndexError, TypeError)) as expected:
        reference(*arguments())
    with pytest.raises(type(expected.value)) as actual:
        command(*arguments())
    assert type(actual.value) is type(expected.value) and str(actual.value) == str(expected.value)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_frame_converter_observes_count_conversion(dtype):
    def arguments():
        x, y, counts = _rings([L_SHAPE], np.int32)
        counts = counts.astype(dtype)

        class Frames:
            def __array__(self, dtype=None, copy=None):
                counts[0] = 0
                return np.array([4], np.int64)

        return 0, x, y, counts, Frames(), [90]

    if dtype == np.int64:
        with pytest.raises(ValueError) as expected:
            _corner_ref(*arguments())
        with pytest.raises(ValueError) as actual:
            _kernel.corner_marks_per_frame(*arguments())
        assert type(actual.value) is type(expected.value) and str(actual.value) == str(expected.value)
    else:
        _same(_kernel.corner_marks_per_frame(*arguments()), _corner_ref(*arguments()))


def test_layout_columns_pinned_and_exported(tmp_path):
    path = tmp_path / "corner-stream.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, L_SHAPE))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1, 0)
    x, y, sizes = (layout._column_token(1, 0, name) for name in ("x", "y", "sizes"))
    frames = np.zeros(len(layer.sizes), np.int64)
    references = (_corner_ref(0, layer.x, layer.y, layer.sizes, frames, [90]),
                  _tidy_ref(layer.x, layer.y, layer.sizes),
                  _extend_ref(layer.x, layer.y, layer.x, layer.y, 1, 2, 3, 4))
    calls = [(lambda: _kernel.corner_marks_per_frame(0, x, y, sizes, frames, [90])),
             (lambda: _kernel.tidy_rings(x, y, sizes)),
             (lambda: _kernel.extend_edges(x, y, x, y, 1, 2, 3, 4))]
    got = tuple(call() for call in calls)
    assert layout._forget(1, 0, "polygon")
    for call in calls:
        with pytest.raises(RuntimeError) as error:
            call()
        assert type(error.value) is RuntimeError
        assert str(error.value) == ("layer 1/0 has been forgotten -- its arrays viewed engine memory that is "
                                    "now released. Read it again to get a live layer.")
    _same(got, references)


def test_extension_refuses_an_endpoint_column_shorter_than_the_first():
    a = np.array([0, 3, 6], np.int32)
    with pytest.raises(IndexError) as caught:
        _kernel.extend_edges(a, a[:2], a, a, 1, 2, 3, 4, 1)
    assert type(caught.value) is IndexError and str(caught.value) == "Out of bounds on buffer access (axis 0)"
    _compare(_kernel.extend_edges, _extend_ref, a[:2], a, a, a, 1, 2, 3, 4, 1)
