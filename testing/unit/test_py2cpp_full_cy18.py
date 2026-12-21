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
"""Frame-wise box sizing, ring gathering and the ordered stream admission contract."""

import numpy as np
import pytest

from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "threads", 1)


def integers(name, column):
    arr = np.asarray(column)
    if arr.ndim != 1:
        raise ValueError(f"ring stream: {name} must be 1-D, not {arr.ndim}-D")
    if arr.size and arr.dtype.kind not in "iu":
        raise TypeError(f"ring stream: {name} must hold integers, not {arr.dtype}")
    return arr


def admit(x, y, sizes, frame, mode):
    x = integers("x", x)
    y = integers("y", y)
    sizes = np.ascontiguousarray(integers("sizes", sizes), dtype=np.int64)
    frame = np.ascontiguousarray(integers("frame", frame), dtype=np.int64)
    if len(x) != len(y):
        raise ValueError(f"ring stream: x and y have {len(x)} and {len(y)} vertices")
    if len(frame) != len(sizes):
        raise ValueError(f"ring stream: {len(frame)} frames for {len(sizes)} rings")
    if x.size and x.dtype != y.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    if not 0 <= mode <= 4:
        raise ValueError("sized: unknown corner mode")
    used = 0
    for size in map(int, sizes):
        if size < 0 or size > len(x)-used:
            raise ValueError("sized per frame: the ring sizes overrun the vertex columns")
        used += size
    if used != len(x):
        raise ValueError("sized per frame: the ring sizes do not add up to the vertex count")
    return x, y, sizes, frame


def gather(answers):
    x, y, sizes, owners = [], [], [], []
    for frame, rings in answers:
        for ring in rings:
            x.extend(p[0] for p in ring)
            y.extend(p[1] for p in ring)
            sizes.append(len(ring))
            owners.append(frame)
    return tuple(np.array(col, np.int64) for col in (x, y, sizes)), np.array(owners, np.int64), 0


def ring(box):
    x0, y0, x1, y1 = box
    return [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]


def stream(boxes, width):
    points = np.array([point for box in boxes for point in ring(box)], width).reshape(-1, 2)
    return points[:, 0], points[:, 1], np.full(len(boxes), 4, np.uint32)


def model(boxes, frames, dx, dy):
    # Each fixture has one distinct rectangular union per frame.
    result = []
    for frame in sorted(set(frames)):
        if dx * dy < 0:
            return None, None, 1
        grouped = {b for b, f in zip(boxes, frames) if f == frame}
        assert len(grouped) == 1
        x0, y0, x1, y1 = grouped.pop()
        margin = 11*max(abs(dx), abs(dy)) + 2
        if min(x0, y0) < -2**31 + margin or max(x1, y1) > 2**31-1-margin:
            return None, None, 2
        grown = (x0-dx, y0-dy, x1+dx, y1+dy)
        survives = grown[0] < grown[2] and grown[1] < grown[3]
        result.append((frame, [ring(grown)] if survives else []))
    return gather(result)


def equal(got, expected, width, owned):
    stream, frame, why = got
    if expected[0] is None:
        assert got == expected
        return
    assert why == expected[2]
    for i, (a, b) in enumerate(zip((*stream, frame), (*expected[0], expected[1]))):
        if owned:
            assert isinstance(a, _kernel._PinnedColumn)
            a = a.export()
        assert a.dtype == (width if owned and i < 2 and width == np.int32 else np.int64)
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("width", [np.int16, np.int32, np.int64])
@pytest.mark.parametrize("dx,dy", [(1, 1), (2, 1), (-2, -2), (1, -1)])
@pytest.mark.parametrize("frames", [[], [-3], [5, -3, 5, 7, 5], [8]*17 + [-1] + [8]*17])
def test_sized_frames(width, dx, dy, frames):
    boxes = [(int(f)*10, -1, int(f)*10 + (3 if f == -3 else 8), 7) for f in frames]
    args = (*stream(boxes, width), np.asarray(frames, np.int16))
    expected = model(boxes, frames, dx, dy)
    for owned in (False, True):
        inputs = tuple(_kernel.facade_column(a, _native=True) for a in args) if owned else args
        got = _kernel.sized_per_frame(0, *inputs, dx, dy, 2, owned=owned)
        equal(got, expected, width, owned)


@pytest.mark.parametrize("base", [-2**31, -2**31+32, 2**31-40, 2**31-7])
def test_coordinate_range_refusal(base):
    boxes = [(base, 0, base+6, 10)]
    args = (*stream(boxes, np.int32), np.array([-(2**63)], np.int64))
    expected = model(boxes, [-2**63], 1, 1)
    equal(_kernel.sized_per_frame(0, *args, 1, 1, 2), expected, np.int32, False)


@pytest.mark.parametrize("x,y,sizes,frames,mode", [
    ([[1]], [1.5], [4.5], [0], -1), ([1], [[1]], [[2]], [1.5], 7),
    ([0], [], [1.5], [0], 7), ([1], [], [1], [0.5], -1),
    (np.array([1], "i4"), np.array([], "i8"), [1], [], -1),
    (np.array([1], "i4"), np.array([1], "i8"), [], [0], -1),
    (np.array([1], "i4"), np.array([1], "i8"), [1], [0], -1),
    ([], [], [-1], [0], 9), ([], [], [-1], [0], 2),
    ([0], [0], [0], [0], 2), ([], [], [2**62, 2**62], [0, 0], 2),
])
def test_stream_errors_and_first_failure(x, y, sizes, frames, mode):
    with pytest.raises(Exception) as oracle:
        admit(x, y, sizes, frames, mode)
    with pytest.raises(type(oracle.value)) as actual:
        _kernel.sized_per_frame(0, x, y, sizes, frames, 1, 1, mode)
    assert type(actual.value) is type(oracle.value)
    assert str(actual.value) == str(oracle.value)


def test_mutation_during_frame_conversion():
    boxes = [(0, 0, 8, 8)]
    for dtype in ("i2", "i8"):
        x, y, _ = stream(boxes, np.int32)
        counts = np.array([4], dtype=dtype)

        class Frame:
            def __array__(self, dtype=None, copy=None):
                counts[0] = 2
                return np.array([1], np.int64)

        if counts.dtype == np.int64:
            with pytest.raises(ValueError) as err:
                _kernel.sized_per_frame(0, x, y, counts, Frame(), 1, 1, 2)
            assert str(err.value) == "sized per frame: the ring sizes do not add up to the vertex count"
        else:
            got = _kernel.sized_per_frame(0, x, y, counts, Frame(), 1, 1, 2)
            equal(got, model(boxes, [1], 1, 1), np.int32, False)


def test_keyhole_and_multiring_frame_gather():
    # This frame has two disjoint shapes, one with a hole. A second identical
    # frame distinguishes row order and missing provenance during concatenation.
    outer = [(0, 0), (0, 20), (20, 20), (20, 0), (0, 0), (0, 4),
             (4, 4), (16, 4), (16, 16), (4, 16), (4, 4), (0, 4)]
    other = ring((30, 0, 38, 8))
    points = np.array(outer + other, np.int32)
    sizes = np.array([len(outer), len(other)], np.int64)
    (x, y, counts), ids, why = _kernel.sized_per_frame(0, *points.T, sizes, [3, 3], 0, 0, 2)
    assert why == 0 and ids.tolist() == [3, 3]
    rings = np.split(np.stack([x, y], axis=1), np.cumsum(counts)[:-1])
    areas = [abs(sum(int(a)*int(d) - int(b)*int(c) for (a, b), (c, d) in zip(r, np.roll(r, -1, axis=0)))) // 2
             for r in rings]
    assert sorted(areas) == [64, 400-144]
    combined = np.concatenate([points, points])
    frames = [2**40, 2**40, -2**40, -2**40]
    got = _kernel.sized_per_frame(0, *combined.T, np.tile(sizes, 2), frames, 0, 0, 2)
    equal(got, gather([(-2**40, rings), (2**40, rings)]), np.int32, False)
