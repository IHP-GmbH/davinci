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
"""Exact predicates, stream admission precedence and original integer widths."""

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings
from test_py2cpp_full_cy19 import refused, same
from test_py2cpp_full_cy21 import bounds, box, columns, overlap
from test_py2cpp_full_f0 import STALE, _open

LIMIT = 2**60


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _integers(name, arg):
    a = np.asarray(arg)
    if a.ndim != 1:
        raise ValueError(f"ring stream: {name} must be 1-D, not {a.ndim}-D")
    if a.size and a.dtype.kind not in "iu":
        raise TypeError(f"ring stream: {name} must hold integers, not {a.dtype}")
    return a


def _pair_model(*args):
    keys = ("ax", "ay", "a_sizes", "bx", "by", "b_sizes", "pair_a", "pair_b")
    cols = [_integers(k, arg) for k, arg in zip(keys, args)]
    streams = []
    for (x, y, sizes), side in zip((cols[:3], cols[3:6]), ("receiver", "partner")):
        if len(x) != len(y) or any(int(s) < 0 for s in sizes) or sum(map(int, sizes)) != len(x):
            raise ValueError(f"ring pairs: the {side} stream's columns do not tile")
        if any(abs(int(v)) > LIMIT for c in (x, y) for v in c):
            raise OverflowError(f"ring pairs: a {side} coordinate is beyond +-2**60")
        pts = list(zip(map(int, x), map(int, y)))
        offsets = [0, *np.cumsum(sizes, dtype=np.int64)]
        streams.append([pts[i:j] for i, j in zip(offsets, offsets[1:])])
    ia, ib = cols[-2:]
    if len(ia) != len(ib):
        raise ValueError("ring pairs: pair_a and pair_b differ in length")
    result = []
    for i, j in zip(ia, ib):
        if not (0 <= int(i) < len(streams[0]) and 0 <= int(j) < len(streams[1])):
            raise IndexError("ring pairs: a pair names no ring")
        a, b = streams[0][i], streams[1][j]
        if len(a) < 4 or len(b) < 3 or any(p[0] != q[0] and p[1] != q[1] for p, q in zip(a, a[1:] + a[:1])):
            result.append(2)
        else:
            result.append(int(overlap(bounds(a), bounds(b)) > 0))
    return np.array(result, dtype=np.uint8)


def _check_pairs(args):
    try:
        want = _pair_model(*args)
    except (IndexError, ValueError, TypeError, OverflowError) as exc:
        refused(type(exc), str(exc), kernel.ring_pairs_sharing_area, *args)
        return
    same(kernel.ring_pairs_sharing_area(*args), want)
    same(kernel.ring_pairs_sharing_area(*args, _native=True).export(), want)


@pytest.mark.parametrize("left,right,ia,ib", [
    (([], [], []), ([], [], []), [], []),
    (([0], [0], [-1, 2]), ([0], [], []), [], []),
    (([0], [0], [2**62] * 4 + [1]), ([], [], []), [], []),
    (([LIMIT + 1], [], [1]), ([0], [0], [1]), [3], []),
    (([-2**63], [0], [1]), ([0], [], []), [], [3]),
    ((np.array([2**64 - 1], "u8"), [0], [1]), ([0], [], []), [3], []),
    (([0], [0], [1]), ([0], [LIMIT + 1], [1]), [], [0]),
    (([0], [0], [1]), ([0], [0], [1]), [-1], []),
    (([0], [0], [1]), ([0], [0], [1]), [0, -1], [0, 1]),
    (([LIMIT + 1], [], [-1]), ([], [], []), [], [0.25]),
    (([], [], [np.uint64(2**64 - 1)]), ([], [], []), [], []),
])
def test_reviewed_pair_refusals(left, right, ia, ib):
    _check_pairs((*left, *right, ia, ib))


def test_pair_order_duplicate_ids_mixed_widths():
    rect = box(-12, -4, -3, 5)
    triangle = [(0, 0), (3, 2), (5, 0)]
    x, y, sizes = columns([rect, triangle, rect], np.dtype(">i4"))
    left = x, y.astype(np.int16), sizes
    right = columns([box(-3, 1, 8, 3), box(-5, -2, -4, 2), [(0, 0)]], np.int64)
    args = (*left, *right, [0, 2, 0, 1, 2], [1, 1, 0, 1, 2])
    _check_pairs(args)
    same(kernel.ring_pairs_sharing_area(
        *(kernel.facade_column(np.asarray(col, dtype=np.int64), _native=True) for col in args)), _pair_model(*args))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_pair_argument_conversion_order(dtype):
    rect = box(0, 0, 9, 5)
    x, y, sizes = columns([rect], dtype)
    x = x.copy()
    partner = columns([rect], dtype)

    class Last:
        def __array__(self, dtype=None, copy=None):
            x[:] += 20
            return np.array([0], dtype=np.int64)

    got = kernel.ring_pairs_sharing_area(x, y, sizes, *partner, [0], Last())
    # A narrow external column had already been widened when Last ran.
    same(got, np.array([dtype == np.int32], dtype=np.uint8))


def _turn(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _proper_crossing(ring):
    edges = list(zip(ring, ring[1:] + ring[:1]))
    return any(_turn(a, b, c) * _turn(a, b, d) < 0 and _turn(c, d, a) * _turn(c, d, b) < 0
               for i, (a, b) in enumerate(edges) for c, d in edges[i + 1:])


@pytest.mark.parametrize("ring", [
    [], [(1, 1)], box(-(2**31), 2, -(2**31) + 9, 10),
    [(1, 1), (9, 9), (1, 9), (9, 1)], [(0, 0), (0, 4), (9, 4), (9, 0), (0, 0)],
])
def test_one_contour_crossing(ring):
    x, y, _ = columns([ring], np.int64)
    assert kernel._ring_crosses_itself(x, y) is _proper_crossing(ring)


@pytest.mark.parametrize("value", [-(2**63), np.uint64(2**64 - 1), LIMIT + 1])
def test_crossing_checks_original_magnitude(value):
    refused(ValueError, "ring: x and y have 1 and 0 vertices", kernel._ring_crosses_itself, [value], [])
    refused(OverflowError, "ring: a coordinate is beyond +-2**60", kernel._ring_crosses_itself, [value], [0])


def _rings(answer):
    x, y, sizes = answer
    assert x.dtype == y.dtype == sizes.dtype == np.int64
    starts = np.r_[0, np.cumsum(sizes)]
    assert starts[-1] == len(x) == len(y)
    points = list(zip(x.tolist(), y.tolist()))
    return [points[i:j] for i, j in zip(starts, starts[1:])]


def _cycle(ring):
    return min(ring[i:] + ring[:i] for i in range(len(ring)))


def test_coverage_per_source():
    outer = box(0, 0, 12, 12)
    keyhole = outer + [outer[0], (3, 3), (8, 3), (8, 8), (3, 8), (3, 3)]
    for rings in [[], [outer], [keyhole], [outer, outer]]:
        assert kernel.source_coverage(*columns(rings)) is None
    # Two overlapping same-winding loops in a single row cover their union once.
    loop = [(0, 0), (6, 0), (6, 6), (0, 6), (0, 0), (2, 0), (8, 0), (8, 6), (2, 6), (2, 0)]
    before, after = box(-12, -9, -2, -1), box(21, 4, 34, 8)
    stream = columns([before, loop, after], np.int64)
    parts = kernel.source_coverage(*stream)
    same(parts[3], np.arange(3, dtype=np.int64))
    first, union, last = _rings(parts[:3])
    assert first == before and last == after
    assert _cycle(union) == _cycle(box(0, 0, 8, 6))
    for pin, col in zip(kernel.source_coverage(*stream, _native=True), parts):
        same(pin.export(), col)


@pytest.mark.parametrize("stitch", [False, True])
def test_joined_stream(stitch):
    hull = box(-10, -8, 4, 9)[::-1]
    hole = box(-5, -3, -1, 5)
    for rings in [[], [hull], [hull, hole], [hull, box(8, 8, 12, 12)[::-1]]]:
        stream = columns(rings, dtype=">i4")
        want = columns(rings, dtype=np.int64)
        actual = kernel._join_at_points(*stream, stitch)
        for col, w in zip(actual, want):
            same(col, w.astype(np.int64))
        held = kernel._join_at_points(*stream, stitch, _native=True)
        assert kernel.source_coverage(*held) is None


def test_point_join_and_checked_counts():
    a, b = box(0, 0, 4, 4)[::-1], box(4, 4, 10, 8)[::-1]
    meet = (4, 4)
    i, j = a.index(meet), b.index(meet)
    joined = a[:i + 1] + b[j + 1:] + b[:j + 1] + a[i + 1:]
    x, y, sizes = columns([a, b])
    sizes = sizes.astype(np.int64)

    class Stitch:
        def __bool__(self):
            sizes[:] = 0
            return True

    result = _rings(kernel._join_at_points(x, y, sizes, Stitch()))
    assert len(result) == 1 and _cycle(result[0]) == _cycle(joined)


def test_empty_non_buffer_dtype():
    empty = np.empty(0, dtype="datetime64[D]")
    assert kernel.source_coverage(empty, empty, empty) is None
    assert kernel._ring_crosses_itself(empty, empty) is False
    same(kernel.ring_pairs_sharing_area(*([empty] * 8)), np.empty(0, np.uint8))


@pytest.mark.parametrize("call", [kernel.source_coverage, kernel._join_at_points])
def test_general_stream_refusals(call):
    refused(TypeError, "ring stream: x and y share one width, not int32 and int64",
            call, np.array([1], "i4"), np.array([1, 2], "i8"), [-1])
    refused(ValueError, "ring stream: a x coordinate beyond +-2**60, the geometry core's range",
            call, [LIMIT + 1], [0], [-1])
    refused(ValueError, "ring stream: a ring size is negative", call, [1], [0], [8, -1])
    refused(ValueError, "ring stream: sizes add up to 0 vertices, the columns hold 1", call, [1], [0], [])


def test_stale_pin_precedes_later_shape(tmp_path):
    layout = _open(tmp_path)
    layout.read_layer(1)
    x = layout._column_token(1, 0, "x")
    assert layout._forget(1, 0, "polygon")
    refused(RuntimeError, STALE, kernel._ring_crosses_itself, x, [[0]])
