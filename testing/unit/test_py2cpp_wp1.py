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
"""Ring admission against the integer-column predicates from 45cdf705."""

import gc
import weakref

import numpy as np
import pytest

LIMIT = 1 << 60
I64_MIN = -(1 << 63)
U64_MAX = (1 << 64) - 1


@pytest.fixture(scope="module")
def kernel():
    from davinci import _kernel
    return _kernel


def _integers(name, value):
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise ValueError(f"ring stream: {name} must be 1-D, not {arr.ndim}-D")
    if arr.size and arr.dtype.kind not in "iu":
        raise TypeError(f"ring stream: {name} must hold integers, not {arr.dtype}")
    return arr


def _stream(x, y, sizes, keep_width):
    x, y, sizes = (_integers(k, a) for k, a in zip(("x", "y", "sizes"), (x, y, sizes)))
    if x.size and y.size and x.dtype != y.dtype:
        raise TypeError(f"ring stream: x and y share one width, not {x.dtype} and {y.dtype}")
    if x.size != y.size:
        raise ValueError(f"ring stream: x and y have {x.size} and {y.size} vertices")
    for name, a in (("x", x), ("y", y)):
        if a.size and (int(a.min()) < -LIMIT or int(a.max()) > LIMIT):
            raise ValueError(f"ring stream: a {name} coordinate beyond +-2**60, the geometry core's range")
    sizes = np.ascontiguousarray(sizes, dtype=np.int64)
    if sizes.size and sizes.min() < 0:
        raise ValueError("ring stream: a ring size is negative")
    if sizes.size and sizes.max() > x.size:
        raise ValueError(f"ring stream: a ring of {sizes.max()} vertices, the columns hold {x.size}")
    total = sum(map(int, sizes))
    if total != x.size:
        raise ValueError(f"ring stream: sizes add up to {total} vertices, the columns hold {x.size}")
    dtype = np.int32 if keep_width and x.dtype == y.dtype == np.int32 else np.int64
    return np.ascontiguousarray(x, dtype=dtype), np.ascontiguousarray(y, dtype=dtype), sizes


def _same(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            _same(got, want)
    elif isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual == expected


def _compare(call, oracle, *args):
    try:
        expected = oracle(*args)
    except (ValueError, TypeError, IndexError, OverflowError) as exc:
        with pytest.raises(type(exc)) as caught:
            call(*args)
        assert type(caught.value) is type(exc)
        assert str(caught.value) == str(exc)
    else:
        _same(call(*args), expected)


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("x,y,sizes", [
    ([], np.empty(0, object), np.empty(0, bool)),
    ([], [], [0, 0]),
    ([3], [7], [0, 1, 0]),
    (np.array([0, 2**32 - 1], "u4"), np.array([8, 9], "u4"), [2]),
    (np.array([-(2**31), 2**31 - 1], "i4"), np.zeros(2, "i4"), [1, 1]),
    (np.arange(12, dtype=">i8")[::-3], np.arange(8, dtype=">i8")[::2], [2, 0, 2]),
    (np.broadcast_to(np.int64(8), (4,)), np.arange(4), [4]),
    ([LIMIT, -LIMIT], [-LIMIT, LIMIT], [2]),
    (np.array([U64_MAX], ">u8"), np.array([0], ">u8"), [-1]),
    ([LIMIT + 1], [-LIMIT - 1], [-1]),
    ([0], [-LIMIT - 1], [2]),
    ([I64_MIN], [0], [1]),
    ([0], [0], np.array([U64_MAX], "u8")),
    ([0] * 4, [0] * 4, [2**62] * 4 + [4]),
    ([0], [0], [3, -1]),
    ([0] * 4, [0] * 4, [3, 3]),
    ([0], [], [-1]),
    ([0], [0], [[1]]),
    ([False], [], [[1]]),
    ([0], [[0]], [1.5]),
    ([0.5], [0], [1]),
    (np.array([0], "i2"), np.array([0, 1], "u2"), [-1]),
])
def test_general_stream(kernel, x, y, sizes, keep):
    def call(x, y, sizes, keep):
        return kernel._stream(x, y, sizes, True) if keep else kernel.check_stream(x, y, sizes)

    _compare(call, _stream, x, y, sizes, keep)


@pytest.mark.parametrize("n", [1000, 10000])
@pytest.mark.parametrize("step", [1, 2])
def test_checked_stream_width_and_owners(kernel, n, step):
    x = np.arange(n * step, dtype=np.int32)[::step]
    y = x[::-1]
    sizes = np.ones(n, dtype=np.int64)
    answer = kernel._stream(x, y, sizes, keep_width=True)
    _same(answer, _stream(x, y, sizes, True))
    assert np.shares_memory(answer[0], x) == (step == 1)
    assert not np.shares_memory(answer[1], y)
    assert np.shares_memory(answer[2], sizes)


def _pair_admission(ax, ay, sa, bx, by, sb, pa, pb):
    cols = [_integers(name, a) for name, a in zip(
        ("ax", "ay", "a_sizes", "bx", "by", "b_sizes", "pair_a", "pair_b"),
        (ax, ay, sa, bx, by, sb, pa, pb))]
    for (x, y, sizes), side in zip((cols[:3], cols[3:6]), ("receiver", "partner")):
        if x.size != y.size or any(v < 0 for v in sizes) or sum(map(int, sizes)) != x.size:
            raise ValueError(f"ring pairs: the {side} stream's columns do not tile")
        if any(abs(int(v)) > LIMIT for col in (x, y) for v in col):
            raise OverflowError(f"ring pairs: a {side} coordinate is beyond +-2**60")
    if cols[6].size != cols[7].size:
        raise ValueError("ring pairs: pair_a and pair_b differ in length")
    assert not cols[6].size  # empty pair lists stop before either ring is walked
    return np.empty(0, np.uint8)


@pytest.mark.parametrize("left,right,pa,pb", [
    (([I64_MIN], [0], [1]), ([], [], []), [], []),
    ((np.array([U64_MAX], "u8"), [0], [1]), ([], [], []), [], []),
    (([LIMIT + 1], [0], []), ([LIMIT + 1], [0], [1]), [], []),
    (([LIMIT + 1], [0], [1]), ([0], [], []), [], []),
    (([], [], []), ([LIMIT + 1], [0], [1]), [], [0]),
    (([], [], []), ([0], [], []), [], [0]),
    (([], [], [2**62] * 4), ([], [], [-1, 1]), [], []),
    (([], [], []), ([], [], []), [0], []),
    (([LIMIT + 1], [], []), ([], [], []), [], [1.5]),
])
def test_pair_admission_without_geometry(kernel, left, right, pa, pb):
    _compare(kernel.ring_pairs_sharing_area, _pair_admission, *left, *right, pa, pb)


def test_intersections_and_pair_order(kernel):
    x = np.array([0, 0, 8, 8])
    y = np.array([0, 4, 4, 0])
    assert not kernel._ring_crosses_itself(x, y)
    assert kernel._ring_crosses_itself(x[[0, 2, 1, 3]], y[[0, 2, 1, 3]])
    args = (x, y, [4], np.r_[x + 30, x + 2], np.tile(y, 2), [4, 4], [0] * 3, [1, 0, 1])
    _same(kernel.ring_pairs_sharing_area(*args), np.array([1, 0, 1], np.uint8))
    with pytest.raises(OverflowError) as exc:
        kernel._ring_crosses_itself([LIMIT + 1], [0])
    assert str(exc.value) == "ring: a coordinate is beyond +-2**60"
    with pytest.raises(ValueError) as exc:
        kernel._ring_crosses_itself([LIMIT + 1], [])
    assert str(exc.value) == "ring: x and y have 1 and 0 vertices"


@pytest.mark.parametrize("half,angles,dtype,frame,sizes,message", [
    (-1, [17], "u4", [], [-1], "corner_marks_per_frame: half -1 is outside 0 .. 2**40"),
    (1, [17], "u4", [], [-1], "corner_marks_per_frame: 17 is not an exact turn"),
    (1, [], "u4", [], [-1], "corner_marks_per_frame: x and y must be int32 or int64, one width"),
    (1, [], "i4", [], [-1], "corner_marks_per_frame: columns of two lengths"),
    (1, [], "i4", [0], [-1], "corner_marks_per_frame: the sizes do not tile the vertices"),
])
def test_corner_first_refusal(kernel, half, angles, dtype, frame, sizes, message):
    xy = np.empty(0, dtype)
    with pytest.raises(TypeError if dtype == "u4" and not angles else ValueError) as exc:
        kernel.corner_marks_per_frame(0, xy, xy, sizes, frame, angles, half)
    assert str(exc.value) == message


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_native_consumers_keep_order_and_width(kernel, width):
    x = np.array([0, 0, 8, 8, 20, 20, 24, 24], width)
    y = np.array([0, 4, 4, 0, 0, 6, 6, 0], width)
    rings = (x, y, np.array([4, 4], dtype=np.int64))
    assert kernel.Region.from_rings(0, *rings).area() == 8 * 4 + 4 * 6
    _same(kernel.tidy_rings(*rings, compress=False, orient=False), rings)
    # Convex clockwise boxes have no concave corners.
    empty = np.zeros(0, np.int64)
    _same(kernel.corner_marks_per_frame(0, *rings, [5, 2], [90]), ((empty, empty, empty), empty, 0))
    assert kernel.ImageRegion(*rings, wound=True, unmerged=True).unmerged
    assert kernel.port_p1_isolated_cell_rows(rings, [0, 1], [0, 1], [0, 1])
    _same(kernel.port_row_hole_loops(x.reshape(2, 4), y.reshape(2, 4), [[4, 4]]), np.zeros(2, np.int64))
    _same(kernel.port_row_hole_loops([], [], [[0, 0]]), np.zeros(2, np.int64))


@pytest.mark.parametrize("adapter,message", [
    ("tidy_rings", "tidy_rings: the sizes must add up to the vertices"),
    ("ImageRegion", "hier rows: the vertex counts do not match x and y"),
    ("port_row_hole_loops", "row_hole_loops: sizes do not tile the vertices"),
])
def test_lengths_even_when_sizes_cover_x(kernel, adapter, message):
    x = np.zeros(0, np.int32)
    with pytest.raises(ValueError) as exc:
        getattr(kernel, adapter)(x, np.ones(1, np.int32), [])
    assert str(exc.value) == message


@pytest.mark.parametrize("sizes", [[2**62] * 4 + [4], [-1, 5], [2, 3]])
@pytest.mark.parametrize("adapter", ["tidy", "view", "corner"])
def test_wrapped_sum_before_dimension_check(kernel, sizes, adapter):
    # Exact coverage is checked before the consumer acquires its 1-D view.
    s = np.array([sizes], dtype=np.int64)
    xy = np.arange(4, dtype=np.int64)
    call, message = {
        "tidy": (lambda: kernel.tidy_rings(xy, xy, s), "tidy_rings: the sizes must add up to the vertices"),
        "view": (lambda: kernel.ImageRegion(xy, xy, s), "hier rows: the vertex counts do not match x and y"),
        "corner": (lambda: kernel.corner_marks_per_frame(0, xy, xy, s, [0], []),
                   "corner_marks_per_frame: the sizes do not tile the vertices"),
    }[adapter]
    if sum(map(int, s.flat)) == xy.size and not (s < 0).any():
        message = "Buffer has wrong number of dimensions (expected 1, got 2)"
    with pytest.raises(ValueError) as exc:
        call()
    assert str(exc.value) == message


@pytest.mark.parametrize("sizes", [[], [2**62] * 4 + [4], [-1, 5], [0, 5]])
def test_isolated_conditional_coverage(kernel, sizes):
    sizes = np.array(sizes, dtype=np.int64)
    x = np.arange(4, dtype=np.int32)
    valid = sum(map(int, sizes)) == x.size and not (sizes < 0).any()
    message = ("isolated frames: one variant per stored row" if valid else
               "isolated frames: ring sizes do not cover the vertices")
    with pytest.raises(ValueError) as exc:
        kernel.port_p1_isolated_cell_rows((x, x, sizes), [0] * (sizes.size + 1), [], [])
    assert str(exc.value) == message


@pytest.mark.parametrize("sizes", [[2**62] * 4, [-1, 1], [4]])
def test_hole_count_admission_before_empty_return(kernel, sizes):
    s = np.array(sizes, dtype=np.int64)
    if sum(map(int, s)) == 0 and s.min() >= 0:
        _same(kernel.port_row_hole_loops([], [], s), np.zeros(s.size, np.int64))
    else:
        with pytest.raises(ValueError) as exc:
            kernel.port_row_hole_loops([], [], s)
        assert str(exc.value) == "row_hole_loops: sizes do not tile the vertices"


def _bent(kernel, angle, mirror, sizes=(4, 4), instance=None):
    x = [0, 0, 8, 8] * 2
    y = [0, 4, 4, 0] * 2
    return kernel.bent_merge(0, x, y, sizes, [0, 1], [1], [0], [angle], [1.0], mirror, [0], [6], 2, instance)


@pytest.mark.parametrize("angle", [0, 30])
@pytest.mark.parametrize("mirror", [np.array([256], ">u2"), [-256], np.float32(-0.), [float("nan")],
                                    np.array([.25], ">f8"), [1j], np.array([256], object)])
def test_bent_columns_use_nonzero(kernel, angle, mirror):
    expected_flags = np.ascontiguousarray(np.asarray(mirror) != 0, dtype=np.uint8)
    _same(_bent(kernel, angle, mirror), _bent(kernel, angle, expected_flags))


def test_mirror_changes_contact(kernel):
    # The ordinary placement misses the parent. Mirroring puts it in contact.
    assert _bent(kernel, 0, [1])[2]["contacts"] > _bent(kernel, 0, [0])[2]["contacts"]


@pytest.mark.parametrize("mirror,sizes,message", [
    ([], [1, 1], "bent merge: the placement columns differ in length"),
    ([256], [1, 1], "bent merge: the ring sizes do not tile the vertices"),
    ([256], [-1, 9], "bent merge: the ring sizes do not tile the vertices"),
    ([256], [4, 4], "bent merge: the instance column differs in length"),
])
def test_bent_error_order(kernel, mirror, sizes, message):
    with pytest.raises(ValueError) as exc:
        _bent(kernel, 30, mirror, sizes, instance=[])
    assert str(exc.value) == message


@pytest.mark.parametrize("value", [I64_MIN, U64_MAX])
def test_coordinate_range_rejection_releases_exporter(kernel, value):
    def check():
        a = np.array([value], dtype=np.uint64 if value > 0 else np.int64)
        ref = weakref.ref(a)
        with pytest.raises(OverflowError, match="beyond"):
            kernel._ring_crosses_itself(a, a)
        with pytest.raises(ValueError, match="beyond"):
            kernel.check_stream(a, a, [1])
        return ref

    ref = check()
    gc.collect()
    assert ref() is None


def test_isolated_frames_rejects_unsigned_coordinate_overflow(kernel):
    x = np.array([U64_MAX], np.uint64)
    y = np.zeros(1, np.uint64)
    with pytest.raises(OverflowError, match="coordinate exceeds int64"):
        kernel.port_p1_isolated_cell_rows((x, y, [1]), [0], [0], [0])


@pytest.mark.parametrize("size", [np.array([1.5]), np.array([1.5], object)])
def test_fractional_ring_count_is_refused(kernel, size):
    with pytest.raises(TypeError):
        kernel.tidy_rings(np.array([0], np.int32), np.array([0], np.int32), size)


@pytest.mark.parametrize("width", [np.int32, np.int64])
def test_unaligned_ring_adapters_and_empty_frames(kernel, width):
    x = np.ndarray(4, width, buffer=bytearray(4 * np.dtype(width).itemsize + 1), offset=1)
    x[:] = [0, 0, 8, 8]
    y = np.array([0, 4, 4, 0], width)
    sizes = np.array([4], np.int64)
    _same(kernel.tidy_rings(x, y, sizes, compress=False, orient=False), (x, y, sizes))
    _same(kernel.corner_marks_per_frame(0, x, y, sizes, [5], [90]),
          kernel.corner_marks_per_frame(0, x.copy(), y, sizes, [5], [90]))
    empty = np.empty(0, width)
    result = kernel.corner_marks_per_frame(0, empty, empty, [0], [5], [90])
    _same(result, kernel.corner_marks_per_frame(0, empty, empty, [], [], [90]))
