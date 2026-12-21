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
"""Placed-row searches, ordered relation flags and audit exports on the CPU."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _hier(offsets=()):
    fields = "a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry"
    h = dict.fromkeys(fields.split(), ())
    return dict(h, cell_count=3, tops=[0], s_x=list(offsets), s_y=[0] * len(offsets),
                s_parent=[0] * len(offsets), s_child=[1] * len(offsets), s_code=[0] * len(offsets))


def _rect(b):
    x0, y0, x1, y1 = b
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _rows(rings, dtype=np.int32, cell=0):
    xy = np.array([p for r in rings for p in r], dtype=dtype).reshape(-1, 2)
    return dict(x=xy[:, 0], y=xy[:, 1], sizes=np.asarray(list(map(len, rings)), np.uint32),
                cell=np.full(len(rings), cell, np.int16))


def _audit(boxes, offsets=(), dtype=np.int32):
    return kernel.HierMergeAudit(_hier(offsets), _rows(list(map(_rect, boxes)), dtype, int(bool(offsets))), threads=1)


def _images(boxes, offsets):
    return [(row, (x0 + dx, y0, x1 + dx, y1))
            for dx in (offsets or [0]) for row, (x0, y0, x1, y1) in enumerate(boxes)]


def _image_box(images):
    if images:
        boxes = [box for row, box in images]
        return tuple(f(col) for f, col in zip((min, min, max, max), zip(*boxes)))
    return None


def _placed(images, queries, keep, cap):
    windows = np.ascontiguousarray(queries, dtype=np.int64).reshape(-1, 4)
    hits = []
    for x0, y0, x1, y1 in windows:
        for row, b in images:
            if keep is None or keep[row]:
                if x0 <= b[2] and b[0] <= x1 and y0 <= b[3] and b[1] <= y1:
                    hits.append(b)
    return np.asarray(hits[:max(cap + 1, 0)], np.int64).reshape(-1, 4)


@pytest.mark.parametrize("boxes,offsets", [([], []), ([(0, 1, 4, 5)], []),
                                           ([(-(1 << 31), 1, -(1 << 31) + 4, 5)], [0, 80]),
                                           ([(0, 0, 4, 4), (0, 0, 4, 4), (7, 4, 10, 8)], [20])])
def test_native_columns_survive_index_transfers(boxes, offsets):
    audit = _audit(boxes, offsets)
    mult = np.array([1, len(offsets), 0], np.int64)
    # Each duplicated rectangle here appears twice. The second row is the union-find root.
    twins = np.array([max(j for j, other in enumerate(boxes) if other == box) for box in boxes], np.int32)
    pins = audit.twin_groups(_native=True), audit.multiplicity(_native=True)
    exported = audit.multiplicity()
    np.testing.assert_array_equal(exported, mult, strict=True)
    exported[:] = -20
    images = _images(boxes, offsets)
    for _ in range(2):
        assert audit.release_index()
        np.testing.assert_array_equal(audit.twin_groups(), twins, strict=True)
        np.testing.assert_array_equal(audit.multiplicity(), mult, strict=True)
        assert not audit.index_held
        assert audit.image_box() == _image_box(images)
        assert audit.index_held
    del audit
    for pin, want in zip(pins, (twins, mult)):
        np.testing.assert_array_equal(pin.export(), want, strict=True)


@pytest.mark.parametrize("cap", [-1, 0, 2, 30])
@pytest.mark.parametrize("keep", [None, [0, 7], [1, 1]])
def test_closed_windows_repeated_in_query_order(keep, cap):
    boxes = [(0, 0, 5, 5), (9, 0, 12, 5)]
    offsets = [0, 100]
    windows = np.array([(112, 5, 118, 7), (5, 5, 7, 9), (112, 5, 118, 7), (100, 0, 101, 2)], np.int32)
    audit = _audit(boxes, offsets, np.int64)
    want = _placed(_images(boxes, offsets), windows, keep, cap)
    np.testing.assert_array_equal(audit.placed_rows_touching(windows, keep, cap), want, strict=True)
    assert audit.release_index()
    packed = kernel.facade_column(windows.ravel(), _native=True)
    got = audit.placed_rows_touching(packed, keep, cap, _native=True)
    del audit
    np.testing.assert_array_equal(got.export(), want.ravel(), strict=True)


OUTER = (-20, -15, 20, 15)
HOLE = (-7, -6, 7, 6)
BOXES = [(-15, -2, -13, 2), (-2, -2, 2, 2), (5, -2, 9, 2), (20, 0, 24, 4), (30, 0, 34, 4)]


def _region(unmerged=False):
    rings = [_rect(OUTER), _rect(HOLE)[::-1]]
    rows = _rows(rings, np.int64)
    return kernel.ImageRegion(rows["x"], rows["y"], rows["sizes"], threads=1, wound=True, unmerged=unmerged)


def _relation(box, touching):
    x0, y0, x1, y1 = box
    for a, b, c, d in (OUTER, HOLE):
        for x in (a, c):
            hit = x0 <= x <= x1 and y0 <= d and b <= y1 if touching else x0 < x < x1 and y0 < d and b < y1
            if hit:
                return 4
        for y in (b, d):
            hit = y0 <= y <= y1 and x0 <= c and a <= x1 if touching else y0 < y < y1 and x0 < c and a < x1
            if hit:
                return 4
    px, py = x0 + x1, y0 + y1
    inside = [2 * a < px < 2 * c and 2 * b < py < 2 * d for a, b, c, d in (OUTER, HOLE)]
    return 1 if inside == [True, False] else 2


@pytest.mark.parametrize("ids", [[], [0], [2, 0, 3, 1, 2]])
@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("contexts", [True, False])
def test_flags_scatter_to_original_queries_around_a_hole(ids, closed, contexts):
    audit, region = _audit(BOXES), _region()
    flags = np.array([_relation(box, closed) for box in BOXES], np.uint8)
    keep = np.array([1, 0, 1, 1, 0], np.uint8)
    kwargs = dict(threads=1, touching=closed, contexts=contexts)
    np.testing.assert_array_equal(audit.relate_to(region, keep=keep, **kwargs), flags * keep, strict=True)
    assert audit.release_index()
    selected = np.asarray(ids, np.int16)
    boxes = np.asarray(BOXES, np.int32)[selected]
    ask = dict(query_rows=kernel.facade_column(selected, _native=True),
               query_boxes=kernel.facade_column(boxes.ravel(), _native=True), keep=[])
    pin = audit.relate_to(region, **ask, **kwargs, _native=True)
    del audit, region
    np.testing.assert_array_equal(pin.export(), flags[selected], strict=True)


def _relate_errors(rows, boxes, keep, touching=False, union=False):
    if touching and union:
        raise ValueError("relate_images: unmerged rings must be wound, with no touching test")
    if (rows is None) != (boxes is None):
        raise ValueError("relate_to: query_rows and query_boxes go together")
    if rows is None:
        mask = np.ascontiguousarray(keep, dtype=np.uint8)
        if mask.shape[0] != len(BOXES):
            raise ValueError("relate_images: one keep value per row")
        if mask.ndim != 1:
            raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {mask.ndim})")
        return
    ids = np.ascontiguousarray(rows, dtype=np.int64)
    windows = np.ascontiguousarray(boxes, dtype=np.int64).reshape(-1, 4)
    if len(windows) != len(ids):
        raise ValueError("relate_to: one box per query")
    if ids.ndim != 1:
        raise TypeError("expected a one-dimensional numeric column")
    for k in np.argsort(ids, kind="stable"):
        i = ids[k]
        if i < 0 or i >= len(BOXES):
            raise ValueError("relate_to: a query names no row")
        if np.any(windows[k, :2] < BOXES[i][:2]) or np.any(windows[k, 2:] > BOXES[i][2:]):
            raise ValueError("relate_to: a query box is not inside its row's box")


@pytest.mark.parametrize("ids,windows,keep,closed,union", [
    ([], None, [], True, True), (None, [], [], False, False), (None, None, [], False, False),
    (None, None, np.zeros((5, 1)), False, False), ([[-1]], [0, 1], [], False, False),
    ([[-1]], [], [], False, False), ([[-1]], [[0] * 4], [], False, False),
    ([99, 0], [BOXES[0], OUTER], [], False, False), ([-1, 99], [OUTER, OUTER], [], False, False),
])
def test_refusals_follow_admission_then_stable_row_order(ids, windows, keep, closed, union):
    audit, region = _audit(BOXES), _region(union)
    with pytest.raises(Exception) as reference:
        _relate_errors(ids, windows, keep, closed, union)
    with pytest.raises(type(reference.value)) as got:
        audit.relate_to(region, keep=keep, query_rows=ids, query_boxes=windows, touching=closed)
    assert type(got.value) is type(reference.value) and str(got.value) == str(reference.value)


def test_query_validation_precedes_keep_and_index_rebuild():
    audit = _audit(BOXES)
    assert audit.release_index()
    readonly = np.zeros((1, 4), np.int64)
    readonly.setflags(write=False)
    for queries, keep, text in [(readonly, [], "buffer source array is read-only"),
                                ([], [], "placed_rows_touching: one keep value per row"),
                                ([], np.zeros((5, 2)), "Buffer has wrong number of dimensions (expected 1, got 2)")]:
        with pytest.raises(ValueError) as error:
            audit.placed_rows_touching(queries, keep=keep)
        assert type(error.value) is ValueError and str(error.value) == text
        assert not audit.index_held


def test_simultaneous_rebuild_and_box_views():
    audit, region = _audit(BOXES), _region()
    boxes = np.array(BOXES, np.int64)
    order = np.array([4, 2, 0, 2], np.int32)
    want = np.array([_relation(BOXES[i], False) for i in order], np.uint8)
    original = audit.row_boxes()

    def query():
        for _ in range(24):
            audit.release_index()
            view = audit.row_boxes(_native=True).export()
            assert np.shares_memory(original, view)
            got = audit.relate_to(region, query_rows=order, query_boxes=boxes[order], threads=1)
            np.testing.assert_array_equal(got, want, strict=True)

    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(query) for _ in range(3)]
        for job in jobs:
            job.result()
    np.testing.assert_array_equal(original, boxes, strict=True)


def _canonical(x, y):
    points = list(zip(x, y))
    start = points.index(min(points))
    return points[start:] + points[:start]


def test_held_merge_vectors_make_independent_writable_copies():
    outer, hole = _rect(OUTER), _rect(HOLE)[::-1]
    frame = outer + [outer[0]] + hole + [hole[0]]
    owner = kernel.HierMerge(_hier(), _rows([frame]), 0, threads=1)
    got = owner.merged()
    for key, values in (("hsizes", [4]), ("hcell", [0]), ("osizes", [4]), ("oowner", [0])):
        np.testing.assert_array_equal(got[key], np.array(values, np.int64), strict=True)
    for key, ring in (("h", outer), ("o", hole)):
        x, y = got[key + "x"], got[key + "y"]
        assert x.dtype == y.dtype == np.int64 and _canonical(x, y) == _canonical(*zip(*ring))
    want = {k: np.array(list(v), dtype=np.int64) for k, v in got.items()}
    for col in got.values():
        assert col.flags.writeable and col.flags.owndata
        col[:] = -1
    again = owner.merged()
    del owner
    for k, col in again.items():
        np.testing.assert_array_equal(col, want[k], strict=True)


def test_rebuilt_index_observes_borrowed_coordinates():
    rows = _rows([_rect((0, 0, 4, 5))])
    rows["x"] = rows["x"].copy()
    audit = kernel.HierMergeAudit(_hier(), rows, threads=1)
    old = audit.row_boxes()
    assert audit.release_index()
    rows["x"] += 70
    expected = (rows["x"].min(), rows["y"].min(), rows["x"].max(), rows["y"].max())
    assert audit.image_box() == expected
    np.testing.assert_array_equal(old, np.array([[0, 0, 4, 5]], np.int64), strict=True)


def test_query_box_conversion_can_change_the_earlier_row_column():
    audit, region = _audit(BOXES), _region()
    rows = np.array([0, 0], np.int64)

    class Windows:
        def __array__(self, dtype=None, copy=None):
            rows[:] = [1, 4]
            return np.array([BOXES[i] for i in rows], dtype=dtype)

    got = audit.relate_to(region, query_rows=rows, query_boxes=Windows(), threads=1)
    want = np.array([_relation(BOXES[i], False) for i in rows], np.uint8)
    np.testing.assert_array_equal(got, want, strict=True)
