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
"""Placement, ring and row admission and the flat exports of a two-layer pass."""

import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel
from davinci.settings import settings
from _deliberate import set_header

pytestmark = pytest.mark.host
SREF = ("s_parent", "s_child", "s_code", "s_x", "s_y")
AREF = ("a_parent", "a_child", "a_code", "a_x", "a_y", "a_cols", "a_rows",
        "a_cx", "a_cy", "a_rx", "a_ry")
STALE = ("layer 1/0 has been forgotten -- its arrays viewed engine memory "
         "that is now released. Read it again to get a live layer.")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _placements(offsets=(), tops=(0,)):
    """Identity translations of cell 1 in cell 0."""
    xs = np.asarray(offsets, dtype=np.int64)
    h = {key: np.empty(0, dtype=np.int64) for key in AREF}
    h.update(cell_count=2, tops=list(tops), s_x=xs.copy(), s_y=np.zeros_like(xs),
             s_parent=np.zeros_like(xs), s_child=np.ones_like(xs), s_code=np.zeros_like(xs))
    return h


def _box(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


def _columns(rings, dtype=np.int32, cell=0):
    xy = np.array([pt for ring in rings for pt in ring], dtype=dtype).reshape(-1, 2)
    return dict(x=xy[:, 0], y=xy[:, 1], sizes=np.array(list(map(len, rings)), np.uint32),
                cell=np.full(len(rings), cell, np.int16))


def _buffer(a):
    """The writable, one-dimensional memoryview requested at the old boundary."""
    if not a.flags.writeable:
        raise ValueError("buffer source array is read-only")
    if a.ndim != 1:
        raise ValueError(f"Buffer has wrong number of dimensions (expected 1, got {a.ndim})")
    return a


def _hierarchy_view(h):
    cols = {}
    for key in SREF + AREF:
        col = np.ascontiguousarray(h[key], dtype=np.int64)
        cols[key] = col
        parent = key[:2] + "parent"
        if col.ndim != 1 or col.shape[0] != cols[parent].shape[0]:
            raise ValueError(f"hier placements: {key} has {col.size} values, {parent} {cols[parent].shape[0]}")
    cells = int(h["cell_count"])
    tops = [int(t) for t in np.asarray(h["tops"], dtype=np.int64)]
    return cells, tops, {key: _buffer(col) for key, col in cols.items()}


def _ring_view(x, y, sizes):
    x, y = np.ascontiguousarray(x), np.ascontiguousarray(y)
    if x.dtype != y.dtype or x.dtype not in (np.int32, np.int64):
        raise TypeError("hier rows: x and y must be both int32 or both int64")
    n = np.ascontiguousarray(sizes, dtype=np.int64)
    if int(n.sum()) != x.shape[0] or x.shape[0] != y.shape[0]:
        raise ValueError("hier rows: the vertex counts do not match x and y")
    _buffer(n)
    if len(x):
        _buffer(x)
        _buffer(y)
    return x, y, n


def _rows_view(rows):
    cell = np.ascontiguousarray(rows["cell"], dtype=np.int64)
    if np.shape(rows["sizes"])[0] != cell.shape[0]:
        raise ValueError("hier rows: one cell per row")
    rings = _ring_view(rows["x"], rows["y"], rows["sizes"])
    return rings + (_buffer(cell),)


def _admit(hier, subject, intruder, reach):
    _, _, placements = _hierarchy_view(hier)
    _rows_view(subject)
    _rows_view(intruder)
    if reach < 0:
        raise ValueError("hier: a negative reach")
    return placements


def _same_error(native, reference):
    with pytest.raises(Exception) as expected:
        reference()
    with pytest.raises(type(expected.value)) as caught:
        native()
    assert type(caught.value) is type(expected.value)
    assert str(caught.value) == str(expected.value)


def _two(h, subject, intruder, reach=8, **opts):
    return _kernel.HierTwoLayer(h, subject, intruder, reach, threads=1, **opts)


def _stream(got, expected):
    assert isinstance(got, tuple) and len(got) == len(expected)
    for col, want in zip(got, expected):
        assert isinstance(col, np.ndarray) and col.dtype == np.int64
        assert col.flags.writeable and col.flags.c_contiguous
        np.testing.assert_array_equal(col, want)


def _rectangle_difference(box, offsets):
    """The fast-path box has its CCW vertices rotated to the minimum, then reversed."""
    x0, y0, x1, y1 = box
    rings = [[(x0 + dx, y1), (x1 + dx, y1), (x1 + dx, y0), (x0 + dx, y0)] for dx in offsets]
    cols = _columns(rings, np.int64)
    return cols["x"], cols["y"], cols["sizes"]


@pytest.mark.parametrize("dtype,lo", [
    (np.int32, -(1 << 31)), (np.int32, (1 << 31) - 21), (np.int64, 1 << 33),
])
@pytest.mark.parametrize("offsets", [[], [20], [800, -300, 29]])
def test_two_layer_detaches_and_emits_in_placement_order(dtype, lo, offsets):
    box = (lo, -3, lo + 20, 17)
    h = _placements(offsets, tops=(0, 0))
    rows = _columns([_box(*box)], dtype, cell=1)
    hp = _two(h, rows, _columns([]))
    rows["x"][:] = 0
    h["s_x"][:] = 0
    assert hp.exact is True and hp.reach == 8
    assert hp.not_rows() == len(offsets)
    expected = _rectangle_difference(box, offsets)
    answer = hp.not_()
    _stream(answer, expected)
    answer[0][:] = 0
    fresh = hp.not_()
    del hp
    _stream(fresh, expected)


def test_mirrored_lattice_reads_its_row_and_column_steps():
    h = _placements()
    values = [0, 1, 5, 13, -29, 2, 3, 71, 0, 0, -37]
    h.update({key: np.array([value], np.int16) for key, value in zip(AREF, values)})
    box = (-2, 7, 9, 18)
    hp = _two(h, _columns([_box(*box)], cell=1), _columns([]))
    x, y, _ = _rectangle_difference(box, [0])
    expected = []
    for col in range(2):
        for row in range(3):
            expected.append([(b + 13 + col * 71, a - 29 - row * 37) for a, b in zip(x[::-1], y[::-1])])
    columns = _columns(expected, np.int64)
    assert hp.not_rows() == len(expected)
    _stream(hp.not_(), (columns["x"], columns["y"], columns["sizes"]))


def _parts(pairs):
    """Split an ordered list of pairs into the two historical int64 matrices."""
    a = np.asarray(pairs, dtype=np.int64).reshape(-1, 2, 4)
    return a[:, 0, :], a[:, 1, :]


@pytest.mark.parametrize("le", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_enclosed_clips_the_single_near_side(le, whole):
    offsets = [93, -234]
    subject = _columns([_box(2, 7, 18, 15)], np.int64, 1)
    intruder = _columns([_box(0, -9, 40, 33)], np.int32, 1)
    hp = _two(_placements(offsets), subject, intruder)
    pairs = []
    if le:
        for dx in offsets:
            lo, hi = (-9, 33) if whole else (7, 15)
            pairs.append(((dx + 2, 7, dx + 2, 15), (dx, lo, dx, hi)))
    _stream(hp.enclosed(2, le=le, metric="projection", whole_edges=whole), _parts(pairs))
    assert hp.not_rows() == 0
    _stream(hp.not_(), ([], [], []))


@pytest.mark.parametrize("le", [False, True])
def test_space_orders_distinct_clipped_pairs(le):
    """Measure the overlap on the facing vertical edges across each two-dbu gap."""
    boxes = [(10, 3, 20, 13), (-2, 6, 8, 16), (22, 4, 32, 12)]
    rows = _columns([_box(*b) for b in boxes])
    hp = _two(_placements(), rows, _columns([]), partners=True)
    pairs = []
    if le:
        for left, right in zip(sorted(boxes), sorted(boxes)[1:]):
            low = max(left[1], right[1])
            high = min(left[3], right[3])
            pairs.append(((left[2], high, left[2], low), (right[0], low, right[0], high)))
    answer = hp.space(2, le=le, metric="projection")
    _stream(answer, _parts(pairs))
    answer[1][:] = 137
    _stream(hp.space(2, le=le, metric="projection"), _parts(pairs))


def _inside(point, ring):
    """Integer ray crossing for rectilinear rings, including the two edges of a keyhole cut."""
    x, y = point
    hits = sum((a[1] > y) != (b[1] > y) and a[0] > x
               for a, b in zip(ring, ring[1:] + ring[:1]) if a[0] == b[0])
    return bool(hits % 2)


def test_two_layer_not_exports_a_keyholed_ring():
    outer = _box(-8, -8, 18, 18)
    hole = _box(-2, -2, 8, 8)
    hp = _two(_placements(), _columns([outer, outer]), _columns([hole], np.int64))
    assert hp.exact and hp.not_rows() == 1
    x, y, sizes = hp.not_()
    assert all(c.dtype == np.int64 and c.ndim == 1 for c in (x, y, sizes))
    assert sizes.tolist() == [len(x)] and len(x) == len(y)
    ring = list(zip(x.tolist(), y.tolist()))
    for px in range(-9, 20, 2):
        for py in range(-9, 20, 2):
            point = (px, py)
            assert _inside(point, ring) == (_inside(point, outer) and not _inside(point, hole))


def _readonly(a):
    a = np.asarray(a)
    a.setflags(write=False)
    return a


@pytest.mark.parametrize("h_change,drop,rows,other", [
    ({"s_child": [2]}, "s_x", {}, {}),
    ({"a_cols": [[1]]}, "tops", {}, {}),
    ({"s_x": _readonly(np.empty(0, np.int64)), "tops": 0}, None, {}, {}),
    ({}, "cell_count", {"cell": []}, {"y": [1.5]}),
    ({}, None, {"sizes": 0}, {}),
    ({}, None, {"y": [1.5], "cell": [1, 2]}, {"cell": []}),
    ({}, None, {"x": [1.5], "sizes": ["invalid"]}, {}),
    ({}, None, {"x": _readonly(np.arange(4)), "sizes": [2]}, {}),
    ({}, None, {"x": _readonly(np.arange(4))}, {"sizes": 0}),
    ({}, None, {"cell": _readonly(np.array([0], np.int64))}, {"cell": []}),
    ({}, None, {"sizes": [[4]]}, {"x": [1.5]}),
    ({}, None, {}, {"cell": []}),
    ({}, None, {}, {}),
])
def test_hierarchy_then_subject_then_intruder_then_reach(h_change, drop, rows, other):
    hier = _placements()
    hier.update(h_change)
    if drop:
        del hier[drop]
    base = _columns([_box(1, 2, 3, 4)], np.int64)
    subject, intruder = {**base, **rows}, {**base, **other}
    _same_error(lambda: _two(hier, subject, intruder, -1), lambda: _admit(hier, subject, intruder, -1))


@pytest.mark.parametrize("method,partners,kwargs,error,text", [
    ("space", False, {"metric": "bad_metric", "zero_distance": "bad_zero"}, KeyError, "'bad_metric'"),
    ("enclosed", True, {"metric": "bad_metric", "zero_distance": "bad_zero"}, KeyError, "'bad_metric'"),
    ("space", False, {"zero_distance": "bad_zero"}, KeyError, "'bad_zero'"),
    ("enclosed", True, {"zero_distance": "bad_zero"}, KeyError, "'bad_zero'"),
    ("space", False, {"le": True}, RuntimeError, "hier: space asked of a pass built without partners"),
    ("space", True, {"le": True, "whole_edges": True}, ValueError, "hier: a space distance beyond the context reach"),
    ("space", True, {"max_projection": 4}, ValueError, "hier: a whole-edge space check on a pass whose partners are cut"),
    ("enclosed", True, {"le": True}, ValueError, "hier: an enclosed distance beyond the context reach"),
    ("enclosed", True, {}, RuntimeError, "hier: enclosed asked of a pass built for space"),
])
def test_query_error_order(method, partners, kwargs, error, text):
    hp = _two(_placements(), _columns([]), _columns([]), partners=partners)
    with pytest.raises(error) as exc:
        getattr(hp, method)(8, **kwargs)
    assert type(exc.value) is error and str(exc.value) == text


def test_crossing_occurrences_refuse_subtraction_and_count():
    ring = _box(0, 0, 10, 10)
    rows = dict(_columns([ring, ring]), cell=[0, 1])
    hp = _two(_placements([2]), rows, _columns([]))
    assert hp.exact is False
    for method in (hp.not_rows, hp.not_):
        with pytest.raises(RuntimeError) as caught:
            method()
        assert type(caught.value) is RuntimeError
        assert str(caught.value) == "hier: a subject cluster crosses an occurrence boundary"


def test_simultaneous_queries_on_one_pass():
    offsets = list(range(0, 4800, 50))
    box = (0, 2, 7, 9)
    hp = _two(_placements(offsets), _columns([_box(*box)], cell=1), _columns([]))
    expected = _rectangle_difference(box, offsets)
    ready = Barrier(4)

    def query(name):
        ready.wait()
        for _ in range(3):
            if name == "not":
                _stream(hp.not_(), expected)
            elif name == "rows":
                assert hp.not_rows() == len(offsets)
            elif name == "enclosed":
                _stream(hp.enclosed(4), _parts([]))
            else:
                assert hp.stats()["occurrences"] == len(offsets)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(query, ("not", "rows", "enclosed", "stats")))


def _relation(box, outer, hole):
    """Classify query boxes with corners away from the two frame boundaries."""
    corners = _box(*box)
    material = [_inside(p, outer) and not _inside(p, hole) for p in corners]
    return 1 if all(material) else (4 if any(material) else 2)


def test_placement_and_image_indexes_hold_the_built_geometry():
    xs = [97]
    hier = _placements(xs)
    table = _kernel.PlacementTable(hier)
    weak = weakref.ref(table)
    boxes = [(0, 0, 4, 4), (8, 7, 12, 11), (25, 10, 27, 14), (14, 11, 18, 15)]
    rows = _columns([_box(*b) for b in boxes], cell=1)
    hier["s_x"][:] = -501
    old = _kernel.HierMergeAudit(hier, rows, threads=1, placements=table)
    del table
    assert weak() is not None
    assert old.image_box() == (97, 0, 124, 15)
    new = _kernel.HierMergeAudit(hier, rows, threads=1, placements=_kernel.PlacementTable(hier))
    assert new.image_box() == (-501, 0, -474, 15)
    outer = _box(96, -1, 117, 20)
    hole = _box(103, 6, 113, 17)
    rings = _columns([outer, hole[::-1]], np.int64)
    region = _kernel.ImageRegion(rings["x"], rings["y"], rings["sizes"], wound=True, threads=1)
    assert not region.unmerged
    rings["x"][:] = 0
    placed = [(x0 + xs[0], y0, x1 + xs[0], y1) for x0, y0, x1, y1 in boxes]
    expected = np.array([_relation(b, outer, hole) for b in placed], np.uint8)
    result = old.relate_to(region, threads=1)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)
    order = [3, 1, 3, 0]
    queries = old.relate_to(region, threads=1, query_rows=order, query_boxes=np.asarray(boxes)[order])
    np.testing.assert_array_equal(queries, expected[order])
    assert np.all(new.relate_to(region, threads=1) == 2)


def _image(x, y, n, wound, unmerged):
    if unmerged and not wound:
        raise ValueError("ImageRegion: unmerged rings must be wound")
    x, y, n = _ring_view(x, y, n)
    if len(x) and (int(x.max()) - int(x.min()) >= 1 << 32 or int(y.max()) - int(y.min()) >= 1 << 32):
        raise ValueError("EdgeGrid: the region spans 2^32 or more")
    return unmerged


@pytest.mark.parametrize("x,y,n,wound,unmerged", [
    ([1.0], [1], [], False, True), ([], [], ["invalid"], True, False),
    (np.arange(4), np.arange(3), [4], True, False),
    (np.arange(4), np.arange(4), ["invalid"], True, False),
    (np.arange(4), np.arange(4), _readonly(np.array([4], np.int64)), True, False),
    (np.zeros((4, 1), np.int32), np.arange(4, dtype=np.int32), [4], False, False),
    (np.array([0, 0, 1 << 32, 1 << 32]), np.array([0, 4, 4, 0]), [4], False, False),
])
def test_image_region_admission_order(x, y, n, wound, unmerged):
    _same_error(lambda: _kernel.ImageRegion(x, y, n, threads=1, wound=wound, unmerged=unmerged),
                lambda: _image(x, y, n, wound, unmerged))


@pytest.mark.parametrize("sizes", [[4.75], ["4"], np.array([4], dtype=">i8")])
def test_sizes_coerced_to_int64_before_coverage(sizes):
    box = (-3, 2, 7, 14)
    rows = {**_columns([_box(*box)]), "sizes": sizes}
    x, y, n, _ = _rows_view(rows)
    assert _kernel.ImageRegion(rows["x"], rows["y"], sizes, threads=1).unmerged == _image(x, y, n, False, False)
    hp = _two(_placements(), rows, _columns([]))
    _stream(hp.not_(), _rectangle_difference(box, [0]))


def test_placement_table_checks_field_order_and_index_values():
    h = _placements([0])
    del h["a_rx"]
    h["s_code"] = []
    _same_error(lambda: _kernel.PlacementTable(h), lambda: _hierarchy_view(h))
    h = _placements([0])
    h.update(s_child=[-1], s_code=[11])
    with pytest.raises(ValueError) as exc:
        _kernel.PlacementTable(h)
    assert type(exc.value) is ValueError and str(exc.value) == "hier: a placement outside the cell table"


def test_live_column_pins_survive_retirement_and_reject_readmission(tmp_path):
    box = (2, 4, 11, 19)
    path = tmp_path / "two.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, _box(*box)))))
    layout = davinci.Layout(str(path))
    layout.read_layer(1)
    pins = {key: layout._column_token(1, 0, key) for key in ("x", "y", "sizes")}
    h = _placements()
    hp = _two(h, {**pins, "cell": [0]}, _columns([]))
    grid = _kernel.ImageRegion(**pins, threads=1)
    assert layout._forget(1, 0, "polygon")
    fresh = layout.read_layer(1)
    fresh.x[:] += 500
    result = _kernel.HierMergeAudit(h, _columns([_box(3, 5, 6, 10)]), threads=1).relate_to(grid, threads=1)
    np.testing.assert_array_equal(result, np.array([1], np.uint8))
    _stream(hp.not_(), _rectangle_difference(box, [0]))
    for call in (lambda: _two(h, {**pins, "cell": [0]}, _columns([])),
                 lambda: _kernel.ImageRegion(**pins, threads=1)):
        with pytest.raises(RuntimeError) as caught:
            call()
        assert type(caught.value) is RuntimeError and str(caught.value) == STALE


def test_size_converter_reshapes_coordinates_after_width_admission():
    def inputs():
        x = np.arange(4, dtype=np.int32)

        class Counts:
            def __array__(self, dtype=None, copy=None):
                set_header(x, shape=(4, 1))
                return np.array([4], np.int64)

        return x, np.arange(4, dtype=np.int32), Counts()

    _same_error(lambda: _kernel.ImageRegion(*inputs()), lambda: _ring_view(*inputs()))


def test_placement_buffers_observe_the_top_converter():
    def inputs():
        h = _placements([10])
        parent = h["s_parent"]

        class Tops:
            def __array__(self, dtype=None, copy=None):
                parent.flags.writeable = False
                return np.array([0], np.int64)

        h["tops"] = Tops()
        return h

    _same_error(lambda: _kernel.PlacementTable(inputs()), lambda: _hierarchy_view(inputs()))
