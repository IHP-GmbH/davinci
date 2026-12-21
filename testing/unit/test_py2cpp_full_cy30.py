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
"""Differential tests of retained halo maps and regular distance markers."""

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from test_py2cpp_full_cy29 import (ARRAY, HIGH, LOW, SINGLE, add_placements, assert_error, box, frame_plan,
                                   frame_rows)
from davinci import _kernel as kernel
from davinci.arrays import EdgePairArray
from davinci.settings import settings

pytestmark = pytest.mark.host
NAMES = "a_x1 a_y1 a_x2 a_y2 b_x1 b_y1 b_x2 b_y2".split()


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _fields(rows, dtype, pinned=False):
    cols = np.array(rows, dtype=dtype).reshape(-1, 8).T
    return SimpleNamespace(**dict(zip(NAMES, [kernel.facade_column(c, _native=True) if pinned else c for c in cols])))


def _canonical(rows, symmetric, dtype):
    # each pair once, keyed by its two edges in order for a symmetric pair, kept as first met and listed by key
    # (decision 349: the frames keep the pick their kernel made)
    kept = {}
    for row in rows:
        a, b = tuple(row[:4]), tuple(row[4:])
        kept.setdefault(b + a if symmetric and b < a else a + b, a + b)
    return np.asarray([kept[k] for k in sorted(kept)], dtype).reshape(-1, 8).T.copy()


def _join(first, second, symmetric):
    def read(side):
        return np.ascontiguousarray([np.asarray(getattr(side, k)) for k in NAMES], np.int64)
    a, b = read(first), read(second)
    if a.ndim != 2 or b.ndim != 2:
        rank = a.ndim if a.ndim != 2 else b.ndim
        raise ValueError(f"Buffer has wrong number of dimensions (expected 2, got {rank})")
    return _canonical([*a.T, *b.T], symmetric, np.asarray(first.a_x1).dtype)


A = (LOW, 5, LOW + 2, 9, 3, 7, 12, HIGH)
B = (8, -1, 13, -1, 0, 2, 0, 6)


@pytest.mark.parametrize("rows,others", [([], []), ([A], []), ([B, A, B], [B[4:] + B[:4], A])])
@pytest.mark.parametrize("symmetric", [False, True])
def test_join_columns_in_native_and_public_order(rows, others, symmetric):
    a, b = _fields(rows, np.int32), _fields(others, np.int64)
    want = _join(a, b, symmetric)
    got = kernel.join_check_pairs(a, b, symmetric)
    np.testing.assert_array_equal(got, want, strict=True)
    assert got.flags.c_contiguous and got.flags.writeable
    pinned = _fields(others, np.int64, True)
    owned = kernel.join_check_pairs(a, pinned, symmetric, _native=True)
    assert owned.size == len(want.T)
    # Consume a packed result directly, then mutate a published coordinate.
    facade = EdgePairArray._from_native(owned)
    np.testing.assert_array_equal(kernel.join_check_pairs(facade, a, symmetric), want, strict=True)
    assert facade._native_pairs is owned
    flags = facade.symmetric
    np.testing.assert_array_equal(flags, np.full(want.shape[1], symmetric, bool), strict=True)
    if want.shape[1]:
        facade.a_x1[0] = 456
        np.testing.assert_array_equal(kernel.join_check_pairs(facade, a, symmetric), _join(facade, a, symmetric), strict=True)


def test_join_compatibility_errors_and_order(monkeypatch):
    a, b = _fields([B], np.int32), _fields([B], np.int64)
    b.b_y2 = np.array([2**31])
    assert_error(OverflowError, "frame sizing: coordinate exceeds run width", kernel.join_check_pairs, a, b, False)
    a.a_y2 = np.zeros(2, np.int64)
    del b.a_y1
    with pytest.raises(ValueError) as want:
        _join(a, b, False)
    assert_error(type(want.value), str(want.value), kernel.join_check_pairs, a, b, False)
    from davinci import placement
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 255)
    assert_error(MemoryError, "check join: input copies exceed projection budget", kernel.join_check_pairs, a, b, True)


def test_join_foreign_getter_snapshots():
    a = _fields([B], np.int64)
    b = _fields([], np.int32)

    class Other:
        def __getattr__(self, key):
            if key == "a_x2":
                a.a_x1[:] = 999
            return getattr(b, key)

    got = kernel.join_check_pairs(a, Other(), False)
    np.testing.assert_array_equal(got, _canonical([B], False, np.int64), strict=True)
    assert a.a_x1[0] == 999


def test_join_reports_missing_field_before_rank():
    first = SimpleNamespace(**{key: np.zeros((1, 1), np.int32) for key in NAMES})
    second = _fields([B], np.int64)
    del second.b_x2
    with pytest.raises(AttributeError) as missing:
        _join(first, second, False)
    assert_error(AttributeError, str(missing.value), kernel.join_check_pairs, first, second, False)
    second.b_x2 = np.array([B[6]])
    with pytest.raises(ValueError) as rank:
        _join(first, second, False)
    assert_error(ValueError, str(rank.value), kernel.join_check_pairs, first, second, False)


def _row_view(columns):
    x, y, starts, counts, owners = (np.ascontiguousarray(c, dtype=np.int64) for c in columns)
    if len(x) != len(y) or len(starts) != len(counts) or len(owners) != len(counts):
        raise ValueError("regular check: unequal column lengths")
    return x, y, starts, counts, owners


def _bbox(ring):
    xs, ys = zip(*ring)
    return min(xs), min(ys), max(xs), max(ys)


def _halo(images, halo):
    # One item is an own ring or one child placement of the top cell.
    pairs, lattice = set(), set()
    for (p, a, item), (q, b, other) in combinations(images, 2):
        ax, ay, ar, at = _bbox(a)
        bx, by, br, bt = _bbox(b)
        if max(ax - br, bx - ar, ay - bt, by - at) <= halo:
            lo, hi = sorted((p, q))
            if lo != hi:
                pairs.add((lo, hi))
            if item is not None and other is not None and item != other:
                lattice.add((lo, hi, 0))
    arr = np.asarray(sorted(pairs), np.int64).reshape(-1, 2)
    return arr[:, 0], arr[:, 1], np.asarray(sorted(lattice), np.int64).reshape(-1, 3)


@pytest.mark.parametrize("halo", [0, 1, 2, 50])
def test_halo_rows_and_sibling_arrays(halo):
    plan = frame_plan()
    add_placements(plan, SINGLE, [1], [1], [4])
    add_placements(plan, ARRAY, [1], [1], [5])
    plan["a_csx"][:] = 11
    rings = [box(0), box(12)]
    rows = frame_rows(rings, [1, 0])
    images = [(0, [(x + dx, y) for x, y in rings[0]], i) for i, dx in enumerate((4, 5, 16))]
    want = _halo(images + [(1, rings[1], None)], halo)
    answer = kernel.retained_halo(plan, *rows, halo, halo == 0)
    for got, expected in zip(answer, want):
        np.testing.assert_array_equal(got, expected, strict=True)
    pins = [kernel.facade_column(v, _native=True) for v in rows]
    answer = kernel.retained_halo(plan, *pins, halo, halo == 0, _native=True)
    for got, expected in zip(answer, want):
        np.testing.assert_array_equal(got.export(), expected.ravel(), strict=True)


def test_exact_halo_excludes_the_hole():
    ring = [(0, 0), (0, 30), (30, 30), (30, 0), (0, 0),
            (5, 5), (25, 5), (25, 25), (5, 25), (5, 5), (0, 0)]
    rows = frame_rows([ring, box(9, 9)], [0, 0])
    for exact in (True, False):
        expected = [] if exact else [(0, 1)]
        a, b, lattice = kernel.retained_halo(frame_plan(), *rows, 0, exact)
        assert list(zip(a, b)) == expected
        assert lattice.shape == (0, 3)


def _options():
    return SimpleNamespace(subject_faces="material", partner_faces="material", pool="intra", d=5,
                           different_polygons=False, metric="projection", angle=90., zero_distance="never",
                           min_projection=0, max_projection=-1, shielded=False, whole_edges=True, symmetric=True)


def _width_pairs(rings, placements, distance, dtype):
    # Opposite clockwise edges of each disjoint axis-aligned rectangle in its cell's frame -- the left edge before
    # the right, the top before the bottom: the reference's polygon order, its deep mode's pick -- placed through
    # every placement (a point map and whether it mirrors, when each edge runs the other way).
    pairs = []
    for ring in rings:
        l, b, r, t = _bbox(ring)
        cell = []
        if r - l < distance:
            cell.append((l, b, l, t, r, t, r, b))
        if t - b < distance:
            cell.append((l, t, r, t, r, b, l, b))
        for place, mirrors in placements:
            for row in cell:
                p = [place(row[k], row[k + 1]) for k in (0, 2, 4, 6)]
                if mirrors:
                    p = [p[1], p[0], p[3], p[2]]
                pairs.append(tuple(v for point in p for v in point))
    return _canonical(pairs, True, dtype)


@pytest.mark.parametrize("rings", [[], [box(2)], [box(2), box(2), box(26)]])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_regular_width_expansion_and_dedup(rings, dtype):
    plan = frame_plan()
    add_placements(plan, SINGLE, [1, 1], [1, 3], [17, 200])
    rows = frame_rows(rings, [1] * len(rings), dtype)
    spec = _options()
    expected = _width_pairs(rings, [(lambda x, y: (x + 17, y), False), (lambda x, y: (200 + y, x), True)], spec.d, dtype)
    got = kernel.regular_distance(plan, rows, None, spec, 1, spec.d + 2)
    np.testing.assert_array_equal(got, expected, strict=True)
    assert got.flags.c_contiguous
    pins = tuple(kernel.facade_column(c, _native=True) for c in rows)
    owned = kernel.regular_distance(plan, pins, None, spec, 1, 7, _native=True)
    cols = kernel._p4_export_pair_array(owned)
    np.testing.assert_array_equal(np.asarray(cols[:8]), expected, strict=True)
    np.testing.assert_array_equal(cols[8], np.ones(expected.shape[1], bool), strict=True)


def test_regular_two_layer_distance():
    plan, spec = frame_plan(), _options()
    spec.pool, spec.symmetric = "two_layer", False
    spec.subject_faces = spec.partner_faces = "empty"
    first = frame_rows([box(0)], [0])
    second = frame_rows([box(12)], [0], np.int64)
    got = kernel.regular_distance(plan, first, second, spec, 1, 7)
    want = [(10, 4, 10, 0, 12, 0, 12, 4)]
    np.testing.assert_array_equal(got, _canonical(want, False, np.int32), strict=True)


def test_regular_errors_follow_argument_order(monkeypatch):
    from davinci import placement

    plan, spec = frame_plan(), _options()
    rows = list(frame_rows([box(0)], [0]))
    spec.subject_faces = "invalid"
    rows[4] = []
    with pytest.raises(ValueError) as want:
        _row_view(rows)
    assert_error(type(want.value), str(want.value), kernel.regular_distance, plan, rows, None, spec, 1, 7)
    rows[4] = [99]
    assert_error(KeyError, "'invalid'", kernel.regular_distance, plan, rows, None, spec, 1, 7)
    spec.subject_faces = "material"
    rows[2] = [-1]
    assert_error(ValueError, "regular check: invalid row attribution", kernel.regular_distance, plan, rows, None, spec, 1, 7)
    rows[4] = [0]
    assert_error(ValueError, "regular check: invalid row window", kernel.regular_distance, plan, rows, None, spec, 1, 7)
    monkeypatch.setattr(placement, "_memory_box_bytes", lambda: 1)
    assert_error(MemoryError, "regular check: source columns exceed projection budget",
                 kernel.regular_distance, {}, rows, None, spec, 1, 7)


def test_retained_halo_refusals():
    plan = frame_plan()
    x, y, starts, sizes, owners = frame_rows([box(0)], [1])
    assert_error(ValueError, "retained halo: invalid row columns", kernel.retained_halo,
                 plan, x, y, [1], sizes, [99], 0, True)
    assert_error(ValueError, "retained halo: vertices do not tile rows", kernel.retained_halo,
                 plan, x, y, starts, sizes - 1, owners, 0, True)
    add_placements(plan, ARRAY, [1], [1], [0])
    plan["a_cols"][:] = 65537
    plan["a_csx"][:] = 0
    assert_error(RuntimeError, "retained halo: index refused", kernel.retained_halo,
                 plan, x, y, starts, sizes, owners, 1, False)


def test_retained_integer_gather_and_real_export():
    plan = frame_plan()
    add_placements(plan, SINGLE, [2, 1, 1], [2, 3, 1], [-8, HIGH, LOW])
    plan["s_parent_ct"] = np.array([3.5, 99.75, -9.75])[::-1]
    plan["ct_angle"] = np.array([0., 0., 0., 90., 45.], dtype=">f8")
    result = kernel.retained_plan(plan, [1, 1])
    ids = np.array([1, 2])
    for key in SINGLE:
        want = np.ascontiguousarray(plan[key], np.int64)[ids].astype(plan[key].dtype, copy=False)
        np.testing.assert_array_equal(result[key], want, strict=True)
    want = np.array([0., 0., 0., 90., 0.])
    np.testing.assert_array_equal(result["ct_angle"], want, strict=True)
    plan["ct_angle"][:] = -1
    np.testing.assert_array_equal(result["ct_angle"], want, strict=True)


def _measure_layer(rows):
    x, y, starts, counts, _ = rows
    return SimpleNamespace(_host_row_vertices=lambda: (x, y, counts, starts), _dbu=lambda: 8)


@pytest.mark.parametrize("rings", [[], [box(0)], [box(-10), box(-10), box(50, width=7)]])
def test_double_copy_from_const_measurement(rings):
    layer = _measure_layer(frame_rows(rings, [0] * len(rings)))
    expected = np.array([(_bbox(r)[2] - _bbox(r)[0]) / 8. for r in rings], np.float64)
    got = kernel.port_p4_measure(layer, "bbox.width")
    again = kernel.port_p4_measure(layer, "bbox.width")
    got[:] = -1
    np.testing.assert_array_equal(again, expected, strict=True)
