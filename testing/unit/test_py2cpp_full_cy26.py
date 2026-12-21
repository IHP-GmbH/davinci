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
"""Hierarchy audit columns, halo pairs and lift coordinates on the CPU route."""

from itertools import combinations
import weakref

import numpy as np
import pytest

import _gdsgen as gds
import davinci
from davinci import _kernel as kernel
from davinci.settings import settings

pytestmark = pytest.mark.host
FIELDS = "s_parent s_child s_code s_x s_y a_parent a_child a_code a_x a_y a_cols a_rows a_cx a_cy a_rx a_ry".split()


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _hier(**fields):
    return dict.fromkeys(FIELDS, ()) | {"cell_count": 1, "tops": [0]} | fields


def _box(x, y=0, size=4):
    return [(x, y), (x, y + size), (x + size, y + size), (x + size, y)]


def _rows(rings, dtype=np.int32, cell=0):
    points = np.array([p for ring in rings for p in ring], dtype).reshape(-1, 2)
    return dict(x=points[:, 0].copy(), y=points[:, 1].copy(), sizes=np.array(list(map(len, rings)), np.uint32),
                cell=np.full(len(rings), cell, np.int16))


def _bounds(ring):
    x, y = zip(*ring)
    return min(x), min(y), max(x), max(y)


def _touch(a, b, halo=0):
    return max(a[0], b[0]) <= min(a[2], b[2]) + halo and max(a[1], b[1]) <= min(a[3], b[3]) + halo


def _facts(rings):
    boxes = [_bounds(ring) for ring in rings]
    kinds, areas = [], []
    for ring, (left, bottom, right, top) in zip(rings, boxes):
        area = abs(sum(x * v - y * u for (x, y), (u, v) in zip(ring, ring[1:] + ring[:1])))
        rect = area == 2 * (right - left) * (top - bottom) and len(ring) == 4
        plain = len(set(ring)) == len(ring) and area < 2 * (right - left) * (top - bottom)
        kind = 3 if not area else 1 if rect else 2 if plain else 0
        areas.append(area if kind in (1, 2) else 0)
        kinds.append(kind)
    dirty = [kind in (0, 3) for kind in kinds]
    for i, j in combinations(range(len(boxes)), 2):
        if _touch(boxes[i], boxes[j]) and not (boxes[i] == boxes[j] and kinds[i] == kinds[j] == 1):
            dirty[i] = dirty[j] = True
    return {"row_boxes": np.array(boxes, np.int64).reshape(-1, 4),
            "row_area2": np.array(areas, np.int64), "row_kinds": np.array(kinds, np.uint8),
            "row_dirty": np.array(dirty, bool)}


FRAME = [(0, 0), (0, 8), (8, 8), (8, 0), (0, 0), (2, 2), (6, 2), (6, 6), (2, 6), (2, 2)]
MIXED = [_box(-10), _box(-10), FRAME, [(20, 0), (22, 4), (24, 0)], [(40, 0), (42, 0), (44, 0)]]


@pytest.mark.parametrize("rings", [[], [_box(-(1 << 31))], [_box((1 << 31) - 5)], MIXED, [_box(4), _box(8)]])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_column_views_and_live_native_pins(rings, dtype):
    audit = kernel.HierMergeAudit(_hier(), _rows(rings, dtype), threads=1)
    facts = _facts(rings)
    assert audit.isolated == (not facts["row_dirty"].any())
    assert not audit.refused
    saved = {}
    for name, expected in facts.items():
        get = getattr(audit, name)
        arr, pin = get(), get(_native=True)
        np.testing.assert_array_equal(arr, expected, strict=True)
        if arr.size:
            assert not arr.flags.writeable and not arr.flags.owndata
            assert np.shares_memory(arr, pin.export())
        saved[name] = arr, pin
    assert audit.release_index()
    del audit, get
    for name, (arr, pin) in saved.items():
        np.testing.assert_array_equal(arr, facts[name], strict=True)
        np.testing.assert_array_equal(pin.export(), facts[name].ravel(), strict=True)


def test_placement_axes_and_rebuild_after_retiring_core_inputs(tmp_path):
    ring = _box(2, 1)
    path = tmp_path / "audit.gds"
    path.write_bytes(gds.library(gds.structure("TOP", gds.boundary(1, 0, ring))))
    layout = davinci.Layout(str(path))
    layer = layout.read_layer(1)
    rows = {k: layout._column_token(1, 0, k) for k in ("x", "y", "sizes")}
    rows["cell"] = [1]
    h = _hier(cell_count=3, s_parent=[0, 0], s_child=[1, 1], s_code=[0, 1], s_x=[0, 100], s_y=[0, 0])
    table = kernel.PlacementTable(h)
    held = weakref.ref(table)
    audit = kernel.HierMergeAudit(h, rows, placements=table, threads=1)
    axes = np.zeros(3, np.uint8)
    axes[0] = 1
    for code in h["s_code"]:
        axes[1] |= 1 << (code % 2)
    exported, pin = audit.axis_classes(), audit.axis_classes(_native=True)
    np.testing.assert_array_equal(exported, axes, strict=True)
    exported[:] = 0
    assert audit.release_index() and layout._forget(1, 0, "polygon")
    del rows, table, layer
    assert held() is not None
    np.testing.assert_array_equal(pin.export(), axes, strict=True)
    np.testing.assert_array_equal(audit.polygon_vertex_counts([0]), np.array([4], np.int64))
    assert audit.index_held


@pytest.mark.parametrize("selection", [[], [0], [1, 0, 1]])
@pytest.mark.parametrize("grid", [True, False])
def test_native_marker_and_count_selection(selection, grid):
    rings = [_box(0), _box(13, 2)]
    audit = kernel.HierMergeAudit(_hier(), _rows(rings), threads=1)
    pairs = set()
    for i in selection:
        ring = rings[i]
        for k, point in enumerate(ring):
            if grid and (point[0] % 3 or point[1] % 2):
                pairs.add(point * 4)
            if not grid:
                pairs.add(ring[k - 1] + point * 2 + ring[(k + 1) % 4])
    want = np.array(sorted(pairs), np.int64).reshape(-1, 8)
    ids = kernel.facade_column(np.array(selection, np.int16), _native=True)
    args = dict(grid=grid, gx=3, gy=2)
    np.testing.assert_array_equal(audit.polygon_markers(ids, **args), want, strict=True)
    np.testing.assert_array_equal(audit.polygon_markers(ids, _native=True, **args).export(), want.ravel(), strict=True)
    counts = np.array([len(rings[i]) for i in selection], np.int64)
    np.testing.assert_array_equal(audit.polygon_vertex_counts(ids, _native=True).export(), counts, strict=True)


@pytest.mark.parametrize("rings", [[], [_box(0)], [_box(0), _box(0), _box(6), _box(40)]])
@pytest.mark.parametrize("halo,exact", [(0, True), (2, False)])
def test_halo_columns(rings, halo, exact):
    boxes = [_bounds(ring) for ring in rings]
    hits = [(i, j) for i, j in combinations(range(len(rings)), 2) if _touch(boxes[i], boxes[j], halo)]
    ij = np.array(hits, np.int64).reshape(-1, 2)
    want = (ij[:, 0], ij[:, 1], np.empty((0, 3), np.int64))
    for native in (False, True):
        got = kernel.halo_map(_hier(), _rows(rings), 0, halo, threads=1, exact=exact, _native=native)
        for col, expected in zip(got, want):
            np.testing.assert_array_equal(col.export() if native else col, expected.ravel() if native else expected,
                                          strict=True)


@pytest.mark.parametrize("left", [None, -(1 << 31), (1 << 31) - 1])
@pytest.mark.parametrize("narrow,native", [(False, False), (True, False), (True, True), (False, True)])
def test_lift_widths_and_omitted_sides(left, narrow, native):
    rings = [] if left is None else [_box(left)]
    subject, empty = _rows(rings, np.int64), _rows([], np.int32)
    for want_and, want_not in ((True, True), (True, False), (False, True)):
        got = kernel.lift_clip(_hier(), subject, empty, 0, want_and, want_not, threads=1, narrow=narrow, _native=native)
        for result, enabled, ref in zip(got, (want_and, want_not), (empty, subject)):
            if not enabled:
                assert result is None
                continue
            for key, col in zip(("x", "y", "sizes", "cell"), (*result[0], result[1])):
                vals = ref[key]
                small = narrow and key in ("x", "y")
                if small and (np.any(vals < -(1 << 31)) or np.any(vals > (1 << 31) - 1)):
                    assert col is None
                else:
                    expect = vals.astype(np.int32 if small else np.int64)
                    np.testing.assert_array_equal(col.export() if native else col, expect, strict=True)


def test_dense_lattice_refusals():
    h = _hier(cell_count=2, a_parent=[0], a_child=[1], a_code=[0], a_x=[0], a_y=[0], a_cols=[257],
              a_rows=[257], a_cx=[0], a_cy=[0], a_rx=[0], a_ry=[0])
    rows = _rows([_box(0)], cell=1)
    assert (h["a_cols"][0] * (2 * h["a_rows"][0] - 1)) > 2**16
    assert kernel.halo_map(h, rows, 0, 0, threads=1) is None
    audit = kernel.HierMergeAudit(h, rows, threads=1)
    assert audit.refused and not audit.isolated
    with pytest.raises(ValueError) as caught:
        audit.polygon_markers([-1])
    assert type(caught.value) is ValueError
    assert str(caught.value) == "hier polygon markers: unproved rows or invalid grid"


@pytest.mark.parametrize("method,ids,opts,message", [
    ("polygon_markers", [[8]], {"grid": True, "gx": 0}, "hier polygon markers: rows must be one-dimensional"),
    ("polygon_markers", [-1], {"grid": True, "gx": 0}, "hier polygon markers: unproved rows or invalid grid"),
    ("polygon_markers", [2], {}, "hier polygon markers: row is not clean"),
    ("polygon_vertex_counts", [[-1]], {}, "hier vertex counts: rows must be one-dimensional"),
    ("polygon_vertex_counts", [-1], {}, "hier vertex counts: row is not clean"),
])
def test_selection_refusal_order(method, ids, opts, message):
    audit = kernel.HierMergeAudit(_hier(), _rows([_box(0)]), threads=1)
    with pytest.raises(ValueError) as caught:
        getattr(audit, method)(ids, **opts)
    assert type(caught.value) is ValueError and str(caught.value) == message


@pytest.mark.parametrize("name", ["build", "lift", "halo"])
def test_hierarchy_checked_before_rows(name):
    h = _hier(s_x=[3])
    rows = _rows([_box(0)]) | {"cell": []}
    with pytest.raises(ValueError) as caught:
        if name == "build":
            kernel.HierMergeAudit(h, rows)
        elif name == "lift":
            kernel.lift_clip(h, rows, {}, 0)
        else:
            kernel.halo_map(h, rows, 0, 0)
    assert type(caught.value) is ValueError
    assert str(caught.value) == "hier placements: s_x has 1 values, s_parent 0"


def test_lattice_columns_include_self_pairs_only_in_the_lattice():
    h = _hier(cell_count=2, a_parent=[0], a_child=[1], a_code=[0], a_x=[0], a_y=[0],
              a_cols=[3], a_rows=[1], a_cx=[3], a_cy=[0], a_rx=[0], a_ry=[20])
    rings = [_box(0), _box(6)]
    placed = [(m, i, _bounds([(x + 3 * m, y) for x, y in r])) for m in range(3) for i, r in enumerate(rings)]
    pairs, lattice = set(), set()
    for (m, i, box), (other, j, neighbour) in combinations(placed, 2):
        if _touch(box, neighbour):
            if m != other:
                lattice.add((min(i, j), max(i, j), 0))
            if i != j:
                pairs.add((min(i, j), max(i, j)))
    got = kernel.halo_map(h, _rows(rings, cell=1), 0, 0, threads=1, _native=True)
    want = np.array(sorted(pairs), np.int64).reshape(-1, 2)
    np.testing.assert_array_equal(got[0].export(), want[:, 0], strict=True)
    np.testing.assert_array_equal(got[1].export(), want[:, 1], strict=True)
    np.testing.assert_array_equal(got[2].export().reshape(-1, 3), np.array(sorted(lattice), np.int64), strict=True)


def test_lift_orders_the_slabs_around_a_hole(monkeypatch):
    monkeypatch.delenv("DAVINCI_LIFT_EXACT", raising=False)
    outer, hole = _box(-8, -8, 20), _box(-3, -3, 10)
    subject, cutter = _rows([outer]), _rows([hole], np.int64)
    both = kernel.lift_clip(_hier(), subject, cutter, 0, True, True, threads=1, narrow=True, _native=True)
    a, b, c, d = _bounds(outer)
    left, bottom, right, top = _bounds(hole)
    parts = [(a, b, left, d), (left, b, right, bottom), (left, top, right, d), (right, b, c, d)]
    for (rings, owners), boxes in zip(both, ([_bounds(hole)], parts)):
        expected = _rows([[(x1, y0), (x0, y0), (x0, y1), (x1, y1)] for x0, y0, x1, y1 in boxes])
        for key, col in zip(("x", "y", "sizes", "cell"), (*rings, owners)):
            want = expected[key].astype(np.int32 if key in ("x", "y") else np.int64)
            np.testing.assert_array_equal(col.export(), want, strict=True)
