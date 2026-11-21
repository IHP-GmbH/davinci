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
"""Polygon corners and off-grid vertices of a MERGED layer: one walk over its merged rings.

A merged receiver's ``with_angle`` / ``without_angle`` and ``ongrid`` read the
layer's merged region as it is -- no second union, no flattened copy of the
source rows -- through the region's corner walk
(``operations/corner_operation.cpp``) and vertex walk
(``api/polygon/grid.cpp``), both at the run's full coordinate width.

The oracle is KLayout 0.30.9 through ``klayout.db``: ``Region.with_angle``
(corner edge pairs, both edges in the polygon's clockwise direction, the
corner between them) and ``Region.grid_check``, on the flattened merged
layer. Covered: flat and hierarchical input (rotated, mirrored, arrayed and
nested placements, overlapping placements that leave rows to the flat part),
int32 and int64 coordinates, holes, seams of abutting shapes, point
contacts, crossings, collinear vertices, a huge polygon, and a tenfold
scaling guard.
"""

import math

import klayout.db as db
import numpy as np
import pytest

import _gdsgen as g
import davinci
from davinci import _kernel as core
from davinci import cpproute
from davinci.cpproute import CppLayer
from davinci.settings import settings


@pytest.fixture(autouse=True)
def native_settings(monkeypatch):
    """Keep every command on the CPU."""
    monkeypatch.setattr(settings, "device", "cpu")


def refused(*args, **kwargs):
    """Stand in for a preserved Python body: reaching it fails the test."""
    raise AssertionError("preserved body executed")


def _ring(*points):
    """A ring as a list of integer points."""
    return [tuple(p) for p in points]


def _box(x0, y0, x1, y1):
    """A four-vertex ring."""
    return _ring((x0, y0), (x1, y0), (x1, y1), (x0, y1))


# Every case the merged walk must read exactly as KLayout's merged polygons:
# an acute triangle, an obtuse spike, an L, two boxes abutting at an off-grid
# seam, two overlapping boxes (the merge makes their crossing vertices), a
# donut drawn with a cut line, two boxes kissing at a point, a collinear
# vertex drawn into a polygon, a 45-degree octagon and an off-grid wedge.
SHAPES = [
    _ring((0, 0), (4000, 0), (0, 1000)),
    _ring((6000, 0), (9000, 200), (6000, 400)),
    _ring((10000, 0), (10000, 3000), (11000, 3000), (11000, 1000), (13000, 1000), (13000, 0)),
    _box(14001, 0, 15003, 1000), _box(15003, 0, 16000, 1000),
    _box(17000, 0, 19000, 2000), _box(18000, 1000, 20000, 3000),
    _ring((21000, 0), (21000, 5000), (26000, 5000), (26000, 0), (21000, 0), (22000, 1000),
          (25000, 1000), (25000, 4000), (22000, 4000), (22000, 1000), (21000, 0)),
    _box(27000, 0, 28001, 1001), _box(28001, 1001, 29000, 2000),
    _ring((30000, 0), (31002, 0), (32000, 0), (30000, 1000)),
    [(33000 + round(1000 * math.cos(k * math.tau / 8 + math.pi / 8)),
      1000 + round(1000 * math.sin(k * math.tau / 8 + math.pi / 8))) for k in range(8)],
    _ring((36003, 7), (38991, 1203), (36001, 2997)),
]
WINDOWS = [(0, 87), (90,), (87, 181), (181, 360), (0, 360), (-100, -1), (100, 0)]


def _design(tmp_path, deep):
    """Write the cases flat in TOP, or deep: in LEAF under rotated, mirrored, arrayed, nested placements.

    The deep form also places a Manhattan PATCH over one LEAF image's L and
    seam boxes, so some rows are dirty and reach the flat part of the
    hierarchical answer (its crossings are integer, as KLayout's are).
    """
    shapes = b"".join(g.boundary(1, 0, ring) for ring in SHAPES)
    if deep:
        cells = g.structure("LEAF", shapes)
        cells += g.structure("INNER", g.sref("LEAF", 0, 0))
        cells += g.structure("PATCH", g.boundary(1, 0, _box(10500, 500, 14500, 1500)))
        refs = b"".join(g.sref("INNER", 0, 100000 * (k + 1), angle=90 * k, reflect=bool(k % 2))
                        for k in range(4))
        refs += g.aref("LEAF", 0, 600000, 2, 2, 50000, 20000)
        refs += g.sref("LEAF", 0, 900000) + g.sref("PATCH", 0, 900000)
        cells += g.structure("TOP", refs)
    else:
        cells = g.structure("TOP", shapes)
    path = tmp_path / ("deep.gds" if deep else "flat.gds")
    path.write_bytes(g.library(cells))
    return str(path)


def _oracle_region(path):
    """KLayout's flattened merged layer 1/0 of a written design.

    The recursive-iterator region reads its layout lazily, so the polygons
    are copied into a plain region before the layout goes away.
    """
    layout = db.Layout()
    layout.read(path)
    region = db.Region()
    for polygon in db.Region(layout.top_cell().begin_shapes_rec(layout.find_layer(1, 0))).each():
        region.insert(polygon)
    region.merged_semantics = True
    return region


def _kl_pairs(pairs):
    """KLayout edge pairs as sorted 8-tuples."""
    return sorted((p.first.x1, p.first.y1, p.first.x2, p.first.y2,
                   p.second.x1, p.second.y1, p.second.x2, p.second.y2) for p in pairs.each())


def _pairs(layer):
    """A davinci edge-pair layer as sorted 8-tuples."""
    arr = layer.edge_pair_array
    columns = [np.asarray(getattr(arr, key)).tolist() for key in
               ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")]
    return sorted(zip(*columns))


def _window(bounds):
    """The klayout.db window of one polygon angle argument list (clamped, half open)."""
    lo = bounds[0]
    hi = bounds[1] if len(bounds) == 2 else lo + 1e-4
    lo, hi = min(max(lo, 0.0), 360.0), min(max(hi, 0.0), 360.0)
    return lo, max(lo, hi)


def _guard(monkeypatch):
    """Fail on any preserved body and count the merged kernels' calls."""
    monkeypatch.setattr(CppLayer, "_cpp_fallback", refused)
    monkeypatch.setattr(CppLayer, "_cpp_interface", refused)
    calls = {"corners": 0, "grid": 0, "raw": 0}
    merged, grid, raw = core.port_p3_merged_corners, core.port_p3_grid, core.port_p3_corners

    def merged_counted(*args, **kwargs):
        calls["corners"] += 1
        return merged(*args, **kwargs)

    def grid_counted(*args, **kwargs):
        calls["grid"] += 1
        return grid(*args, **kwargs)

    def raw_counted(*args, **kwargs):
        calls["raw"] += 1
        return raw(*args, **kwargs)

    monkeypatch.setattr(core, "port_p3_merged_corners", merged_counted)
    monkeypatch.setattr(core, "port_p3_grid", grid_counted)
    monkeypatch.setattr(core, "port_p3_corners", raw_counted)
    return calls


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("name", ["with_angle", "without_angle"])
@pytest.mark.parametrize("bounds", WINDOWS)
def test_merged_corners_equal_klayout(tmp_path, monkeypatch, deep, name, bounds):
    """Directed corner pairs of the merged layer equal klayout.db's, flat and deep."""
    path = _design(tmp_path, deep)
    lo, hi = _window(bounds)
    want = _kl_pairs(_oracle_region(path).with_angle(lo, hi, name == "without_angle"))
    calls = _guard(monkeypatch)
    before = cpproute.route_counts()["cpp"].get(name, 0)
    layer = davinci.Layout(path).read_layer(1, 0)
    assert _pairs(getattr(layer, name)(*bounds)) == want
    assert cpproute.route_counts()["cpp"].get(name, 0) > before
    assert calls["raw"] == 0
    if not deep:
        assert calls["corners"] == 1


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("grid", [(0.005,), (0.003, 0.002), (0, 0.003), (0.003, 0)])
def test_merged_grid_points_equal_klayout(tmp_path, monkeypatch, deep, grid):
    """Off-grid vertices of the merged layer equal klayout.db's grid check, flat and deep."""
    path = _design(tmp_path, deep)
    gx = round(grid[0] * 1000)
    gy = round(grid[-1] * 1000)
    want = _kl_pairs(_oracle_region(path).grid_check(gx, gy))
    calls = _guard(monkeypatch)
    layer = davinci.Layout(path).read_layer(1, 0)
    assert _pairs(layer.ongrid(*grid)) == want
    if not deep:
        assert calls["grid"] == 1


def _stream(rings, dtype, shift=0):
    """Rings as native ``(x, y, sizes)`` columns, moved by ``shift`` on both axes."""
    return (np.array([p[0] + shift for r in rings for p in r], dtype=dtype),
            np.array([p[1] + shift for r in rings for p in r], dtype=dtype),
            np.array([len(r) for r in rings], dtype=np.int64))


def _kl_shapes():
    """The cases as a merged klayout.db region."""
    region = db.Region()
    for ring in SHAPES:
        region.insert(db.Polygon([db.Point(x, y) for x, y in ring]))
    region.merged_semantics = True
    return region


def _rows(first, second, shift=0):
    """Two native ``(n, 4)`` columns as sorted 8-tuples, moved back by ``shift``."""
    return sorted(tuple(int(v) - shift for v in a) + tuple(int(v) - shift for v in b)
                  for a, b in zip(np.asarray(first).tolist(), np.asarray(second).tolist()))


@pytest.mark.parametrize("dtype,shift", [(np.int32, 0), (np.int64, 0), (np.int64, 30 * 2 ** 33)])
@pytest.mark.parametrize("merge", [False, True])
def test_kernels_at_both_widths(dtype, shift, merge):
    """The compiled calls answer klayout.db exactly at int32 and past int32, merged or not yet merged.

    KLayout's coordinates are 32-bit, so the int64 subject is the same
    geometry moved by a multiple of every grid, and its answer is moved back.
    """
    region = core.Region.from_rings(0, *_stream(SHAPES, dtype, shift), merge=merge)
    oracle = _kl_shapes()
    for lo, hi in (_window(w) for w in WINDOWS):
        for negate in (False, True):
            got = _rows(*core.port_p3_merged_corners(region, lo, hi, negate), shift)
            assert got == _kl_pairs(oracle.with_angle(lo, hi, negate)), (lo, hi, negate)
    for gx, gy in ((5, 5), (3, 2), (0, 3), (3, 0)):
        points = np.asarray(core.port_p3_grid(region, gx, gy))
        assert _rows(points, points, shift) == _kl_pairs(oracle.grid_check(gx, gy))


def test_merged_region_is_read_in_place():
    """The merged walk neither changes nor copies a merged region's rings."""
    region = core.Region.from_rings(0, *_stream(SHAPES, np.int64), merge=True)
    before = tuple(np.array(c, copy=True) for c in region.rings())
    core.port_p3_merged_corners(region, 0, 87, False)
    core.port_p3_grid(region, 5, 5)
    for actual, original in zip(region.rings(), before):
        np.testing.assert_array_equal(actual, original)


def test_huge_polygon_against_many_small_shapes():
    """A 200,000-vertex polygon with 10,000 boxes it swallows and 10,000 apart: exact against klayout.db.

    The boxes never cross the curve, so both merges are exact integer
    operations and any difference would be the walk's.
    """
    n = 200000
    radius = 10 ** 7
    huge = [(round(radius * math.cos(k * math.tau / n)), round(radius * math.sin(k * math.tau / n)))
            for k in range(n)]
    swallowed = [_box(x, y, x + 1003, y + 997) for x in range(-1_000_000, 1_000_000, 20000)
                 for y in range(-1_000_000, 1_000_000, 20000)]
    apart = [_box(x, y, x + 1003, y + 997) for x in range(11_000_000, 13_000_000, 20000)
             for y in range(-1_000_000, 1_000_000, 20000)]
    rings = [huge] + swallowed + apart
    region = core.Region.from_rings(0, *_stream(rings, np.int64), merge=True)
    oracle = db.Region()
    for ring in rings:
        oracle.insert(db.Polygon([db.Point(x, y) for x, y in ring]))
    oracle.merged_semantics = True
    got = _rows(*core.port_p3_merged_corners(region, 0, 87, False))
    assert got == _kl_pairs(oracle.with_angle(0, 87, False))
    points = np.asarray(core.port_p3_grid(region, 5, 5))
    assert _rows(points, points) == _kl_pairs(oracle.grid_check(5, 5))


def _framed_boxes(n):
    """``n`` off-grid frames, each with a box in its hole, merged: every inner box lies in its frame's box."""
    ids = np.arange(n, dtype=np.int64)
    ox = (ids % 100) * 100
    oy = (ids // 100) * 100
    frame = np.array([(0, 0), (0, 81), (81, 81), (81, 0), (0, 0), (11, 11), (71, 11), (71, 71),
                      (11, 71), (11, 11)], dtype=np.int64)
    inner = np.array([(21, 21), (21, 61), (61, 61), (61, 21)], dtype=np.int64)
    rings = np.concatenate([frame, inner])
    x = (ox[:, None] + rings[None, :, 0]).ravel()
    y = (oy[:, None] + rings[None, :, 1]).ravel()
    sizes = np.tile(np.array([len(frame), len(inner)], dtype=np.int64), n)
    return core.Region.from_rings(0, x, y, sizes, merge=True)


def _walk_unions(region, repeats=3):
    """The merge normalisations (unions, input paths) ``repeats`` runs of both merged walks add."""
    unions, paths = core.port_merge_normalize_counts()
    for _ in range(repeats):
        core.port_p3_merged_corners(region, 0, 87, False)
        core.port_p3_grid(region, 5, 5)
    after = core.port_merge_normalize_counts()
    return after[0] - unions, after[1] - paths


@pytest.mark.parametrize("n", [20000, 200000])
def test_merged_walks_scale_linearly(n):
    """The walks read a merged region in place: no second union, at either size.

    Counted, not timed (the wall-clock ratio of the two sizes crossed its
    bound under a loaded parallel run): three runs of both walks over
    ``n`` framed boxes run the merge normalisation at most once, over at
    most the region's own 3 ``n`` paths (frame, hole, inner box).
    """
    unions, paths = _walk_unions(_framed_boxes(n))
    assert unions <= 1 and paths <= 3 * n, (unions, paths)
