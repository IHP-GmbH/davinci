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
"""Per-row perimeters, hole counts and polygon facts, whole-layer.

``perimeter`` / ``with_perimeter`` / ``without_perimeter``, ``with_holes`` /
``without_holes`` and the shape measurement's ``perimeter`` are computed for
every row at once (``port/ring_measures.hpp``: whole-layer sorts of edge and
event keys, per-row sums), and a layer's per-polygon ``ortho`` / ``ring``
facts by one lexicographic sort of its vertices. These tests hold the answers
to KLayout 0.30.9 through ``klayout.db`` -- on keyhole donuts, several holes,
a guard ring of four bars, sloped and Manhattan outlines, a same-winding inner
loop -- with int32 and int64 coordinates, and check that ten times the rows
costs about ten times the time (no per-row engine call).
"""

import time

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel
from hiercorpus.compare import kl_snapshot, snapshot

DBU = 0.001

# The code under test is the C++ route's (p3 filter / total, p4 shape measurement, p8 facts).
pytestmark = [pytest.mark.host]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The C++ route, whatever route the session runs."""


def _rect(x0, y0, x1, y1):
    """A box as a KLayout polygon."""
    return kdb.Polygon(kdb.Box(x0, y0, x1, y1))


def _donut(x0, y0, size, wall):
    """A square ring: a box with one square hole."""
    poly = _rect(x0, y0, x0 + size, y0 + size)
    poly.insert_hole(kdb.Box(x0 + wall, y0 + wall, x0 + size - wall, y0 + size - wall))
    return poly


def _two_holes(x0, y0):
    """A 6000 x 3000 plate with two 1000 x 1000 holes."""
    poly = _rect(x0, y0, x0 + 6000, y0 + 3000)
    poly.insert_hole(kdb.Box(x0 + 1000, y0 + 1000, x0 + 2000, y0 + 2000))
    poly.insert_hole(kdb.Box(x0 + 4000, y0 + 1000, x0 + 5000, y0 + 2000))
    return poly


def _octagon(cx, cy, r, cut):
    """An octagon with 45-degree corners (irrational edge lengths)."""
    pts = [(cx - r + cut, cy - r), (cx + r - cut, cy - r), (cx + r, cy - r + cut), (cx + r, cy + r - cut),
           (cx + r - cut, cy + r), (cx - r + cut, cy + r), (cx - r, cy + r - cut), (cx - r, cy - r + cut)]
    return kdb.Polygon([kdb.Point(*p) for p in pts])


def _sloped_donut(cx, cy):
    """An octagon with an octagonal hole: sloped hull and hole edges."""
    poly = _octagon(cx, cy, 3000, 900)
    hole = _octagon(cx, cy, 1500, 400)
    poly.insert_hole([kdb.Point(p.x, p.y) for p in hole.each_point_hull()])
    return poly


def _fixture_polygons(x0=0):
    """Every case, spread apart along x."""
    polys = [_rect(x0, 0, x0 + 1000, 2000), _donut(x0 + 3000, 0, 4000, 1000), _two_holes(x0 + 9000, 0),
             _octagon(x0 + 20000, 4000, 3000, 900), _sloped_donut(x0 + 30000, 4000),
             kdb.Polygon([kdb.Point(x0 + 40000, 0), kdb.Point(x0 + 48000, 0), kdb.Point(x0 + 48000, 8000)])]
    # A guard ring drawn as four bars: merged, one polygon with one hole.
    gx = x0 + 52000
    polys += [_rect(gx, 0, gx + 5000, 1000), _rect(gx, 4000, gx + 5000, 5000),
              _rect(gx, 0, gx + 1000, 5000), _rect(gx + 4000, 0, gx + 5000, 5000)]
    return polys


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS: (davinci layer, the merged klayout region)."""
    layout = kdb.Layout()
    layout.dbu = DBU
    top = layout.create_cell("TOP")
    lay = layout.layer(1, 0)
    region = kdb.Region()
    for poly in polygons:                                    # loop-ok: fixtures
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


@pytest.fixture
def written(tmp_path):
    return _written(tmp_path, "cases", _fixture_polygons())


def test_holes_select_as_the_reference(written):
    """``with_holes`` / ``without_holes``, by presence and by count."""
    layer, region = written
    assert snapshot(layer.with_holes(), properties=False) == kl_snapshot(region.with_holes(1, None, False))
    assert snapshot(layer.without_holes(), properties=False) == kl_snapshot(region.with_holes(1, None, True))
    # The reference's count window is [min, max): one exact count n is (n, n + 1).
    assert snapshot(layer.with_holes(2), properties=False) == kl_snapshot(region.with_holes(2, 3, False))
    assert snapshot(layer.with_holes(1), properties=False) == kl_snapshot(region.with_holes(1, 2, False))
    assert len(snapshot(layer.with_holes(), properties=False)[1]) == 4   # donut, plate, sloped donut, guard ring


@pytest.mark.parametrize("lo,hi", [(0.0, 10.0), (10.0, 20.0), (15.0, 30.0), (20.0, None), (0.0, 100.0)])
def test_perimeter_windows_select_as_the_reference(written, lo, hi):
    """Windows in microns; the reference's in dbu (no value sits on an end)."""
    layer, region = written
    kmax = None if hi is None else int(round(hi / DBU))
    got = layer.with_perimeter(lo, hi)
    assert snapshot(got, properties=False) == kl_snapshot(region.with_perimeter(int(round(lo / DBU)), kmax, False))
    got = layer.without_perimeter(lo, hi)
    assert snapshot(got, properties=False) == kl_snapshot(region.with_perimeter(int(round(lo / DBU)), kmax, True))


def test_perimeter_total_matches_the_reference(written):
    """The scalar: the per-polygon once-rounded totals of the merged layer."""
    layer, region = written
    assert layer.perimeter().value == region.perimeter()


def _row_stream(polygons, dtype, shift):
    """Raw rows of the polygons' keyhole outlines (as a file stores them), shifted."""
    xs, ys, sizes = [], [], []
    for poly in polygons:                                     # loop-ok: fixtures
        pts = list(poly.to_simple_polygon().each_point())    # the keyhole outline, cut stitched in
        xs += [p.x + shift for p in pts]
        ys += [p.y + shift for p in pts]
        sizes.append(len(pts))
    return np.array(xs, dtype=dtype), np.array(ys, dtype=dtype), np.array(sizes, dtype=np.int64)


@pytest.mark.parametrize("width,shift", [(32, 0), (64, 0), (64, 1 << 34)])
def test_shape_perimeter_of_raw_rows_at_both_widths(tmp_path, width, shift):
    """The shape measurement's ``perimeter`` per raw row (a keyhole cut does not
    count): KLayout's per-polygon perimeter, at int32 and int64 coordinates and
    far from the origin."""
    polygons = _fixture_polygons()
    x, y, sizes = _row_stream(polygons, f"int{width}", shift)
    _written(tmp_path, "frame", [_rect(0, 0, 10, 10)])
    layout = davinci.Layout(str(tmp_path / "frame.gds"))
    rows = davinci.Layer.from_vertices(201, 0, x, y, sizes, layout=layout)
    got = _kernel.port_p4_measure(rows.raw(), "perimeter")
    want = [kdb.Polygon(p).perimeter() * DBU for p in polygons]
    assert np.allclose(got, want, rtol=0, atol=1e-9), (got, want)


def _ring_flags_reference(x, y, sizes):
    """1.2.0's ring flag (compute/common.py ``ring_flags``) and axis flag, in numpy."""
    pid = np.repeat(np.arange(sizes.size), sizes)
    order = np.lexsort((y, x, pid))
    sp, sx, sy = pid[order], x[order], y[order]
    dup = (sp[1:] == sp[:-1]) & (sx[1:] == sx[:-1]) & (sy[1:] == sy[:-1])
    ring = np.zeros(sizes.size, dtype=bool)
    ring[sp[1:][dup]] = True
    off = np.concatenate(([0], np.cumsum(sizes)))
    nxt = np.arange(1, x.size + 1)
    keep = sizes > 0
    nxt[(off[1:] - 1)[keep]] = off[:-1][keep]
    bad = np.zeros(sizes.size, dtype=np.int64)
    np.add.at(bad, pid, ((x[nxt] != x) & (y[nxt] != y)).astype(np.int64))
    return bad == 0, ring


@pytest.mark.parametrize("width", [32, 64])
def test_polygon_facts_equal_the_whole_layer_reference(width):
    """``ortho`` and ``ring`` on keyholes, sloped outlines and random rows."""
    polygons = _fixture_polygons()
    x, y, sizes = _row_stream(polygons, f"int{width}", 0)
    rng = np.random.default_rng(5)
    extra = rng.integers(3, 9, size=3000)
    rx = rng.integers(-50, 50, size=int(extra.sum())).astype(f"int{width}")
    ry = rng.integers(-50, 50, size=int(extra.sum())).astype(f"int{width}")
    x, y, sizes = np.concatenate([x, rx]), np.concatenate([y, ry]), np.concatenate([sizes, extra])
    ortho, ring = (np.asarray(v).astype(bool) for v in _kernel.facade_polygon_facts(x, y, sizes))
    want_ortho, want_ring = _ring_flags_reference(x.astype(np.int64), y.astype(np.int64), sizes)
    assert np.array_equal(ortho, want_ortho) and np.array_equal(ring, want_ring)
    # The keyhole outlines repeat a vertex; the box, the octagon and the triangle do not.
    assert ring[:6].tolist() == [False, True, True, False, True, False]
    assert ortho[:6].tolist() == [True, True, True, False, False, False]


def _timed(func):
    began = time.perf_counter()
    func()
    return time.perf_counter() - began


def test_ten_times_the_rows_costs_about_ten_times(tmp_path):
    """No per-row engine call: 10N donuts against N, untimed generous ratio."""
    def layer_of(count, name):
        polys = [_donut((i % 100) * 6000, (i // 100) * 6000, 4000, 1000) for i in range(count)]
        return _written(tmp_path, name, polys)

    small, small_ref = layer_of(1000, "small")
    large, large_ref = layer_of(10000, "large")
    for layer in (small, large):                              # warm both reads and merges
        layer.with_holes(), layer.with_perimeter(0, 20)
    # The best of five, so a loaded machine's slow call does not decide; a per-row
    # engine call would make the ratio grow with the rows, not stay near ten.
    t_small = min(_timed(lambda: (small.with_holes(), small.with_perimeter(0, 20))) for _ in range(5))
    t_large = min(_timed(lambda: (large.with_holes(), large.with_perimeter(0, 20))) for _ in range(5))
    assert t_large < 40 * max(t_small, 5e-3), (t_small, t_large)
    assert len(snapshot(large.with_holes(), properties=False)[1]) == 10000
    assert large.perimeter().value == large_ref.perimeter()


def test_a_huge_outline_is_one_row(tmp_path):
    """An 8 000-vertex near-circle with a hole: one row, the reference's
    perimeter and hole count (below the 2**14 sloped edges a 2**-16 bracket
    decides; past it the measure refuses, as 1.2.0's did)."""
    n = 8000
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    hull = [kdb.Point(int(round(1e6 * np.cos(a))), int(round(1e6 * np.sin(a)))) for a in angles]
    poly = kdb.Polygon(hull)
    poly.insert_hole(kdb.Box(-100000, -100000, 100000, 100000))
    layer, region = _written(tmp_path, "huge", [poly])
    assert layer.perimeter().value == region.perimeter()
    # Selected or not (the outline's own vertex list is the reader's business, not this measure's).
    assert len(snapshot(layer.with_holes(1), properties=False)[1]) == region.with_holes(1, 2, False).count() == 1
    assert len(snapshot(layer.without_holes(), properties=False)[1]) == region.with_holes(1, None, True).count() == 0
