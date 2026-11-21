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
"""A growth's concave loops settled on the grid, and the union's exact ties.

THE CURVE CASE: a 96-vertex ring with a 96-vertex hole, grown by 17 dbu.
Every vertex of the hole is a concave joint of the material; where the two
moved edges of a joint miss each other by less than a pixel, the reference
keeps both moved ends and the union of the plain loops did not (1,380 dbu^2
over the corpus's four copies). The answers here are KLayout 0.30.9's own
(``Region.sized`` through ``klayout.db``), compared EXACTLY -- vertex for
vertex after normalisation, not within a tolerance.

THE UNION'S TIE: two sloped edges leaving one vertex whose positions on the
next scanline round to the same integer x were never found out of order,
and a maximum further up put its own vertex on the edge that never passes
through it (Clipper2 patch 0010, for the swept rings' Positive union). On
the curve case the hole's joint at (2017,3658) is one: without the patch
the noded rings still differ from the reference by a 13 dbu^2 sliver there.
"""

import math

import klayout.db as db
import numpy as np
import pytest

import davinci
from davinci.cpproute import CppLayer, route_counts
from davinci.settings import settings
from hiercorpus import write
from hiercorpus.compare import snapshot, kl_snapshot
from hiercorpus.oracle import Oracle

pytestmark = [pytest.mark.host]


@pytest.fixture(autouse=True)
def native_route(monkeypatch):
    """The C++ route, one thread; the command's interface may not be handed the call."""
    monkeypatch.setattr(settings, "threads", 1)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the command's interface was handed the call")

    monkeypatch.setattr(CppLayer, "_cpp_interface", forbidden)


def _circle(radius, count, cx, cy):
    """``count`` integer points on a circle, counter-clockwise."""
    return [(round(radius * math.cos(t * math.tau / count)) + cx,
             round(radius * math.sin(t * math.tau / count)) + cy) for t in range(count)]


def _ring_layout(path, outer, inner, cx=3000, cy=3000):
    """A GDS with one ring polygon (a hole when ``inner``) on layer 1/0."""
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    poly = db.Polygon([db.Point(*p) for p in _circle(outer, 96, cx, cy)])
    if inner:
        poly.insert_hole([db.Point(*p) for p in _circle(inner, 96, cx, cy)])
    top.shapes(layout.layer(1, 0)).insert(poly)
    layout.write(str(path))
    return path


def _kl_sized(path, dbu_amount):
    """KLayout 0.30.9's sizing of layer 1/0 of the file as read back."""
    layout = db.Layout()
    layout.read(str(path))
    region = db.Region(layout.top_cell().begin_shapes_rec(layout.layer(1, 0)))
    return region.sized(dbu_amount)


def _sized_counted(layer, amount):
    """``layer.sized(amount)``, asserting the C++ route answered it."""
    before = route_counts()["cpp"].get("sized", 0)
    got = layer.sized(amount)
    assert route_counts()["cpp"].get("sized", 0) > before
    return got


@pytest.mark.parametrize("hier", [False, True])
def test_corpus_curves_grown_is_the_reference(tmp_path, hier):
    """The corpus's curves family grown by 17 dbu: flat and deep, exact."""
    paths = write(tmp_path, "curves")
    oracle = Oracle(paths[0])
    want = oracle.region(1).sized(17)
    a = davinci.Layout(str(paths[0 if hier else 1]), top_cell="TOP").read_layer(1, 0)
    got = _sized_counted(a, 0.017)
    assert snapshot(got, properties=False, merged=True) == kl_snapshot(want, merged=True)


@pytest.mark.parametrize("outer, inner, amount", [
    (1500, 1200, 17), (1500, 1200, 5), (1500, 1200, 50),
    (777, 500, 33), (2500, 2300, 17), (300, None, 17)])
def test_ring_growth_is_the_reference(tmp_path, outer, inner, amount):
    """Rings (with and without a hole) grown by several amounts, exact."""
    path = _ring_layout(tmp_path / "ring.gds", outer, inner)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    got = _sized_counted(a, amount / 1000)
    assert snapshot(got, properties=False, merged=True) == \
        kl_snapshot(_kl_sized(path, amount), merged=True)


@pytest.mark.parametrize("suffix", ["gds", "oas"])
@pytest.mark.parametrize("width", [None, 32, 64])
def test_frame_hole_growth(tmp_path, suffix, width):
    """A hole whose every joint is concave, in both containers.

    The frame's hole is the curve case's hole alone. With ``width`` the
    sized operand is the read layer ANDed with the same frame given as a
    generated keyhole row of that integer width (the generated operand path);
    without it, the read layer itself.
    """
    frame = [(-500, -500), (6500, -500), (6500, 6500), (-500, 6500)]
    hole = _circle(1200, 96, 3000, 3000)
    path = tmp_path / f"frame.{suffix}"
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    poly = db.Polygon([db.Point(*p) for p in frame])
    poly.insert_hole([db.Point(*p) for p in hole])
    top.shapes(layout.layer(1, 0)).insert(poly)
    layout.write(str(path))
    reader = davinci.Layout(str(path), top_cell="TOP")
    a = reader.read_layer(1, 0)
    if width is not None:
        keyhole = frame + [frame[0]] + hole[::-1] + [hole[-1]]
        x = np.array([p[0] for p in keyhole], dtype=f"int{width}")
        y = np.array([p[1] for p in keyhole], dtype=f"int{width}")
        generated = davinci.Layer.from_vertices(201, 0, x, y, np.array([len(keyhole)]), layout=reader)
        a = a & generated
    got = _sized_counted(a, 0.017)
    assert snapshot(got, properties=False, merged=True) == \
        kl_snapshot(_kl_sized(path, 17), merged=True)


def test_the_tie_joint_of_the_curve_hole(tmp_path):
    """The hole joint where the union's rounded tie mattered (patch 0010).

    Grown by 17, the hole's moved edges leave (2017,3658) towards (2016,3657)
    and (1976,3591), which round to the same x on y = 3657; the reference's
    hole runs straight from (2017,3658) to (1976,3591), with no vertex at
    (2016,3657).
    """
    path = _ring_layout(tmp_path / "ring.gds", 1500, 1200)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    got = _region_of(_sized_counted(a, 0.017))
    vertices = {(p.x, p.y) for poly in got.each() for h in range(poly.holes())
                for p in poly.each_point_hole(h)}
    assert (2017, 3658) in vertices and (1976, 3591) in vertices
    assert (2016, 3657) not in vertices
    assert (got ^ _kl_sized(path, 17).merged()).is_empty()


def _rings_file(path, centres, big=None):
    """A GDS of 24-vertex rings with holes at ``centres``, plus ``big``."""
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    shapes = top.shapes(layout.layer(1, 0))
    for cx, cy in centres:
        poly = db.Polygon([db.Point(*p) for p in _circle(300, 24, cx, cy)])
        poly.insert_hole([db.Point(*p) for p in _circle(200, 24, cx, cy)])
        shapes.insert(poly)
    if big is not None:
        shapes.insert(db.Polygon([db.Point(*p) for p in big]))
    layout.write(str(path))
    return path


def test_growth_noding_scales_with_the_rings(tmp_path):
    """N against 10N rings: the noding is filed per cell, not per pair.

    A guard with a generous factor (30 for 10x the rings) on the C++ route's
    whole sizing, after one warm-up call; both answers checked against the
    reference.
    """
    import time

    times = []
    for count in (40, 400):
        centres = [(1000 * (k % 20), 1000 * (k // 20)) for k in range(count)]
        path = _rings_file(tmp_path / f"rings{count}.gds", centres)
        a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
        a.sized(0.017)
        start = time.perf_counter()
        got = _sized_counted(a, 0.017)
        times.append(time.perf_counter() - start)
        assert snapshot(got, properties=False, merged=True) == \
            kl_snapshot(_kl_sized(path, 17), merged=True)
    assert times[1] < 30 * times[0] + 0.5, times


def test_huge_sloped_argument(tmp_path):
    """A huge 45-degree square (edges 2.8 mm long) with rings along it.

    Its long sloped edges cross thousands of grid cells; each is filed only
    under the cells its band passes through. The growth equals the
    reference's.
    """
    half = 1_000_000
    big = [(0, -half), (half, 0), (0, half), (-half, 0)]
    centres = [(k * 2500, -half + k * 2500 + 450) for k in range(1, 200)]
    path = _rings_file(tmp_path / "huge.gds", centres, big)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    got = _sized_counted(a, 0.017)
    assert snapshot(got, properties=False, merged=True) == \
        kl_snapshot(_kl_sized(path, 17), merged=True)


def _region_of(layer):
    """A layer's polygons as a merged klayout.db region."""
    _kind, rows = snapshot(layer, properties=False, merged=True)
    region = db.Region()
    for row in rows:
        for contour in row:
            region.insert(db.Polygon.from_s(contour))
    return region.merged()


@pytest.mark.parametrize("outer, inner", [(1500, None), (1500, 1200)])
def test_shrink_stays_within_the_gate(tmp_path, outer, inner):
    """A shrink keeps its own path (shortcuts, per-polygon unions).

    Shrinks of curves were never claimed exact (the sizing tests hold them
    to the gate's one-dbu tolerance); the growth's noding must not move
    them beyond it: same polygon count, XOR waived only up to one dbu.
    """
    path = _ring_layout(tmp_path / "ring.gds", outer, inner)
    a = davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0)
    got = _region_of(_sized_counted(a, -0.017))
    want = _kl_sized(path, -17).merged()
    assert got.count() == want.count()
    assert (got ^ want).transformed(db.ICplxTrans(2)).sized(-1).is_empty()
