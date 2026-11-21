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
"""The C++ route's ``a | b`` of two deep generated layers, kept in the cells.

The rule this mirrors is GF180's PL.6: the boxes grown around a polygon
layer's convex corners united with those around its concave ones, less a
marker layer, then the polygons lying inside another layer. The corner boxes
overlap one another inside a cell (a comb's teeth closer than the boxes are
wide), across two abutting placements of the cell, across a placement and
the cell it nests, and with a polygon of the top cell; the cell is placed
plain, rotated, mirrored, rotated and mirrored, and as an array. A union
with a sloped layer keeps the flat union.

Every answer is held to the flat count and the area (dbu^2) KLayout 0.30.9
gives for the same file and the same calls in deep mode (``_KLAYOUT``), and
to the flat union of the same operands on this route.
"""

import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

#: KLayout 0.30.9 on ``_write``'s file, deep mode, ``(flat count, area in
#: dbu^2)``: ``u = l.corners(90, 90).sized(100) | l.corners(-90, -90).sized(100)``
#: for 1/0 (``union``; 64 hierarchical polygons there), ``(u - l3).inside(l2)``
#: and ``.not_inside(l2)`` for 1/0 against 2/0 with 3/0 empty, and
#: ``l5.corners(-90, -90).sized(100) | l5`` (``sloped_union``: the triangle
#: and the box with the boxes on their right-angle convex corners). Flat
#: mode answers the same.
_KLAYOUT = {
    "union": (94, 10501216),
    "inside": (37, 4671268),
    "not_inside": (57, 5829948),
    "sloped_union": (2, 903015),
}


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(params=["cpp"])
def route(request):
    """Each test on the C++ route, deep, the session's settings afterwards.

    Yields
    ------
    str
        The route.
    """
    before = (settings.mode, settings.flat_ratio_force_flattening)
    settings.mode = "deep"
    # a layer whose flatness ratio is at or below this routes deep: every
    # layer of the fixture is far below it
    settings.flat_ratio_force_flattening = 0.99
    yield request.param
    settings.mode, settings.flat_ratio_force_flattening = before


def _box(layer, x0, y0, x1, y1):
    """A rectangle on ``layer``/0, dbu.

    Returns
    -------
    bytes
        The BOUNDARY element.
    """
    return g.boundary(layer, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])


def _inner():
    """The nested cell: one box whose corners meet the parent's L.

    Returns
    -------
    bytes
        Its elements.
    """
    return _box(1, 0, 0, 200, 120)


def _cell():
    """The placed cell on 1/0, with the nested cell placed mirrored.

    Returns
    -------
    bytes
        An L (five convex corners, one concave), a comb of four teeth 100
        wide and 150 apart on a spine (the teeth's corner boxes overlap),
        a bar at the cell's right edge (its corner boxes overlap those of
        the next placement at a pitch of 2,050), and the nested box.
    """
    return b"".join((
        g.boundary(1, 0, [(0, 0), (1000, 0), (1000, 300), (300, 300),
                          (300, 1000), (0, 1000)]),
        _box(1, 400, 500, 1500, 600),
        _box(1, 400, 600, 500, 900), _box(1, 650, 600, 750, 900),
        _box(1, 900, 600, 1000, 900), _box(1, 1150, 600, 1250, 900),
        _box(1, 1900, 0, 2000, 1000),
        g.sref("Q", 1250, 150, reflect=True),
    ))


def _write(path):
    """Write the layout: the cell placed six ways, top-cell shapes.

    Parameters
    ----------
    path : str
        The GDS file.

    Returns
    -------
    str
        ``path``.
    """
    top = b"".join((
        g.sref("P", 0, 0),
        g.sref("P", 2050, 0),
        g.sref("P", 10000, 0, angle=90.0),
        g.sref("P", 0, 6000, reflect=True),
        g.sref("P", 14000, 6000, angle=270.0, reflect=True),
        g.aref("P", 20000, 0, 3, 2, 2050, 1150),
        # a top-cell bar whose corner boxes meet the plain copy's L
        _box(1, 1050, 250, 1300, 350),
        # the argument: covers the plain copy's L and part of its comb
        _box(2, -200, -200, 1120, 1200),
        _box(2, 20000, 0, 26150, 2300),
        # the sloped layer: a right triangle beside a box
        g.boundary(5, 0, [(0, 40000), (1000, 40000), (0, 41000)]),
        _box(5, 3000, 40000, 3500, 40500),
    ))
    return _layoutgen.write(path, g.library(
        g.structure("Q", _inner()) + g.structure("P", _cell())
        + g.structure("TOP", top)))


def _count_area(layer):
    """``(polygons, area)`` of a layer's flat projection.

    Returns
    -------
    tuple of int
        The flat rows' count and the area in dbu^2.

    Notes
    -----
    Counted with the threshold at 0.0, under which every layer may be
    projected flat: at the fixture's threshold a deep layer refuses to.
    """
    before = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.0
    try:
        flat = layer.as_flat()
        return int(flat.size), int(flat.area().value) if flat.size else 0
    finally:
        settings.flat_ratio_force_flattening = before


def _union(layout, number):
    """PL.6's union of corner boxes over layer ``number``/0.

    Returns
    -------
    tuple
        The two operands and their union.
    """
    lay = layout.read_layer(number, 0)
    convex = lay.corners(90.0).sized(0.1)
    concave = lay.corners(-90.0).sized(0.1)
    return convex, concave, convex | concave


def test_the_union_is_klayouts(route, tmp_path):
    layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
    _a, _b, union = _union(layout, 1)
    assert _count_area(union.merged()) == _KLAYOUT["union"]
    # the C++ route's rows ARE the merged polygons
    assert _count_area(union) == _KLAYOUT["union"]


def test_the_union_stays_in_the_cells_on_the_cpp_route(route, tmp_path):
    layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
    before = cpproute.route_counts()["cpp"].get("__or__", 0)
    convex, concave, union = _union(layout, 1)
    routed = cpproute.route_counts()["cpp"].get("__or__", 0) - before
    assert routed == 1
    # rows in their cells: fewer stored rows than flat polygons
    assert not isinstance(union, cpproute.CppLayer)
    assert union._deep_rows                      # noqa: SLF001
    assert int(union.size) < _KLAYOUT["union"][0]
    # the flat union of the same operands, projected first
    before = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.0
    try:
        flat = convex.as_flat().merged() | concave.as_flat().merged()
    finally:
        settings.flat_ratio_force_flattening = before
    assert _count_area(flat.merged()) == _KLAYOUT["union"]


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_the_rule_after_the_union(route, tmp_path, name):
    layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
    _a, _b, union = _union(layout, 1)
    less = union - layout.read_layer(3, 0)
    got = getattr(less, name)(layout.read_layer(2, 0))
    assert _count_area(got) == _KLAYOUT[name]
    # less nothing, the union is itself; the selection runs in the cells
    assert less is union
    assert not isinstance(got, cpproute.CppLayer)


@pytest.mark.parametrize("name", ["inside", "not_inside"])
def test_the_rule_through_the_projection(route, tmp_path, name):
    layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
    _a, _b, union = _union(layout, 1)
    # the argument less nothing on the C++ route is a whole read, and a
    # receiver less a non-empty layer is a flat answer: the area test runs
    less = union - layout.read_layer(5, 0)
    got = getattr(less, name)(layout.read_layer(2, 0) - layout.read_layer(3, 0))
    assert _count_area(got) == _KLAYOUT[name]
    assert isinstance(got, cpproute.CppLayer)


def test_a_sloped_operand_keeps_the_flat_union(route, tmp_path):
    layout = davinci.Layout(_write(str(tmp_path / "union.gds")))
    sloped = layout.read_layer(5, 0)
    union = sloped.corners(-90.0).sized(0.1) | sloped
    assert _count_area(union) == _KLAYOUT["sloped_union"]
    # the flat union's answer: a route layer over a merged flat region
    assert isinstance(union, cpproute.CppLayer)
