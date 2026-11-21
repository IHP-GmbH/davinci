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
"""The C++ route answers the documentation's demo layout as KLayout 0.30.9 does.

The documentation's examples run on a small hierarchical layout: a child cell
holding one 1 x 1 um metal1 square, placed twice and as a 2 x 2 array; in the
top cell two bars, a neck, a donut, a poly strip, a poly square, a 45-degree
poly triangle and an nwell box. Two of its doctest answers once differed
between the routes (the outputs of an older engine): ``ongrid(1.0)`` of the
merged metal1, 10 against 11 markers, and ``((metal1 | poly).sized(0.15) -
nwell)``, area 21.011272 against 21.01106 um^2 with the triangle's grown corner
a database unit apart. The route is pinned here to KLayout 0.30.9's answers
of the same layout (``Region.grid_check(1000, 1000)`` of the merged metal1:
one marker per off-grid vertex -- bar B's two at y = -1.8, the neck's four,
the donut hole's four; ``((m1 | poly).sized(150) - nwell)``: 10 polygons,
21,011,272 dbu^2, box (-150,-3150;23212,6150), the triangle's grown corner
at (23212, 0)).
"""

import pytest

# THE ROUTE IS THE SUBJECT, on the host.
pytestmark = pytest.mark.host


def _box(x0, y0, x1, y1):
    """A box ring, counter-clockwise."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _demo_gds(path):
    """Write the documentation's demo layout (dbu 1 nm) and return its path."""
    import _gdsgen as g
    import _layoutgen

    child = g.structure("CHILD", g.boundary(8, 0, _box(0, 0, 1000, 1000)))
    neck = [(12000, -3000), (13000, -3000), (13000, -2550), (14000, -2550), (14000, -3000), (15000, -3000),
            (15000, -2000), (14000, -2000), (14000, -2450), (13000, -2450), (13000, -2000), (12000, -2000)]
    # the donut as a GDS writer stores a polygon with a hole: one ring, the hole joined by a cut
    donut = [(16000, -3000), (18000, -3000), (18000, -1000), (16000, -1000), (16000, -1500), (16500, -1500),
             (17500, -1500), (17500, -2500), (16500, -2500), (16500, -1500), (16000, -1500)]
    body = b"".join([
        g.sref("CHILD", 0, 0), g.sref("CHILD", 5000, 0), g.aref("CHILD", 0, 3000, 2, 2, 2000, 2000),
        g.boundary(8, 0, _box(0, -3000, 10000, -2000)), g.boundary(8, 0, _box(0, -1800, 10000, -1000)),
        g.boundary(8, 0, neck), g.boundary(8, 0, donut),
        g.boundary(30, 0, _box(300, -3500, 600, -500)), g.boundary(30, 0, _box(20000, 0, 21000, 1000)),
        g.boundary(30, 0, [(22000, 0), (23000, 0), (22000, 1000)]),
        g.boundary(31, 0, _box(-1000, -4000, 11000, 0)),
    ])
    return _layoutgen.write(str(path), g.library(child + g.structure("TOP", body)))


@pytest.fixture(params=["cpp"])
def route(request):
    """Run one test on the C++ route."""
    return request.param


@pytest.fixture
def demo(tmp_path, route):
    """The demo layout's metal1, poly and nwell, read on the chosen route."""
    import davinci

    layout = davinci.Layout(_demo_gds(tmp_path / "demo.gds"))
    return layout.read_layer(8, 0), layout.read_layer(30, 0), layout.read_layer(31, 0)


def test_ongrid_of_the_merged_metal_is_klayouts(demo):
    """KLayout: 10 off-grid vertices, from (0,-1800) to (17500,-1500); each marker a point, 1 dbu enlarged."""
    metal1, _poly, _nwell = demo
    markers = metal1.merged().ongrid(1.0)
    assert markers.size == 10
    assert markers.polygons().size == 0
    boxes = markers.polygons(0.001)
    assert boxes.size == 10
    assert str(boxes.bbox) == "(-0.001,-2.551;17.501,-1.499)"


def test_grown_union_less_the_well_is_klayouts(demo):
    """KLayout: 10 polygons, 21,011,272 dbu^2, box (-150,-3150;23212,6150) -- the grown triangle's corner at x 23212."""
    metal1, poly, nwell = demo
    metal = (metal1 | poly).sized(0.15) - nwell
    assert metal.size == 10
    assert str(metal.area()) == "21.011272"     # um^2 to the dbu^2: 21,011,272 dbu^2
    assert str(metal.bbox) == "(-0.15,-3.15;23.212,6.15)"
