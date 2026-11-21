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
"""Row expressions evaluated node by node over whole columns (split_if, selected_if).

Each node of the parsed program is one pass over all rows; the shape columns
are measured once -- area and box per row, every perimeter and hole count by
port/ring_measures over the whole layer, the one counter of both predicates.
Perimeters and hole counts are checked against klayout.db (keyhole cuts not
counted as edges but counted as holes, holes touching at a corner, sloped
edges); work counters show the node passes do not grow with the rows.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from _routecheck import pinned_routes
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread, flat layers."""
    monkeypatch.setattr(davinci.settings, "threads", 1)
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.0)


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


SHAPES = [kdb.Polygon(kdb.Box(0, 0, 1000, 500)),                                  # perimeter 3.0 um
          _donut((2000, 0, 6000, 4000), (3000, 1000, 5000, 3000)),               # 16 + 8 um, cut not counted
          kdb.Polygon([kdb.Point(*p) for p in ((8000, 0), (9000, 0), (8500, 700))]),   # sloped
          kdb.Polygon([kdb.Point(*p) for p in ((10000, 0), (10000, 300), (10200, 300),
                                               (10200, 0), (10100, 0))])]          # a collinear extra vertex


def _layer(tmp_path, shapes, merged=True):
    """A flat layout of the shapes on 1/0, read back (merged, or as stored)."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    for polygon in shapes:  # loop-ok: fixture
        top.shapes(layout.layer(1, 0)).insert(polygon)
    path = tmp_path / "expr.gds"
    layout.write(str(path))
    layer = davinci.Layout(str(path)).read_layer(1, 0)
    return layer.merged() if merged else layer


def test_perimeter_column_equals_klayout(tmp_path):
    """shape.perimeter of every row is klayout's perimeter, to the nearest dbu."""
    layer = _layer(tmp_path, SHAPES)
    for k, polygon in enumerate(SHAPES):  # loop-ok: fixture rows
        exact = polygon.perimeter() / 1000.0
        low, high = exact - 0.0005, exact + 0.0005
        got = layer.split_if(f"shape.perimeter > {low} && shape.perimeter < {high}")[0]
        assert got.size >= 1, (k, exact)


@pytest.mark.parametrize("expression,kept", [
    ("shape.area > 0.4", 2),                               # the box (0.5) and the donut (12); triangle 0.35
    ("shape.bbox.width >= 1 && shape.bbox.height < 1", 2),  # the box and the triangle, both 1 um wide
    ("shape.perimeter > 2.9 ? shape.area > 1 : 0", 1),     # only the donut (24 um, 12 um^2)
    ("skip(shape.area > 10); shape.area > 0", 3),
    ("!(shape.area > 0.4)", 2),
    ("shape.bbox.height * 2 == shape.bbox.width || shape.perimeter == 3", 1),  # the box
])
def test_column_program_answers(tmp_path, expression, kept):
    """Conditionals, skips, negation and the shape columns, node by node."""
    kept_rows, rejected_rows = _layer(tmp_path, SHAPES).split_if(expression)
    assert (kept_rows.size, rejected_rows.size) == (kept, len(SHAPES) - kept)


PLATE = kdb.Polygon(kdb.Box(20000, 0, 26000, 3000))           # two holes touching at a corner
PLATE.insert_hole(kdb.Box(21000, 1000, 22000, 2000))
PLATE.insert_hole(kdb.Box(22000, 2000, 23000, 2500))
OCTAGON_DONUT = kdb.Polygon([kdb.Point(*p) for p in (          # sloped hull and sloped hole
    (30900, 0), (33100, 0), (34000, 900), (34000, 3100), (33100, 4000), (30900, 4000), (30000, 3100), (30000, 900))])
OCTAGON_DONUT.insert_hole([kdb.Point(*p) for p in (
    (31400, 1000), (32600, 1000), (33000, 1400), (33000, 2600), (32600, 3000), (31400, 3000), (31000, 2600),
    (31000, 1400))])
KISSING = kdb.Polygon(kdb.Box(40000, 0, 44000, 4000))          # a diamond hole touching the hull edge
KISSING.insert_hole([kdb.Point(*p) for p in ((40000, 2000), (41000, 1000), (42000, 2000), (41000, 3000))])
HOLE_SHAPES = SHAPES + [PLATE, OCTAGON_DONUT, KISSING]


@pytest.mark.parametrize("route", pinned_routes("cpp"))
@pytest.mark.parametrize("merged", [True, False], ids=["merged", "as_read"])
@pytest.mark.parametrize("holes", [0, 1, 2])
def test_hole_counts_equal_klayout(tmp_path, route, merged, holes):
    """shape.holes and with_holes are klayout.db's hole count on the merged region (W322).

    The GDS donut comes back as one keyhole ring whose cut retrace the writer
    fused into the hole edge; the plate's two holes touch at a corner; the
    octagon donut is sloped; one hole touches its hull at a point. One counter
    (port/ring_measures row_hole_loops) answers split_if, selected_if and
    with_holes.
    """
    shapes = HOLE_SHAPES
    layer = _layer(tmp_path, shapes, merged)
    want = kdb.Region(shapes).merged().with_holes(holes, holes + 1, False).count()
    expression = f"shape.holes == {holes}"
    assert layer.split_if(expression)[0].size == layer.selected_if(expression).size == want
    if holes:
        assert layer.with_holes(holes).size == want


def test_node_passes_do_not_grow_with_the_rows(tmp_path):
    """N and 10 N rows: the same node passes; the edges measured for perimeters grow 10x."""
    passes, events = [], []
    for n in (200, 2000):  # loop-ok: two sizes
        shapes = [kdb.Polygon(kdb.Box(30 * i, 0, 30 * i + 20, 20 + i % 7)) for i in range(n)]
        layer = _layer(tmp_path, shapes)
        before = _kernel.port_p2_expression_work()
        got = layer.split_if("shape.perimeter > 0.08 && shape.area > 0.0004")[0]
        after = _kernel.port_p2_expression_work()
        passes.append(after[0] - before[0])
        events.append(after[1] - before[1])
        assert got.size == sum(1 for i in range(n) if 2 * (20 + 20 + i % 7) > 80)
    assert passes[0] == passes[1] > 0, passes
    assert events[1] == 10 * events[0], events
    assert np.isfinite(events[0])


@pytest.mark.parametrize("expression,kept", [
    ("var t = shape.perimeter / 2; t > 1.4 && t < 2", 1),    # the box (1.5)
    ("var a = shape.area; skip(a > 10); a > 0.3", 2),        # the box and the triangle
    ("shape.bbox.width % 0.3 < 0.11", 3),                    # floor-mod 0.1 at 1 and 4 um; 0.2 um wide fails
    ("-shape.area < -0.4 ? 1 : 0", 2),
])
def test_selected_if_column_program_answers(tmp_path, expression, kept):
    """selected_if: variables, skips, conditionals and floor-mod, node by node."""
    assert _layer(tmp_path, SHAPES).selected_if(expression).size == kept


@pytest.mark.parametrize("expression", ["shape.area > 0.4", "shape.perimeter > 2.9 ? shape.area > 1 : 0",
                                        "!(shape.bbox.height < 1)"])
def test_selected_if_equals_split_if_kept_half(tmp_path, expression):
    """The two row predicates keep the same rows."""
    layer = _layer(tmp_path, SHAPES)
    assert layer.selected_if(expression).size == layer.split_if(expression)[0].size


def test_selected_if_node_passes_do_not_grow_with_the_rows(tmp_path):
    """N and 10 N rows: selected_if runs the same node passes (W324, counted)."""
    passes = []
    for n in (200, 2000):  # loop-ok: two sizes
        shapes = [kdb.Polygon(kdb.Box(30 * i, 0, 30 * i + 20, 20 + i % 7)) for i in range(n)]
        layer = _layer(tmp_path, shapes)
        before = _kernel.port_p2_expression_work()[0]
        got = layer.selected_if("var h = shape.bbox.height; skip(h > 0.025); h * 1000 > 22.5")
        passes.append(_kernel.port_p2_expression_work()[0] - before)
        assert got.size == sum(1 for i in range(n) if 22 < 20 + i % 7 <= 25)
    assert passes[0] == passes[1] > 0, passes


def _donuts(n):
    """n keyhole donuts in a row (each 1 hole), and n plain boxes beside them."""
    out = []
    for i in range(n):  # loop-ok: fixture
        donut = kdb.Polygon(kdb.Box(3000 * i, 0, 3000 * i + 2000, 2000))
        donut.insert_hole(kdb.Box(3000 * i + 500, 500, 3000 * i + 1500, 1500))
        out += [donut, kdb.Polygon(kdb.Box(3000 * i, 5000, 3000 * i + 1000, 6000))]
    return out


def test_hole_loops_work_scales_with_the_rows(tmp_path):
    """N and 10 N rows: the runs the hole count links grow exactly 10x (W324, counted)."""
    work = []
    for n in (100, 1000):  # loop-ok: two sizes
        layer = _layer(tmp_path, _donuts(n), merged=False)
        before = _kernel.port_hole_loop_work()
        assert layer.split_if("shape.holes == 1")[0].size == n
        work.append(_kernel.port_hole_loop_work() - before)
    assert work[1] == 10 * work[0] > 0, work


def test_a_huge_outline_with_a_hole(tmp_path):
    """An 8 000-vertex near-circle with a square hole: one hole, as klayout.db counts it."""
    angles = np.linspace(0, 2 * np.pi, 8000, endpoint=False)
    circle = kdb.Polygon([kdb.Point(int(round(1e6 * np.cos(a))), int(round(1e6 * np.sin(a)))) for a in angles])
    circle.insert_hole(kdb.Box(-100000, -100000, 100000, 100000))
    want = kdb.Region(circle).merged().with_holes(1, 2, False).count()
    for merged in (True, False):  # loop-ok: two forms
        layer = _layer(tmp_path, [circle], merged)
        assert layer.split_if("shape.holes == 1")[0].size == layer.selected_if("shape.holes == 1").size == want == 1
