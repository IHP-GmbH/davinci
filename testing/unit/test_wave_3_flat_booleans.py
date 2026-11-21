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
"""Booleans of flat operands: the merged form, KLayout's start vertex, no seam between abutting rows.

Two shapes from a flat IHP slice reproduced each defect:

* duplicate contact squares touching a sealring box at a corner and along an
  edge -- ``cont - seal`` wrote a square from its lower-right vertex where
  the reference writes it from its lowest, then leftmost vertex;
* a sealring corner drawn as a staircase of abutting boxes on two layers,
  with a sloped shape far away on one of them -- ``(m & s).width(3.5)``
  flagged the seam between two abutting pieces as a zero-width pair.

Every answer is compared with ``klayout.db`` doing the same operation, on the
flat layout and on the same shapes placed through a mirrored, rotated cell,
at the int32 and the int64 coordinate widths.
"""

import re
import xml.etree.ElementTree as ET

import klayout.db as db
import pytest

import davinci
from davinci import cpproute
from davinci._cppcmds import CppCommandsMixin
from hiercorpus.compare import assert_equal, kl_snapshot, snapshot

pytestmark = [pytest.mark.host]


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route: the engine's one route, so there is nothing to pin; every test here reads its
    counters (``cpproute.route_counts``)."""


# Near the int32 edge (every shape still fits GDS's int32), where the
# layout opens at the int64 width.
WIDE = 2_147_000_000
SQUARES = [(160, 160, 240, 240), (340, 0, 420, 80)]
SEAL_SQUARES = [(240, 240, 320, 320), (420, 0, 500, 80)]
STAIRS = [(32200, 49000, 36400, 53200), (36400, 44800, 40600, 53200), (40600, 40600, 44800, 49000),
          (44800, 36400, 49000, 44800), (49000, 32200, 53200, 40600), (32200, 53200, 36400, 225000),
          (53200, 32200, 225000, 36400)]
FAR_OCTAGON = [(205500, 147000), (147000, 205500), (147000, 225000), (172500, 225000), (172500, 215700),
               (215700, 172500), (225000, 172500), (225000, 147000)]
# A trapezoid abutting the staircase's last box: the sloped edge is in the
# same connected group as the abutting boxes.
NEAR_TRAPEZOID = [(225000, 32200), (225000, 36400), (228000, 36400), (230000, 32200)]


def _refuse(*args, **kwargs):
    """The commands under test must stay in their compiled route."""
    raise AssertionError("preserved command body reached")


def _layout(tmp_path, shapes, hierarchical, wide):
    """Write `shapes` ({(layer, datatype): [polygon points]}) flat or through a placed cell.

    Returns the path. The hierarchical form puts every shape in a leaf cell
    placed mirrored and rotated by 90 degrees, so its flat image differs from
    the flat form; the oracle reads the same file, so both are checked
    against KLayout's own answer on that file.
    """
    offset = WIDE if wide else 0
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    holder = layout.create_cell("LEAF") if hierarchical else top
    for (number, datatype), polygons in shapes.items():
        target = layout.layer(number, datatype)
        for points in polygons:
            holder.shapes(target).insert(db.Polygon([db.Point(x + offset, y) for x, y in points]))
    if hierarchical:
        top.insert(db.CellInstArray(holder.cell_index(), db.Trans(1, True, 1000, -2000)))
    path = tmp_path / ("hier.gds" if hierarchical else "flat.gds")
    layout.write(str(path))
    return path


def _boxes(boxes):
    """Box tuples as clockwise point lists."""
    return [[(x0, y0), (x0, y1), (x1, y1), (x1, y0)] for x0, y0, x1, y1 in boxes]


def _oracle(path, *numbers):
    """KLayout's regions of the given layers, flattened (copied, so they outlive the layout)."""
    layout = db.Layout()
    layout.read(str(path))
    return [db.Region([p for p in db.Region(layout.top_cell().begin_shapes_rec(layout.layer(n, 0))).each()])
            for n in numbers]


def _written_vertices(layer, path):
    """Each polygon of the written report as its vertex sequence in dbu, in written order."""
    from davinci.report import report

    rep = report(str(path), layer.layout, threads=1)
    rep.add_output(layer, category="answer", description="answer")
    rep.save()
    dbu = int(layer.layout.dbu)
    rows = []
    for value in ET.parse(path).findall(".//items/item/values/value"):
        text = value.text or ""
        if text.startswith("polygon: ("):
            body = text[len("polygon: ("):-1]
            numbers = [round(float(v) * dbu) for v in re.split(r"[;,]", body)]
            rows.append(list(zip(numbers[0::2], numbers[1::2])))
    return rows


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("hierarchical", [False, True], ids=["flat", "hier"])
@pytest.mark.parametrize("sloped", [False, True], ids=["manhattan", "far_octagon"])
def test_difference_writes_the_reference_start_vertex(tmp_path, monkeypatch, sloped, hierarchical, wide):
    """Duplicate squares minus corner- and edge-touching boxes: KLayout's polygons, from KLayout's start.

    With a sloped octagon far away on the same layer, the squares' group
    still has no sloped edge and is answered from the merged operands.
    """
    squares = _boxes(SQUARES * 2) + ([FAR_OCTAGON] if sloped else [])
    path = _layout(tmp_path, {(6, 0): squares, (39, 0): _boxes(SEAL_SQUARES)}, hierarchical, wide)
    cont, seal = _oracle(path, 6, 39)
    expected = cont - seal
    native = davinci.Layout(str(path), top_cell="TOP")
    first, second = native.read_layer(6, 0), native.read_layer(39, 0)
    assert native.coord_width == ("int64" if wide else "int32")
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = cpproute.route_counts()["cpp"].get("__sub__", 0)
    answer = first - second
    assert cpproute.route_counts()["cpp"].get("__sub__", 0) > before
    assert_equal(snapshot(answer, properties=False, merged=True), kl_snapshot(expected, merged=True))
    if not hierarchical:
        # The written start vertex and direction are the reference's: its
        # polygons' hulls in the order it normalizes them to. (A deep answer
        # is written through its placement's transform, so its start is
        # that of the transformed cell polygon; only its area is compared.)
        def small(ring):
            return max(x for x, _ in ring) - min(x for x, _ in ring) < 1000

        want = sorted(r for r in ([(p.x, p.y) for p in poly.each_point_hull()]
                                  for poly in expected.merged().each()) if small(r))
        got = [r for r in _written_vertices(answer, tmp_path / "answer.lyrdb") if small(r)]
        assert sorted(got) == want and len(want) == 2


def _stairs(sloped):
    """The staircase on two layers; `sloped` adds a far octagon to the first, or a trapezoid abutting it."""
    first = _boxes(STAIRS)
    if sloped == "far":
        first.append(FAR_OCTAGON)
    elif sloped == "near":
        first.append(NEAR_TRAPEZOID)
    return {(1, 0): first, (2, 0): _boxes(STAIRS)}


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("hierarchical", [False, True], ids=["flat", "hier"])
@pytest.mark.parametrize("sloped", ["none", "far", "near"])
def test_abutting_rows_answer_no_seam(tmp_path, monkeypatch, sloped, hierarchical, wide):
    """`(m & s).width` over abutting boxes: one polygon and no zero-width pair, as KLayout answers."""
    path = _layout(tmp_path, _stairs(sloped), hierarchical, wide)
    metal, seal = _oracle(path, 1, 2)
    expected_and = metal & seal
    expected_width = expected_and.width_check(3500, False, db.Metrics.Euclidian)
    native = davinci.Layout(str(path), top_cell="TOP")
    first, second = native.read_layer(1, 0), native.read_layer(2, 0)
    assert native.coord_width == ("int64" if wide else "int32")
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = cpproute.route_counts()["cpp"].get("__and__", 0)
    both = first & second
    assert cpproute.route_counts()["cpp"].get("__and__", 0) > before
    assert_equal(snapshot(both, properties=False, merged=True), kl_snapshot(expected_and, merged=True))
    width = both.width(3.5, metric=davinci.euclidean)
    assert_equal(snapshot(width, properties=False), kl_snapshot(expected_width))
    # KLayout's answer is one polygon, and so are our rows.
    assert expected_and.count() == 1
    assert both.count() == 1


# The pad shapes of the IHP synth slice where `(passiv & dfpad) & topmetal2`
# left a vertex on a sloped dart edge: two darts, two 48-gon circles and a
# box, the same on all three layers.
DART_A = [(30000, 15000), (33000, 16700), (36000, 15000), (33000, 15400)]
DART_B = [(35000, 15000), (33300, 18000), (35000, 21000), (34600, 18000)]
PAD_BOX = [(35102, 13999), (35102, 14399), (35503, 14399), (35503, 13999)]
# One quarter of a 48-gon of radius 1500 (offsets from its centre); the
# other three by symmetry, in the slice's vertex order.
_QUARTER = [(0, 1500), (196, 1487), (388, 1449), (574, 1386), (750, 1299), (913, 1190), (1061, 1061),
            (1190, 913), (1299, 750), (1386, 574), (1449, 388), (1487, 196)]


def _circle(cx, cy):
    """The slice's 48-gon around (cx, cy), clockwise from its top."""
    right = _QUARTER + [(x, -y) for y, x in _QUARTER]
    ring = right + [(-x, -y) for x, y in right]
    return [(cx + x, cy + y) for x, y in ring]


SEAL_BELOW = [(28000, 5000), (28000, 6000), (40000, 6000), (40000, 5000)]


@pytest.mark.parametrize("wide", [False, True], ids=["int32", "int64"])
@pytest.mark.parametrize("hierarchical", [False, True], ids=["flat", "hier"])
def test_answer_of_a_boolean_is_swept_merged(tmp_path, monkeypatch, hierarchical, wide):
    """`((a & b) & c).separation(seal)`: a command's answer is not swept as drawn; KLayout's markers."""
    shapes = [DART_A, DART_B, PAD_BOX, _circle(32500, 15000), _circle(30000, 17500)]
    path = _layout(tmp_path, {(9, 0): shapes, (41, 0): shapes, (134, 0): shapes, (39, 0): [SEAL_BELOW]},
                   hierarchical, wide)
    a, b, c, seal = _oracle(path, 9, 41, 134, 39)
    expected_pad = (a & b) & c
    expected = expected_pad.separation_check(seal, 25000, False, db.Metrics.Euclidian)
    native = davinci.Layout(str(path), top_cell="TOP")
    first, second, third, edge = (native.read_layer(n, 0) for n in (9, 41, 134, 39))
    assert native.coord_width == ("int64" if wide else "int32")
    monkeypatch.setattr(CppCommandsMixin, "_cpp_fallback", _refuse)
    monkeypatch.setattr(CppCommandsMixin, "_cpp_interface", _refuse)
    before = cpproute.route_counts()["cpp"].get("__and__", 0)
    pad = (first & second) & third
    assert cpproute.route_counts()["cpp"].get("__and__", 0) >= before + 2
    got = pad.separation(edge, 25, metric=davinci.euclidean)
    assert_equal(snapshot(got, properties=False), kl_snapshot(expected))
    written = _written_vertices(pad, tmp_path / "pad.lyrdb")
    ours = db.Region([db.Polygon([db.Point(x, y) for x, y in r], True) for r in written])
    assert (ours ^ expected_pad).sized(-1).is_empty()
    # No vertex the reference does not have (a shallow crossing of a
    # rounded answer edge with the drawn edge it came from).
    reference = {(p.x, p.y) for poly in expected_pad.each() for p in poly.each_point_hull()}
    assert {v for ring in written for v in ring} <= reference


def _grid_layout(tmp_path, n, octagon):
    """`n` x `n` small squares on layer 1 and one huge octagon (sloped) or box on layer 2, flat."""
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    squares, big = layout.layer(1, 0), layout.layer(2, 0)
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            top.shapes(squares).insert(db.Box(i * 400, j * 400, i * 400 + 200, j * 400 + 200))
    side = n * 400
    cut = side // 4
    if octagon:
        top.shapes(big).insert(db.Polygon([db.Point(x, y) for x, y in (
            (cut, -100), (-100, cut), (-100, side - cut), (cut, side), (side - cut, side), (side, side - cut),
            (side, cut), (side - cut, -100))]))
    else:
        top.shapes(big).insert(db.Box(-100, -100, side, side))
    path = tmp_path / f"grid_{n}_{int(octagon)}.gds"
    layout.write(str(path))
    return path


@pytest.mark.parametrize("octagon", [False, True], ids=["box", "octagon"])
def test_contour_boolean_scales_with_the_layer(tmp_path, octagon):
    """A huge argument polygon against many small receivers: the answer is KLayout's, and the work COUNTED -- the
    vertices the exact tasks hand to the clipping passes -- grows with the rows, never with their square: ten times
    the rows is at most fifteen times the vertices (plus the argument's own few, a pass or two each)."""
    from davinci import _kernel

    work = []
    for n in (40, 126):  # loop-ok: two sizes, 1,600 and 15,876 squares
        path = _grid_layout(tmp_path, n, octagon)
        a, b = _oracle(path, 1, 2)
        native = davinci.Layout(str(path), top_cell="TOP")
        first, second = native.read_layer(1, 0), native.read_layer(2, 0)
        tasks, vertices = _kernel._boolean_task_counts()
        answer = first & second
        answer.count()
        after_tasks, after_vertices = _kernel._boolean_task_counts()
        work.append((n * n, after_tasks - tasks, after_vertices - vertices))
        assert_equal(snapshot(answer, properties=False, merged=True), kl_snapshot(a & b, merged=True))
    (small_rows, small_tasks, small), (big_rows, big_tasks, big) = work
    assert big <= 1.5 * small * big_rows / small_rows + 64, work
    assert big_tasks <= 1.5 * small_tasks * big_rows / small_rows + 4, work
    if octagon:   # the sloped argument is swept as drawn: real work, counted
        assert small > 0, work
