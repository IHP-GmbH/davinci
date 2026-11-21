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
"""``sized`` at a CUT corner of a sloped edge, against KLayout 0.30.9, live.

THE CASE is a right triangle whose two acute corners are cut by the
corner mode: (2500,0) (3300,0) (2500,900) grown by 50 dbu. The
reference's cut points on the hypotenuse are (2504,971) and (3371,-4) --
the real points (2504.15, 970.59) and (3370.59, -4.15) rounded ONCE.
Every route of the time answered (2504,970) and (3370,-4) on the Python
offset since removed: the offset foot was rounded, the cap step along
the edge was rounded again,
and the cap's length was taken from the rounded offset (49 dbu, not 50),
so the moved hypotenuse lay a dbu inside the reference's and 970 dbu^2
were missing in every orientation -- 20,370 on the design below, which
places the triangle 21 times, mirrored, rotated and in a skewed array.

THE SAME DESIGN GROWN LESS ITSELF is a ring of growth round every shape,
a polygon with a hole, and the C++ route stores that as one ring with a
cut from the hole to the hull. Where the cut met a sloped hull edge off
the grid it rounded the crossing into the edge and lost a thin triangle
along it: 528 dbu^2 on the design at 50 dbu, with the growth alone exact.

EACH ANSWER IS THE REFERENCE'S, EXACTLY: the XOR of the merged regions is
empty. The orientations are the eight of the GDS grid; the design is read
deep (its cells and placements as written) and as a flat copy, so the
hierarchy cannot hide what the offset does. The C++ route answers both
forms, and both are held to the same answer.
"""

import klayout.db as kdb
import pytest

import davinci

TRIANGLE = [(2500, 0), (3300, 0), (2500, 900)]

ORIENTATIONS = {"r0": kdb.Trans.R0, "r90": kdb.Trans.R90,
                "r180": kdb.Trans.R180, "r270": kdb.Trans.R270,
                "m0": kdb.Trans.M0, "m45": kdb.Trans.M45,
                "m90": kdb.Trans.M90, "m135": kdb.Trans.M135}


def _polygon(points):
    """A KLayout polygon from ``(x, y)`` dbu pairs."""
    return kdb.Polygon([kdb.Point(*p) for p in points])


def _near_cell(ly):
    """The design's leaf cell: three boxes, the triangle and a 45-degree pentagon.

    Parameters
    ----------
    ly : klayout.db.Layout
        The layout the cell is made in.

    Returns
    -------
    klayout.db.Cell
        The new cell ``NEAR`` with its shapes on layer 2/0.
    """
    cell = ly.create_cell("NEAR")
    shapes = cell.shapes(ly.layer(2, 0))
    for box in ((0, 0, 1000, 500), (1200, 0, 2000, 500), (0, 800, 500, 1300)):
        shapes.insert(kdb.Box(*box))
    shapes.insert(_polygon(TRIANGLE))
    shapes.insert(_polygon([(3600, 0), (4200, 0), (4500, 300), (4500, 900),
                            (3600, 900)]))
    return cell


def _design(path):
    """Writes the design: the leaf placed rotated, mirrored, arrayed and nested.

    Parameters
    ----------
    path : str
        Where the GDS goes.

    Returns
    -------
    klayout.db.Layout
        The layout written, kept for the reference's region.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    near = _near_cell(ly)
    mid = ly.create_cell("MID")
    mid.insert(kdb.CellInstArray(near.cell_index(),
                                 kdb.Trans(kdb.Trans.R90, 7000, 1000)))
    mid.shapes(ly.layer(2, 0)).insert(kdb.Box(0, 0, 300, 300))
    for i, rot in enumerate((kdb.Trans.R0, kdb.Trans.R180, kdb.Trans.R270,
                             kdb.Trans.M0, kdb.Trans.M90, kdb.Trans.M135)):
        top.insert(kdb.CellInstArray(near.cell_index(),
                                     kdb.Trans(rot, i * 10000, 0)))
    top.insert(kdb.CellInstArray(near.cell_index(),
                                 kdb.Trans(kdb.Trans.R90, 0, 30000),
                                 kdb.Vector(6000, 0), kdb.Vector(0, 7000), 3, 2))
    top.insert(kdb.CellInstArray(near.cell_index(),
                                 kdb.Trans(kdb.Trans.M45, 40000, 30000),
                                 kdb.Vector(6000, 1000), kdb.Vector(-1000, 7000),
                                 2, 3))
    top.insert(kdb.CellInstArray(mid.cell_index(),
                                 kdb.Trans(kdb.Trans.M0, 0, -20000)))
    top.insert(kdb.CellInstArray(mid.cell_index(),
                                 kdb.Trans(kdb.Trans.R270, 30000, -20000),
                                 kdb.Vector(15000, 0), kdb.Vector(0, 15000), 2, 1))
    top.shapes(ly.layer(2, 0)).insert(kdb.Box(-5000, -5000, -4000, -4400))
    ly.write(path)
    return ly


def _flat(path, polygons):
    """Writes ``polygons`` into the top cell of a new GDS, as they are."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    shapes = ly.create_cell("TOP").shapes(ly.layer(2, 0))
    for polygon in polygons:
        shapes.insert(polygon)
    ly.write(path)


def _as_region(layer):
    """A product layer's polygons, every placement flattened, as one merged
    KLayout region."""
    x, y, sizes, _ = (layer.merged() if layer.is_ref else layer).flatten().row_vertices()
    x, y, sizes = list(map(int, x)), list(map(int, y)), list(map(int, sizes))
    region, at = kdb.Region(), 0
    for n in sizes:
        region.insert(_polygon([(x[i], y[i]) for i in range(at, at + n)]))
        at += n
    return region.merged()


def _verdict(got, want):
    """``(ours only, reference only)`` areas in dbu^2 of two merged regions."""
    return (got - want).area(), (want - got).area()


@pytest.mark.parametrize("d", [50, 100, 137])
@pytest.mark.parametrize("orientation", sorted(ORIENTATIONS))
def test_the_triangle_in_every_orientation(tmp_path, orientation, d):
    """The triangle alone, turned, grown by ``d`` dbu: the reference's answer."""
    polygon = _polygon(TRIANGLE).transformed(kdb.Trans(ORIENTATIONS[orientation], 0, 0))
    path = str(tmp_path / "triangle.gds")
    _flat(path, [polygon])
    want = kdb.Region(polygon).sized(d)
    got = _as_region(davinci.Layout(path).read_layer(2, 0).sized(d / 1000.0))
    assert _verdict(got, want) == (0, 0), (orientation, d)


def test_a_hole_cut_onto_a_sloped_edge_keeps_its_area(tmp_path):
    """The NOT of two flat operands whose answer is a polygon with a hole.

    THE CASE is the grown triangle less the triangle, cut out of the design
    below: the hole's leftmost vertex (6700,0) sees the hull's sloped edge
    (7496,-971) (6629,4) at x = 6632.56, off the grid. A single-ring answer
    that lands its cut there rounds the crossing into the edge and loses
    the thin triangle (6629,4) (6633,0) (7496,-971), 216 dbu^2; the answer
    must keep the edge whole and its area exact.
    """
    hull = _polygon([(7496, -971), (6629, 4), (6650, 50), (7550, 50), (7550, -950)])
    hole = _polygon([(7500, -900), (6700, 0), (7500, 0)])
    box = kdb.Box(6000, -500, 8000, 20)  # across the ring, the cut and its turn
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    top.shapes(ly.layer(9, 0)).insert(hull)
    top.shapes(ly.layer(2, 0)).insert(hole)
    top.shapes(ly.layer(5, 0)).insert(box)
    path = str(tmp_path / "keyhole.gds")
    ly.write(path)
    want = kdb.Region(hull) - kdb.Region(hole)
    layout = davinci.Layout(path)
    answer = layout.read_layer(9, 0) - layout.read_layer(2, 0)
    assert _verdict(_as_region(answer), want) == (0, 0)
    # The answer as the operand of the next boolean: its single ring, cut
    # included, still reads as the polygon with its hole.
    window = layout.read_layer(5, 0)
    assert _verdict(_as_region(answer & window), want & kdb.Region(box)) == (0, 0)
    assert _verdict(_as_region(answer - window), want - kdb.Region(box)) == (0, 0)


def _plate_of_quads(rise):
    """A slab less 20 x 20 asymmetric quads, merged by KLayout: one polygon.

    Each hole's leftmost vertex looks left onto the sloped right edge of
    the hole before it in the row, strictly between two grid points; the
    near end of that edge lies ``rise`` .. ``rise`` + 1 rows above the cut.
    Twelve more vertices on each hole's upper left side put the polygon's
    holes x vertices (2,562,000) past the work from which the vertex export
    tries the sweep first (2**21).

    Parameters
    ----------
    rise : int
        The near end's height above the cut's row, in dbu.

    Returns
    -------
    klayout.db.Region
        The merged plate.
    """
    import random

    rnd = random.Random(1)
    holes = kdb.Region()
    for i in range(400):  # loop-ok: fixture
        row, col = divmod(i, 20)
        x0, y0 = 400 + col * 700, 400 + row * 600
        a, h1 = 150 + rnd.randint(0, 40), 200 + rnd.randint(0, 40)
        w, d = 420 + rnd.randint(0, 40), rise + rnd.randint(0, 1)
        b, h2 = 180 + rnd.randint(0, 40), 230 + rnd.randint(0, 40)
        points = [(x0, y0), (x0 + a, y0 - h1), (x0 + w, y0 + d), (x0 + b, y0 + h2)]
        points += [(round(x0 + b * (1 - k / 13.0)) - 6 * (k % 2), round(y0 + h2 * (1 - k / 13.0)))
                   for k in range(1, 13)]  # loop-ok: fixture
        holes.insert(_polygon(points))
    slab = _polygon([(0, 0), (14800, 0), (14800, 12500), (14600, 12800), (0, 12800)])
    return (kdb.Region(slab) - holes).merged()


def plate_on_one_sloped_edge(side=35):
    """A slab less ``side`` x ``side`` quads whose rows' first cuts all meet ONE sloped hull edge.

    Every quad's right edge rises 300 dbu over 3, so a horizontal cut onto
    it lands between grid points; the next quad in the row is high enough
    for its cut to meet it, and the first quad of each row looks onto the
    slab's left edge, sloped 3 dbu over the slab's height. That edge takes
    every row's cut, so no turn and no straight cut to its corner is clear:
    those holes need vertex cuts. ``side`` 35 (1,225 holes, 4,904 vertices)
    is past the work from which the export tries the sweep first (2**21).

    Returns
    -------
    klayout.db.Region
        The merged plate: one polygon.
    """
    pitch = 400
    holes = kdb.Region()
    for k in range(side * side):  # loop-ok: fixture
        i, j = k % side, k // side
        cx, cy = 400 + i * pitch, 400 + j * pitch + i * 7
        holes.insert(_polygon([(cx, cy), (cx + 200, cy - 150), (cx + 203, cy + 150), (cx + 60, cy + 140)]))
    top = 400 + side * pitch + side * 7 + 400
    right = 400 + side * pitch + 400
    slab = _polygon([(0, 0), (right, 0), (right, top), (3, top)])
    return (kdb.Region(slab) - holes).merged()


def _rings_region(stream):
    """A ring stream ``(x, y, sizes)``, each ring read as one polygon, merged by KLayout."""
    x, y, sizes = (list(map(int, column)) for column in stream)
    region, at = kdb.Region(), 0
    for n in sizes:  # loop-ok: one ring
        region.insert(kdb.SimplePolygon([kdb.Point(x[i], y[i]) for i in range(at, at + n)], True))
        at += n
    return region.merged()


def _ours(polygons):
    """Klayout polygons as our region (from_spans, hulls clockwise, holes counter-clockwise)."""
    import numpy as np

    from davinci import _kernel

    xs, ys, sizes = _spans_of(polygons)  # defined below; read at call time
    return _kernel.Region.from_spans(1 << 16, np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64),
                                     np.array(sizes, dtype=np.int64), clockwise=True)


@pytest.mark.parametrize("rise", [1, 17])
def test_a_plate_whose_cuts_turn_keeps_the_sweeps_ring(rise):
    """The vertex keyhole export keeps the sweep's ring where every cut lands exactly.

    The export joins a polygon whose cuts could land off the grid with cuts
    that end on vertices; past 2**21 visits it tries the sweep first and
    keeps its ring when it needed no vertex cut. A cut turned to the end of
    the sloped edge it meets is exact (near ends one or two rows above the
    cut); where that turn is refused (near ends 17 or 18 rows above), the
    cut runs straight to the edge's end when the triangle it closes holds
    nothing, exact too. Either way the export answers under a work budget of
    1, its stream is the one ``rings()`` writes, and both are the plate
    exactly.
    """
    import numpy as np

    plate = _plate_of_quads(rise)
    polygon = next(plate.each())
    ours = _ours([polygon])
    assert plate.count() == 1 and polygon.holes() == 400
    stitched = ours.rings()
    bounded = ours.vertex_keyhole_rings(1)
    exact = ours.vertex_keyhole_rings()
    assert (_rings_region(exact) ^ plate).is_empty()
    assert bounded is not None, "every cut landed on the grid, turned or ran to a corner: the sweep's ring is kept"
    assert all(np.array_equal(u, v) for u, v in zip(bounded, stitched))  # loop-ok: three columns
    assert (_rings_region(stitched) ^ plate).is_empty()


def test_holes_on_one_sloped_edge_take_vertex_cuts_within_the_budget():
    """Rows whose first cuts all meet ONE sloped hull edge: those holes are joined by vertex cuts.

    The sweep keeps every other cut and leaves those holes out (with the holes
    joined to them); they are joined into its ring by cuts to vertices. That
    work is bounded like the hole-by-hole join's: refused under a budget of
    1, answered under holes x vertices; unbounded, the ring is the plate
    exactly, and ``rings()`` writes the same ring.
    """
    import numpy as np

    plate = plate_on_one_sloped_edge()
    polygon = next(plate.each())
    ours = _ours([polygon])
    assert plate.count() == 1 and polygon.holes() == 35 * 35
    exact = ours.vertex_keyhole_rings()
    assert (_rings_region(exact) ^ plate).is_empty()
    assert all(np.array_equal(u, v) for u, v in zip(ours.rings(), exact))  # loop-ok: three columns
    assert ours.vertex_keyhole_rings(1) is None, "the held-back holes' vertex cuts, past the budget"
    loose = polygon.holes() * polygon.num_points()
    assert all(np.array_equal(u, v) for u, v in zip(ours.vertex_keyhole_rings(loose), exact))  # loop-ok: three columns


def _spans_of(polygons):
    """Klayout polygons as ``Region.from_spans`` columns, hulls clockwise and holes counter-clockwise."""
    xs, ys, sizes = [], [], []
    for polygon in polygons:  # loop-ok: fixture
        rings = [(list(polygon.each_point_hull()), True)]
        rings += [(list(polygon.each_point_hole(k)), False) for k in range(polygon.holes())]  # loop-ok: fixture
        for ring, hull in rings:  # loop-ok: fixture
            pts = [(p.x, p.y) for p in ring]
            n = len(pts)
            twice = sum(pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1]
                        for k in range(n))  # loop-ok: fixture
            if (twice > 0) == hull:
                pts.reverse()
            xs += [p[0] for p in pts]
            ys += [p[1] for p in pts]
            sizes.append(n)
    return xs, ys, sizes


@pytest.mark.parametrize("plate_first", [True, False])
def test_a_refused_polygon_refuses_the_stream_at_every_thread_count(plate_first):
    """Polygons are joined in batches as wide as the thread count; a refusal
    anywhere in a batch still answers None, and with no budget the stream is
    the same at every thread count. The plate's holes on one sloped edge need
    vertex cuts (the test above); a square less a square beside it is joined
    without a refusal."""
    import numpy as np

    from davinci import _kernel

    plate = next(plate_on_one_sloped_edge().each())
    frame = (kdb.Region(_polygon([(-3000, 0), (-1000, 0), (-1000, 2000), (-3000, 2000)]))
             - kdb.Region(_polygon([(-2500, 500), (-1500, 500), (-1500, 1500), (-2500, 1500)])))
    frame = next(frame.each())
    xs, ys, sizes = _spans_of([plate, frame] if plate_first else [frame, plate])
    ours = _kernel.Region.from_spans(1 << 16, np.array(xs, dtype=np.int64), np.array(ys, dtype=np.int64),
                                     np.array(sizes, dtype=np.int64), clockwise=True)
    before = _kernel.max_threads()
    try:
        streams = []
        for threads in (1, 2, 4):  # loop-ok: three thread counts
            _kernel.set_threads(threads)
            assert ours.vertex_keyhole_rings(1) is None, f"refused at {threads} threads"
            streams.append(ours.vertex_keyhole_rings())
    finally:
        _kernel.set_threads(before)
    for stream in streams[1:]:  # loop-ok: two comparisons
        assert all(np.array_equal(u, v) for u, v in zip(stream, streams[0]))  # loop-ok: three columns


@pytest.mark.parametrize("d", [50, 100])
@pytest.mark.parametrize("form", ["deep", "flat_copy"])
def test_the_design_grown_less_itself(tmp_path, form, d):
    """``a.sized(d) - a`` on the design: the ring of growth around every
    shape, each a polygon with a hole, the reference's answer exactly."""
    path = str(tmp_path / "design.gds")
    ly = _design(path)
    region = kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(2, 0)))
    if form == "flat_copy":
        path = str(tmp_path / "flat.gds")
        _flat(path, list(region.each()))
    want = region.sized(d) - region
    a = davinci.Layout(path).read_layer(2, 0)
    grown = a.sized(d / 1000.0)
    ring = grown - a
    assert _verdict(_as_region(ring), want) == (0, 0), (form, d)
    # The rings as the operand of the next boolean.
    assert _verdict(_as_region(grown - ring), region.sized(d) - want) == (0, 0), (form, d)


@pytest.mark.parametrize("d", [50, 100])
@pytest.mark.parametrize("form", ["deep", "flat_copy"])
def test_the_design(tmp_path, form, d):
    """The design read deep, and as a flat copy of its polygons, grown by ``d``."""
    path = str(tmp_path / "design.gds")
    ly = _design(path)
    region = kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(2, 0)))
    if form == "flat_copy":
        path = str(tmp_path / "flat.gds")
        _flat(path, list(region.each()))
    want = region.sized(d)
    got = _as_region(davinci.Layout(path).read_layer(2, 0).sized(d / 1000.0))
    assert _verdict(got, want) == (0, 0), (form, d)
