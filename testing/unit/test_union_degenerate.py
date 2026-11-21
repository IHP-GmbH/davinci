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
"""Repeated sloped sizing: the phantom hole, and the bridge it exposed.

Four 37-sided near-circles, grown by 0.005 um and merged forty times,
against klayout-0.30.9 doing exactly the same thing. This file first
pinned that case as an OPEN union defect -- one polygon in every round
in KLayout, two at davinci's round 30, and a stitch guard raising at
round 34 -- and attributed it to whatever corrupts the boundary at
round 30. That attribution was wrong, and the measurement that settled
it is recorded here so it is not re-derived.

WHAT WAS MEASURED (2026-09-05), every stage of ``sized`` dumped per
round and evaluated exactly against KLayout under davinci's own covered
predicate, winding >= 1 with material on the left:

    * The union's classification was EXACT in every round -- 0 of 112
      probed segments disagreed with an independent rational ray cast at
      round 30, 0 of 114 at round 34, 0 of 566 in the deck rule that
      first reported the crash. The stitch was faithful to it.

    * The offset outlines arriving at the union were already wrong.
      From round 8 on they carried a HOLE THE OFFSET HAD CONSUMED: a
      0.5 dbu^2 sliver hole, offset outward by 5 dbu, came back as a
      19 x 19 dbu triangle still wound as a hole (doubled area -1 in,
      -361 out), the next round as a sliver again, and so on for
      twenty-five rounds. A collapse in both axes is a reflection
      through a point, which keeps the winding, so the sign test in
      ``drop_collapsed_rings`` never saw it and the box test was only
      written for outers under an inward offset. That is the defect,
      and it is fixed in ``compute/shapes.py``.

    * Everything else was downstream of it. A phantom hole is bridged
      into its outer every round, the bridge point is floored onto the
      grid, and the floored vertex kinks the outer boundary; thirty
      rounds of sloped offsets grew those kinks into hairline notches.
      Round 30's second polygon was a 1.5 dbu^2 sliver of one such
      notch touching the outer at a single vertex -- KLayout counts a
      kissing corner as one polygon, this engine's rings do not -- and
      round 34's raise was a hole bridge whose floored point turned a
      piece of the split segment into the exact reverse of the
      neighbouring notch wall.

With the consumed hole dropped the forty rounds give one polygon
throughout, no holes, matching KLayout's count in every round; that is
``test_growing_a_merged_region_keeps_it_whole`` below, no longer
expected to fail.

WHAT THAT LEFT OPEN, and what closed it (2026-09-05, commit
d74a364b in ``compute/union.py``): the bridge mechanism above was
reachable with a REAL hole and a hairline notch on its scanline, and
worse, every floored bridge kinked the outer by up to a database unit
-- under repeated sizing each kink became a notch in the next offset,
each notch a hole and each hole another kink. On the IHP latch-up rule
LU.b that cascade took forty octagon sizings from five polygons to
fifty-nine. Now a crossing is exact only on the original grid, and an
inexact cut turns at the first grid point inside the material on the
seed's scanline and runs to a vertex of the winner, verified in exact
integers against the boundary and every other cut; holes sharing one
sloped winner chain along it; a cut whose ray passes a boundary vertex
ends there. ``TestTheHoleBridge`` pins the notch, ``TestTheCutAlongAnEdge``
the ray convention's blind spot, ``TestHolesOnOneSlopedEdge`` the chain.
The second half of LU.b's cascade -- the offset's needle at a hairline
crack -- is ``compute/shapes.py``'s, commit b1687598, pinned in
``test_cmd_sized.py``.
"""

import math

import klayout.db as kdb

import davinci


def _blobs(tmp_path):
    """Four near-circles: every edge sloped, so snapping is inexact.

    Notes
    -----
    IMPORTED, NOT PROBED. This said ``pytest.importorskip`` while
    klayout was an optional apt binary; it is a declared test
    requirement now, so a missing one is a broken environment and the
    ImportError is the right way to say so.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    lay = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    for cx, cy in ((0, 0), (1500, 200), (3000, -150), (900, 1400)):
        top.shapes(lay).insert(kdb.Polygon([
            kdb.Point(int(cx + 900 * math.cos(2 * math.pi * i / 37)),
                      int(cy + 900 * math.sin(2 * math.pi * i / 37)))
            for i in range(37)]))
    path = str(tmp_path / "sloped.gds")
    layout.write(path)
    return path


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS and return its path and KLayout region.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's temporary directory.
    name : str
        File stem.
    polygons : list of tuple
        ``(hull, holes)`` point lists, in dbu.

    Returns
    -------
    tuple
        ``(path, region)`` -- the file, and the shapes READ BACK from
        it as a KLayout region for the reference answer.

    Notes
    -----
    THE REFERENCE IS THE FILE, not the polygon handed to the writer. A
    GDS boundary has no hole record, so the writer stitches each hole
    in with a cut of its own choosing, and that cut's point on the
    outer is rounded to the grid like any other vertex: on the notch
    case below it lands one unit off the crack wall and moves 955 units
    of area. Both engines read the same file, so both see that.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    lay = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    for hull, holes in polygons:
        poly = kdb.Polygon([kdb.Point(*p) for p in hull])
        for hole in holes:
            poly.insert_hole([kdb.Point(*p) for p in hole])
        top.shapes(lay).insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    back = kdb.Layout()
    back.read(path)
    index = [i for i in back.layer_indexes()
             if (back.get_info(i).layer, back.get_info(i).datatype) == (1, 0)]
    region = kdb.Region()
    for poly in kdb.Region(back.top_cell().begin_shapes_rec(index[0])).each():
        region.insert(poly)         # copied while the layout is alive
    return path, region


def _area(layer):
    """A layer's area in dbu^2, as an int."""
    return int(layer.area().value)


class TestIteratedSizingOfSlopedGeometry:
    """The reproduction, split so each symptom is named separately."""

    def test_growing_a_merged_region_keeps_it_whole(self, tmp_path):
        """One connected region, grown forty times, stays one region.

        KLayout completes the same forty rounds at one polygon; so does
        this, now that a hole the offset consumed is dropped instead of
        coming back inside out.

        The first ten rounds are asserted on their own first: the early
        behaviour is sound, which is what localizes the bug -- this is not
        a case that was broken from the start, so a fix must not simply
        make the whole loop refuse. (They were a second test that ran the
        same ten rounds again.)
        """
        layer = davinci.Layout(_blobs(tmp_path)).read_layer(1, 0)
        counts = []
        for _ in range(40):
            layer = layer.sized(0.005).merged()
            counts.append(layer.size)
        assert counts[9] == 1, f"the first ten rounds: {counts[:10]}"
        # Merged by round 10 in both engines, and one region thereafter.
        assert counts[9:] == [1] * 31, f"count history: {counts}"


class TestConsumedHoles:
    """A hole the outward offset consumes is gone, not inside out."""

    def test_a_sub_dbu_hole_is_consumed(self, tmp_path):
        """The pinned case's own hole, on its own: a 1 dbu triangle.

        Offset outward by 5 dbu it used to come back as a 19 x 19 dbu
        triangle wound as a hole. KLayout's answer is the grown outer
        with no hole at all, and so is this one, exactly.
        """
        outer = [(0, 0), (30000, 0), (30000, 30000), (0, 30000)]
        sliver = [(15000, 15000), (15000, 15001), (15001, 15000)]
        path, ref = _written(tmp_path, "sliver", [(outer, [sliver])])
        got = davinci.Layout(path).read_layer(1, 0).sized(0.005)
        want = ref.sized(5).merged()
        assert got.size == 1
        assert _area(got) == want.area() == 30010 * 30010

    def test_a_hole_narrower_than_the_offset_is_consumed(self, tmp_path):
        """A 4 x 4 um hole grown by 5 um: KLayout says solid, so do we."""
        outer = [(0, 0), (40000, 0), (40000, 40000), (0, 40000)]
        hole = [(18000, 18000), (18000, 22000), (22000, 22000),
                (22000, 18000)]
        path, ref = _written(tmp_path, "hole4", [(outer, [hole])])
        got = davinci.Layout(path).read_layer(1, 0).sized(5.0)
        want = ref.sized(5000).merged()
        assert got.size == want.count() == 1
        assert _area(got) == want.area() == 50000 * 50000

    def test_a_thick_hole_with_a_reflex_corner_survives(self, tmp_path):
        """The box test must not throw away a hole that is not consumed.

        An L-shaped hole with 20 um arms grown by 3 um keeps its shape,
        reflex corner and all, and the area is the reference's exactly
        -- rectilinear, so no rounding is involved.
        """
        outer = [(0, 0), (60000, 0), (60000, 60000), (0, 60000)]
        ell = [(10000, 10000), (50000, 10000), (50000, 30000),
               (30000, 30000), (30000, 50000), (10000, 50000)]
        path, ref = _written(tmp_path, "ell", [(outer, [ell])])
        got = davinci.Layout(path).read_layer(1, 0).sized(3.0)
        want = ref.sized(3000).merged()
        assert got.size == want.count() == 1
        assert _area(got) == want.area()
        assert sum(p.holes() for p in want.each()) == 1
        assert _area(got) == 66000 * 66000 - (34000 * 14000 + 14000 * 20000)

    def test_a_bar_beside_a_block_is_consumed_and_the_block_is_not(
            self, tmp_path):
        """The mirrored box test drops the consumed ring and no other.

        A 4 um bar and a 56 um block a micron apart, both shrunk by
        5 um: the bar's one-axis collapse is refused by the sign test
        (its inverted ring was also being re-admitted by the box
        branch, unobservably -- it can never reach a neighbour's shrunk
        ring, and the union cancels a lone clockwise ring), and the
        block comes back 30 x 46, the reference's answer exactly.
        """
        bar = [(0, 0), (40000, 0), (40000, 4000), (0, 4000)]
        block = [(0, 5000), (40000, 5000), (40000, 61000), (0, 61000)]
        path, ref = _written(tmp_path, "bar", [(bar, []), (block, [])])
        got = davinci.Layout(path).read_layer(1, 0).sized(-5.0)
        want = ref.sized(-5000).merged()
        assert got.size == want.count() == 1
        assert _area(got) == want.area() == 30000 * 46000


class TestTheHoleBridge:
    """The floored hole bridge and a hairline notch, FIXED in d74a364b.

    The outer polygon has a crack whose walls run (4006, -4009) down to
    the tip and exactly (-1, 1) back up, a 0.04 degree opening. The
    hole's leftmost-lowest vertex is on y = 311, where the nearest-left
    boundary crossing is the first wall at x = -310.77. The bridge used
    to be floored to -311, the second wall's own lattice crossing, and
    the piece of the first wall below the bridge came out as the second
    wall's exact reverse; the stitch guard refused the zero-width spur.
    Now the cut turns at x = -310 on the seed's scanline and runs to
    the notch tip (0, 0), a vertex of the winner, and nothing on the
    boundary moves: the merge is one polygon with one hole, and its
    area is the reference's to the unit.

    The second polygon is there so the merge is a union at all -- a
    lone ring is carried through unmerged.
    """

    OUTER = [(-6000, -3000), (6000, -3000), (6000, 5000), (-4006, 4009),
             (0, 0), (-1141, 1141), (-6000, 5000)]
    HOLE = [(2000, 311), (2400, 311), (2400, 700), (2000, 700)]
    OTHER = [(5000, -4000), (7000, -4000), (7000, -2000), (5000, -2000)]

    def test_a_hole_bridged_across_a_hairline_notch(self, tmp_path):
        """The merge completes as one polygon with one hole."""
        path, ref = _written(tmp_path, "bridge", [
            (self.OUTER, [self.HOLE]), (self.OTHER, [])])
        got = davinci.Layout(path).read_layer(1, 0).merged()
        assert got.size == 1
        assert _area(got) == ref.merged().area()


def _region(layer):
    """A davinci layer's rings as a merged KLayout region.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Keyhole rings, holes stitched in.

    Returns
    -------
    klayout.db.Region
        The same material, merged.
    """
    x, y, sizes = layer.x.tolist(), layer.y.tolist(), layer.sizes.tolist()
    region = kdb.Region()
    at = 0
    for n in sizes:
        region.insert(kdb.Polygon([kdb.Point(x[at + i], y[at + i])
                                   for i in range(n)], True))
        at += n
    return region.merged()


class TestTheCutAlongAnEdge:
    """A boundary edge lying ON the seed's scanline, FIXED in d74a364b.

    The nesting ray treats a vertex on its own line as below it, so a
    boundary edge lying along the scanline is not a crossing -- right
    for nesting, and blind for the cut. Here the outer's left side has
    a wedge whose sloped edge ends exactly where a flat edge on the
    hole's scanline begins: the winner is the sloped edge, its crossing
    is the flat edge's start, and the cut used to run along that edge
    into a vertex with two out-rows of one angle. The stitch traced
    four polygons out of one and lost an eighth of the area. The cut
    now ends at the flat edge's far vertex.
    """

    OUTER = [(0, 0), (40000, 0), (40000, 40000), (0, 40000), (0, 12000),
             (4000, 10000), (6000, 10000), (0, 8000)]
    HOLE = [(20000, 10000), (24000, 10000), (24000, 14000), (20000, 14000)]
    OTHER = [(35000, -4000), (45000, -4000), (45000, 6000), (35000, 6000)]

    def test_the_cut_ends_at_the_edge_on_its_scanline(self, tmp_path):
        """One polygon, one hole, the reference's area exactly."""
        path, ref = _written(tmp_path, "along", [
            (self.OUTER, [self.HOLE]), (self.OTHER, [])])
        got = davinci.Layout(path).read_layer(1, 0).merged()
        want = ref.merged()
        assert got.size == want.count() == 1
        assert sum(p.holes() for p in _region(got).each()) == 1
        assert _area(got) == want.area()


class TestHolesOnOneSlopedEdge:
    """Several holes whose rays all meet one sloped edge, FIXED in d74a364b.

    Built from bands and one triangle so the file carries no hole cuts
    of its own: the bands leave six holes uncovered, and the triangle
    gives the left side a slope of 4006 in 20000, so every hole's ray
    meets it between lattice points. Each such hole's cut turns just
    inside the material and runs along the edge -- to the edge's end
    for the nearest hole, to the previous hole's turning point for the
    others -- and none of the legs cross. The floored bridge used to
    kink the edge at every crossing, 8000 units of area in all.
    """

    def test_six_holes_chain_along_the_edge(self, tmp_path):
        """One polygon, six holes, the reference's area exactly."""
        def box(x0, y0, x1, y1):
            return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

        pieces = [box(0, 0, 30000, 5000), box(0, 14000, 30000, 20000),
                  box(0, 0, 10000, 20000), box(16000, 0, 30000, 20000),
                  box(12000, 0, 14000, 20000), box(0, 7000, 30000, 9000),
                  box(0, 11000, 30000, 12000),
                  [(-4006, 0), (0, 0), (0, 20000)]]
        path, ref = _written(tmp_path, "chain", [(p, []) for p in pieces])
        got = davinci.Layout(path).read_layer(1, 0).merged()
        want = ref.merged()
        assert got.size == want.count() == 1
        assert sum(p.holes() for p in _region(got).each()) == 6
        assert _area(got) == want.area()
