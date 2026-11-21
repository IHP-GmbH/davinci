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
"""``sized`` where the offset consumes PART of a shape.

An inward offset of more than half a feature's width consumes the
feature; when the feature is part of a larger shape -- the base of a U,
the neck of a dumbbell, the stem of a T, the wall between a plate's
edge and its slit -- the rest of the shape must survive. The reference
gets this from its construction: at every corner the offset closes the
outline loops through the original vertex, and a positive-winding merge
cancels whatever the loops wind against. ``offset_rings`` now builds
the same outline and ``union_signed`` applies the same rule, so every
rectilinear case here is the reference's answer EXACTLY -- compared as
geometry, through the reference's own XOR, not as an area.

TWO FENCED DECK RULES ARE SHRINKS OF EXACTLY THIS KIND.
``Slt.c`` is ``(metal - slit).sized(-15).sized(15)``: a plate with a
hole, whose cores must survive the offset that consumes the wall
beside the slit. ``V4.b1`` merges a via array into a blob with
``sized(+d).sized(-d)`` and then shrinks the blob by half the array's
span; the blob's outline carries seam joints from the merge, and a
shrink that dropped any ring with such a joint reported nothing.
Both derivations are replayed below against the reference.

WHAT USED TO HAPPEN. A per-ring box test stood between the offset and
the union: any ring whose offset outline reached outside its own box
shrunk by the offset was dropped whole. That is what a whole-feature
collapse looks like, and it is also what a partial one looks like, so
the arms went with the base -- and, once a sharp closing corner was
bevelled at its feet, so did every polygon with a corner under 45
degrees. A triangle sized inward by a tenth of its height came back
empty.

EVERY NUMBER HERE IS MEASURED against KLayout 0.30.9 in process, and
the rectilinear cases are held to a zero XOR rather than to a count.
"""

import math

import klayout.db as kdb
import pytest

import davinci
from davinci import (acute_limit, diamond_limit, no_limit, octagon_limit,
                     square_limit)


U = 1000                        # dbu per micron

MODES = {square_limit: 2, diamond_limit: 0, octagon_limit: 1,
         acute_limit: 3, no_limit: 4}


def _rect(x0, y0, x1, y1):
    """A rectangle's four corners, counter-clockwise, in dbu."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _written(tmp_path, name, polygons):
    """Write polygons to a GDS; return davinci's layer and the region.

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
        ``(layer, region)`` -- the layer read back by davinci, and the
        same shapes as a KLayout region for the reference answer.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    lay = layout.layer(1, 0)
    top = layout.create_cell("TOP")
    region = kdb.Region()
    for hull, holes in polygons:
        poly = kdb.Polygon([kdb.Point(*p) for p in hull])
        for hole in holes:
            poly.insert_hole([kdb.Point(*p) for p in hole])
        top.shapes(lay).insert(poly)
        region.insert(poly)
    path = str(tmp_path / f"{name}.gds")
    layout.write(path)
    return davinci.Layout(path).read_layer(1, 0), region


def _region_of(layer):
    """A davinci polygon layer as a merged KLayout region."""
    x, y, sizes, _ = layer.row_vertices()
    region = kdb.Region()
    off = 0
    for n in [int(v) for v in sizes]:               # loop-ok: rows
        pts = [kdb.Point(int(x[off + i]), int(y[off + i]))
               for i in range(n)]
        off += n
        region.insert(kdb.Polygon(pts, True))
    return region.merged()


def _same(got, want):
    """Assert a davinci layer IS a KLayout region, geometrically.

    Parameters
    ----------
    got : davinci.layer.Layer
        The engine's answer.
    want : klayout.db.Region
        The reference's, merged.
    """
    assert got.size == want.count()
    assert int(got.area().value) == want.area()
    assert (_region_of(got) ^ want).area() == 0


def _sized(layer, region, dx, dy=None, mode=square_limit):
    """Size both engines the same way.

    Parameters
    ----------
    layer : davinci.layer.Layer
        davinci's receiver.
    region : klayout.db.Region
        KLayout's.
    dx, dy : float
        Microns; ``dy`` defaults to ``dx``.
    mode : str
        A davinci corner mode; mapped to the reference's number.

    Returns
    -------
    tuple
        ``(got, want)``.
    """
    if dy is None:
        dy = dx
    if dx == dy:
        got = layer.sized(dx, mode)
    else:
        got = layer.sized(dx, dy)
    want = region.sized(round(dx * U), round(dy * U), MODES[mode]).merged()
    return got, want


# A 100 x 40 um plate with a 3 um slit from y = 10 to the top edge: a
# U whose base is 10 um thick and whose arms are 48.5 um wide.
U_SHAPE = [(0, 0), (100 * U, 0), (100 * U, 40 * U), (51500, 40 * U),
           (51500, 10 * U), (48500, 10 * U), (48500, 40 * U), (0, 40 * U)]


class TestTheUShape:
    """A U whose base is consumed keeps its two arms."""

    @pytest.mark.parametrize("d", [-4.9, -5.1, -10.0, -15.0, -19.0])
    def test_the_arms_survive_the_base(self, tmp_path, d):
        """Below 5 um the U is one polygon; past it the base is gone and
        the arms are two -- 28.5 x 20 um each at 10 um. Every count and
        every polygon is the reference's."""
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got, want = _sized(layer, region, d)
        assert got.size == (1 if d > -5.0 else 2)
        _same(got, want)

    def test_the_arms_at_ten_are_the_expected_cores(self, tmp_path):
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got, want = _sized(layer, region, -10.0)
        assert int(got.area().value) == 2 * (28500 * 20000)
        _same(got, want)

    @pytest.mark.parametrize("mode", [diamond_limit, octagon_limit,
                                      square_limit, acute_limit, no_limit])
    def test_every_corner_mode_agrees(self, tmp_path, mode):
        """The modes act on the gap side; the collapse is on the other
        one, so all five give the reference's two arms."""
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got, want = _sized(layer, region, -10.0, mode=mode)
        assert got.size == 2
        _same(got, want)

    @pytest.mark.parametrize("dx,dy", [(-10.0, -3.0), (-3.0, -10.0),
                                       (0.0, -10.0), (0.0, -6.0),
                                       (-10.0, 0.0)])
    def test_an_anisotropic_offset_consumes_one_axis(self, tmp_path,
                                                     dx, dy):
        """The base is 10 um tall: an offset whose y component reaches
        5 um consumes it and one that does not, does not -- including
        the offsets with a ZERO axis, whose feet fall on the vertex."""
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got, want = _sized(layer, region, dx, dy)
        assert got.size == (2 if dy <= -5.0 else 1)
        _same(got, want)

    def test_the_wide_line_derivation_keeps_the_arms(self, tmp_path):
        """`sized(-w).sized(w)` on the U: the base, thinner than 2w, is
        gone and the arms come back at their full width."""
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got = layer.sized(-10.0).sized(10.0)
        want = region.sized(-10 * U, -10 * U, 2).merged() \
            .sized(10 * U, 10 * U, 2).merged()
        assert got.size == want.count() == 2
        _same(got, want)


class TestThePlateWithASlit:
    """A deck's ``Slt.c`` derivation: metal minus its slit, shrunk by
    half the limit and grown back. The slit is an interior HOLE."""

    PLATE = _rect(0, 0, 100 * U, 40 * U)
    SLIT = _rect(48500, 10 * U, 51500, 30 * U)

    @pytest.mark.parametrize("d", [-5.0, -10.0, -14.0, -15.0, -19.0])
    def test_the_two_cores_survive(self, tmp_path, d):
        """Two cores whatever the offset up to the plate's own half
        height; at 15 um they are 18.5 x 10 um each, 370 um2 together
        -- the reference's, exactly."""
        layer, region = _written(tmp_path, "plate", [(self.PLATE,
                                                      [self.SLIT])])
        got, want = _sized(layer, region, d)
        assert got.size == 2
        _same(got, want)
        if d == -15.0:
            assert int(got.area().value) == 370 * U * U

    def test_past_the_half_height_nothing_survives(self, tmp_path):
        layer, region = _written(tmp_path, "plate", [(self.PLATE,
                                                      [self.SLIT])])
        got, want = _sized(layer, region, -20.0)
        assert got.size == want.count() == 0

    def test_the_slit_rule_itself(self, tmp_path):
        """`(metal - slit).sized(-15).sized(15)`: the 40 um plate's two
        cores grow back to the reference's two blobs; a 60 um plate with
        a longer slit has two 18.5 x 30 um cores, and they grow back to
        two blobs 3 um apart -- the slit keeps them apart, exactly as
        the rule intends."""
        layer, region = _written(tmp_path, "plate", [(self.PLATE,
                                                      [self.SLIT])])
        got = layer.sized(-15.0).sized(15.0)
        want = region.sized(-15 * U, -15 * U, 2).merged() \
            .sized(15 * U, 15 * U, 2).merged()
        _same(got, want)
        wide, region = _written(
            tmp_path, "wide", [(_rect(0, 0, 100 * U, 60 * U),
                                [_rect(48500, 10 * U, 51500, 50 * U)])])
        got = wide.sized(-15.0).sized(15.0)
        want = region.sized(-15 * U, -15 * U, 2).merged() \
            .sized(15 * U, 15 * U, 2).merged()
        assert got.size == want.count() == 2
        _same(got, want)


class TestTheViaArray:
    """A deck's ``V4.b1`` derivation: vias merged into a blob and the
    blob shrunk by half the array's span."""

    @staticmethod
    def _vias(rows, cols, pitch_x, pitch_y, side=260):
        return [(_rect(c * pitch_x, r * pitch_y,
                       c * pitch_x + side, r * pitch_y + side), [])
                for r in range(rows) for c in range(cols)]

    def test_the_merged_blob_survives_its_own_seams(self, tmp_path):
        """`sized(+d).sized(-d)` leaves seam joints on the blob; the
        shrink must not drop the blob for them. 4 x 4 vias at 0.29 um
        space, merged at half that space and shrunk by the array's
        half span, are the reference's one polygon."""
        layer, region = _written(
            tmp_path, "array", self._vias(4, 4, 550, 550))
        half = 0.29 / 2
        got = layer.sized(half).sized(-half)
        want = region.sized(145, 145, 2).merged() \
            .sized(-145, -145, 2).merged()
        assert got.size == want.count() == 1
        _same(got, want)
        span = ((3 + 1) * 0.26 + 3 * 0.29 - 0.05) / 2
        got = got.sized(-span).sized(span)
        want = want.sized(-round(span * U), -round(span * U), 2).merged() \
            .sized(round(span * U), round(span * U), 2).merged()
        assert got.size == want.count() == 1
        _same(got, want)

    def test_an_array_of_bars_is_bars(self, tmp_path):
        """Tight in one direction only: the merge makes bars, and the
        half-span shrink consumes every one of them -- the rule's own
        "required in one direction" case answers nothing, as the
        reference does."""
        layer, region = _written(
            tmp_path, "bars", self._vias(4, 4, 550, 900))
        got = layer.sized(0.145).sized(-0.145)
        want = region.sized(145, 145, 2).merged() \
            .sized(-145, -145, 2).merged()
        assert got.size == want.count() == 4
        _same(got, want)
        span = ((3 + 1) * 0.26 + 3 * 0.29 - 0.05) / 2
        got = got.sized(-span).sized(span)
        want = want.sized(-round(span * U), -round(span * U), 2).merged() \
            .sized(round(span * U), round(span * U), 2).merged()
        assert got.size == want.count() == 0


class TestOtherPartialCollapses:
    """The shapes the box test used to lose."""

    def test_a_dumbbell_loses_its_neck(self, tmp_path):
        """Two 20 um heads on a 4 um neck: at 3 um the neck is gone and
        the heads are 14 um squares; at 9 um they are 2 um squares; at
        11 um nothing is left."""
        shape = [(0, 0), (20 * U, 0), (20 * U, 8 * U), (30 * U, 8 * U),
                 (30 * U, 0), (50 * U, 0), (50 * U, 20 * U),
                 (30 * U, 20 * U), (30 * U, 12 * U), (20 * U, 12 * U),
                 (20 * U, 20 * U), (0, 20 * U)]
        layer, region = _written(tmp_path, "dumbbell", [(shape, [])])
        for d, count in ((-1.0, 1), (-3.0, 2), (-9.0, 2), (-11.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)

    def test_a_t_loses_its_stem(self, tmp_path):
        """A 4 um stem under a 10 um bar: the stem goes at 3 um and the
        bar stays; at 4.9 um a sliver of bar; at 5 um nothing."""
        shape = [(48 * U, 0), (52 * U, 0), (52 * U, 10 * U),
                 (100 * U, 10 * U), (100 * U, 20 * U), (0, 20 * U),
                 (0, 10 * U), (48 * U, 10 * U)]
        layer, region = _written(tmp_path, "t", [(shape, [])])
        for d, count in ((-1.0, 1), (-3.0, 1), (-4.9, 1), (-5.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)

    def test_a_comb_loses_its_teeth_one_width_at_a_time(self, tmp_path):
        """Teeth of 8, 6, 4 and 2 um on a 4 um spine: each offset takes
        the teeth thinner than twice it and, past 2 um, the spine."""
        x = 40 * U
        teeth = []
        for w in (8, 6, 4, 2):                       # loop-ok: fixed
            x0 = x - 2 * U - w * U
            teeth += [(x - 2 * U, 4 * U), (x - 2 * U, 20 * U),
                      (x0, 20 * U), (x0, 4 * U)]
            x = x0
        comb = [(0, 0), (40 * U, 0), (40 * U, 4 * U)] + teeth + [(0, 4 * U)]
        layer, region = _written(tmp_path, "comb", [(comb, [])])
        for d, count in ((-0.9, 1), (-1.5, 1), (-2.5, 2), (-3.5, 1)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)

    def test_a_merge_seam_is_not_a_collapse(self, tmp_path):
        """Two abutting boxes merge into a square whose outline keeps
        the seam joints; a shrink deeper than the joint's distance from
        the corner used to drop the whole square."""
        layer, region = _written(
            tmp_path, "seam", [(_rect(0, 0, 200, 1420), []),
                               (_rect(200, 0, 1420, 1420), [])])
        for d in (-0.19, -0.21, -0.5):                # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == 1
            assert int(got.area().value) == round((1420 + 2 * d * U) ** 2)
            _same(got, want)

    def test_a_collinear_vertex_is_not_a_collapse(self, tmp_path):
        layer, region = _written(
            tmp_path, "collinear",
            [([(0, 0), (1420, 0), (1420, 1420), (0, 1420), (0, 200)], [])])
        for d in (-0.19, -0.21, -0.5):                # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == 1
            _same(got, want)

    def test_an_l_with_a_thin_leg(self, tmp_path):
        """Both legs 3 um wide: whole at 1 um, gone at 1.5."""
        ell = [(0, 0), (30 * U, 0), (30 * U, 3 * U), (3 * U, 3 * U),
               (3 * U, 30 * U), (0, 30 * U)]
        layer, region = _written(tmp_path, "ell", [(ell, [])])
        for d, count in ((-1.0, 1), (-1.5, 0), (-2.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)


class TestWholeCollapses:
    """What the box test was for still holds without it."""

    def test_a_square_consumed_in_both_axes_is_nothing(self, tmp_path):
        """The 4 um square offset by -5 um: the reflected 6 um square
        that used to need a special test cancels itself now."""
        layer, region = _written(tmp_path, "sq", [(_rect(0, 0, 4 * U, 4 * U),
                                                   [])])
        for d, count in ((-1.9, 1), (-2.0, 0), (-2.1, 0), (-5.0, 0),
                         (-20.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == want.count() == count
            _same(got, want)

    def test_a_bar_consumed_in_one_axis_is_nothing(self, tmp_path):
        layer, region = _written(tmp_path, "bar", [(_rect(0, 0, 40 * U, 4 * U),
                                                    [])])
        for d, count in ((-1.9, 1), (-2.0, 0), (-2.1, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == want.count() == count
            _same(got, want)

    def test_a_donut_whose_wall_is_consumed_is_nothing(self, tmp_path):
        """A 3 um wall shrunk by 1.5 um: outer and hole meet, and the
        two rings cancel each other rather than one surviving."""
        layer, region = _written(
            tmp_path, "donut", [(_rect(0, 0, 30 * U, 30 * U),
                                 [_rect(3 * U, 3 * U, 27 * U, 27 * U)])])
        for d, count in ((-1.0, 1), (-1.4, 1), (-1.5, 0), (-2.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)

    def test_two_holes_whose_bridge_is_consumed(self, tmp_path):
        """4 um walls everywhere: at 2 um the whole plate is consumed,
        holes and outer together."""
        layer, region = _written(
            tmp_path, "holes", [(_rect(0, 0, 40 * U, 20 * U),
                                 [_rect(4 * U, 4 * U, 18 * U, 16 * U),
                                  _rect(22 * U, 4 * U, 36 * U, 16 * U)])])
        for d, count in ((-1.0, 1), (-2.0, 0), (-5.0, 0)):
            got, want = _sized(layer, region, d)
            assert got.size == count
            _same(got, want)

    def test_a_hole_beside_the_edge_grown_outward(self, tmp_path):
        """The 2 um wall between a hole and the outside is consumed by
        an outward offset of 1 um; the hole shrinks and then goes."""
        layer, region = _written(
            tmp_path, "wall", [(_rect(0, 0, 30 * U, 30 * U),
                                [_rect(2 * U, 5 * U, 12 * U, 25 * U)])])
        for d in (0.5, 1.0, 1.5, 6.0):                 # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == 1
            _same(got, want)

    def test_an_outward_offset_of_a_concave_shape(self, tmp_path):
        """The closing side under growth is the concave corner; the U's
        slit fills at 1.5 um, and every mode agrees."""
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        for d in (1.0, 1.4, 1.5, 2.0):                 # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == 1
            _same(got, want)
        for mode in (diamond_limit, no_limit):        # loop-ok: fixed
            got, want = _sized(layer, region, 2.0, mode=mode)
            _same(got, want)


class TestSharpCorners:
    """A polygon with a corner under 45 degrees, sized inward.

    A bevelled hairpin's feet lie outside the shrunken box, so the box
    test dropped EVERY such polygon: a triangle shrunk by a tenth of
    its height came back empty. These are sloped, so the crossing the
    union finds at the tip and the reference's can round a database
    unit apart; the count, the box and the area within a small bound
    are pinned, and the reference's own count is asserted beside them.
    """

    @staticmethod
    def _star():
        pts = []
        for i in range(10):                            # loop-ok: fixed
            r = 30 * U if i % 2 == 0 else 12 * U
            a = math.radians(90 + 36 * i)
            pts.append((round(r * math.cos(a)), round(r * math.sin(a))))
        return pts

    def test_a_thin_triangle_keeps_its_point(self, tmp_path):
        h = 60 * U
        half = round(h * math.tan(math.radians(10)))
        layer, region = _written(tmp_path, "tri",
                                 [([(-half, 0), (half, 0), (0, h)], [])])
        for d in (-1.0, -2.0, -5.0):                   # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == want.count() == 1
            assert abs(int(got.area().value) - want.area()) <= 5000
            assert (_region_of(got) ^ want).area() <= 5000

    def test_a_star_shrinks_to_a_star(self, tmp_path):
        layer, region = _written(tmp_path, "star", [(self._star(), [])])
        for d in (-1.0, -3.0, -6.0):                   # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == want.count() == 1
            assert (_region_of(got) ^ want).area() <= 100000
        got, want = _sized(layer, region, -3.0, mode=octagon_limit)
        assert got.size == want.count() == 1
        assert (_region_of(got) ^ want).area() <= 100000

    def test_a_house_whose_roof_edge_inverts(self, tmp_path):
        """The flat top of a roof inverts before the walls do: the
        reference keeps the pentagon with the roof's apex."""
        house = [(0, 0), (10 * U, 0), (10 * U, 10 * U), (6 * U, 12 * U),
                 (4 * U, 12 * U), (0, 10 * U)]
        layer, region = _written(tmp_path, "house", [(house, [])])
        for d in (-3.0, -4.3, -4.9):                   # loop-ok: fixed
            got, want = _sized(layer, region, d)
            assert got.size == want.count() == 1
            assert (_region_of(got) ^ want).area() <= 100


class TestTheEdges:
    """The empty and the trivial receivers."""

    def test_an_empty_receiver(self, tmp_path):
        layer, _region = _written(tmp_path, "empty", [])
        assert layer.sized(-1.0).size == 0
        assert layer.sized(1.0).size == 0

    def test_a_zero_offset_is_the_merge(self, tmp_path):
        layer, region = _written(tmp_path, "u", [(U_SHAPE, [])])
        got = layer.sized(0.0)
        assert got.size == 1
        _same(got, region.merged())
