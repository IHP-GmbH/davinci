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
"""The union where shapes touch: a void closed at its corners.

THE DEFECT (measured 2026-10-25 against klayout-0.30.9). Shapes that
touch only at their corners close a VOID between them, a hole every one
of whose vertices another ring also visits. A hole pinched to its outer
at its seed came back with no parent and was read as an outer: one void
was dropped from ``holes`` and came back as a second hull.

The scenes below are the reduced twins of that defect, read through the
commands that read the nesting -- ``holes`` and ``hulls`` -- and held to
KLayout's answer for the same shapes.
"""
import klayout.db as kdb

# Seven rhombi kissing at their corners, closing two voids: one pinched,
# the other's ray meeting it (reduced from a 45-degree checker scene).
SEVEN_RHOMBI = (
    ((0, -400), (-100, -500), (0, -600), (100, -500)),
    ((-200, -400), (-300, -500), (-200, -600), (-100, -500)),
    ((0, -600), (-100, -700), (0, -800), (100, -700)),
    ((-400, -400), (-500, -500), (-400, -600), (-300, -500)),
    ((-200, -600), (-300, -700), (-200, -800), (-100, -700)),
    ((-100, -700), (-200, -800), (-100, -900), (0, -800)),
    ((-400, -600), (-500, -700), (-400, -800), (-300, -700)),
)

# Six sloped shapes around a box: one polygon with three holes. The
# largest hole is pinched at its leftmost vertex; the two small ones
# share no vertex with any outer, and the ray of each meets the large
# one first (reduced from a 100-shape sloped scene).
SIX_SLOPED = (
    ((500, 2600), (800, 2600), (800, 2800), (500, 2800)),
    ((521, 2840), (514, 2775), (553, 2781)),
    ((810, 2746), (730, 3069), (521, 2840)),
    ((530, 2840), (487, 2968), (372, 2889)),
    ((372, 2889), (136, 2914), (209, 2706)),
    ((209, 2706), (388, 2692), (530, 2840)),
)

# Twenty-one boxes and quads, one polygon with four holes, holes uncut. Two
# sound holes' rays meet a pinched hole whose own chase stops at a second
# pinched hole, and only that second one touches the outer: a chain two
# links long (reduced from a 174-ring Manhattan scene).
CHAIN_OF_TWO = (
    ((-820, 640), (-1060, 640), (-1060, 160), (-820, 160)),
    ((-1060, 880), (-1540, 880), (-1540, 640), (-1060, 640)),
    ((-1060, 160), (-1540, 160), (-1540, -80), (-1060, -80)),
    ((-1222, 484), (-1240, 484), (-1240, 324), (-1222, 324)),
    ((-1240, 564), (-1400, 564), (-1400, 484), (-1240, 484)),
    ((-1400, 484), (-1480, 484), (-1480, 324), (-1400, 324)),
    ((-1240, 324), (-1400, 324), (-1400, 244), (-1240, 244)),
    ((-960, 880), (-1440, 880), (-1440, 640), (-960, 640)),
    ((-1440, 640), (-1680, 640), (-1680, 160), (-1440, 160)),
    ((-960, 160), (-1440, 160), (-1440, -80), (-960, -80)),
    ((-1120, 480), (-1165, 480), (-1165, 320), (-1120, 320)),
    ((-1165, 429), (-1176, 409), (-1176, 320), (-1165, 320)),
    ((-1176, 409), (-1190, 397), (-1190, 320), (-1176, 320)),
    ((-1165, 480), (-1191, 480), (-1191, 425), (-1165, 429)),
    ((-1191, 480), (-1212, 480), (-1212, 440), (-1191, 425)),
    ((-1190, 397), (-1222, 413), (-1222, 320), (-1190, 320)),
    ((-1212, 480), (-1222, 480), (-1222, 413), (-1212, 440)),
    ((-1520, 440), (-1760, 440), (-1760, -40), (-1520, -40)),
    ((-1760, 680), (-2240, 680), (-2240, 440), (-1760, 440)),
    ((-2240, 440), (-2480, 440), (-2480, -40), (-2240, -40)),
    ((-1760, -40), (-2240, -40), (-2240, -280), (-1760, -280)),
)


def _reference(rings, tight):
    """KLayout's merge of the rings, as a region."""
    region = kdb.Region()
    for ring in rings:
        region.insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    region.min_coherence = tight
    return region.merged()


def _rings_and_area(layer):
    """A polygon layer's ring count and its total ring area, in dbu^2."""
    x, y, sizes, off = layer.row_vertices()
    x, y, off = x.tolist(), y.tolist(), off.tolist()
    area2 = 0
    for r in range(len(sizes)):
        xs, ys = x[off[r]:off[r + 1]], y[off[r]:off[r + 1]]
        n = len(xs)
        area2 += abs(sum(xs[k] * ys[(k + 1) % n] - xs[(k + 1) % n] * ys[k]
                         for k in range(n)))
    return len(sizes), area2 // 2


class TestAVoidClosedAtItsCorners:
    """The failing twins, against KLayout's merge."""

    def test_the_seven_rhombi_holes_and_hulls(self, tmp_path):
        """The twin through the commands that read the nesting:
        ``holes`` 2 rings of 40,000, ``hulls`` 1 of 180,000, as KLayout
        answers (one void used to be dropped from ``holes`` and come back
        as a second hull)."""
        import davinci

        ly = kdb.Layout()
        ly.dbu = 0.001
        top = ly.create_cell("TOP")
        index = ly.layer(1, 0)
        for ring in SEVEN_RHOMBI:
            top.shapes(index).insert(
                kdb.Polygon([kdb.Point(*p) for p in ring]))
        path = str(tmp_path / "rhombi7.gds")
        ly.write(path)
        layer = davinci.Layout(path).read_layer(1, 0)
        assert _rings_and_area(layer.holes()) == (2, 40_000)
        assert _rings_and_area(layer.hulls()) == (1, 180_000)

    def test_the_six_sloped_holes_and_hulls(self, tmp_path):
        """The twin through ``holes`` and ``hulls``: 3 holes of doubled
        area 40,959 together and 1 hull of 333,716, as KLayout answers (a
        small hole used to be dropped from ``holes`` and come back as a
        second hull)."""
        import davinci

        ly = kdb.Layout()
        ly.dbu = 0.001
        top = ly.create_cell("TOP")
        index = ly.layer(1, 0)
        for ring in SIX_SLOPED:
            top.shapes(index).insert(
                kdb.Polygon([kdb.Point(*p) for p in ring]))
        path = str(tmp_path / "sloped6.gds")
        ly.write(path)
        layer = davinci.Layout(path).read_layer(1, 0)
        assert _rings_and_area(layer.holes()) == (3, 40_959 // 2)
        assert _rings_and_area(layer.hulls()) == (1, 333_716 // 2)

    def test_the_chain_of_two_holes_and_hulls(self, tmp_path):
        """The twin through ``holes`` and ``hulls``, against KLayout's own
        ``holes`` and ``hulls`` of the merge."""
        import davinci

        ref = _reference(CHAIN_OF_TWO, False)
        ly = kdb.Layout()
        ly.dbu = 0.001
        top = ly.create_cell("TOP")
        index = ly.layer(1, 0)
        for ring in CHAIN_OF_TWO:
            top.shapes(index).insert(
                kdb.Polygon([kdb.Point(*p) for p in ring]))
        path = str(tmp_path / "chain21.gds")
        ly.write(path)
        layer = davinci.Layout(path).read_layer(1, 0)
        assert _rings_and_area(layer.holes()) \
            == (ref.holes().count(), ref.holes().area())
        assert _rings_and_area(layer.hulls()) \
            == (ref.hulls().count(), ref.hulls().area())
