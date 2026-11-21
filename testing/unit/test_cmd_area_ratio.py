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
"""``area_ratio`` -- the BOUNDING BOX's area over the POLYGON's.

THE DIRECTION IS MEASURED AND IT IS THE ONE THE DECKS ASSUME. Both
ported ``get_circle`` helpers say so in a comment -- "bbox-area /
shape-area ~ 4/pi ~ 1.2732" -- and the reference agrees: a rectangle
reads 1, an L reads 25/16, a triangle and a diamond read 2. A BIGGER
number is a WORSE fit, so ``with_area_ratio(nil, 1.3)`` is "nearly
convex" and not "nearly degenerate".

THE WINDOW CLOSES AT BOTH ENDS. The reference registers the ratio
filters with ``min_included`` and ``max_included`` both defaulting to
TRUE, which the length filters do not -- so ``with_area_ratio(2)``
keeps the triangle and ``with_bbox_height(1.0, 2.0)`` drops the row
whose height is exactly 2 microns. Two conventions, side by side, both
measured.

NOTHING IS DIVIDED AND NO FLOAT IS FORMED. The numerator stays
FACTORED -- a bounding box's area is ``w * h`` and both reach the
coordinate width -- and the factor lists are compared exactly, so the
answer never depends on a rounding.

THE FACTOR OF TWO LIVES IN THE BOUND. The reference divides by
``0.5 * area2``; halving the denominator would round, so the BOUND is
halved instead and the denominator stays the undivided doubled area.
"""

import pytest

import _cmdselects as cs

ORACLE = cs.load("with_area_ratio")
STEM = "g14_with_area_ratio_1"

# The fourteen subjects of ``g14_*``, by their bbox key and what each is
# for. Every one sits in its own 100 000 dbu tile, so a marker is a row.
SQUARE = "0,0,1000,1000"
RECT21 = "100000,0,102000,1000"
RECT12 = "200000,0,201000,2000"
ELL = "300000,0,301000,1000"
TRIANGLE = "400000,0,401000,1000"
DIAMOND = "500000,0,501000,1000"
CIRCLE64 = "600000,0,610000,10000"
OCTAGON = "700000,0,710000,10000"
DONUT = "800000,0,810000,10000"
STAIRCASE = "900000,0,903000,3000"
THIN = "1000000,0,1001000,1"
FIVE_POINT = "1100000,0,1101000,1000"
BIG_SQUARE = "1200000,0,1205000,5000"
SLOPE = "1300000,0,1301000,1000"
EVERY = {SQUARE, RECT21, RECT12, ELL, TRIANGLE, DIAMOND, CIRCLE64,
         OCTAGON, DONUT, STAIRCASE, THIN, FIVE_POINT, BIG_SQUARE, SLOPE}


@pytest.fixture(scope="module")
def subject(tmp_path_factory):
    """The fourteen-row shape subject, freshly opened."""
    root = str(tmp_path_factory.mktemp("g14"))
    # the rows AS DRAWN: the oracle is the reference's raw mode
    return cs.operands(cs.replay(ORACLE, root),
                       cs.case_of(ORACLE, STEM, "gds"), raw=True)[0]


def keys(layer):
    """One answer as the set of bbox keys the fixture spells."""
    return set(cs.boxes(layer))


class TestTheCircleWindow:
    """(1) The window both PDK decks use to find a circle."""

    def test_only_the_many_sided_polygon_is_a_circle(self, subject):
        assert keys(subject.area_ratio(1.270, 1.276)) == {CIRCLE64}

    def test_the_octagon_is_outside_it(self, subject):
        assert OCTAGON not in keys(subject.area_ratio(1.270, 1.276))

    def test_the_alias_is_the_with_form(self, subject):
        assert (keys(subject.area_ratio(1.270, 1.276))
                == keys(subject.with_area_ratio(1.270, 1.276)))

    def test_the_complement_is_every_other_row(self, subject):
        assert (keys(subject.without_area_ratio(1.270, 1.276))
                == EVERY - {CIRCLE64})


class TestTheMeasuredRatios:
    """(2) The exact values the case was built to pin."""

    def test_a_rectangle_reads_one(self, subject):
        assert keys(subject.with_area_ratio(1, 1)) >= {SQUARE, RECT21,
                                                       RECT12, BIG_SQUARE}

    def test_a_collinear_fifth_vertex_still_reads_one(self, subject):
        assert FIVE_POINT in keys(subject.with_area_ratio(1, 1))

    def test_the_ell_reads_twenty_five_sixteenths(self, subject):
        assert keys(subject.with_area_ratio(1.5625, 1.5625)) >= {ELL}

    def test_a_triangle_and_a_diamond_read_two(self, subject):
        assert keys(subject.with_area_ratio(2)) == {TRIANGLE, DIAMOND}

    def test_the_exact_form_closes_the_upper_bound(self, subject):
        assert keys(subject.with_area_ratio(2)) == keys(
            subject.with_area_ratio(2, 2))


class TestTheOpenBounds:
    """(3) ``None`` drops a term; zero does not."""

    def test_an_open_lower_bound_is_not_a_zero_one(self, subject):
        assert (keys(subject.with_area_ratio(None, 1.3))
                == keys(subject.with_area_ratio(0, 1.3)))

    def test_an_open_upper_bound_keeps_everything_above(self, subject):
        assert (keys(subject.with_area_ratio(1, None))
                | keys(subject.with_area_ratio(None, 1))) == EVERY

    def test_two_open_bounds_are_the_identity(self, subject):
        assert keys(subject.with_area_ratio(None, None)) == EVERY

    def test_a_minimum_above_the_maximum_selects_nothing(self, subject):
        assert keys(subject.with_area_ratio(2, 1)) == set()


class TestTheRefusals:
    """(4) What the command will not do."""

    def test_three_bounds_are_refused(self, subject):
        with pytest.raises(TypeError):
            subject.with_area_ratio(1, 2, 3)

    def test_no_bound_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.with_area_ratio()

    def test_an_edge_receiver_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.to_edges().with_area_ratio(1, 2)
