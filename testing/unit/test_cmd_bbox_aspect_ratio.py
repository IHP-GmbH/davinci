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
"""``bbox_aspect_ratio`` -- the LARGER bbox side over the SMALLER.

NOT WIDTH OVER HEIGHT, and the case carries the pair that proves it: a
2000 x 1000 row and a 1000 x 2000 row BOTH read 2.0. The reference's
own axis-ordered metric is ``with_relative_height``, a different
command, deliberately not implemented here -- no deck calls it.

A DEGENERATE BOX READS ZERO, NOT INFINITY. The reference guards its
division with ``if (d < 1) return false``, so a row whose smaller side
is under one dbu is reported as ratio 0 and fails ``(1, 1)``. It is a
guard and not a path: a bbox side of zero means a zero AREA, and
davinci's reader drops such a ring while decoding.

A ONE-DBU SIDE IS A REAL RATIO. The 1000 x 1 subject reads 1000 and
passes ``(2, nil)``, which is what separates the guard's ``< 1`` from
``<= 1``.

BOTH DECKS SPELL IT BARE. ``get_circle`` and ``get_octagon`` in both
ported entrypoints call ``polygon_check.bbox_aspect_ratio(1, 1)``, so
the alias exists for the same reason ``area`` carries one.
"""

import pytest

import _cmdselects as cs

ORACLE = cs.load("with_bbox_aspect_ratio")
STEM = "g14_with_bbox_aspect_ratio_7"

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
    return cs.operands(cs.replay(ORACLE, root),
                       cs.case_of(ORACLE, STEM, "gds"))[0]


def keys(layer):
    """One answer as the set of bbox keys the fixture spells."""
    return set(cs.boxes(layer))


class TestLargerOverSmaller:
    """(1) The metric, on the pair that tells it from width/height."""

    def test_both_orientations_read_the_same_ratio(self, subject):
        two = keys(subject.bbox_aspect_ratio(2))
        assert two == {RECT21, RECT12}

    def test_a_square_bounding_box_reads_one(self, subject):
        one = keys(subject.bbox_aspect_ratio(1, 1))
        assert {SQUARE, ELL, TRIANGLE, DIAMOND, BIG_SQUARE} <= one

    def test_a_one_dbu_side_is_a_thousand(self, subject):
        assert keys(subject.bbox_aspect_ratio(1000, 1000)) == {THIN}

    def test_the_alias_is_the_with_form(self, subject):
        assert (keys(subject.bbox_aspect_ratio(1, 1))
                == keys(subject.with_bbox_aspect_ratio(1, 1)))


class TestTheComplement:
    """(2) ``without_*`` is the plain complement on the same rows."""

    def test_the_two_halves_partition_the_layer(self, subject):
        assert (keys(subject.with_bbox_aspect_ratio(1, 1))
                | keys(subject.without_bbox_aspect_ratio(1, 1))) == EVERY

    def test_they_share_nothing(self, subject):
        assert not (keys(subject.with_bbox_aspect_ratio(1, 1))
                    & keys(subject.without_bbox_aspect_ratio(1, 1)))

    def test_the_thin_row_is_not_square_bounded(self, subject):
        assert THIN in keys(subject.without_bbox_aspect_ratio(1, 1))


class TestTheDeckHelper:
    """(3) ``get_circle``'s own composition, as the decks write it."""

    def test_the_three_filters_chain(self, subject):
        got = subject.area_ratio(1.270, 1.276) \
                     .without_holes() \
                     .bbox_aspect_ratio(1, 1)
        assert keys(got) == {CIRCLE64}

    def test_the_chain_is_a_reference_and_copies_nothing(self, subject):
        got = subject.area_ratio(1.270, 1.276).without_holes()
        assert got.is_ref and len(got.index_ref) == int(got.size)

    def test_the_octagon_is_not_a_circle(self, subject):
        got = subject.area_ratio(1.270, 1.276).without_holes()
        assert OCTAGON not in keys(got)


class TestTheRefusals:
    """(4) What the command will not do."""

    def test_three_bounds_are_refused(self, subject):
        with pytest.raises(TypeError):
            subject.with_bbox_aspect_ratio(1, 2, 3)

    def test_an_edge_receiver_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.to_edges().bbox_aspect_ratio(1, 1)
