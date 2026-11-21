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
"""``squares`` and the shape predicates -- four points, or every edge.

THREE PREDICATES AND THEIR THREE COMPLEMENTS, all on one carrier. The
reference builds them the same way: ``RectangleFilter`` takes an
``is_square`` flag rather than being a second class, and
``RectilinearFilter`` asks its own question of every edge. Sharing
``_shape`` is what keeps ``rectangles`` and the already-sealed
``non_rectangles`` from drifting.

A COLLINEAR FIFTH VERTEX IS NOT A RECTANGLE. ``FIVE_POINT`` has an area
exactly equal to its bounding box and the reference still rejects it,
so the predicate counts VERTICES and is not an area test -- the fact
``non_rectangles`` was sealed on, re-measured here on its complement.

RECTILINEAR IS WEAKER THAN RECTANGLE AND STRONGER THAN NOTHING. The L,
the staircase, the cut-line donut and the five-point square all pass it
and none of them is a box; one 45-degree side fails it.

THE ORCHESTRATOR NEEDS THE SQUARE PAIR TOGETHER. The IHP deck derives
``cont_sq`` with ``squares`` and ``contbar`` with ``non_squares``, and
two whole rule tables read one half each -- so the two must partition
the layer exactly, which is asserted here rather than assumed.
"""

import pytest

import _cmdselects as cs

ORACLE = cs.load("squares")
STEM = "g14_squares_13"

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


class TestSquares:
    """(1) A box whose two bbox sides are equal."""

    def test_only_the_two_true_squares(self, subject):
        assert keys(subject.squares()) == {SQUARE, BIG_SQUARE}

    def test_a_square_bounding_box_is_not_enough(self, subject):
        assert not ({ELL, TRIANGLE, DIAMOND, CIRCLE64}
                    & keys(subject.squares()))

    def test_the_five_point_square_is_not_one(self, subject):
        assert FIVE_POINT not in keys(subject.squares())

    def test_the_pair_partitions_the_layer(self, subject):
        assert (keys(subject.squares())
                | keys(subject.non_squares())) == EVERY

    def test_the_pair_shares_nothing(self, subject):
        assert not (keys(subject.squares()) & keys(subject.non_squares()))


class TestRectangles:
    """(2) Four points and axis-parallel, whatever the two sides are."""

    def test_every_box_of_the_case(self, subject):
        assert keys(subject.rectangles()) == {SQUARE, RECT21, RECT12,
                                              THIN, BIG_SQUARE}

    def test_a_square_is_a_rectangle(self, subject):
        assert keys(subject.squares()) <= keys(subject.rectangles())

    def test_it_is_the_complement_of_the_sealed_command(self, subject):
        assert (keys(subject.rectangles())
                | keys(subject.non_rectangles())) == EVERY

    def test_the_two_share_nothing(self, subject):
        assert not (keys(subject.rectangles())
                    & keys(subject.non_rectangles()))


class TestRectilinear:
    """(3) Every edge axis-parallel, the closing one included."""

    def test_a_box_is_rectilinear(self, subject):
        assert keys(subject.rectangles()) <= keys(subject.rectilinear())

    def test_so_is_an_ell_a_staircase_and_a_donut(self, subject):
        assert {ELL, STAIRCASE, DONUT} <= keys(subject.rectilinear())

    def test_one_sloped_side_is_enough_to_fail(self, subject):
        assert SLOPE in keys(subject.non_rectilinear())

    def test_the_pair_partitions_the_layer(self, subject):
        assert (keys(subject.rectilinear())
                | keys(subject.non_rectilinear())) == EVERY

    def test_the_curves_are_the_non_rectilinear_ones(self, subject):
        assert keys(subject.non_rectilinear()) == {TRIANGLE, DIAMOND,
                                                   CIRCLE64, OCTAGON,
                                                   SLOPE}


class TestTheAnswerShape:
    """(4) What the six commands return."""

    def test_the_answer_names_rows_and_copies_nothing(self, subject):
        got = subject.squares()
        assert got.is_ref and len(got.index_ref) == int(got.size)

    def test_an_edge_receiver_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.to_edges().squares()

    def test_an_argument_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.rectilinear(1)


class TestTheMergedSemanticsReceiver:
    """On a plain read the predicates see the MERGED polygons."""

    def test_the_five_point_square_is_a_square_merged(self, tmp_path_factory):
        # The merge drops the straight-through vertex, as the
        # reference's does (measured at 0.30.9), so the box is a
        # square like any other -- and a rectangle. The DONUT of this
        # case is wound the same way as its outline, so its "hole" is
        # covered twice rather than left out, and both engines merge it
        # to its outer box (measured: one polygon, no hole, a square).
        root = str(tmp_path_factory.mktemp("g14clean"))
        clean = cs.operands(cs.replay(ORACLE, root),
                            cs.case_of(ORACLE, STEM, "gds"), raw=False)[0]
        assert keys(clean.squares()) == {SQUARE, BIG_SQUARE, FIVE_POINT,
                                         DONUT}
        assert FIVE_POINT in keys(clean.rectangles())
