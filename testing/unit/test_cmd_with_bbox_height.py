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
"""``with_bbox_height`` -- the Y extent, and a HALF-OPEN window.

THE MISSING AXIS TWIN. ``with_bbox_width`` is the X extent and this is
the Y one; ``with_bbox_max`` and ``with_bbox_min`` are the unordered
pair. Four metrics over the same two columns, one window, one
conversion -- which is why the reference's ``height`` needed no new
machinery, only a name.

THE MAXIMUM IS EXCLUSIVE, WHICH THE RATIO WINDOW'S IS NOT. A row two
microns tall is DROPPED by ``with_bbox_height(1.0, 2.0)`` and KEPT by
``without_bbox_height(1.0, 2.0)``; the sibling ratio filters close both
ends. Both conventions are the reference's, measured, and they live
side by side on purpose.

A BARE NUMBER IS MICRONS, and the conversion happens once, in exact
arithmetic, against the run's own dbu.
"""

import pytest

import _cmdselects as cs

ORACLE = cs.load("with_bbox_height")
STEM = "g14_with_bbox_height_18"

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


class TestTheAxis:
    """(1) It measures Y, and not the smaller side."""

    def test_the_tall_rectangle_is_two_microns_high(self, subject):
        assert keys(subject.with_bbox_height(2.0)) == {RECT12}

    def test_the_wide_rectangle_is_one_micron_high(self, subject):
        assert RECT21 in keys(subject.with_bbox_height(1.0))

    def test_it_is_not_the_width(self, subject):
        assert (keys(subject.with_bbox_height(2.0))
                != keys(subject.with_bbox_width(2.0)))

    def test_the_thin_row_is_one_dbu_high(self, subject):
        assert keys(subject.with_bbox_height(0.001)) == {THIN}


class TestTheWindow:
    """(2) Inclusive minimum, EXCLUSIVE maximum."""

    def test_a_row_on_the_upper_bound_is_dropped(self, subject):
        assert RECT12 not in keys(subject.with_bbox_height(1.0, 2.0))

    def test_and_therefore_kept_by_the_complement(self, subject):
        assert RECT12 in keys(subject.without_bbox_height(1.0, 2.0))

    def test_a_row_on_the_lower_bound_is_kept(self, subject):
        assert SQUARE in keys(subject.with_bbox_height(1.0, 2.0))

    def test_the_two_halves_partition_the_layer(self, subject):
        assert (keys(subject.with_bbox_height(1.0, 2.0))
                | keys(subject.without_bbox_height(1.0, 2.0))) == EVERY


class TestTheRefusals:
    """(3) What the command will not do."""

    def test_three_bounds_are_refused(self, subject):
        with pytest.raises(TypeError):
            subject.with_bbox_height(1, 2, 3)

    def test_an_edge_receiver_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.to_edges().with_bbox_height(1.0)
