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
"""``without_holes`` -- the merged polygons whose outline encloses none.

NEITHER CONTAINER HAS A HOLE RECORD, and the reference's DRC layer
MERGES before it counts: a keyhole outline with a real inner ring is a
polygon with a hole there (see ``test_cmd_with_holes``), while this
case's ``DONUT`` is a ring whose merge closes no hole -- the reference
keeps all fourteen rows (``data/without_holes/probe_merged_0_30_9.log``),
and so does this engine.

THE BARE FORM IS THE DECK SPELLING. Both ported ``get_circle`` helpers
call ``.without_holes()`` with no argument, and the reference's own DRC
layer has NO zero-argument form -- its generated method raises
"Invalid number of arguments (1 or 2 expected)" although its
documentation promises one. So the oracle is the reference's
``without_holes(1, nil)``, which is the same predicate written the way
it will accept, and that mapping is stated here rather than hidden.

THE BARE FORM IS 'EXACTLY NONE', not 'not exactly one'. It is the
complement of the bare ``with_holes``, which is 'at least one'.
"""

import pytest

import _cmdselects as cs

ORACLE = cs.load("without_holes")
STEM = "g14_without_holes_11"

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


class TestTheBareForm:
    """(1) No argument means no holes at all."""

    def test_every_row_read_from_a_file_passes(self, subject):
        assert keys(subject.without_holes()) == EVERY

    def test_the_cut_line_donut_is_among_them(self, subject):
        assert DONUT in keys(subject.without_holes())

    def test_it_is_the_complement_of_the_bare_with_form(self, subject):
        assert (keys(subject.without_holes())
                | keys(subject.with_holes())) == EVERY

    def test_the_with_form_is_empty_here(self, subject):
        assert keys(subject.with_holes()) == set()


class TestTheCountedForms:
    """(2) The counted arm ships, tested rather than reserved."""

    def test_a_zero_count_keeps_nothing(self, subject):
        assert keys(subject.without_holes(0)) == set()

    def test_a_one_count_keeps_everything(self, subject):
        assert keys(subject.without_holes(1)) == EVERY

    def test_a_window_above_zero_keeps_everything(self, subject):
        assert keys(subject.without_holes(1, None)) == EVERY

    def test_the_window_form_complements_the_with_form(self, subject):
        assert (keys(subject.without_holes(0, 2))
                | keys(subject.with_holes(0, 2))) == EVERY


class TestTheRefusals:
    """(3) What the command will not do."""

    def test_three_bounds_are_refused(self, subject):
        with pytest.raises(TypeError):
            subject.without_holes(1, 2, 3)

    def test_an_edge_receiver_is_refused(self, subject):
        with pytest.raises(TypeError):
            subject.to_edges().without_holes()
