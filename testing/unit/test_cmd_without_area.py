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
"""``without_area`` -- the complement of ``with_area``, at either arity.

ONE BOUND IS THE COMPLEMENT OF AN EXACT MATCH AND NEVER OF A WINDOW,
and ``R0`` is the single row that separates the two readings. Its area
is 16 um**2. ``without_area(15)`` KEEPS it -- 16 is not 15 -- and
``without_area(10, 28)`` DROPS it, because 16 lies inside the half-open
window. One row, two measured answers, and no other row in the case
tells them apart.

TWO BOUNDS ARE THE COMPLEMENT OF THE SAME HALF-OPEN WINDOW
``with_area`` keeps: minimum inclusive, maximum exclusive. That is the
sealed sibling's R-E1, inherited and confirmed at the operator rather
than re-derived here, and the partition below runs both commands on the
same case to show it.

THE RANGE SPELLING IS ITS TWO-ARGUMENT TWIN, probed once and measured
identical.

THE SCALE IS SQUARE MICRONS AND THE CONVERSION IS EXACT. It is
``area_threshold``, the sealed sibling's own, and a rule value is
converted once per bound in Fraction arithmetic with a half rounding
away from zero.

WHAT THIS FILE DOES NOT REACH. Every ``without_*`` constant the corpus
references carry converts exactly at every corpus ``dbu``, so no stored
reference in this batch exercises the rounding; the witness for that is
generated data and it is S7's.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_areas as row_area
# the interface's own micron conversion, the one the native filter reads
from davinci._hostforms import area_threshold
from davinci.layout import Layout

CMD = "without_area"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

R0 = "0,0,4000,4000"
R1 = "10000,0,13000,5000"
R2 = "20000,0,25000,3000"
R3 = "30000,0,32000,2000"
R4 = "40000,0,46000,6000"
R5 = "50000,0,51000,1000"
R6A = "60000,0,62500,5000"
R6B = "70000,0,72501,5000"


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory."""
    return cs.replay(ORACLE, str(tmp_path_factory.mktemp(CMD)))


@pytest.fixture(scope="module")
def guards(tmp_path_factory):
    """A file carrying a polygon, a label and an undrawn layer."""
    return cs.guard_layout(str(tmp_path_factory.mktemp(CMD + "_g")))


def _subject(stem, replays, fmt="oas"):
    """One case's receiver, freshly opened."""
    return cs.operands(replays, cs.case_of(ORACLE, stem, fmt))[0]


def _boxes(args, replays, name=CMD):
    """One filter's answer on ``rowfilters``, as sorted bbox keys."""
    subject = _subject("rowfilters", replays)
    return cs.boxes(getattr(subject, name)(*args))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_both_without_area_rows(self):
        assert ORACLE["vars"] == [27, 28]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {27, 28}

    def test_every_answer_cites_the_line_it_came_from(self):
        assert all(a["log"] > 0 and a["label"] for _, a in ANSWERS)

    @pytest.mark.parametrize("case", ORACLE["cases"],
                             ids=[cs.key_of(c) for c in ORACLE["cases"]])
    def test_the_replay_reads_the_rows_that_were_written(self, case,
                                                         replays):
        layout = Layout(replays[cs.key_of(case)])
        keys = sorted({(r["layer"], r["datatype"]) for r in case["rings"]})
        for lay, dat in keys:
            want = case["live"].get(f"{lay}/{dat}", 0)
            assert int(layout.read_layer(lay, dat).size) == want

    @pytest.mark.parametrize("pair", ANSWERS, ids=cs.ids(ANSWERS))
    def test_it_selects_what_klayout_selected(self, pair, replays):
        case, answer = pair
        got = cs.run(CMD, case, answer, replays)
        assert cs.boxes(got) == answer["bboxes"]


class TestOneBoundIsAnExactMatch:
    """(2) VAR 27 -- and ``R0`` is the row that proves the reading."""

    def test_it_keeps_six_of_the_eight_rows(self, replays):
        assert len(_boxes([15.0], replays)) == 6

    def test_the_two_it_drops_are_exactly_on_the_value(self, replays):
        gone = set(cs.expected_anchor(cs.case_of(ORACLE, "rowfilters"))) \
            - set(_boxes([15.0], replays))
        assert gone == {R1, R2}

    def test_their_area_really_is_the_threshold(self, replays):
        got = [int(v) for v in row_area(_subject("rowfilters", replays))]
        assert got.count(area_threshold(15.0, 1000)) == 2

    def test_a_larger_row_is_kept(self, replays):
        assert R0 in _boxes([15.0], replays)

    def test_a_smaller_row_is_kept_as_well(self, replays):
        assert R3 in _boxes([15.0], replays)

    def test_a_value_no_row_carries_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        assert _boxes([13.0], replays) == cs.expected_anchor(case)


class TestTwoBoundsAreAWindow:
    """(3) VAR 28 -- the complement of the half-open window."""

    def test_it_keeps_two_of_the_eight_rows(self, replays):
        assert _boxes([10.0, 28.0], replays) == sorted([R3, R5])

    def test_the_row_that_separates_the_readings_flips(self, replays):
        assert R0 in _boxes([15.0], replays)
        assert R0 not in _boxes([10.0, 28.0], replays)

    def test_the_rows_inside_the_window_are_dropped(self, replays):
        gone = _boxes([10.0, 28.0], replays)
        assert R4 not in gone and R6A not in gone and R6B not in gone

    def test_the_minimum_is_inclusive_so_a_row_on_it_is_dropped(self,
                                                                replays):
        assert R6A not in _boxes([12.5, 28.0], replays)

    def test_the_maximum_is_exclusive_so_a_row_on_it_is_kept(self,
                                                             replays):
        assert R4 in _boxes([10.0, 27.0], replays)

    def test_the_range_spelling_was_measured_equal(self):
        labels = {a["label"]: a["bboxes"] for _, a in ANSWERS}
        assert labels["D-V28 without_area(10..28)"] == \
            labels["D-V28 without_area(10,28)"]


class TestTheComplement:
    """(4) It partitions the receiver against ``with_area``, both arities."""

    @pytest.mark.parametrize("args", [[15.0], [10.0, 28.0]],
                             ids=["exact", "window"])
    def test_the_two_sides_partition_the_receiver(self, args, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        away = _boxes(args, replays)
        here = _boxes(args, replays, "with_area")
        assert sorted(away + here) == cs.expected_anchor(case)

    def test_the_positive_exact_form_keeps_the_two(self, replays):
        assert _boxes([15.0], replays, "with_area") == sorted([R1, R2])

    def test_the_positive_window_keeps_the_six(self, replays):
        assert len(_boxes([10.0, 28.0], replays, "with_area")) == 6


class TestTheConversion:
    """(5) Square microns to dbu**2, in exact arithmetic."""

    def test_an_integer_value_converts(self):
        assert area_threshold(15, 1000) == 15000000

    def test_a_decimal_value_is_exact(self):
        assert area_threshold(12.505, 1000) == 12505000

    def test_a_half_rounds_away_from_zero(self):
        assert area_threshold(0.0000005, 1000) == 1

    def test_the_width_comes_from_the_run(self):
        assert area_threshold(15, 2000) == 60000000

    def test_the_two_neighbouring_rows_differ_by_five_thousand(self,
                                                               replays):
        got = [int(v) for v in row_area(_subject("rowfilters", replays))]
        assert 12500000 in got and 12505000 in got


class TestTheGuards:
    """(6) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).without_area(15.0)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).without_area()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).without_area(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).without_area(15.0)


class TestAnEmptyReceiver:
    """(7) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.without_area(15.0)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(8) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).without_area(15.0)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_area(15.0)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_area(15.0)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_area(15.0).without_area(16.0)
        assert R0 not in cs.boxes(got) and R3 in cs.boxes(got)
