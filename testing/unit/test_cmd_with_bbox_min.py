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
"""``with_bbox_min`` -- the SMALLER bbox side, and two rows that differ.

TWO VARIANT ROWS THAT DO NOT COLLAPSE. ``with_bbox_min(N)`` is an EXACT
match and ``with_bbox_min(N..nil)`` is an open-ended window; over the
same eight rows the reference returned two for the first and four for
the second, so the one-argument spelling is not an abbreviation of the
other. Both are measured here, and the range spelling was measured equal
to its two-positional twin.

THIS FILE CARRIES THE CONVERSION WITNESS. ``with_bbox_min(2.5005)``
selects ``R6B``, whose smaller side is 2 501 dbu, and NOT ``R6A`` at
2 500. The two rows exist for that one question: 2 500.5 dbu rounds to
2 501, so the conversion is round-to-nearest with ties AWAY FROM ZERO --
truncation and half-to-even both give 2 500 and both select the wrong
row. It is the only measured reference in the batch that separates them.

THE METRIC IS THE SMALLER OF THE TWO SIDES, which ``R2`` shows: 5 000 x
3 000, kept by the ``min`` filter at 3 and dropped by the ``width``
filter's complement at the same value, because its X extent is 5 000.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_extents as row_extent
from davinci.checks import length_threshold
from davinci.layout import Layout

CMD = "with_bbox_min"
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

    def test_it_owns_both_with_bbox_min_rows(self):
        assert ORACLE["vars"] == [21, 22]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {21, 22}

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


class TestTheTwoRowsDoNotCollapse:
    """(2) VAR 21 is an exact match; VAR 22 is an open-ended window."""

    def test_the_exact_form_answers_two_rows(self, replays):
        assert _boxes([3.0], replays) == sorted([R1, R2])

    def test_the_open_ended_form_answers_four(self, replays):
        assert _boxes([3.0, None], replays) == sorted([R0, R1, R2, R4])

    def test_the_two_are_not_the_same_answer(self, replays):
        assert _boxes([3.0], replays) != _boxes([3.0, None], replays)

    def test_the_exact_form_is_strictly_inside_the_open_one(self, replays):
        assert set(_boxes([3.0], replays)) < set(_boxes([3.0, None],
                                                        replays))

    def test_the_rows_the_open_form_adds_are_above_the_bound(self, replays):
        extra = set(_boxes([3.0, None], replays)) - set(_boxes([3.0],
                                                               replays))
        assert extra == {R0, R4}

    def test_the_range_spelling_is_the_two_positional_one(self, replays):
        labels = {a["label"]: a["bboxes"] for _, a in ANSWERS}
        assert labels["D-V22 with_bbox_min(3..nil)"] == \
            labels["D-V22 with_bbox_min(3,nil)"]


class TestTheConversionRounds:
    """(3) The one measured reference that separates the roundings."""

    def test_the_half_dbu_bound_selects_the_higher_row(self, replays):
        assert _boxes([2.5005], replays) == [R6B]

    def test_and_not_the_row_one_dbu_below(self, replays):
        assert R6A not in _boxes([2.5005], replays)

    def test_the_two_rows_really_differ_by_one_dbu(self, replays):
        got = [int(v) for v in row_extent(_subject("rowfilters", replays),
                                          "min")]
        assert sorted(got).count(2500) == 1 and sorted(got).count(2501) == 1

    def test_the_threshold_is_the_rounded_one(self):
        assert length_threshold(2.5005, 1000) == 2501

    def test_truncation_would_have_selected_the_other_row(self, replays):
        assert _boxes([2.5], replays) == [R6A]

    def test_half_to_even_is_refused_on_its_own_number(self):
        assert length_threshold(0.0025, 1000) == 3

    def test_an_exact_integer_needs_no_rounding(self):
        assert length_threshold(3, 1000) == 3000


class TestTheMetricIsTheSmallerSide:
    """(4) ``min`` against ``max`` and ``width`` on the same rows."""

    def test_the_scalar_is_the_minimum_of_the_two_extents(self, replays):
        got = sorted(int(v) for v in row_extent(_subject("rowfilters",
                                                         replays), "min"))
        assert got == [1000, 2000, 2500, 2501, 3000, 3000, 4000, 6000]

    def test_a_wide_flat_row_is_kept_by_its_smaller_side(self, replays):
        assert R2 in _boxes([3.0], replays)

    def test_its_larger_side_is_not_what_was_compared(self, replays):
        assert R2 not in _boxes([5.0], replays)

    def test_a_small_square_row_is_below_the_bound(self, replays):
        assert R3 not in _boxes([3.0, None], replays)

    def test_the_smallest_row_is_too(self, replays):
        assert R5 not in _boxes([3.0, None], replays)


class TestTheComplement:
    """(5) ``without_bbox_min`` of one bound, measured on the same rows."""

    def test_the_complement_keeps_six(self, replays):
        assert len(_boxes([3.0], replays, "without_bbox_min")) == 6

    def test_the_two_partition_the_receiver(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        here = _boxes([3.0], replays)
        away = _boxes([3.0], replays, "without_bbox_min")
        assert sorted(here + away) == cs.expected_anchor(case)

    def test_the_complement_is_of_the_exact_match(self, replays):
        away = _boxes([3.0], replays, "without_bbox_min")
        assert R0 in away and R4 in away


class TestTheGuards:
    """(6) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).with_bbox_min(3.0)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).with_bbox_min()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).with_bbox_min(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).with_bbox_min(3.0)


class TestAnEmptyReceiver:
    """(7) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.with_bbox_min(3.0, None)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(8) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).with_bbox_min(3.0, None)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_min(3.0, None)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_min(3.0, None)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_min(3.0, None).with_bbox_min(None, 5.0)
        assert cs.boxes(got) == sorted([R0, R1, R2])
