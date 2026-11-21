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
"""``with_bbox_max`` -- the LARGER bbox side, in a half-open window.

THE METRIC IS THE LARGER OF THE TWO SIDES, and ``R2`` is what says so:
5 000 x 3 000, so its ``min`` is 3 000 and its ``max`` is 5 000, and the
measured ``with_bbox_max(4, nil)`` keeps it where the ``min`` filter at
the same bound would not.

THE MINIMUM IS INCLUSIVE. ``R0`` is 4 000 x 4 000 and the bound is
exactly 4 000; the reference KEEPS it. That is ``with_area``'s R-E1,
inherited and confirmed at the operator rather than re-derived, and the
complement measured on the same eight rows drops exactly that one row.

ONE BOUND IS AN EXACT MATCH AND NOT AN OPEN WINDOW. The reference was
asked the exact form on the ``min`` metric -- two rows out of eight,
against four for the open-ended spelling -- and the ``without_*``
complement of a single bound was measured on THIS metric: seven of
eight, the one dropped being the row whose larger side equals the value.
The two are run against each other below, so the exact form is pinned by
a measured complement rather than by analogy.

THE CONVERSION ROUNDS HALF AWAY FROM ZERO, one bound at a time, in exact
arithmetic. No float is formed and none reaches the comparison.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_extents as row_extent
from davinci.checks import length_threshold
from davinci.layout import Layout

CMD = "with_bbox_max"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``rowfilters``: eight rows at distinct offsets, by shape.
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

    def test_it_owns_the_with_bbox_max_row(self):
        assert ORACLE["vars"] == [20]

    def test_every_answer_cites_the_line_it_came_from(self):
        assert all(a["log"] > 0 and a["label"] for _, a in ANSWERS)

    def test_every_case_carries_its_own_geometry(self):
        assert all(len(r["pts"]) >= 3 for c in ORACLE["cases"]
                   for r in c["rings"])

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


class TestTheMetricIsTheLargerSide:
    """(2) VAR 20 -- which of the two extents is compared."""

    def test_a_wide_flat_row_is_kept_by_its_larger_side(self, replays):
        assert R2 in _boxes([4.0, None], replays)

    def test_a_tall_narrow_row_is_kept_the_same_way(self, replays):
        assert R1 in _boxes([4.0, None], replays)

    def test_a_small_square_row_is_dropped(self, replays):
        assert R3 not in _boxes([4.0, None], replays)

    def test_the_smallest_row_is_dropped(self, replays):
        assert R5 not in _boxes([4.0, None], replays)

    def test_it_answers_six_of_the_eight_rows(self, replays):
        assert len(_boxes([4.0, None], replays)) == 6

    def test_the_scalar_is_the_maximum_of_the_two_extents(self, replays):
        subject = _subject("rowfilters", replays)
        got = sorted(int(v) for v in row_extent(subject, "max"))
        assert got == [1000, 2000, 4000, 5000, 5000, 5000, 5000, 6000]


class TestTheMinimumIsInclusive:
    """(3) A row exactly on the bound is KEPT -- R-E1, inherited."""

    def test_the_row_on_the_bound_is_kept(self, replays):
        assert R0 in _boxes([4.0, None], replays)

    def test_its_larger_side_really_is_the_bound(self):
        dbu = cs.case_of(ORACLE, "rowfilters")["dbu"]
        assert length_threshold(4.0, dbu) == 4000

    def test_raising_the_bound_by_one_dbu_drops_it(self, replays):
        assert R0 not in _boxes([4.001, None], replays)

    def test_the_upper_bound_is_exclusive(self, replays):
        assert R0 not in _boxes([None, 4.0], replays)

    def test_and_admits_the_row_just_under_it(self, replays):
        assert R3 in _boxes([None, 4.0], replays)


class TestTheExactForm:
    """(4) One bound is an exact match, pinned by its measured complement."""

    def test_the_exact_form_keeps_only_the_row_on_the_value(self, replays):
        assert _boxes([4.0], replays) == [R0]

    def test_the_complement_keeps_the_other_seven(self, replays):
        assert len(_boxes([4.0], replays, "without_bbox_max")) == 7

    def test_the_two_partition_the_receiver(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        here = _boxes([4.0], replays)
        away = _boxes([4.0], replays, "without_bbox_max")
        assert sorted(here + away) == cs.expected_anchor(case)

    def test_the_exact_form_is_not_the_open_ended_one(self, replays):
        assert _boxes([4.0], replays) != _boxes([4.0, None], replays)

    def test_a_value_no_row_carries_selects_nothing(self, replays):
        assert _boxes([4.5], replays) == []


class TestTheConversion:
    """(5) Microns to dbu, in exact arithmetic, half AWAY from zero."""

    def test_a_half_dbu_rounds_away_from_zero(self):
        assert length_threshold(2.5005, 1000) == 2501

    def test_it_is_not_half_to_even(self):
        assert length_threshold(0.0025, 1000) == 3

    def test_it_does_not_truncate(self):
        assert length_threshold(2.5009, 1000) == 2501

    def test_an_integer_value_converts(self):
        assert length_threshold(4, 1000) == 4000

    def test_the_width_comes_from_the_run(self):
        assert length_threshold(4.0, 2000) == 8000

    def test_the_two_neighbouring_rows_differ_by_one_dbu(self, replays):
        subject = _subject("rowfilters", replays)
        got = [int(v) for v in row_extent(subject, "min")]
        assert 2500 in got and 2501 in got


class TestTheGuards:
    """(6) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).with_bbox_max(4.0, None)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).with_bbox_max()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).with_bbox_max(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).with_bbox_max(4.0, None)


class TestAnEmptyReceiver:
    """(7) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.with_bbox_max(4.0, None)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(8) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).with_bbox_max(4.0, None)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_max(4.0, None)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_max(4.0, None)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.with_bbox_max(4.0, None).with_bbox_max(None, 6.0)
        assert R4 not in cs.boxes(got) and R0 in cs.boxes(got)
