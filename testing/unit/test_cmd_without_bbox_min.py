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
"""``without_bbox_min`` -- the complement of an EXACT smaller-side match.

SIX OF EIGHT, AND ITS ``max`` TWIN KEEPS SEVEN. The two commands were
measured beside each other on the same eight rows at their own bounds
and they drop different rows: this one drops the TWO whose smaller side
is exactly 3 000, and ``without_bbox_max(4)`` drops the ONE whose larger
side is exactly 4 000. That difference is what tells the two metrics
apart, and it is why the pair was measured together.

ONE BOUND IS AN EXACT MATCH AND NOT A WINDOW. A complement of the
open-ended ``with_bbox_min(3, nil)`` would have kept four rows; the
reference kept six.

THE POSITIVE EXACT FORM IS ALSO MEASURED on these rows -- two of eight,
the same two -- so the partition below is between two measured answers
rather than between one measurement and a derivation.

THE TWO-BOUND FORM IS THE COMPLEMENT OF THE HALF-OPEN WINDOW, the
family rule the sealed area pair established at both arities. It is
inherited and every use of it here is checked by partitioning against
``with_bbox_min``.

THE CONVERSION IS NOT EXERCISED BY THIS REFERENCE -- 3 um converts
exactly at every corpus ``dbu``. The rounding witness lives on the
positive spelling, whose ``2.5005`` bound separates the roundings, and
the generated case for it is S7's.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_extents as row_extent
from davinci.layout import Layout

CMD = "without_bbox_min"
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

    def test_it_owns_the_without_bbox_min_row(self):
        assert ORACLE["vars"] == [30]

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
    """(2) VAR 30 -- six of eight, and which two go."""

    def test_it_keeps_six_of_the_eight_rows(self, replays):
        assert len(_boxes([3.0], replays)) == 6

    def test_the_two_it_drops_are_the_ones_on_the_value(self, replays):
        gone = set(cs.expected_anchor(cs.case_of(ORACLE, "rowfilters"))) \
            - set(_boxes([3.0], replays))
        assert gone == {R1, R2}

    def test_a_complement_of_the_open_window_would_keep_four(self, replays):
        assert len(_boxes([3.0, None], replays)) == 4

    def test_which_is_not_what_was_measured(self, replays):
        assert _boxes([3.0], replays) != _boxes([3.0, None], replays)

    def test_the_bigger_rows_survive(self, replays):
        kept = _boxes([3.0], replays)
        assert R0 in kept and R4 in kept

    def test_a_value_no_row_carries_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        assert _boxes([3.5], replays) == cs.expected_anchor(case)


class TestItIsNotTheMaxTwin:
    """(3) The two metrics, measured side by side on the same rows."""

    def test_this_one_drops_two_rows(self, replays):
        assert len(_boxes([3.0], replays)) == 6

    def test_its_twin_drops_one(self, replays):
        assert len(_boxes([4.0], replays, "without_bbox_max")) == 7

    def test_and_they_are_not_the_same_rows(self, replays):
        assert set(_boxes([3.0], replays)) != \
            set(_boxes([4.0], replays, "without_bbox_max"))

    def test_the_scalar_is_the_minimum_of_the_two_extents(self, replays):
        got = sorted(int(v) for v in row_extent(_subject("rowfilters",
                                                         replays), "min"))
        assert got == [1000, 2000, 2500, 2501, 3000, 3000, 4000, 6000]

    def test_a_row_wider_than_it_is_tall_is_measured_by_its_height(self,
                                                                   replays):
        assert R2 not in _boxes([3.0], replays)


class TestTheComplement:
    """(4) It partitions the receiver against a MEASURED positive form."""

    def test_the_positive_exact_form_keeps_the_two(self, replays):
        assert _boxes([3.0], replays, "with_bbox_min") == sorted([R1, R2])

    @pytest.mark.parametrize("args", [[3.0], [3.0, None], [None, 3.0],
                                      [3.0, 5.0]],
                             ids=["exact", "open_max", "open_min", "window"])
    def test_every_arity_partitions_the_receiver(self, args, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        away = _boxes(args, replays)
        here = _boxes(args, replays, "with_bbox_min")
        assert sorted(away + here) == cs.expected_anchor(case)

    def test_the_minimum_is_inclusive_so_a_row_on_it_is_dropped(self,
                                                                replays):
        assert R1 not in _boxes([3.0, 5.0], replays)

    def test_the_maximum_is_exclusive_so_a_row_on_it_is_kept(self,
                                                             replays):
        away = _boxes([2.5, 2.501], replays)
        assert R6A not in away and R6B in away


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).without_bbox_min(3.0)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).without_bbox_min()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).without_bbox_min(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).without_bbox_min(3.0)


class TestAnEmptyReceiver:
    """(6) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.without_bbox_min(3.0)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).without_bbox_min(3.0)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_min(3.0)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_min(3.0)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_min(3.0).without_bbox_min(4.0)
        assert R0 not in cs.boxes(got) and R5 in cs.boxes(got)
