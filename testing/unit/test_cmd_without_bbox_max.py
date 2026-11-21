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
"""``without_bbox_max`` -- the complement of an EXACT larger-side match.

ONE BOUND, AND IT IS NOT A WINDOW. On the reference's eight rows
``without_bbox_max(4)`` keeps SEVEN, and the one it drops is the row
whose larger side is exactly 4 000 dbu. A complement of the open-ended
window ``with_bbox_max(4, nil)`` would have kept two, so the two
readings are separated by six rows and the measurement is unambiguous.

THE METRIC IS THE LARGER SIDE. ``R2`` is 5 000 x 3 000 and survives this
filter at a bound of 4 because its larger side is 5 000, not 4 000; its
twin on the ``min`` metric drops it at a bound of 3.

THE TWO-BOUND FORM IS THE COMPLEMENT OF THE HALF-OPEN WINDOW, which is
the family rule the sealed ``with_area``/``without_area`` pair measured
at both arities. It is inherited here rather than re-derived, and every
statement of it below is checked by partitioning against
``with_bbox_max`` on the same case.

THE CONVERSION IS NOT EXERCISED BY THIS REFERENCE. Every ``without_*``
constant the corpus samples carry converts exactly at every corpus
``dbu``; the rounding witness is generated data, and it belongs to S7.
"""

import pytest

import _cmdselects as cs
from _klgeom import row_extents as row_extent
from davinci.checks import length_threshold
from davinci.layout import Layout

CMD = "without_bbox_max"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

R0 = "0,0,4000,4000"
R1 = "10000,0,13000,5000"
R2 = "20000,0,25000,3000"
R3 = "30000,0,32000,2000"
R4 = "40000,0,46000,6000"
R5 = "50000,0,51000,1000"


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

    def test_it_owns_the_without_bbox_max_row(self):
        assert ORACLE["vars"] == [29]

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
    """(2) VAR 29 -- seven of eight, and which one goes."""

    def test_it_keeps_seven_of_the_eight_rows(self, replays):
        assert len(_boxes([4.0], replays)) == 7

    def test_the_row_it_drops_is_the_one_on_the_value(self, replays):
        gone = set(cs.expected_anchor(cs.case_of(ORACLE, "rowfilters"))) \
            - set(_boxes([4.0], replays))
        assert gone == {R0}

    def test_that_row_s_larger_side_is_exactly_the_threshold(self,
                                                             replays):
        got = [int(v) for v in row_extent(_subject("rowfilters", replays),
                                          "max")]
        assert got.count(length_threshold(4.0, 1000)) == 1

    def test_a_complement_of_the_open_window_would_keep_two(self, replays):
        assert len(_boxes([4.0, None], replays)) == 2

    def test_which_is_not_what_was_measured(self, replays):
        assert _boxes([4.0], replays) != _boxes([4.0, None], replays)

    def test_a_value_no_row_carries_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        assert _boxes([4.5], replays) == cs.expected_anchor(case)


class TestTheMetricIsTheLargerSide:
    """(3) ``max`` against ``min`` on the rows that separate them."""

    def test_a_wide_flat_row_survives_at_four(self, replays):
        assert R2 in _boxes([4.0], replays)

    def test_and_its_min_twin_drops_it_at_three(self, replays):
        assert R2 not in _boxes([3.0], replays, "without_bbox_min")

    def test_the_scalar_is_the_maximum_of_the_two_extents(self, replays):
        got = sorted(int(v) for v in row_extent(_subject("rowfilters",
                                                         replays), "max"))
        assert got == [1000, 2000, 4000, 5000, 5000, 5000, 5000, 6000]

    def test_the_small_rows_survive(self, replays):
        kept = _boxes([4.0], replays)
        assert R3 in kept and R5 in kept and R4 in kept


class TestTheTwoBoundForm:
    """(4) The complement of the half-open window, inherited and checked."""

    def test_it_is_the_complement_of_the_window(self, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        away = _boxes([4.0, 5.0], replays)
        here = _boxes([4.0, 5.0], replays, "with_bbox_max")
        assert sorted(away + here) == cs.expected_anchor(case)

    def test_the_minimum_is_inclusive_so_the_row_on_it_is_dropped(self,
                                                                  replays):
        assert R0 not in _boxes([4.0, 5.0], replays)

    def test_the_maximum_is_exclusive_so_the_row_on_it_is_kept(self,
                                                               replays):
        assert R1 in _boxes([4.0, 5.0], replays)

    @pytest.mark.parametrize("args", [[4.0], [4.0, None], [None, 4.0]],
                             ids=["exact", "open_max", "open_min"])
    def test_every_arity_partitions_the_receiver(self, args, replays):
        case = cs.case_of(ORACLE, "rowfilters")
        away = _boxes(args, replays)
        here = _boxes(args, replays, "with_bbox_max")
        assert sorted(away + here) == cs.expected_anchor(case)


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_text_receiver_refuses(self, guards):
        with pytest.raises(TypeError):
            Layout(guards).read_labels(7, 0).without_bbox_max(4.0)

    def test_no_bound_refuses(self, replays):
        with pytest.raises(TypeError, match="one bound"):
            _subject("rowfilters", replays).without_bbox_max()

    def test_three_bounds_refuse(self, replays):
        with pytest.raises(TypeError, match="got 3"):
            _subject("rowfilters", replays).without_bbox_max(1, 2, 3)

    def test_a_layer_with_no_layout_refuses(self):
        with pytest.raises(NotImplementedError, match="no layout"):
            cs.made([cs.BOX]).without_bbox_max(4.0)


class TestAnEmptyReceiver:
    """(6) Zero rows: an empty reference, and no raise."""

    def test_an_empty_layer_gives_an_empty_reference(self, replays):
        case = cs.case_of(ORACLE, "empty_rows")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and argument is None
        got = subject.without_bbox_max(4.0)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    def test_the_result_is_a_polygon_reference(self, replays):
        got = _subject("rowfilters", replays).without_bbox_max(4.0)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_receiver(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_max(4.0)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_max(4.0)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_a_filter_of_a_filter_composes(self, replays):
        subject = _subject("rowfilters", replays)
        got = subject.without_bbox_max(4.0).without_bbox_max(6.0)
        assert R0 not in cs.boxes(got) and R4 not in cs.boxes(got)
