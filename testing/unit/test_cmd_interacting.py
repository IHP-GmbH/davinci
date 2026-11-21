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
"""``interacting`` -- five spellings, one kernel, and a raw count.

FIVE VARIANT ROWS AND THREE ARITIES. ``interacting(L)``,
``interacting(L, N)``, ``interacting(L, N, N)``, ``interacting(L, N..N)``
and ``interacting(L, N..nil)`` are the census rows; the last two are
Ruby ranges and the reference answered them EXACTLY as their
two-argument and one-argument twins, so they are the same two calls and
not a third code path. Both equalities are asserted below against the
measured sets rather than assumed.

ANY SHARED POINT AT ALL. A neighbour sharing a whole edge and one
touching at a single corner are both selected -- ``EDGE`` and ``KISS``
below -- which is the entire difference from ``overlapping``, and the
reason a touching row is ``interacting`` and ``outside`` at the same
time. The sealed siblings measured the same nine anchors and the four
collapses hold across all of them.

THE COUNT IS OVER MERGED ARGUMENT POLYGONS, and this file is where that
is pinned. ``SPAN_ABUT`` lies across two ABUTTING argument rows that
merge into one ring; it is kept by ``interacting(o, 1, 1)`` and dropped
by ``interacting(o, 2)`` and ``interacting(o, 2, 2)``, because the
reference merges the argument whenever a count is asked (KLayout's own
note in ``selected_interacting_generic``: "with counting the other
region needs to be merged", in both its flat and its deep code; the
stored answers were re-measured under that default on 2026-09-16, the
earlier ones having been taken over raw rows). A ``raw()`` argument
counts each row as drawn.

WHAT THIS FILE DOES NOT CLOSE. ``selfrel``'s ``interacting(self)`` is
NOT replayed: its tiles hold rows that overlap without being equal, so
the reference merges them in its output and this command does not, and
the two counts are not comparable. The corpus-scale separation of the
touch-inclusive reading is likewise S7's -- here it is separated at
fixture scale by ``EDGE`` and ``KISS`` alone.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "interacting"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# The four anchors of ``g1_collapse`` that separate the meet relations.
INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
FAR = "860000,60000,864000,64000"

# ``g2_merge``: a subject spanning two ABUTTING argument rows, one over
# a single argument box, and the row carrying three partners.
SPAN_ABUT = "2000,5000,18000,15000"
ONE_BOX = "102000,5000,118000,15000"
THREE = "804000,4000,812000,12000"


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory."""
    return cs.replay(ORACLE, str(tmp_path_factory.mktemp(CMD)))


@pytest.fixture(scope="module")
def guards(tmp_path_factory):
    """A file carrying a polygon, a label and an undrawn layer."""
    return cs.guard_layout(str(tmp_path_factory.mktemp(CMD + "_g")))


def _on(stem, args, replays, fmt="oas"):
    """One call of this command on one committed case."""
    return cs.run(CMD, cs.case_of(ORACLE, stem, fmt), {"args": args}, replays)


def _boxes(stem, args, replays, fmt="oas"):
    """Its answer as sorted bbox keys."""
    return cs.boxes(_on(stem, args, replays, fmt))


def _measured(stem, label, fmt="oas"):
    """One committed answer of this command, by its probe label."""
    case = cs.case_of(ORACLE, stem, fmt)
    return next(a for a in case["answers"] if a["label"] == label)


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_five_interacting_rows(self):
        assert ORACLE["vars"] == [1, 2, 3, 4, 5]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {1, 2, 3, 4, 5}

    def test_every_answer_cites_the_line_it_came_from(self):
        assert all(a["log"] > 0 and a["label"] for _, a in ANSWERS)

    def test_every_case_carries_its_own_geometry(self):
        assert all(len(r["pts"]) >= 3 for c in ORACLE["cases"]
                   for r in c["rings"])

    def test_no_answer_names_a_row_the_reader_drops(self):
        assert all(not set(a["bboxes"]) & set(c["dead"])
                   for c, a in ANSWERS)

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


class TestTheUncountedForm:
    """(2) VAR 1 -- any shared point, and the touch that proves it."""

    def test_a_whole_shared_edge_is_an_interaction(self, replays):
        assert EDGE in _boxes("g1_collapse", [], replays)

    def test_a_single_shared_corner_is_an_interaction(self, replays):
        assert KISS in _boxes("g1_collapse", [], replays)

    def test_a_strictly_contained_row_is_one_too(self, replays):
        assert INNER in _boxes("g1_collapse", [], replays)

    def test_a_row_with_nothing_near_it_is_not(self, replays):
        assert FAR not in _boxes("g1_collapse", [], replays)

    def test_it_answers_eight_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", [], replays)) == 8

    def test_the_chain_case_answers_six_of_ten(self, replays):
        # Two subject rows touching at ONE corner are one merged polygon
        # (the reference's merge), so the seven raw rows selected are six.
        assert len(_boxes("chain", [], replays)) == 6


class TestTheCountIsOverMergedRows:
    """(3) VARs 2-3 -- the count is over merged argument polygons."""

    def test_the_span_over_two_abutting_rows_scores_one(self, replays):
        assert SPAN_ABUT not in _boxes("g2_merge", [2], replays)
        assert SPAN_ABUT in _boxes("g2_merge", [1, 1], replays)

    def test_and_not_two(self, replays):
        assert SPAN_ABUT not in _boxes("g2_merge", [2, 2], replays)

    def test_a_raw_argument_counts_each_row(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        subject, argument = cs.operands(replays, case)
        assert SPAN_ABUT in cs.boxes(subject.interacting(argument.raw(), 2, 2))

    def test_a_single_argument_box_scores_one(self, replays):
        assert ONE_BOX in _boxes("g2_merge", [1, 1], replays)

    def test_and_is_absent_from_the_two_or_more_form(self, replays):
        assert ONE_BOX not in _boxes("g2_merge", [2], replays)

    def test_the_upper_bound_bites(self, replays):
        assert THREE in _boxes("g2_merge", [2], replays)
        assert THREE not in _boxes("g2_merge", [2, 2], replays)

    def test_the_counted_forms_narrow_the_uncounted_one(self, replays):
        bare = set(_boxes("g2_merge", [], replays))
        assert set(_boxes("g2_merge", [2], replays)) < bare


class TestTheRangeSpellings:
    """(4) VARs 4-5 -- a range is its twin, and ``nil`` is an ABSENCE.

    RUBY'S ``n..m`` IS TWO POSITIONALS AND ``n..nil`` IS ONE. The
    reference measured every range spelling equal to the plain call, so
    the two rows below assert that equality on its own numbers and then
    on ours. ``nil`` does NOT become ``None`` in a count slot: a count
    guard takes plain integers, and passing ``None`` as an upper count
    RAISES rather than opening the window -- which is exactly why an
    open-ended range is spelled with one argument and not with two.
    """

    def test_the_reference_measured_the_closed_range_equal(self):
        assert _measured("g2_merge", "F-V4 interacting(o,1..1)")["bboxes"] \
            == _measured("g2_merge", "F-V3 interacting(o,1,1)")["bboxes"]

    def test_the_reference_measured_the_open_range_equal(self):
        assert _measured("g2_merge", "F-V5 interacting(o,2..nil)")["bboxes"] \
            == _measured("g2_merge", "F-V2 interacting(o,2)")["bboxes"]

    def test_the_closed_range_is_its_two_argument_twin(self, replays):
        assert _boxes("g2_merge", [1, 1], replays) == \
            _measured("g2_merge", "F-V4 interacting(o,1..1)")["bboxes"]

    def test_the_open_range_is_the_one_argument_form(self, replays):
        assert _boxes("g2_merge", [2], replays) == \
            _measured("g2_merge", "F-V5 interacting(o,2..nil)")["bboxes"]

    def test_the_open_form_is_not_the_closed_one(self, replays):
        assert _boxes("g2_merge", [2], replays) != \
            _boxes("g2_merge", [2, 2], replays)

    def test_an_open_upper_count_is_not_spelled_none(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("g2_merge", [2, None], replays)

    def test_no_range_object_is_accepted(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("g2_merge", [range(2, 3)], replays)


class TestTheDuplicateCollapse:
    """(5) Byte-identical rows collapse on BOTH sides, and agree."""

    def test_the_subject_holds_seven_rows_over_four_tiles(self):
        assert cs.live(cs.case_of(ORACLE, "dupout")) == 7

    def test_the_answer_is_one_row_per_tile(self, replays):
        assert len(_boxes("dupout", [], replays)) == 4

    def test_and_it_is_the_reference_s_own_four(self, replays):
        assert _boxes("dupout", [], replays) == \
            _measured("dupout", "J-A15 interacting")["bboxes"]


class TestTheGuards:
    """(6) Every refusal this command owns, and none of them clamps."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.interacting(2)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.interacting(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).interacting(argument)

    def test_a_count_below_one_refuses(self, replays):
        with pytest.raises(ValueError, match="positive, non-zero"):
            _on("g2_merge", [0], replays)

    def test_a_float_count_refuses(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("g2_merge", [2.0], replays)

    def test_a_boolean_count_refuses(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("g2_merge", [True], replays)

    def test_three_counts_refuse(self, replays):
        with pytest.raises(TypeError, match="at most two counts"):
            _on("g2_merge", [1, 2, 3], replays)

    def test_the_message_names_this_command(self, replays):
        with pytest.raises(ValueError, match="interacting"):
            _on("g2_merge", [0], replays)


class TestAnEmptyOperand:
    """(7) Zero rows on either side: an empty answer, and no raise."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.interacting(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.interacting(argument).size) == 0

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.interacting(argument).size) == 0

    def test_a_counted_form_over_an_empty_argument_is_empty_too(self,
                                                                replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.interacting(argument, 1, 1).size) == 0


class TestTheReferenceContract:
    """(8) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection, on the collapse case."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        return subject, subject.interacting(argument)

    def test_the_result_is_a_polygon_reference(self, replays):
        _, got = self._pair(replays)
        assert got.lay_type == "polygon_ref" and got.is_ref

    def test_it_names_rows_of_the_subject(self, replays):
        subject, got = self._pair(replays)
        rows = got.index_ref.tolist()
        assert rows == sorted(set(rows))
        assert all(0 <= r < int(subject.size) for r in rows)

    def test_it_owns_no_geometry(self, replays):
        subject, got = self._pair(replays)
        # THE COLUMNS ARE THE RECEIVER'S AS THE COMMAND READ IT: a raw
        # view's own, a plain read's MERGED polygons (`merged()` hands
        # back the same owner once per layer).
        base = subject if subject.is_raw() else subject.merged()
        assert got.x is base.x and got.y is base.y

    def test_it_keeps_the_receiver_s_layer(self, replays):
        subject, got = self._pair(replays)
        assert (got.layer, got.datatype) == (subject.layer, subject.datatype)

    def test_a_reference_argument_answers_like_its_rows(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        whole = argument.with_area(0.0, None)
        assert cs.boxes(subject.interacting(whole)) == \
            cs.boxes(subject.interacting(argument))

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('interacting')


@pytest.fixture(params=ce.CONTAINERS)
def edge_case(request, tmp_path):
    """The group 5 case in one container, with its five receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedges.receivers`.
    """
    return ce.receivers(EDGE_ORACLE,
                        ce.opened(EDGE_ORACLE, str(tmp_path), request.param))


@pytest.mark.parametrize("record", ce.answers(EDGE_ORACLE),
                         ids=lambda r: r["category"])
def test_the_edge_receiver_matches_the_reference(edge_case, record):
    assert ce.edges_of(ce.call(record, edge_case)) == record["edges"]


class TestTheEdgeCounts:
    """The counted forms, over the argument rows AS GIVEN."""

    def test_a_range_equals_its_two_positional_twin(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert (ce.edges_of(se.interacting(r, 1, 2))
                == ce.edges_of(se.interacting(r, 1, 2)))
        assert se.interacting(r, 2).size == 4

    def test_the_counts_narrow(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert se.interacting(r, 1).size == 19
        assert se.interacting(r, 3).size == 1
        assert se.interacting(r, 4).size == 0

    def test_a_zero_count_raises(self, edge_case):
        with pytest.raises(ValueError):
            edge_case["se"].interacting(edge_case["r"], 0)

    def test_a_number_where_a_layer_belongs_raises(self, edge_case):
        with pytest.raises(TypeError):
            edge_case["se"].interacting(2)
