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
"""``select_inside`` -- ``inside`` under a second name, measured so.

THE SAME RESULT SET AS ``inside``. The reference's ``select_*``
spellings REBIND their receiver rather than returning a new layer, and
the rows are identical: four of nine anchors, the same four, both
spellings, on the file built to break the collapse. Its sibling
``select_not_inside`` was measured identical to ``not_inside`` the same
way and again at 2.59 M rows, where the in-place spelling cost the same
wall and the same peak memory to the digit. A reference layer rebinds
nothing and copies nothing, so there is no in-place variant to build
here -- which the equality below is the evidence for.

ONE OF THIS FIXTURE'S TWO ANSWERS IS THE COLLAPSE'S. ``g1_collapse``
carries the reference's own ``select_inside`` line. ``g2_merge`` carries
its ``inside`` line, replayed here BECAUSE the two were measured equal
on the file that separates every relation in the family; the case is
kept because it is the only one that exercises the merged argument, and
the substitution is named rather than hidden.

THE ARGUMENT MERGES AND THE RECEIVER DOES NOT. ``SPAN_ABUT`` lies
across two abutting argument rows, is inside neither alone, and is
selected; ``SPAN_GAP`` spans two disjoint rows and is not.

CONTAINMENT IS CLOSED: a row equal to its argument is inside, one
merely touching it is not.

WHAT THIS FILE DOES NOT CLOSE. No self-argument case is replayed. The
reference's ``inside(self)`` and ``not_inside(self)`` do not partition
their subject, which is recorded as a measured anomaly and handed to
S7 with a case built to isolate it.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "select_inside"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
EQUAL = "300000,0,310000,10000"
FAR = "860000,60000,864000,64000"

SPAN_ABUT = "2000,5000,18000,15000"
ONE_BOX = "102000,5000,118000,15000"
SPAN_OVER = "202000,5000,218000,15000"
SPAN_GAP = "302000,5000,318000,15000"


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Every committed case, rebuilt in the run's directory."""
    return cs.replay(ORACLE, str(tmp_path_factory.mktemp(CMD)))


@pytest.fixture(scope="module")
def guards(tmp_path_factory):
    """A file carrying a polygon, a label and an undrawn layer."""
    return cs.guard_layout(str(tmp_path_factory.mktemp(CMD + "_g")))


def _boxes(stem, replays, fmt="oas"):
    """This command's answer on one case, as sorted bbox keys."""
    case = cs.case_of(ORACLE, stem, fmt)
    return cs.boxes(cs.run(CMD, case, {"args": []}, replays))


def _sibling(stem, name, replays):
    """Another command's answer on the same case, freshly read."""
    subject, argument = cs.operands(replays, cs.case_of(ORACLE, stem))
    return cs.boxes(getattr(subject, name)(argument))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_select_inside_row(self):
        assert ORACLE["vars"] == [18]

    def test_one_answer_is_the_command_s_own_probe_line(self):
        labels = [a["label"] for _, a in ANSWERS]
        assert "E-V18 select_inside" in labels

    def test_the_other_is_the_measured_collapse_s(self):
        labels = [a["label"] for _, a in ANSWERS]
        assert "F-QG2 inside" in labels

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


class TestContainmentIsClosed:
    """(2) VAR 18 -- equal is inside, touching is not."""

    def test_an_equal_row_is_selected(self, replays):
        assert EQUAL in _boxes("g1_collapse", replays)

    def test_a_strictly_contained_row_is_selected(self, replays):
        assert INNER in _boxes("g1_collapse", replays)

    def test_a_touching_edge_is_not(self, replays):
        assert EDGE not in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_not(self, replays):
        assert FAR not in _boxes("g1_collapse", replays)

    def test_it_answers_four_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 4


class TestTheArgumentMerges:
    """(3) The three spans, which flip together or not at all."""

    def test_a_span_over_two_abutting_rows_is_selected(self, replays):
        assert SPAN_ABUT in _boxes("g2_merge", replays)

    def test_a_span_over_two_overlapping_rows_is_selected(self, replays):
        assert SPAN_OVER in _boxes("g2_merge", replays)

    def test_a_span_over_two_DISJOINT_rows_is_not(self, replays):
        assert SPAN_GAP not in _boxes("g2_merge", replays)

    def test_a_row_in_one_stored_box_is_selected(self, replays):
        assert ONE_BOX in _boxes("g2_merge", replays)

    def test_it_answers_four_of_the_ten_anchors(self, replays):
        assert len(_boxes("g2_merge", replays)) == 4

    def test_the_owner_is_not_merged_in_place(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        subject, argument = cs.operands(replays, case)
        before = int(argument.size)
        subject.select_inside(argument)
        assert int(argument.size) == before


class TestTheMeasuredCollapse:
    """(4) One predicate under two names, run rather than assumed."""

    def test_not_inside_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        into = set(_boxes("g1_collapse", replays))
        out = set(_sibling("g1_collapse", "not_inside", replays))
        assert not into & out
        assert into | out == set(cs.expected_anchor(case))

    def test_and_on_the_merge_case_too(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        into = set(_boxes("g2_merge", replays))
        out = set(_sibling("g2_merge", "not_inside", replays))
        assert not into & out
        assert into | out == set(cs.expected_anchor(case))

    def test_it_is_narrower_than_overlapping(self, replays):
        assert set(_boxes("g1_collapse", replays)) < \
            set(_sibling("g1_collapse", "overlapping", replays))

    def test_the_receiver_is_not_rebound(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        subject, argument = cs.operands(replays, case)
        before = int(subject.size)
        got = subject.select_inside(argument)
        assert int(subject.size) == before and int(got.size) == 4


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.select_inside(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="select_inside"):
            subject.select_inside(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.select_inside(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).select_inside(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.select_inside(argument, 1)


class TestAnEmptyOperand:
    """(6) Zero rows on either side: an empty answer, and no raise."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.select_inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.select_inside(argument).size) == 0

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.select_inside(argument).size) == 0


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g2_merge"))
        return subject, subject.select_inside(argument)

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

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('select_inside')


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


class TestTheEdgeSelectInside:
    """Same rows as ``inside``, and the receiver survives."""

    def test_it_equals_inside(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert ce.edges_of(se.select_inside(r)) == ce.edges_of(se.inside(r))

    def test_the_receiver_is_not_mutated(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        before = se.size
        se.select_inside(r)
        assert se.size == before
