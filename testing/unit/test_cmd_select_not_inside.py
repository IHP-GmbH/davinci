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
"""``select_not_inside`` -- ``not_inside`` under a second name.

MEASURED IDENTICAL TO ``not_inside``, five of nine anchors at fixture
scale and 2 592 842 of 2 594 890 rows on the corpus, where the two also
cost the same wall and the same peak memory to the digit. The
reference's ``select_*`` spelling rebinds its receiver in place; a
reference layer neither rebinds nor copies, so the in-place saving the
spelling suggests is not available and is not needed -- the measurement
found none.

ONE OF THIS FIXTURE'S TWO ANSWERS IS THE COLLAPSE'S. ``g1_collapse``
carries this command's own probe line; ``g2_merge`` carries the
reference's ``not_inside`` line, replayed here because the two were
measured equal on the file that separates every relation in the family.
The substitution is named, and the case is kept because it is the only
one that exercises the merged argument.

THE ARGUMENT MERGES. ``SPAN_ABUT`` lies across two abutting argument
rows and is absent from this answer though it is inside neither alone;
``SPAN_GAP``, spanning two disjoint rows, is present.

WHAT THIS FILE DOES NOT CLOSE. No self-argument case is replayed -- the
reference's containment pair does not partition under a self argument
and that anomaly is S7's, recorded rather than turned into a semantic.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "select_not_inside"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
EQUAL = "300000,0,310000,10000"
FAR = "860000,60000,864000,64000"

SPAN_ABUT = "2000,5000,18000,15000"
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

    def test_it_owns_the_select_not_inside_row(self):
        assert ORACLE["vars"] == [19]

    def test_one_answer_is_the_command_s_own_probe_line(self):
        labels = [a["label"] for _, a in ANSWERS]
        assert "E-V19 select_not_inside" in labels

    def test_the_other_is_the_measured_collapse_s(self):
        labels = [a["label"] for _, a in ANSWERS]
        assert "F-QG2 not_inside" in labels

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
    """(2) VAR 19 -- equal is inside, so it is absent here."""

    def test_an_equal_row_is_absent(self, replays):
        assert EQUAL not in _boxes("g1_collapse", replays)

    def test_a_strictly_contained_row_is_absent(self, replays):
        assert INNER not in _boxes("g1_collapse", replays)

    def test_a_touching_edge_is_present(self, replays):
        assert EDGE in _boxes("g1_collapse", replays)

    def test_a_touching_corner_is_present(self, replays):
        assert KISS in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_present(self, replays):
        assert FAR in _boxes("g1_collapse", replays)

    def test_it_answers_five_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 5


class TestTheArgumentMerges:
    """(3) The union decides, and the receiver is left alone."""

    def test_a_span_over_two_abutting_rows_is_absent(self, replays):
        assert SPAN_ABUT not in _boxes("g2_merge", replays)

    def test_a_span_over_two_DISJOINT_rows_is_present(self, replays):
        assert SPAN_GAP in _boxes("g2_merge", replays)

    def test_it_answers_six_of_the_ten_anchors(self, replays):
        assert len(_boxes("g2_merge", replays)) == 6

    def test_the_owner_is_not_merged_in_place(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        subject, argument = cs.operands(replays, case)
        before = int(argument.size)
        subject.select_not_inside(argument)
        assert int(argument.size) == before


class TestTheMeasuredCollapse:
    """(4) One predicate under two names, run rather than assumed."""

    def test_it_returns_not_inside_s_rows(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "not_inside", replays)

    def test_and_on_the_merge_case_too(self, replays):
        assert _boxes("g2_merge", replays) == \
            _sibling("g2_merge", "not_inside", replays)

    def test_select_inside_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        out = set(_boxes("g1_collapse", replays))
        into = set(_sibling("g1_collapse", "select_inside", replays))
        assert not out & into
        assert out | into == set(cs.expected_anchor(case))

    def test_the_receiver_is_not_rebound(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        subject, argument = cs.operands(replays, case)
        before = int(subject.size)
        got = subject.select_not_inside(argument)
        assert int(subject.size) == before and int(got.size) == 5


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.select_not_inside(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="select_not_inside"):
            subject.select_not_inside(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.select_not_inside(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).select_not_inside(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.select_not_inside(argument, 1)


class TestAnEmptyOperand:
    """(6) Zero rows on either side, and the complement's asymmetry."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.select_not_inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.select_not_inside(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.select_not_inside(argument).size) == 0


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g2_merge"))
        return subject, subject.select_not_inside(argument)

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


EDGE_ORACLE = ce.load('select_not_inside')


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


class TestTheEdgeSelectNotInside:
    """Same rows as ``not_inside``, and the receiver survives."""

    def test_it_equals_not_inside(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert (ce.edges_of(se.select_not_inside(r))
                == ce.edges_of(se.not_inside(r)))

    def test_the_receiver_is_not_mutated(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        before = se.size
        se.select_not_inside(r)
        assert se.size == before
