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
"""``not_outside`` -- it is ``overlapping``, and the audit had it back.

IT IS NOT "HAS ANY INTERACTION". The name reads like the complement of
``outside`` in the loose sense and the complement is taken in the strict
one: because a TOUCH is still outside, a touch-only neighbour is absent
here and present in ``interacting``. ``EDGE`` and ``KISS`` below are the
two rows that say so, and the reading reaches 84 deck sites.

MEASURED EQUAL TO ``overlapping``, row for row, on nine anchors built to
break the identity and again on 2.47 M rows where the two returned the
same count to the digit. Neither is derived from the other here: both
run on the same case and the sets are compared.

WHAT IS NOT COMPARED. The reference reaches this answer by a different
path than it reaches ``overlapping``'s -- the two walls differ by 1.6 s
at an identical selected count -- and none of that is asserted. A path
is not a semantic and this suite pins the answer.

WHAT THIS FILE DOES NOT CLOSE. At corpus scale the touch-only
population measured zero three ways, so the touch-inclusive and
touch-exclusive readings coincide there; the separation is at fixture
scale only and S7 owns the rest.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "not_outside"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
EQUAL = "300000,0,310000,10000"
FAR = "860000,60000,864000,64000"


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

    def test_it_owns_the_not_outside_row(self):
        assert ORACLE["vars"] == [14]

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


class TestTheTouchIsExcluded:
    """(2) VAR 14 -- the complement is taken in the STRICT sense."""

    def test_a_whole_shared_edge_is_absent(self, replays):
        assert EDGE not in _boxes("g1_collapse", replays)

    def test_a_single_shared_corner_is_absent(self, replays):
        assert KISS not in _boxes("g1_collapse", replays)

    def test_but_both_of_them_do_interact(self, replays):
        met = _sibling("g1_collapse", "interacting", replays)
        assert EDGE in met and KISS in met

    def test_it_is_therefore_narrower_than_interacting(self, replays):
        assert set(_boxes("g1_collapse", replays)) < \
            set(_sibling("g1_collapse", "interacting", replays))

    def test_a_strictly_contained_row_is_kept(self, replays):
        assert INNER in _boxes("g1_collapse", replays)

    def test_an_equal_row_is_kept(self, replays):
        assert EQUAL in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_absent(self, replays):
        assert FAR not in _boxes("g1_collapse", replays)

    def test_it_answers_six_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 6


class TestTheMeasuredCollapse:
    """(3) One predicate under two names, run rather than assumed."""

    def test_it_is_overlapping_under_another_name(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "overlapping", replays)

    def test_outside_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        here = set(_boxes("g1_collapse", replays))
        away = set(_sibling("g1_collapse", "outside", replays))
        assert not here & away
        assert here | away == set(cs.expected_anchor(case))

    def test_not_interacting_is_not_its_complement(self, replays):
        here = set(_boxes("g1_collapse", replays))
        away = set(_sibling("g1_collapse", "not_interacting", replays))
        assert here | away != set(
            cs.expected_anchor(cs.case_of(ORACLE, "g1_collapse")))


class TestTheGuards:
    """(4) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_outside(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="not_outside"):
            subject.not_outside(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_outside(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_outside(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.not_outside(argument, 2)


class TestAnEmptyOperand:
    """(5) Zero rows on either side: an empty answer, and no raise."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_outside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_outside(argument).size) == 0

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_outside(argument).size) == 0


class TestTheReferenceContract:
    """(6) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        return subject, subject.not_outside(argument)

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


EDGE_ORACLE = ce.load('not_outside')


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


class TestTheEdgeNotOutside:
    """It is not ``interacting``, and against edges it is not a length."""

    def test_it_is_narrower_than_interacting(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert se.not_outside(r).size == 14
        assert se.interacting(r).size == 19

    def test_a_crossing_edge_counts_against_an_edges_argument(self,
                                                              edge_case):
        se, ee = edge_case["se"], edge_case["ee"]
        assert [160000, 10000, 170000, 10000] in ce.edges_of(se.not_outside(ee))
