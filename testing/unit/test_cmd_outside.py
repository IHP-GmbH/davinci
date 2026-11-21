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
"""``outside`` -- a touch is STILL outside, and that is the trap.

``a.outside(b)`` AND ``a.not_interacting(b)`` ARE DIFFERENT COMMANDS. A
shape sharing a whole edge with the argument is in the first and not in
the second, because there is no area between them and there is a shared
point. The audit had these two as one and the reference separated them
on ``EDGE`` and ``KISS`` below; the mistake is worth naming because it
silently widens or narrows every rule that ports through it.

MEASURED EQUAL TO ``not_overlapping``, which is the reference's own
collapse rather than ours: the positive area mode and the negated one
describe the same set once a touch is excluded from both. The two are
run on the same case here rather than one being derived from the other.

ONE SIGNATURE AND NO COUNTED FORM -- the census gives arity one and the
reference's decks never spell another.

WHAT THIS FILE DOES NOT CLOSE. At corpus scale the touch-only population
measured zero three ways, so no stored reference separates the
touch-inclusive reading from the touch-exclusive one; that separation is
S7's, and here it rests on two fixture rows.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "outside"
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

    def test_it_owns_the_outside_row(self):
        assert ORACLE["vars"] == [16]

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


class TestATouchIsStillOutside:
    """(2) VAR 16 -- the two rows the audit got wrong."""

    def test_a_whole_shared_edge_is_outside(self, replays):
        assert EDGE in _boxes("g1_collapse", replays)

    def test_a_single_shared_corner_is_outside(self, replays):
        assert KISS in _boxes("g1_collapse", replays)

    def test_and_neither_is_not_interacting(self, replays):
        apart = _sibling("g1_collapse", "not_interacting", replays)
        assert EDGE not in apart and KISS not in apart

    def test_so_the_two_commands_are_not_the_same(self, replays):
        assert _boxes("g1_collapse", replays) != \
            _sibling("g1_collapse", "not_interacting", replays)

    def test_not_interacting_is_strictly_narrower(self, replays):
        assert set(_sibling("g1_collapse", "not_interacting", replays)) < \
            set(_boxes("g1_collapse", replays))

    def test_a_strictly_contained_row_is_not_outside(self, replays):
        assert INNER not in _boxes("g1_collapse", replays)

    def test_an_equal_row_is_not_outside(self, replays):
        assert EQUAL not in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_outside(self, replays):
        assert FAR in _boxes("g1_collapse", replays)

    def test_it_answers_three_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 3


class TestTheMeasuredCollapse:
    """(3) One predicate under two names, run rather than assumed."""

    def test_it_is_not_overlapping_under_another_name(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "not_overlapping", replays)

    def test_overlapping_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        away = set(_boxes("g1_collapse", replays))
        here = set(_sibling("g1_collapse", "overlapping", replays))
        assert not here & away
        assert here | away == set(cs.expected_anchor(case))


class TestTheGuards:
    """(4) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.outside(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="outside"):
            subject.outside(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.outside(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).outside(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.outside(argument, 2)


class TestAnEmptyOperand:
    """(5) Zero rows on either side, and the asymmetry the negation buys.

    AN EMPTY ARGUMENT LEAVES EVERY ROW OUTSIDE IT, which is the correct
    answer and not a special case: nothing shares area with nothing, so
    the whole receiver falls outside the count window and the negation
    keeps it.
    """

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.outside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.outside(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.outside(argument).size) == 0


class TestTheReferenceContract:
    """(6) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        return subject, subject.outside(argument)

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


EDGE_ORACLE = ce.load('outside')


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


class TestTheEdgeOutside:
    """A touch is outside, and the reference agrees."""

    def test_a_touching_edge_is_outside_and_interacting(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        out = {tuple(e) for e in ce.edges_of(se.outside(r))}
        touching = {tuple(e) for e in ce.edges_of(se.interacting(r))}
        assert len(out & touching) == 5

    def test_not_outside_is_the_exact_complement(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert (se.outside(r).size + se.not_outside(r).size
                == se.inside(se).size)

    def test_a_count_is_refused(self, edge_case):
        with pytest.raises(TypeError):
            edge_case["se"].outside(edge_case["r"], 1)
