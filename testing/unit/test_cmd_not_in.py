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
"""``not_in`` -- RING identity, and the three things it is not.

IT IS A TEST OF THE MERGED RING. ``DONUT`` below is the same area on
both sides and is drawn cut on opposite sides of its hole; under merged
semantics both sides are the same merged polygon and the row is DROPPED
(KLayout 0.30.9, re-measured 2026-09-16 under its default merged
semantics on both operands -- the earlier answer had been taken over
raw rows, where the two drawings differ). A ``raw()`` receiver would
compare the rings as drawn.

IT IS NOT A BBOX TEST. ``NEAR`` shares a corner and a box with nothing
equal to it and survives.

A ROLLED RING IS THE SAME VALUE. ``ROLLED`` is one box written from a
different start vertex on each side and it MATCHES, so a rectangle
record and a polygon record of one box are not told apart.

MULTIPLICITY FOLLOWS THE RECEIVER. ``TRIPLE`` is three identical
receiver rows against ONE argument copy, and all three are dropped --
nothing collapses on either side. That is the difference between this
command and every relation in the batch, where byte-identical rows
collapse to one; the ``in``/``not_in`` pair is the only place in the
census where a duplicate receiver row is answered individually.

THE SEALED SIBLING'S SUPERSESSION IS RECORDED IN ITS OWN FILE. ``in_``'s
suite once asserted that no command spelled the negated kernel; row 9 of
the census does, and that assertion became its positive successor there
rather than being deleted.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "not_in"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)
FORMATS = ["oas", "gds"]

# ``identity``: one box rolled to another start vertex, a donut cut on
# the other side of its hole, three identical rows against one copy, a
# near miss and an exact match.
ROLLED = "0,0,4000,4000"
DONUT = "100000,0,120000,20000"
TRIPLE = "200000,0,204000,4000"
NEAR = "300000,0,304000,4000"
EQUAL_BOX = "410000,10000,414000,14000"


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


def _sibling(stem, name, replays, fmt="oas"):
    """Another command's answer on the same case, freshly read."""
    subject, argument = cs.operands(replays, cs.case_of(ORACLE, stem, fmt))
    return cs.boxes(getattr(subject, name)(argument))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_not_in_row(self):
        assert ORACLE["vars"] == [9]

    def test_it_was_measured_in_both_containers(self):
        got = {c["fmt"] for c in ORACLE["cases"] if c["stem"] == "identity"}
        assert got == {"oas", "gds"}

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


class TestTheComparisonIsTheRing:
    """(2) VAR 9 -- neither the region nor the box decides."""

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_a_donut_cut_the_other_way_is_the_same_value(self, fmt, replays):
        assert DONUT not in _boxes("identity", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_a_rolled_ring_is_the_same_value(self, fmt, replays):
        assert ROLLED not in _boxes("identity", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_an_overlapping_but_unequal_row_survives(self, fmt, replays):
        assert NEAR in _boxes("identity", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_an_exactly_equal_row_is_dropped(self, fmt, replays):
        assert EQUAL_BOX not in _boxes("identity", replays, fmt)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_it_answers_one_of_the_seven_rows(self, fmt, replays):
        assert len(_boxes("identity", replays, fmt)) == 1

    def test_both_containers_answer_the_same(self, replays):
        assert _boxes("identity", replays, "oas") == \
            _boxes("identity", replays, "gds")


class TestMultiplicityFollowsTheReceiver:
    """(3) Three identical rows against one copy: ONE merged polygon.

    The receiver is read through its merged polygons, so the three
    byte-identical rows are one polygon, in the argument once; the two
    sides partition the MERGED rows. The rows as drawn still number
    seven -- `size` counts them -- and nothing collapsed on the way.
    """

    def test_the_receiver_really_holds_three_of_them(self, replays):
        case = cs.case_of(ORACLE, "identity")
        subject, _ = cs.operands(replays, case)
        assert cs.boxes(subject).count(TRIPLE) == 3

    def test_and_the_argument_holds_one(self, replays):
        case = cs.case_of(ORACLE, "identity")
        _, argument = cs.operands(replays, case)
        assert cs.boxes(argument).count(TRIPLE) == 1

    def test_none_of_the_three_survives(self, replays):
        assert TRIPLE not in _boxes("identity", replays)

    def test_the_positive_sibling_returns_all_three(self, replays):
        assert _sibling("identity", "in_", replays).count(TRIPLE) == 1

    def test_the_two_sides_partition_the_receiver(self, replays):
        case = cs.case_of(ORACLE, "identity")
        out = sorted(_boxes("identity", replays)
                     + _sibling("identity", "in_", replays))
        subject, _ = cs.operands(replays, case)
        assert out == cs.boxes(subject.merged())

    def test_nothing_collapsed_on_the_receiver(self, replays):
        case = cs.case_of(ORACLE, "identity")
        subject, _ = cs.operands(replays, case)
        assert int(subject.size) == 7


class TestTheGuards:
    """(4) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "identity"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_in(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "identity"))
        with pytest.raises(TypeError, match="not_in"):
            subject.not_in(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_in(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_in(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "identity"))
        with pytest.raises(TypeError):
            subject.not_in(argument, 1)


class TestAnEmptyOperand:
    """(5) Zero rows on either side, and the negation's asymmetry."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_in(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_in(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_in(argument).size) == 0


class TestTheReferenceContract:
    """(6) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "identity"))
        return subject, subject.not_in(argument)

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


EDGE_ORACLE = ce.load('not_in')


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


class TestTheEdgeComplement:
    """``not_in`` is what ``in`` leaves of the merged receiver."""

    def test_a_region_argument_is_refused(self, edge_case):
        with pytest.raises(TypeError):
            edge_case["ee"].not_in(edge_case["r"])

    def test_it_is_the_complement_of_in(self, edge_case):
        ee, ie = edge_case["ee"], edge_case["ie"]
        kept = {tuple(e) for e in ce.edges_of(ee.in_(ie))}
        dropped = {tuple(e) for e in ce.edges_of(ee.not_in(ie))}
        assert not kept & dropped
        assert len(kept | dropped) == ee.in_(ee).size
