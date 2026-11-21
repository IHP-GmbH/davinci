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
"""``not_overlapping`` -- no shared AREA, and a touch qualifies.

MEASURED EQUAL TO ``outside``. The reference computes the two by
different routes -- the walls differ by a second at an identical
selected count -- and returns the same rows, so they are one predicate
under two names. That equality is run here on the same case, not
inherited from the name.

A TOUCHING NEIGHBOUR IS IN THIS ANSWER, which is what separates it from
``not_interacting``: a shared edge is a shared point but not a shared
area, so ``EDGE`` and ``KISS`` below are here and absent from
``not_interacting``.

ONE SIGNATURE AND NO COUNTED FORM -- the census gives arity one.

WHAT THIS FILE DOES NOT CLOSE. The corpus pairing measured the
touch-only population at zero three ways, so the touch-inclusive and
touch-exclusive readings coincide at scale; the fixture separates them
and S7 owns the corpus case.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout

CMD = "not_overlapping"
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

    def test_it_owns_the_not_overlapping_row(self):
        assert ORACLE["vars"] == [15]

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


class TestATouchHasNoArea:
    """(2) VAR 15 -- what a shared edge buys, and what it does not."""

    def test_a_whole_shared_edge_is_kept(self, replays):
        assert EDGE in _boxes("g1_collapse", replays)

    def test_a_single_shared_corner_is_kept(self, replays):
        assert KISS in _boxes("g1_collapse", replays)

    def test_neither_is_not_interacting(self, replays):
        apart = _sibling("g1_collapse", "not_interacting", replays)
        assert EDGE not in apart and KISS not in apart

    def test_a_strictly_contained_row_is_dropped(self, replays):
        assert INNER not in _boxes("g1_collapse", replays)

    def test_an_equal_row_is_dropped(self, replays):
        assert EQUAL not in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_kept(self, replays):
        assert FAR in _boxes("g1_collapse", replays)

    def test_it_answers_three_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 3


class TestTheMeasuredCollapse:
    """(3) One predicate under two names, run rather than assumed."""

    def test_it_is_outside_under_another_name(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "outside", replays)

    def test_overlapping_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        away = set(_boxes("g1_collapse", replays))
        here = set(_sibling("g1_collapse", "overlapping", replays))
        assert not here & away
        assert here | away == set(cs.expected_anchor(case))

    def test_it_strictly_contains_not_interacting(self, replays):
        assert set(_sibling("g1_collapse", "not_interacting", replays)) < \
            set(_boxes("g1_collapse", replays))


class TestTheGuards:
    """(4) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_overlapping(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="not_overlapping"):
            subject.not_overlapping(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_overlapping(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_overlapping(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.not_overlapping(argument, 2)


class TestAnEmptyOperand:
    """(5) Zero rows on either side, and the negation's asymmetry."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_overlapping(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_overlapping(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_overlapping(argument).size) == 0


class TestTheReferenceContract:
    """(6) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        return subject, subject.not_overlapping(argument)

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


class TestTheEdgeReceiverIsRefused:
    """The reference has no such command on an Edges collection.

    ``edges.not_overlapping(region)`` answers *"Requires input of the same kind"*
    and ``edges.not_overlapping(edges)`` *"Requires a polygon layer"* -- this is
    an AREA relation and an edge has none. No deck in this workspace,
    ported or original, calls it on an edge receiver; the variant came
    from the campaign matrix doubling every relation into a polygon row
    and an edge row.
    """

    def test_an_edge_receiver_raises(self, tmp_path):
        import _cmdedges as ce

        oracle = ce.load("inside")
        layers = ce.receivers(oracle, ce.opened(oracle, str(tmp_path)))
        with pytest.raises(TypeError):
            layers["se"].not_overlapping(layers["r"])
        with pytest.raises(TypeError):
            layers["se"].not_overlapping(layers["ee"])
