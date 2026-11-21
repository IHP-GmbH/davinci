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
"""``overlapping`` -- shared AREA, and a touch is not one.

ONE SIGNATURE AND NO COUNTED FORM. The census gives this command arity
one and the reference's decks never spell another, so there is no window
to open and nothing branches on a spelling.

A TOUCH IS NOT AN OVERLAP, which is the whole of it. A neighbour sharing
a complete edge and one meeting at a single corner are both excluded --
``EDGE`` and ``KISS`` below -- and both are ``interacting``. The
difference is non-zero shared area, and it is what 84 deck sites ride
on.

MEASURED EQUAL TO ``not_outside``, row for row, on nine anchors built to
break the identity and again at 2.47 M rows on the corpus. The two are
one predicate under two names; ``test_it_is_not_outside_under_another
_name`` runs both on the same case rather than trusting the collapse.

A SHAPE WITH NO INTERIOR OVERLAPS NOTHING, which is the rule the whole
area family uses: the area guard sits on the overlap fact, so a
zero-width box lying on a real one's edge is ``interacting`` and
``outside`` at once and is absent here.

WHAT THIS FILE DOES NOT CLOSE. The corpus pairing measured the
touch-only population at zero three separate ways, so no reference at
scale separates the touch-inclusive reading from the touch-exclusive
one; the separation here is at fixture scale, on ``EDGE`` and ``KISS``
alone, and the corpus-scale case is S7's.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout

CMD = "overlapping"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``g1_collapse``: the two touches, the two containments, and the row
# with no argument near it.
INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
EQUAL = "300000,0,310000,10000"
HOLDER = "600000,0,610000,10000"
PARTIAL = "708000,8000,716000,16000"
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

    def test_it_owns_the_overlapping_row(self):
        assert ORACLE["vars"] == [17]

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


class TestATouchIsNotAnOverlap:
    """(2) VAR 17 -- the two witnesses that separate it from meeting."""

    def test_a_whole_shared_edge_is_excluded(self, replays):
        assert EDGE not in _boxes("g1_collapse", replays)

    def test_a_single_shared_corner_is_excluded(self, replays):
        assert KISS not in _boxes("g1_collapse", replays)

    def test_but_both_of_them_do_interact(self, replays):
        met = _sibling("g1_collapse", "interacting", replays)
        assert EDGE in met and KISS in met

    def test_a_strictly_contained_row_overlaps(self, replays):
        assert INNER in _boxes("g1_collapse", replays)

    def test_an_equal_row_overlaps(self, replays):
        assert EQUAL in _boxes("g1_collapse", replays)

    def test_a_row_that_holds_its_argument_overlaps(self, replays):
        assert HOLDER in _boxes("g1_collapse", replays)

    def test_an_ordinary_partial_overlap_is_kept(self, replays):
        assert PARTIAL in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_excluded(self, replays):
        assert FAR not in _boxes("g1_collapse", replays)

    def test_it_answers_six_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 6


class TestTheMeasuredCollapse:
    """(3) One predicate under two names, run rather than assumed."""

    def test_it_is_not_outside_under_another_name(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "not_outside", replays)

    def test_and_its_complement_is_outside(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        here = set(_boxes("g1_collapse", replays))
        away = set(_sibling("g1_collapse", "outside", replays))
        assert not here & away
        assert here | away == set(cs.expected_anchor(case))

    def test_it_is_strictly_inside_the_interacting_answer(self, replays):
        assert set(_boxes("g1_collapse", replays)) < \
            set(_sibling("g1_collapse", "interacting", replays))


class TestTheGuards:
    """(4) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.overlapping(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="overlapping"):
            subject.overlapping(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.overlapping(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).overlapping(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.overlapping(argument, 2)


class TestAnEmptyOperand:
    """(5) Zero rows on either side: an empty answer, and no raise."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.overlapping(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.overlapping(argument).size) == 0

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.overlapping(argument).size) == 0


class TestTheReferenceContract:
    """(6) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        return subject, subject.overlapping(argument)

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

    ``edges.overlapping(region)`` answers *"Requires input of the same kind"*
    and ``edges.overlapping(edges)`` *"Requires a polygon layer"* -- this is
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
            layers["se"].overlapping(layers["r"])
        with pytest.raises(TypeError):
            layers["se"].overlapping(layers["ee"])
