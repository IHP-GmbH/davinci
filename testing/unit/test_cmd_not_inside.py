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
"""``not_inside`` -- the complement of CLOSED containment, over a MERGE.

THE ARGUMENT MERGES AND THE RECEIVER DOES NOT. This is the one family
in the batch that pays for the union, and it is why: ``SPAN_ABUT``
below lies across two ABUTTING argument rows and is inside NEITHER of
them alone, yet the reference drops it from this answer. ``SPAN_OVER``
does the same across two OVERLAPPING rows, and ``SPAN_GAP`` -- the
counter-control, spanning two DISJOINT rows -- is kept. The three flip
together or the merge has been misread.

CONTAINMENT IS CLOSED. A row equal to its argument, or flush with its
outline, is INSIDE and so is absent here; a row that merely touches it
from outside is not inside and is present. ``EQUAL`` and ``EDGE`` are
the two.

MEASURED EQUAL TO ``select_not_inside``, row for row, at fixture scale
and again at 2.59 M rows. The reference's ``select_*`` spelling rebinds
its receiver in place, which a reference layer does anyway.

WHAT THIS FILE DOES NOT CLOSE, AND WILL NOT PRETEND TO. The reference
answered ``inside(self)`` = 1 and ``not_inside(self)`` = 1 over eight
anchors, which do not partition; the interacting pair partitions
cleanly on the same file, so the anomaly is specific to containment
under a self argument. It is recorded, not converted into a semantic,
and no self-argument case is replayed here -- S7 owns it with a case
built to isolate it. This build answers ALL rows for ``a.not_inside(a)``
because the merged argument is a fresh unregistered array and identity
is excluded by ROW; that divergence is registered, not asserted.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "not_inside"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``g1_collapse``: the containment anchors.
INNER = "2000,2000,6000,6000"
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
EQUAL = "300000,0,310000,10000"
HOLDER = "600000,0,610000,10000"
FAR = "860000,60000,864000,64000"

# ``g2_merge``: the three spans and the single-box control.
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

    def test_it_owns_the_not_inside_row(self):
        assert ORACLE["vars"] == [10]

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


class TestTheArgumentMerges:
    """(2) The three spans, which flip together or not at all."""

    def test_a_span_over_two_abutting_rows_is_inside_their_union(self,
                                                                 replays):
        assert SPAN_ABUT not in _boxes("g2_merge", replays)

    def test_a_span_over_two_overlapping_rows_is_too(self, replays):
        assert SPAN_OVER not in _boxes("g2_merge", replays)

    def test_a_span_over_two_DISJOINT_rows_is_not(self, replays):
        assert SPAN_GAP in _boxes("g2_merge", replays)

    def test_a_row_in_one_stored_box_is_inside_it(self, replays):
        assert ONE_BOX not in _boxes("g2_merge", replays)

    def test_the_merge_does_not_reach_the_receiver(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        subject, _ = cs.operands(replays, case)
        assert int(subject.size) == len(cs.expected_anchor(case))

    def test_it_answers_six_of_the_ten_anchors(self, replays):
        assert len(_boxes("g2_merge", replays)) == 6


class TestContainmentIsClosed:
    """(3) VAR 10 -- flush and equal are inside; touching is not."""

    def test_an_equal_row_is_absent(self, replays):
        assert EQUAL not in _boxes("g1_collapse", replays)

    def test_a_strictly_contained_row_is_absent(self, replays):
        assert INNER not in _boxes("g1_collapse", replays)

    def test_a_touching_edge_is_present(self, replays):
        assert EDGE in _boxes("g1_collapse", replays)

    def test_a_touching_corner_is_present(self, replays):
        assert KISS in _boxes("g1_collapse", replays)

    def test_a_row_that_holds_its_argument_is_present(self, replays):
        assert HOLDER in _boxes("g1_collapse", replays)

    def test_a_row_with_nothing_near_it_is_present(self, replays):
        assert FAR in _boxes("g1_collapse", replays)

    def test_it_answers_five_of_the_nine_anchors(self, replays):
        assert len(_boxes("g1_collapse", replays)) == 5


class TestTheMeasuredCollapse:
    """(4) ``select_not_inside`` is this command under another name."""

    def test_the_select_spelling_returns_the_same_rows(self, replays):
        assert _boxes("g1_collapse", replays) == \
            _sibling("g1_collapse", "select_not_inside", replays)

    def test_and_the_same_rows_on_the_merge_case(self, replays):
        assert _boxes("g2_merge", replays) == \
            _sibling("g2_merge", "select_not_inside", replays)

    def test_select_inside_is_its_exact_complement(self, replays):
        case = cs.case_of(ORACLE, "g1_collapse")
        out = set(_boxes("g1_collapse", replays))
        into = set(_sibling("g1_collapse", "select_inside", replays))
        assert not out & into
        assert out | into == set(cs.expected_anchor(case))

    def test_it_is_not_the_outside_answer(self, replays):
        assert _boxes("g1_collapse", replays) != \
            _sibling("g1_collapse", "outside", replays)


class TestTheGuards:
    """(5) Every refusal this command owns."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_inside(2)

    def test_the_message_names_this_command(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="not_inside"):
            subject.not_inside(None)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_inside(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_inside(argument)

    def test_it_takes_no_count(self, replays):
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError):
            subject.not_inside(argument, 1)


class TestAnEmptyOperand:
    """(6) Zero rows on either side, and what the complement makes of it."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_inside(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_inside(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_inside(argument).size) == 0


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g2_merge"))
        return subject, subject.not_inside(argument)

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

    def test_the_owner_is_not_merged_in_place(self, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        subject, argument = cs.operands(replays, case)
        before = int(argument.size)
        subject.not_inside(argument)
        assert int(argument.size) == before

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('not_inside')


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


class TestTheEdgeNotInside:
    """The plain complement of closed containment."""

    def test_it_is_the_exact_complement(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        kept = {tuple(e) for e in ce.edges_of(se.inside(r))}
        dropped = {tuple(e) for e in ce.edges_of(se.not_inside(r))}
        assert not kept & dropped
        assert len(kept | dropped) == se.inside(se).size
