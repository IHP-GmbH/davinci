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
"""``not_interacting`` -- three arities, and it is NOT ``outside``.

THE TRAP THIS FILE EXISTS FOR. A shape sharing a whole edge with the
argument is ``outside`` -- there is no area between them -- and it is
NOT ``not_interacting``, because a shared edge is a shared point. The
reference's own documentation reads the other way and the two commands
were measured apart on the same nine anchors: ``EDGE`` and ``KISS``
below are absent here and present in ``outside``.

THE COUNTED FORM IS THE COMPLEMENT OF THE COUNTED POSITIVE, not the
un-counted complement and not ``count <= n``. Over ten anchors at three
windows the two sides partition exactly, which is asserted here by
running both commands on the same case and checking that the union is
the anchor and the intersection is empty. ``not_interacting(o, 2, 2)``
therefore contains rows that DO interact -- the ones carrying one
partner or three -- which is the whole of the reading.

THE COUNT IS OVER RAW ARGUMENT POLYGONS. Two abutting argument rows
score two, so the subject spanning them is dropped from
``not_interacting(o, 2)`` and kept by ``not_interacting(o, 1, 1)``.

WHAT THIS FILE DOES NOT CLOSE. ``selfrel``'s ``not_interacting(self)``
is NOT replayed as an agreement: the reference merges overlapping rows
in its output and this command does not, so the counts are not
comparable there. What IS asserted from that axis is the settled part --
object identity buys nothing, since the reference gave the same answer
for a layer compared with itself and for a second, equal, independently
loaded one.
"""

import numpy as np
import pytest

import _cmdselects as cs
from davinci.layout import Layout
import _cmdedges as ce

CMD = "not_interacting"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``g1_collapse``: the two touches that separate this from ``outside``,
# and the one row with no argument anywhere near it.
EDGE = "110000,0,114000,10000"
KISS = "210000,10000,214000,14000"
FAR = "860000,60000,864000,64000"

# ``g2_merge``: the isolated subject, the span over two abutting
# argument rows, and the row over a single argument box.
ISOLATED = "504000,4000,512000,12000"
SPAN_ABUT = "2000,5000,18000,15000"
ONE_BOX = "102000,5000,118000,15000"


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


def _positive(stem, args, replays):
    """The POSITIVE sibling's answer on the same case, freshly read."""
    subject, argument = cs.operands(replays, cs.case_of(ORACLE, stem))
    return cs.boxes(subject.interacting(argument, *args))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_three_not_interacting_rows(self):
        assert ORACLE["vars"] == [11, 12, 13]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {11, 12, 13}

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


class TestItIsNotOutside:
    """(2) VAR 11 -- a shared point is an interaction, area or not."""

    def test_a_whole_shared_edge_is_absent(self, replays):
        assert EDGE not in _boxes("g1_collapse", [], replays)

    def test_a_single_shared_corner_is_absent(self, replays):
        assert KISS not in _boxes("g1_collapse", [], replays)

    def test_only_the_row_with_no_neighbour_survives(self, replays):
        assert _boxes("g1_collapse", [], replays) == [FAR]

    def test_the_isolated_subject_is_the_whole_answer(self, replays):
        assert _boxes("g2_merge", [], replays) == [ISOLATED]

    def test_a_case_where_every_row_interacts_answers_nothing(self,
                                                              replays):
        assert _boxes("dupout", [], replays) == []


class TestTheCountedComplement:
    """(3) VARs 12-13 -- the complement of the counted POSITIVE."""

    @pytest.mark.parametrize("args", [[], [2], [2, 2], [1, 1]],
                             ids=["bare", "n2", "n2_2", "n1_1"])
    def test_the_two_sides_partition_the_anchor(self, args, replays):
        case = cs.case_of(ORACLE, "g2_merge")
        negative = set(_boxes("g2_merge", args, replays))
        positive = set(_positive("g2_merge", args, replays))
        assert not negative & positive
        assert negative | positive == set(cs.expected_anchor(case))

    def test_it_is_not_the_uncounted_complement(self, replays):
        assert _boxes("g2_merge", [2, 2], replays) != \
            _boxes("g2_merge", [], replays)

    def test_it_keeps_rows_that_do_interact(self, replays):
        assert ONE_BOX in _boxes("g2_merge", [2], replays)

    def test_the_span_over_two_abutting_rows_is_kept_at_two(self,
                                                            replays):
        # The two abutting argument rows are ONE merged polygon to the
        # count (the reference merges the argument whenever a count is
        # asked), so the span scores one and survives the at-least-two
        # window.
        assert SPAN_ABUT in _boxes("g2_merge", [2], replays)

    def test_and_dropped_at_exactly_one(self, replays):
        assert SPAN_ABUT not in _boxes("g2_merge", [1, 1], replays)

    def test_the_windows_are_not_nested(self, replays):
        two = set(_boxes("g2_merge", [2], replays))
        one = set(_boxes("g2_merge", [1, 1], replays))
        assert two - one and one - two


class TestTheRangeSpellings:
    """(4) A range is its twin; ``nil`` in a count slot is an absence."""

    def test_an_open_upper_count_is_not_spelled_none(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("g2_merge", [2, None], replays)

    def test_the_one_argument_form_is_the_open_ended_range(self, replays):
        assert len(_boxes("g2_merge", [2], replays)) == 7


class TestTheGuards:
    """(5) Every refusal this command owns, and none of them clamps."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "g1_collapse"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_interacting(2)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_interacting(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_interacting(argument)

    def test_a_count_below_one_refuses(self, replays):
        with pytest.raises(ValueError, match="positive, non-zero"):
            _on("g2_merge", [0], replays)

    def test_three_counts_refuse(self, replays):
        with pytest.raises(TypeError, match="at most two counts"):
            _on("g2_merge", [1, 2, 3], replays)

    def test_the_message_names_this_command(self, replays):
        with pytest.raises(ValueError, match="not_interacting"):
            _on("g2_merge", [0], replays)


class TestAnEmptyOperand:
    """(6) Zero rows on either side -- and the asymmetry is the point.

    AN EMPTY ARGUMENT KEEPS EVERY ROW HERE, where the positive sibling
    keeps none. That is the complement doing its job rather than a
    special case: nothing interacts with nothing, so the whole receiver
    falls outside the count window.
    """

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_interacting(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_interacting(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_interacting(argument).size) == 0


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection, on the merge case."""
        subject, argument = cs.operands(replays,
                                        cs.case_of(ORACLE, "g2_merge"))
        return subject, subject.not_interacting(argument)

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

    def test_a_select_of_a_select_is_one_hop(self, replays):
        _, got = self._pair(replays)
        again = got.select(np.array([0], dtype=np.int64))
        assert again.index_ref.tolist() == got.index_ref.tolist()[:1]

# ----------------------------------------------------- the EDGE receiver


EDGE_ORACLE = ce.load('not_interacting')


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


class TestTheEdgeNegatedCounts:
    """The counted form is not the un-counted complement."""

    def test_it_is_the_counted_complement(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert se.not_interacting(r, 1, 1).size == 45
        assert se.not_interacting(r).size == 41

    def test_the_uncounted_form_partitions(self, edge_case):
        se, r = edge_case["se"], edge_case["r"]
        assert (se.interacting(r).size + se.not_interacting(r).size
                == se.inside(se).size)
