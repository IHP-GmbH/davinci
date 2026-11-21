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
"""``not_covering`` -- ``covering``'s window, rejected instead of kept.

TWO VARIANT ROWS, ONE KERNEL. ``not_covering(L)`` and
``not_covering(L, N, N)`` are the census rows and they are the sealed
``covering`` predicate under a negated count window; the un-counted form
is the counted one at ``n_min = 1``, which the sibling measured and this
file inherits rather than re-derives.

TOUCH-ONLY IS NOT COVERING. ``TOUCHED`` below holds an argument row
against its right edge from OUTSIDE and is in this answer, which is what
makes ``covering`` not the dual of ``inside`` with the operands swapped.

THE COUNT IS OVER MERGED ARGUMENT POLYGONS, and ``TWO_ABUT`` is the case
that shows it: it encloses two ABUTTING argument rows that merge into
one ring, and the reference merges the argument whenever a count is
asked, so ``covering(o, 2, 2)`` drops it -- it scored one, not two --
and ``not_covering(o, 2, 2)`` keeps it beside ``ONE_IN``, which encloses
a single argument row and is absent from the un-counted answer. (The
stored answer was re-measured under merged semantics on 2026-09-16.)

THE NEGATION IS OF THE WINDOW, NOT OF THE PREDICATE. A row covering one
argument polygon is not covering TWO, so it is selected by
``not_covering(o, 2, 2)`` although it does cover something; that is the
same complement the interacting family takes and it is asserted below by
partitioning the anchor against ``covering`` at both arities.
"""

import pytest

import _cmdselects as cs
from davinci.layout import Layout

CMD = "not_covering"
ORACLE = cs.load(CMD)
ANSWERS = cs.answers(ORACLE)

# ``notcov``: one enclosed argument row, two enclosed, one touched from
# outside, and one subject with no argument anywhere near it.
ONE_IN = "0,0,10000,10000"
TWO_SEPARATE = "100000,0,110000,10000"
TOUCHED = "200000,0,210000,10000"
TWO_ABUT = "300000,0,320000,20000"
ALONE = "440000,0,444000,4000"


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


def _covering(stem, args, replays):
    """The SEALED positive sibling's answer, freshly read."""
    subject, argument = cs.operands(replays, cs.case_of(ORACLE, stem))
    return cs.boxes(subject.covering(argument, *args))


class TestTheStoredOracle:
    """(1) The committed fixture, and what it says the command answers."""

    def test_the_fixture_names_its_oracle(self):
        assert ORACLE["klayout"] == "0.30.9"

    def test_it_owns_the_two_not_covering_rows(self):
        assert ORACLE["vars"] == [7, 8]

    def test_every_variant_row_carries_a_measured_answer(self):
        assert {a["var"] for _, a in ANSWERS} == {7, 8}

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


class TestTheUncountedForm:
    """(2) VAR 7 -- what fails to cover, touch included."""

    def test_a_row_touched_from_outside_is_not_covering(self, replays):
        assert TOUCHED in _boxes("notcov", [], replays)

    def test_a_row_with_no_argument_near_it_is_not_covering(self, replays):
        assert ALONE in _boxes("notcov", [], replays)

    def test_a_row_enclosing_one_argument_row_is_covering(self, replays):
        assert ONE_IN not in _boxes("notcov", [], replays)

    def test_a_row_enclosing_two_separate_rows_is_covering(self, replays):
        assert TWO_SEPARATE not in _boxes("notcov", [], replays)

    def test_it_answers_two_of_the_five_anchors(self, replays):
        assert len(_boxes("notcov", [], replays)) == 2


class TestTheCountIsOverMergedRows:
    """(3) VAR 8 -- two abutting argument rows score one, not two."""

    def test_the_row_enclosing_two_abutting_rows_scores_one(self, replays):
        assert TWO_ABUT not in _covering("notcov", [2, 2], replays)
        assert TWO_ABUT in _covering("notcov", [1, 1], replays)

    def test_so_it_is_present_in_the_negated_window(self, replays):
        assert TWO_ABUT in _boxes("notcov", [2, 2], replays)

    def test_a_row_enclosing_one_is_present_in_it(self, replays):
        assert ONE_IN in _boxes("notcov", [2, 2], replays)

    def test_though_that_row_does_cover_something(self, replays):
        assert ONE_IN in _covering("notcov", [], replays)

    def test_it_answers_four_of_the_five_anchors(self, replays):
        assert len(_boxes("notcov", [2, 2], replays)) == 4

    def test_the_counted_answer_is_not_the_uncounted_one(self, replays):
        assert _boxes("notcov", [2, 2], replays) != \
            _boxes("notcov", [], replays)


class TestTheNegatedWindow:
    """(4) The two sides partition the anchor at both arities."""

    @pytest.mark.parametrize("args", [[], [2, 2]], ids=["bare", "n2_2"])
    def test_the_two_sides_partition_the_anchor(self, args, replays):
        case = cs.case_of(ORACLE, "notcov")
        negative = set(_boxes("notcov", args, replays))
        positive = set(_covering("notcov", args, replays))
        assert not negative & positive
        assert negative | positive == set(cs.expected_anchor(case))

    def test_the_uncounted_form_is_the_counted_one_at_min_one(self,
                                                              replays):
        assert _boxes("notcov", [], replays) == \
            _boxes("notcov", [1], replays)


class TestTheGuards:
    """(5) Every refusal this command owns, and none of them clamps."""

    def test_a_number_where_the_layer_belongs_refuses(self, replays):
        subject, _ = cs.operands(replays, cs.case_of(ORACLE, "notcov"))
        with pytest.raises(TypeError, match="polygon layer"):
            subject.not_covering(2)

    def test_a_text_argument_refuses(self, guards):
        layout = Layout(guards)
        subject = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            subject.not_covering(layout.read_labels(7, 0))

    def test_a_text_receiver_refuses(self, guards):
        layout = Layout(guards)
        argument = layout.read_layer(1, 0)
        with pytest.raises(TypeError):
            layout.read_labels(7, 0).not_covering(argument)

    def test_a_count_below_one_refuses(self, replays):
        with pytest.raises(ValueError, match="positive, non-zero"):
            _on("notcov", [0], replays)

    def test_three_counts_refuse(self, replays):
        with pytest.raises(TypeError, match="at most two counts"):
            _on("notcov", [1, 2, 3], replays)

    def test_an_open_upper_count_is_not_spelled_none(self, replays):
        with pytest.raises(TypeError, match="plain integer"):
            _on("notcov", [2, None], replays)

    def test_the_message_names_this_command(self, replays):
        with pytest.raises(ValueError, match="not_covering"):
            _on("notcov", [0], replays)


class TestAnEmptyOperand:
    """(6) Zero rows on either side, and the negation's asymmetry."""

    def test_an_empty_subject_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_subject")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 1
        got = subject.not_covering(argument)
        assert int(got.size) == 0 and got.lay_type == "polygon_ref"

    def test_an_empty_argument_keeps_every_row(self, replays):
        case = cs.case_of(ORACLE, "empty_arg")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 1 and int(argument.size) == 0
        assert int(subject.not_covering(argument).size) == 1

    def test_both_empty_selects_nothing(self, replays):
        case = cs.case_of(ORACLE, "empty_both")
        subject, argument = cs.operands(replays, case)
        assert int(subject.size) == 0 and int(argument.size) == 0
        assert int(subject.not_covering(argument).size) == 0


class TestTheReferenceContract:
    """(7) What comes back: a reference over the receiver's own rows."""

    @staticmethod
    def _pair(replays):
        """The subject and its selection."""
        subject, argument = cs.operands(replays, cs.case_of(ORACLE, "notcov"))
        return subject, subject.not_covering(argument)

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

    ``edges.not_covering(region)`` answers *"Requires input of the same kind"*
    and ``edges.not_covering(edges)`` *"Requires a polygon layer"* -- this is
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
            layers["se"].not_covering(layers["r"])
        with pytest.raises(TypeError):
            layers["se"].not_covering(layers["ee"])
