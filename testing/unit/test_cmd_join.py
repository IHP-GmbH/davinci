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
"""``join`` -- rows concatenated, and deliberately NOT merged.

``join`` is the command the reference contrasts with ``or`` in as many
words: ``Region#+`` "usually creates unmerged regions and polygons may
overlap", where ``|`` merges. So the two answers stored here differ,
and the interesting assertion is not that the area is right -- both
give the same covered ground -- but that the ROW COUNT is the sum of
the two inputs and nothing was deduplicated.
"""

import pytest

import davinci

import _cmdbuilders as cb


ORACLE = cb.load('join')
VARIANTS = ORACLE["variants"]


@pytest.fixture(params=cb.CONTAINERS)
def case(request, tmp_path):
    """The case in one container, opened, with its three receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    tuple
        ``(a, b, edges)``.
    """
    layout = cb.opened(ORACLE, str(tmp_path), request.param)
    return cb.receivers(ORACLE, layout)


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_polygon_join_matches(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a.join(b), VARIANTS["3/0"])
        assert got == want

    def test_edge_join_matches(self, case):
        _a, b, edges = case
        got, want = cb.agrees(edges.join(b.to_edges()), VARIANTS["4/0"],
                              edges=True)
        assert got == want


class TestConcatenation:
    """What separates `join` from `or`."""

    def test_rows_are_the_sum_of_both_inputs(self, case):
        a, b, _edges = case
        assert a.join(b).size == a.size + b.size

    def test_joining_a_layer_with_itself_doubles_it(self, case):
        a, _b, _edges = case
        assert a.join(a).size == 2 * a.size

    def test_the_result_is_not_merged(self, case):
        a, b, _edges = case
        # `or` merges and `join` does not, so on operands that overlap
        # the two disagree about the count while covering one ground.
        assert a.join(b).size > (a | b).size

    def test_a_reference_operand_stays_whole(self, case):
        a, b, _edges = case
        rows = list(range(0, a.size, 2))
        assert a.select(rows).join(b).size == len(rows) + b.size

    def test_two_disjoint_references_stay_a_reference(self, case):
        a, _b, _edges = case
        left, right = a.select([0, 1]), a.select([2, 3])
        joined = left.join(right)
        assert joined.is_ref
        assert joined.index_ref.tolist() == [0, 1, 2, 3]

    def test_two_overlapping_references_materialise(self, case):
        a, _b, _edges = case
        # The fast path would answer ONCE for a row both sides name,
        # and `join` must answer twice -- so it is not taken.
        joined = a.select([0, 1]).join(a.select([1, 2]))
        assert not joined.is_ref
        assert joined.size == 4


class TestRefusals:
    """What `join` will not do."""

    def test_a_polygon_layer_refuses_an_edge_argument(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            a.join(edges)

    def test_an_edge_layer_refuses_a_polygon_argument(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            edges.join(a)

    def test_it_refuses_anything_that_is_not_a_layer(self, case):
        a, _b, _edges = case
        with pytest.raises(TypeError, match="needs a Layer"):
            a.join(object())


class TestTheEdgePairThirdKind:
    """`join` on a check's answer, and the `+` the decks spell it with.

    Added 2026-09-04 from the GF180 regression. A rule that must clear
    several partners is written upstream as
    `l1 = a.separation(x); l1 += a.separation(y)`, so the operand of
    that `+=` is an edge PAIR layer -- and `join` took polygons and
    edges only, while `+` was not a Layer operator at all. 31 such
    sites are live in that deck; each one ended its whole table.
    """

    def test_two_check_answers_concatenate(self, case):
        a, b, _edges = case
        one = a.space(0.001, metric=davinci.euclidean)
        two = a.separation(b, 0.001, metric=davinci.euclidean)
        joined = one.join(two)
        assert joined.lay_type == "edge_pair"
        assert joined.size == one.size + two.size

    def test_the_plus_operator_is_the_same_command(self, case):
        a, b, _edges = case
        one = a.space(0.001, metric=davinci.euclidean)
        two = a.separation(b, 0.001, metric=davinci.euclidean)
        assert (one + two).size == one.join(two).size

    def test_it_joins_polygons_and_edges_too(self, case):
        a, b, edges = case
        assert (a + b).size == a.join(b).size
        assert (edges + b.to_edges()).size == edges.join(b.to_edges()).size

    def test_a_symmetric_half_does_not_promote_the_other(self, case):
        """`space` pairs are commutable and `separation` pairs are not.

        Joining the two must carry each side's own answer.
        """
        a, b, _edges = case
        one = a.space(0.001, metric=davinci.euclidean)
        two = a.separation(b, 0.001, metric=davinci.euclidean)
        flags = one.join(two).edge_pair_array.symmetric
        if one.size and two.size:
            assert flags is not None
            assert int(flags[:one.size].sum()) == one.size
            assert int(flags[one.size:].sum()) == 0

    def test_the_plus_refuses_a_mixed_pair(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            a + edges
