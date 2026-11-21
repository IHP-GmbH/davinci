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
"""``not`` -- the difference, spelled ``a - b``.

The interesting row of the case is the CONTAINED pair: subtracting a
shape strictly inside another leaves a polygon with a hole, which is
where the difference stops being a boolean over boxes and becomes a
question about how a hole is written.

THE EDGE ARM IS A DIFFERENT QUESTION WITH ITS OWN ORACLE. ``e - f`` on
two edge layers is the parts of ``e``'s edges that lie on NONE of
``f``'s -- KLayout 0.30.9's ``Edges#-``, measured on group 6's case
(``data/not/klayout_0_30_9_edges.json``). Each operand is WOUND on its
own first, so an argument edge that its own opposite twin cancelled
subtracts nothing; between the operands direction is not compared; and
the answer runs the receiver's way. ``test_cmd_and`` pins the shared
kernel facts; the tests here are the ones only a difference shows.
"""

import pytest

import _cmdbuilders as cb
import _cmdedgebool as cx
from test_cmd_and import kernel, kernel_edges, kernel_host, within  # noqa: F401 -- kernel_host: pytest fixture


ORACLE = cb.load('not')
VARIANTS = ORACLE["variants"]
EDGE_ORACLE = cx.load('not')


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
    """The stored answer, replayed in both containers."""

    def test_difference_matches(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a - b, VARIANTS["17/0"])
        assert got == want

    def test_the_named_alias_is_the_operator(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a.not_(b), VARIANTS["17/0"])
        assert got == want


class TestAlgebra:
    """Identities the winding formulation has to satisfy."""

    def test_subtracting_nothing_is_the_merge(self, case):
        a, b, _edges = case
        assert int((a - b.select([])).area().value) == \
            int((a | a).area().value)

    def test_subtracting_itself_leaves_nothing(self, case):
        a, _b, _edges = case
        assert (a - a).size == 0

    def test_a_contained_subtraction_leaves_a_hole(self, case):
        a, b, _edges = case
        ring = a.select([2]) - b.select([2])
        assert ring.size == 1
        # 20x20 outer minus 10x10 inner, in dbu^2.
        assert int(ring.area().value) == 400000000 - 100000000
        assert ring.holes().size == 1

    def test_it_is_not_commutative_where_the_operands_differ(self, case):
        a, b, _edges = case
        assert int((a - b).area().value) != int((b - a).area().value)

    def test_difference_and_intersection_partition_the_left(self, case):
        a, b, _edges = case
        whole = int((a | a).area().value)
        assert int((a - b).area().value) + int((a & b).area().value) == whole

    def test_an_overlapping_left_operand_is_merged_first(self, case):
        a, b, _edges = case
        # `selfoverlap-a1` and `-a2` overlap each other; without the
        # pre-merge the doubled winding would survive the subtraction.
        pair = a.select([5, 6])
        assert int((pair - b).area().value) == int((pair | pair).area().value)


class TestRefusals:
    """What the boolean will not do."""

    def test_it_refuses_a_mixed_pair(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            a - edges

    def test_an_edge_receiver_with_a_REGION_is_the_clip(self, case):
        """GROUP 14 IMPLEMENTED THIS, and it is not this command.

        The reference reads ``edges - region`` as CLIPPING each edge
        to the region and returning the pieces, which is a different
        machine from the polygon boolean -- so the dispatch is on BOTH
        operands and this pair no longer refuses.
        """
        a, _b, edges = case
        assert (edges - a).lay_type == "edge"


# ------------------------------------------------------ the EDGE receiver

@pytest.fixture(params=cx.CONTAINERS)
def edge_case(request, tmp_path):
    """Group 6's case in one container, opened, with its receivers.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.
    tmp_path : pathlib.Path
        The run's temporary directory.

    Returns
    -------
    dict
        From :func:`_cmdedgebool.receivers`.
    """
    return cx.receivers(EDGE_ORACLE,
                        cx.opened(EDGE_ORACLE, str(tmp_path), request.param))


@pytest.mark.parametrize("record", cx.answers(EDGE_ORACLE),
                         ids=lambda r: r["category"])
def test_the_edge_arm_matches_the_reference(edge_case, record):
    assert cx.edges_of(cx.call(record, edge_case)) == record["edges"]


class TestWhatADifferenceShows:
    """The cases where `not` says something `and` cannot."""

    def test_a_cancelled_wall_is_not_there_to_keep_either(self, edge_case):
        # THE `wall` GROUP. A's two abutting boxes wound their wall
        # away, so the difference is the boundary of the MERGED pair --
        # top and bottom JOINED across where the wall was -- with A's
        # right edge SPLIT around the part B covers.
        got = within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                     200000, 220000)
        assert got == [[200000, 0, 200000, 10000],
                       [200000, 10000, 220000, 10000],
                       [220000, 0, 200000, 0],
                       [220000, 2000, 220000, 0],
                       [220000, 10000, 220000, 8000]]

    def test_a_surviving_net_one_wall_is_subtracted(self, edge_case):
        # THE `three` GROUP: the wall A holds three times survives A's
        # winding, and B's edge on it takes it away.
        got = within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                     1200000, 1220000)
        assert [e for e in got if e[0] == e[2] == 1210000] == []
        # and from B's side the same wall covers B's left edge
        got = within(cx.edges_of(edge_case["be"] - edge_case["ae"]),
                     1200000, 1220000)
        assert got == []

    def test_an_anti_parallel_argument_still_subtracts(self, edge_case):
        # THE `abut` GROUP: B's left edge runs the other way along A's
        # right edge, and takes it away all the same.
        got = within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                     100000, 120000)
        assert got == [[100000, 0, 100000, 10000],
                       [100000, 10000, 110000, 10000],
                       [110000, 0, 100000, 0]]

    def test_the_argument_splits_an_edge_into_two(self, edge_case):
        # THE `inner` GROUP.
        got = within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                     700000, 720000)
        assert [705000, 0, 700000, 0] in got
        assert [720000, 0, 715000, 0] in got
        assert [720000, 0, 700000, 0] not in got

    def test_a_ring_written_twice_answers_once(self, edge_case):
        # THE `dup` GROUP: eight raw rows, three answers.
        got = within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                     300000, 310000)
        assert got == [[300000, 5000, 300000, 10000],
                       [300000, 10000, 310000, 10000],
                       [310000, 10000, 310000, 5000]]

    def test_a_lone_receiver_comes_back_whole(self, edge_case):
        assert len(within(cx.edges_of(edge_case["ae"] - edge_case["be"]),
                          1400000, 1410000)) == 4
        assert len(within(cx.edges_of(edge_case["be"] - edge_case["ae"]),
                          1500000, 1510000)) == 4

    def test_the_answer_runs_the_receivers_way(self, edge_case):
        got = within(cx.edges_of(edge_case["be"] - edge_case["ae"]),
                     100000, 120000)
        assert got == [[110000, 10000, 120000, 10000],
                       [120000, 0, 110000, 0],
                       [120000, 10000, 120000, 0]]

    def test_a_merge_of_the_edges_before_the_operator_changes_nothing(
            self, edge_case):
        ae, be = edge_case["ae"], edge_case["be"]
        want = cx.edges_of(ae - be)
        assert cx.edges_of(ae.merged() - be) == want
        assert cx.edges_of(ae - be.merged()) == want


@pytest.mark.usefixtures("kernel_host")
class TestTheKernel:
    """The difference over hand-written edges (asked of the - command, see test_cmd_and.kernel)."""

    def test_an_arguments_own_opposite_pair_subtracts_nothing(self):
        assert kernel("not", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((2, 0, 8, 0), (8, 0, 2, 0))) == [
                          (0, 0, 10, 0)]

    def test_a_receivers_own_opposite_pair_leaves_nothing(self):
        assert kernel("not", kernel_edges((0, 0, 10, 0), (10, 0, 0, 0)),
                      kernel_edges((0, 1, 10, 1))) == []

    def test_an_identical_opposite_argument_removes_all(self):
        assert kernel("not", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((10, 0, 0, 0))) == []

    def test_the_pieces_keep_the_receivers_direction(self):
        assert kernel("not", kernel_edges((10, 0, 0, 0)),
                      kernel_edges((2, 0, 4, 0))) == [(2, 0, 0, 0),
                                                      (10, 0, 4, 0)]

    def test_a_crossing_argument_removes_nothing(self):
        assert kernel("not", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((5, -5, 5, 5))) == [(0, 0, 10, 0)]

    def test_an_empty_operand_on_either_side(self):
        assert kernel("not", kernel_edges((0, 0, 10, 0)),
                      kernel_edges()) == [(0, 0, 10, 0)]
        assert kernel("not", kernel_edges(), kernel_edges((0, 0, 10, 0))) == []

    def test_a_degenerate_argument_removes_nothing(self):
        # The reference agrees here: `A - point` is A. The recorded
        # difference is on the other side, a degenerate RECEIVER, which
        # the reference keeps off the argument and drops on it and this
        # package drops either way.
        assert kernel("not", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((5, 0, 5, 0))) == [(0, 0, 10, 0)]
        assert kernel("not", kernel_edges((5, 1, 5, 1)),
                      kernel_edges((0, 0, 10, 0))) == []
