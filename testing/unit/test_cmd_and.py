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
"""``and`` -- the intersection, spelled ``a & b``.

``and`` is a Python reserved word, so the operator is the surface and
``and_`` is the named alias. The stored answer is KLayout 0.30.9's on
a case built for the boolean's own corner cases: a disjoint pair, an
overlapping pair, a contained pair, a pair that touches without
overlapping, and two rings of ONE operand that overlap each other --
which is where merged semantics decides the answer.

THE EDGE ARM IS A DIFFERENT QUESTION WITH ITS OWN ORACLE. ``e & f`` on
two edge layers is the parts of ``e``'s edges that are COINCIDENT with
``f``'s -- KLayout 0.30.9's ``Edges#&``, measured on group 6's case
(``data/and/klayout_0_30_9_edges.json``). Three facts decide it, each
pinned below by a test and not by prose: every operand is WOUND on its
own first, so two coincident opposite edges of one operand cancel and
neither reaches the operator; between the operands direction is not
compared; and the answer runs the first operand's way.
"""

import pytest

import _cmdbuilders as cb
import _cmdedgebool as cx


ORACLE = cb.load('and')
VARIANTS = ORACLE["variants"]
EDGE_ORACLE = cx.load('and')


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

    def test_intersection_matches(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a & b, VARIANTS["9/0"])
        assert got == want

    def test_the_named_alias_is_the_operator(self, case):
        a, b, _edges = case
        got, want = cb.agrees(a.and_(b), VARIANTS["9/0"])
        assert got == want


class TestAlgebra:
    """Identities the winding formulation has to satisfy."""

    def test_touching_shapes_have_no_intersection(self, case):
        a, b, _edges = case
        # `touch-a` and `touch-b` share an edge and no area.
        touch = (a.select([3]) & b.select([3]))
        assert touch.size == 0

    def test_a_disjoint_pair_intersects_in_nothing(self, case):
        a, b, _edges = case
        assert (a.select([0]) & b.select([0])).size == 0

    def test_it_is_commutative(self, case):
        a, b, _edges = case
        assert int((a & b).area().value) == int((b & a).area().value)

    def test_intersecting_with_itself_is_the_merge(self, case):
        a, _b, _edges = case
        assert int((a & a).area().value) == int((a | a).area().value)

    def test_the_result_is_inside_both_operands(self, case):
        a, b, _edges = case
        both = a & b
        assert int((both - a).area().value) == 0
        assert int((both - b).area().value) == 0

    def test_an_empty_operand_gives_an_empty_answer(self, case):
        a, b, _edges = case
        empty = b.select([])
        assert (a & empty).size == 0
        assert (empty & a).size == 0


class TestRefusals:
    """What the boolean will not do."""

    def test_it_refuses_a_mixed_pair(self, case):
        a, _b, edges = case
        with pytest.raises(TypeError, match="same type on both sides"):
            a & edges

    def test_an_edge_receiver_with_a_REGION_is_the_clip(self, case):
        """GROUP 14 IMPLEMENTED THIS, and it is not this command.

        The reference reads ``edges & region`` as CLIPPING each edge
        to the region and returning the pieces, which is a different
        machine from the polygon boolean -- so the dispatch is on BOTH
        operands and this pair no longer refuses.
        """
        a, _b, edges = case
        assert (edges & a).lay_type == "edge"


# ------------------------------------------------------ the EDGE receiver

def within(edges, lo, hi):
    """The edges of a sorted list whose x lies in one shape group.

    Parameters
    ----------
    edges : list of list
        ``[x1, y1, x2, y2]`` rows.
    lo, hi : int
        The group's x-range in dbu, inclusive.

    Returns
    -------
    list of list
        The rows with both endpoints inside the range.
    """
    return [e for e in edges if lo <= e[0] <= hi and lo <= e[2] <= hi]


def kernel_edges(*rows):
    """A bare edge payload, from ``(x1, y1, x2, y2)`` rows.

    Parameters
    ----------
    *rows : tuple of int
        The edges, in dbu.

    Returns
    -------
    davinci.arrays.EdgeArray
        int32 host columns, every edge owned by polygon 0.
    """
    import numpy as np
    from davinci.arrays import EdgeArray

    cols = np.asarray(list(rows), dtype=np.int64).reshape(-1, 4)
    return EdgeArray(np.zeros(len(rows), dtype=np.int64),
                     *(cols[:, k].astype(np.int32) for k in range(4)))


#: The layer the operands are built over (the ``kernel_host`` fixture).
_HOST = []


@pytest.fixture
def kernel_host(tmp_path):
    """A one-box layer the operand edge layers of :func:`kernel` are built over.

    Used by this module's and test_cmd_not's TestTheKernel, which import
    :func:`kernel`.
    """
    import _gdsgen as g
    import davinci

    path = tmp_path / "host.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, [(0, 0), (0, 5), (5, 5), (5, 0)]))))
    _HOST.append(davinci.Layout(str(path)).read_layer(1, 0))
    yield
    _HOST.pop()


def kernel(op, first, second):
    """One edge boolean asked of the COMMAND, as the sorted edge list the fixtures store.

    The operands become edge layers over the test's host layer, and the
    command (``&``, ``-`` or ``|``) answers.

    Parameters
    ----------
    op : str
        ``"and"``, ``"not"`` or ``"or"``.
    first, second : davinci.arrays.EdgeArray
        The operands.

    Returns
    -------
    list of tuple
        Sorted ``(x1, y1, x2, y2)``.
    """
    import numpy as np
    from davinci.layer import Layer

    a, b = (Layer.from_edge_array(_HOST[-1], arr) for arr in (first, second))  # loop-ok: two
    got = {"and": lambda: a & b, "not": lambda: a - b, "or": lambda: a | b}[op]().edge_array
    return sorted(zip(*(np.asarray(c).astype(np.int64).tolist() for c in (got.x1, got.y1, got.x2, got.y2))))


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


class TestEachOperandIsWoundFirst:
    """The cancellation, shown on the fixture and not asserted in prose."""

    def test_the_wall_of_two_abutting_rings_is_gone_before_the_and(
            self, edge_case):
        # THE `wall` GROUP. A is two abutting boxes, so its RAW edges
        # hold the wall x=210000 TWICE, opposite ways; B has an edge on
        # that wall. If the wall reached the operator it would be in
        # the answer. It is not: A's winding cancelled it. B's right
        # edge lies on A's outer edge, and that IS kept -- so the group
        # proves the operator ran and found nothing on the wall.
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     200000, 220000)
        assert [e for e in got if e[0] == e[2] == 210000] == []
        assert got == [[220000, 8000, 220000, 2000]]
        # and the raw receiver really did carry the wall twice
        raw = within(cx.edges_of(edge_case["ae"]), 200000, 220000)
        assert sorted(e for e in raw if e[0] == e[2] == 210000) == [
            [210000, 0, 210000, 10000], [210000, 10000, 210000, 0]]

    def test_three_coincident_edges_net_to_one_and_survive(self, edge_case):
        # THE `three` GROUP. The same wall, but A holds it three times
        # (+1, -1, +1): the net is one, the wall survives A's winding,
        # and B's edge on it is found -- in A's direction.
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     1200000, 1220000)
        assert [1210000, 10000, 1210000, 0] in got

    def test_the_region_merge_is_a_different_receiver(self, edge_case):
        # `a.merged().to_edges()` is the boundary of the merged REGION,
        # which has no wall however many times a raw ring repeats it.
        # The two receivers differ by exactly that one edge -- the
        # reference measured 21 against 20 -- which is why the edge
        # merge is idempotent under the operator and the region merge
        # is not the same thing at all.
        raw = cx.edges_of(edge_case["ae"] & edge_case["be"])
        clean = cx.edges_of(edge_case["am"] & edge_case["bm"])
        assert [e for e in raw if e not in clean] == [
            [1210000, 10000, 1210000, 0]]
        assert [e for e in clean if e not in raw] == []

    def test_a_merge_of_the_edges_before_the_operator_changes_nothing(
            self, edge_case):
        # A WINDING OF A WINDING IS THE WINDING. No command merges an
        # edge receiver for the caller; the caller who does anyway gets
        # the same answer, on either side.
        ae, be = edge_case["ae"], edge_case["be"]
        want = cx.edges_of(ae & be)
        assert cx.edges_of(ae.merged() & be) == want
        assert cx.edges_of(ae & be.merged()) == want
        assert cx.edges_of(ae.merged() & be.merged()) == want

    def test_a_ring_written_twice_answers_once(self, edge_case):
        # THE `dup` GROUP. A is the same box twice -- winding two on
        # every side -- and B shares three sides in part. Eight raw
        # rows in, three answers out, each once.
        assert len(within(cx.edges_of(edge_case["ae"]),
                          300000, 310000)) == 8
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     300000, 310000)
        assert got == [[300000, 0, 300000, 5000],
                       [310000, 0, 300000, 0],
                       [310000, 5000, 310000, 0]]


class TestBetweenTheOperands:
    """Direction is not compared, and the answer is the first's."""

    def test_an_anti_parallel_coincident_edge_is_found(self, edge_case):
        # THE `abut` GROUP. A's right edge runs down and B's left edge
        # runs up on the same line: coincident, and kept.
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     100000, 120000)
        assert got == [[110000, 10000, 110000, 0]]

    def test_the_answer_runs_the_first_operands_way(self, edge_case):
        # THE SAME WALL, THE OTHER ORDER: B's direction now.
        got = within(cx.edges_of(edge_case["be"] & edge_case["ae"]),
                     100000, 120000)
        assert got == [[110000, 0, 110000, 10000]]

    def test_two_abutting_argument_edges_cover_as_one(self, edge_case):
        # THE `chain` GROUP. A's bottom edge is covered by the top
        # edges of two ABUTTING B boxes; the answer is ONE edge, not
        # the two pieces the argument was written in.
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     800000, 820000)
        assert got == [[820000, 0, 800000, 0]]

    def test_an_edge_inside_another_is_the_inner_part(self, edge_case):
        # THE `inner` GROUP.
        got = within(cx.edges_of(edge_case["ae"] & edge_case["be"]),
                     700000, 720000)
        assert got == [[715000, 0, 705000, 0]]

    def test_crossing_touching_and_nested_edges_contribute_nothing(
            self, edge_case):
        got = cx.edges_of(edge_case["ae"] & edge_case["be"])
        assert within(got, 500000, 520000) == []      # cross
        assert within(got, 600000, 620000) == []      # corner
        assert within(got, 900000, 930000) == []      # gap, collinear
        assert within(got, 1300000, 1320000) == []    # nest
        assert within(got, 1400000, 1410000) == []    # A alone

    def test_the_owner_column_is_the_first_operands(self, edge_case):
        # The answer is parts of A's edges and nothing else, so the
        # ids count A's rows -- never zeroed the way `|` must. An edge
        # answer is its own owner, as every edge answer is (the clip,
        # to_edges): its ids count its own rows.
        import numpy as np

        got = edge_case["ae"] & edge_case["be"]
        ids = np.asarray(got.edge_array.poly_id)
        assert ids.tolist() == list(range(got.size))


class TestTheDeckShape:
    """DF.2a as the deck writes it, end to end."""

    def test_the_channel_width_edges_and_the_length_filter(self, edge_case):
        a, c = edge_case["a"], edge_case["c"]
        # The source/drain pieces are (a - c); the left piece's right
        # edge runs DOWN and the right piece's left edge runs UP, the
        # clockwise convention every stored ring is in, and the answer
        # keeps that -- it is parts of the receiver's edges.
        df2a = (a - c).to_edges() & (c & a).to_edges()
        assert cx.edges_of(df2a) == [[1603000, 10000, 1603000, 0],
                                     [1607000, 0, 1607000, 10000]]
        assert df2a.with_length(None, 0.22).size == 0
        assert df2a.with_length(10.0).size == 2
        assert df2a.lay_type == "edge"


@pytest.mark.usefixtures("kernel_host")
class TestTheKernel:
    """The operator over hand-written edges, both signs (asked of the command)."""

    def test_an_operands_own_opposite_pair_cancels(self):
        assert kernel("and", kernel_edges((0, 0, 10, 0), (10, 0, 0, 0)),
                      kernel_edges((0, 0, 10, 0))) == []
        assert kernel("and", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((0, 0, 10, 0), (10, 0, 0, 0))) == []

    def test_a_net_of_minus_two_is_covered_and_keeps_its_sign(self):
        assert kernel("and", kernel_edges((10, 0, 0, 0), (10, 0, 0, 0)),
                      kernel_edges((0, 0, 10, 0))) == [(10, 0, 0, 0)]

    def test_opposite_halves_stay_two_edges(self):
        assert kernel("and", kernel_edges((0, 0, 5, 0), (10, 0, 5, 0)),
                      kernel_edges((0, 0, 10, 0))) == [(0, 0, 5, 0),
                                                       (10, 0, 5, 0)]

    def test_a_reduced_direction_is_the_line_key(self):
        # (6, 3) and (8, 4) are both the line through the origin with
        # direction (2, 1); the answer is the overlap along it.
        assert kernel("and", kernel_edges((0, 0, 6, 3)),
                      kernel_edges((2, 1, 10, 5))) == [(2, 1, 6, 3)]

    def test_an_empty_operand_on_either_side(self):
        assert kernel("and", kernel_edges((0, 0, 10, 0)), kernel_edges()) == []
        assert kernel("and", kernel_edges(), kernel_edges((0, 0, 10, 0))) == []

    def test_a_degenerate_edge_contributes_nothing(self):
        # THE ONE RECORDED DIFFERENCE. The reference keeps a zero-length
        # edge lying on the other operand ((5,0;5,0) here); this package
        # drops it, exactly as `|` always has. No deck edge is
        # degenerate -- they are boundaries of merged polygons.
        assert kernel("and", kernel_edges((0, 0, 10, 0)),
                      kernel_edges((5, 0, 5, 0))) == []
        assert kernel("and", kernel_edges((5, 0, 5, 0)),
                      kernel_edges((0, 0, 10, 0))) == []
