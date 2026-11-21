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
"""Two-layer checks of an EDGE receiver against an EDGE partner on the C++ route.

``separation``, ``overlap``, ``enclosing`` and ``enclosed`` of one edge
collection against another (``bridge::edge_sets_two_layer_pairs``). The
oracle is KLayout 0.30.9's own ``Edges`` checks of the same collections,
pair for pair, receiver edge first, on collections built to disagree with
a naive reading:

* edges cut in two, listed twice, overlapping, or reversed over part of
  their length -- on the receiver, on the partner, on both. The reference
  reads both sides as merged edges (each line's signed cover), so a split
  edge pairs as one and an edge and its reverse cancel where they overlap;
* random collections on shared horizontal, vertical, 45-degree and 1:2
  lines, in every metric, with and without ``whole_edges``, and under an
  angle limit;
* the same collection in another row order (the route groups nearby edges
  into kernel bodies as they come; no pair may depend on it), and edges far
  apart next to long ones.
"""

import random

import numpy as np
import pytest

import davinci
from _frozen import Frozen
from _routecheck import pinned_routes
from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ checks have no device path.
pytestmark = pytest.mark.host
# The confirmed half ties, and the refusal, frozen
# (data/frozen/test_cpproute_edgechecks.json, see _frozen).
FROZEN = Frozen(__file__)

#: Our command -> the reference's Edges method.
_CHECKS = (("enclosed", "inside_check"), ("enclosing", "enclosing_check"),
           ("overlap", "overlap_check"), ("separation", "separation_check"))
_METRICS = (("euclidean", "Euclidian"), ("projection", "Projection"), ("square", "Square"))

_UP = (150, -20, 0, -20)
_DOWN = (0, 20, 150, 20)

#: (id, receiver rows, partner rows), product direction (interior to the right).
_COVER_CASES = [
    ("receiver-twice", [(0, 0, 100, 0), (0, 0, 100, 0)], [_UP, _DOWN]),
    ("receiver-split", [(0, 0, 50, 0), (50, 0, 100, 0)], [_UP, _DOWN]),
    ("receiver-overlap", [(0, 0, 70, 0), (30, 0, 100, 0)], [_UP, _DOWN]),
    ("receiver-reversed-part", [(0, 0, 100, 0), (150, 0, 50, 0)], [_UP, _DOWN]),
    ("receiver-cancelled", [(0, 0, 100, 0), (100, 0, 0, 0)], [_UP, _DOWN]),
    ("partner-twice", [(0, 0, 100, 0), (100, 10, 0, 10)], [_UP, _UP, _DOWN]),
    ("partner-split", [(0, 0, 100, 0), (100, 10, 0, 10)], [(150, -20, 70, -20), (70, -20, 0, -20), _DOWN]),
    ("partner-reversed-part", [(0, 0, 100, 0), (100, 10, 0, 10)], [_UP, (0, -20, 100, -20), _DOWN]),
    ("both-split", [(0, 0, 50, 0), (50, 0, 100, 0), (100, 10, 0, 10)],
     [(150, -20, 70, -20), (70, -20, 0, -20), (0, 20, 60, 20), (60, 20, 150, 20)]),
    ("sloped-split", [(0, 0, 40, 40), (40, 40, 100, 100), (100, 120, 0, 20)],
     [(120, 100, 20, 0), (20, 0, 10, -10), (-20, 20, 80, 120)]),
    ("vertical-mixed", [(0, 0, 0, 100), (0, 100, 0, 50), (0, 100, 0, 200)],
     [(-20, 200, -20, 0), (20, 0, 20, 120), (20, 120, 20, 200)]),
    ("touching-ends", [(0, 0, 100, 0)], [(100, 0, 200, 0), (100, 0, 100, 50), (130, 20, 100, 0)]),
    ("crossing", [(0, 0, 100, 0), (50, -50, 50, 50)], [(100, 10, 0, -10), (40, 60, 60, -60)]),
]

#: The lines the random collections live on: a direction and a base point.
_LINES = [((1, 0), (0, y)) for y in (0, 10, 25, 40)] + \
         [((0, 1), (x, 0)) for x in (0, 15, 30)] + \
         [((1, 1), (0, 0)), ((1, 1), (20, 0)), ((1, -1), (0, 200)), ((2, 1), (0, 5))]


def _random_rows(rnd, n):
    """``n`` random edges on :data:`_LINES`, either way, never of zero length."""
    rows = []
    for _ in range(n):  # loop-ok: fixture
        (ux, uy), (bx, by) = rnd.choice(_LINES)
        t0 = rnd.randint(-5, 120)
        t1 = t0 + rnd.randint(1, 60)
        if rnd.random() < 0.5:
            t0, t1 = t1, t0
        rows.append((bx + ux * t0, by + uy * t0, bx + ux * t1, by + uy * t1))
    return rows


def _random_field(seed):
    """``(id, receiver rows, partner rows)``: 50 random edges per side."""
    rnd = random.Random(seed)
    receiver = _random_rows(rnd, 50)
    return f"random{seed}", receiver, _random_rows(rnd, 50)


_FIELDS = [_random_field(seed) for seed in (1, 2, 3, 4)]  # loop-ok: fixture


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's settings afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture(scope="module")
def _one_box(tmp_path_factory):
    """A layout of one box on 1/0 (dbu 0.001)."""
    import _gdsgen as g
    import _layoutgen

    path = str(tmp_path_factory.mktemp("edgechecks") / "one.gds")
    ring = [(0, 0), (100, 0), (100, 100), (0, 100)]
    return _layoutgen.write(path, g.library(g.structure("TOP", g.boundary(1, 0, ring))))


@pytest.fixture(scope="module")
def _like(_one_box):
    """A registered edge layer to build edge collections like."""
    return davinci.Layout(_one_box).read_layer(1, 0).to_edges()


def _layer(like, rows):
    """An edge layer over ``rows`` (product direction)."""
    return cpproute._edge_layer(like, np.array(rows, np.int64).reshape(-1, 4))


def _ordered_pairs(layer):
    """An edge-pair layer as sorted ``(first edge, second edge)`` rows."""
    ep = layer.edge_pair_array
    cols = [c.tolist() for c in (ep.a_x1, ep.a_y1, ep.a_x2, ep.a_y2,  # loop-ok: eight
                                 ep.b_x1, ep.b_y1, ep.b_x2, ep.b_y2)]
    return sorted((r[:4], r[4:]) for r in zip(*cols))  # loop-ok: rows


def _klayout(check, a, b, d, whole, metric, angle=None):
    """KLayout 0.30.9's answer for the same two collections."""
    import klayout.db as kdb

    ea, eb = kdb.Edges(), kdb.Edges()
    for r in a:  # loop-ok: fixture
        ea.insert(kdb.Edge(*r))
    for r in b:  # loop-ok: fixture
        eb.insert(kdb.Edge(*r))
    method = getattr(ea, check)
    if angle is None:
        got = method(eb, d, whole, getattr(kdb.Metrics, metric))
    else:
        got = method(eb, d, whole, getattr(kdb.Metrics, metric), angle)
    return sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                   (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))
                  for p in got.each())  # loop-ok: rows


def _ours(like, command, a, b, d, whole, metric, angle=None):
    """The route's answer, and how many calls it routed and handed back."""
    options = [getattr(davinci, metric)]
    if whole:
        options.append(davinci.whole_edges)
    kwargs = {} if angle is None else {"angle_limit": angle}
    before = cpproute.route_counts()
    got = getattr(_layer(like, a), command)(_layer(like, b), d / 1000.0, *options, **kwargs)
    after = cpproute.route_counts()
    grew = [sum(after[k].values()) - sum(before[k].values()) for k in ("cpp", "fallback")]  # loop-ok: two
    return _ordered_pairs(got), grew


def _exact_half_ties(request, command, metric, have, ref):
    """Whether every pair where the route and the reference differ is an exact half tie.

    KNOWN DIFFERENCE: a marker end whose exact position lies on a half
    unit is rounded half away from its edge's start, exactly, where the
    reference's double arithmetic can land one unit off. Each differing
    route pair must be one unit from a reference pair in one coordinate,
    and must be one of the pairs frozen per form (answered on the two
    merged pieces alone, which need no merging).
    """
    ours, theirs = sorted(set(have) - set(ref)), sorted(set(ref) - set(have))
    if len(ours) != len(theirs):
        return False
    for mine, other in zip(ours, theirs):  # loop-ok: the few differing pairs
        flat_mine, flat_other = mine[0] + mine[1], other[0] + other[1]
        steps = [abs(p - q) for p, q in zip(flat_mine, flat_other)]  # loop-ok: eight
        if sorted(steps) != [0] * 7 + [1]:
            return False
    got, want = FROZEN.expect(request, ours, f"{command}-{metric}")
    return got == want


def _compare_everything(like, a, b, d=30, ties=None, request=None):
    """Every check, metric and whole_edges form against KLayout; the pairs seen.

    ``ties``, a list, collects the forms that differed only by exact half
    ties (:func:`_exact_half_ties`, which needs the test's ``request``);
    without it any difference fails.
    """
    seen = 0
    for command, check in _CHECKS:  # loop-ok: four
        for ours, theirs in _METRICS:  # loop-ok: three
            for whole in (False, True):  # loop-ok: two
                have, (routed, fell) = _ours(like, command, a, b, d, whole, ours)
                assert (routed, fell) == (1, 0), (command, ours, whole)
                ref = _klayout(check, a, b, d, whole, theirs)
                if have != ref and ties is not None and not whole \
                        and _exact_half_ties(request, command, ours, have, ref):
                    ties.append((command, ours))
                    continue
                assert have == ref, (command, ours, whole)
                seen += len(have)
    return seen


# EVERY ROUTE (this class and the two below): they read operands built on
# the session's own route before they pin theirs, so each route session
# runs them.
class TestTheReferenceReadsBothSidesMerged:
    """Split, repeated and reversed edges on either side: the reference's pairs."""

    @pytest.mark.parametrize("case", [c[0] for c in _COVER_CASES])
    def test_every_check_is_klayouts(self, _like, case):
        _name, a, b = next(c for c in _COVER_CASES if c[0] == case)
        seen = _compare_everything(_like, a, b)
        # a receiver cancelled by its own reverse has no edge left to pair
        assert seen == 0 if case == "receiver-cancelled" else seen > 0


class TestRandomCollections:
    """Random edges on shared lines, both sides: the reference's pairs."""

    @pytest.mark.parametrize("case", [c[0] for c in _FIELDS])
    def test_every_check_is_klayouts(self, request, _like, case):
        """KLayout's pairs, but for exact half ties, frozen (random3 has some)."""
        _name, a, b = next(c for c in _FIELDS if c[0] == case)
        ties = []
        assert _compare_everything(_like, a, b, ties=ties, request=request) > 100
        if case == "random3":
            assert ties, "random3's half ties are the test of the tie rule"

    @pytest.mark.parametrize("angle", [45, 135, 180])
    def test_an_angle_limit_is_klayouts(self, _like, angle):
        _name, a, b = _FIELDS[0]
        for command, check in _CHECKS:  # loop-ok: four
            have, _ = _ours(_like, command, a, b, 30, False, "euclidean", angle)
            assert have == _klayout(check, a, b, 30, False, "Euclidian", angle), command

    def test_the_row_order_changes_nothing(self, _like):
        """Bodies are formed in row order; shuffled rows answer the same pairs."""
        _name, a, b = _FIELDS[1]
        rnd = random.Random(7)
        sa, sb = a[:], b[:]
        rnd.shuffle(sa)
        rnd.shuffle(sb)
        for command, _check in _CHECKS:  # loop-ok: four
            want, _ = _ours(_like, command, a, b, 30, False, "euclidean")
            have, _ = _ours(_like, command, sa, sb, 30, False, "euclidean")
            assert have == want and want, command

    def test_long_edges_beside_far_small_ones(self, _like):
        """Small edges far apart, then long ones: bodies stay near their members."""
        a = [(1000 * i, 0, 1000 * i + 10, 0) for i in range(40)]  # loop-ok: fixture
        a += [(0, 500, 40000, 500), (40000, 520, 0, 520)]
        b = [(1000 * i + 10, -20, 1000 * i, -20) for i in range(0, 40, 3)]  # loop-ok: fixture
        b += [(5000, 480, 0, 480), (20000, 540, 30000, 540)]
        assert _compare_everything(_like, a, b) > 10


class TestKnownDifferences:
    """What the distance kernels answer differently, pinned so a change shows."""

    def test_a_cut_at_two_crossing_sloped_edges_is_exact(self, _like):
        """The route reproduces the rounded crossing of two sloped edges.

        Two sloped edges crossing at (13977.78, 1111.11): the receiver's
        near part ends at the rounded crossing, (13978, 1111) in the
        reference. The native endpoint composition combines disk roots
        before clipping to the carrier edge.
        """
        a, b = [(13600, 3000, 14200, 0)], [(13700, 0, 14400, 2800)]
        ref = _klayout("separation_check", a, b, 600, False, "Euclidian")
        assert ((13703, 2486, 13978, 1111), (13978, 1111, 14318, 2471)) in ref
        have, _ = _ours(_like, "separation", a, b, 600, False, "euclidean")
        assert have == ref

    def test_projection_at_a_near_perpendicular_crossing_edges(self, _like):
        """KNOWN DIFFERENCE of the C++ kernels (pre-existing; polygon form below).

        A receiver of slope 1/1000 crossed by a vertical partner within the
        rule, projection metric: the reference answers the zero-length
        receiver piece at the crossing, (30, 0)-(30, 0);
        the kernels answer the receiver's whole stretch to its end,
        (30, 0)-(0, 0) -- wrong by up to the rule. The markers touch, so a
        distance rule's interaction gate does not see it; an axis-parallel
        receiver does not reach it. The euclidean metric agrees everywhere.
        The test fails when either side changes.
        """
        a, b = [(1000, 1, 0, 0)], [(30, -3, 30, 31)]
        partner = (30, -3, 30, 0)
        ref = _klayout("separation_check", a, b, 30, False, "Projection")
        assert ref == [((30, 0, 30, 0), partner)]
        have, _ = _ours(_like, "separation", a, b, 30, False, "projection")
        assert have == [((30, 0, 0, 0), partner)]
        euclid = _klayout("separation_check", a, b, 30, False, "Euclidian")
        assert _ours(_like, "separation", a, b, 30, False, "euclidean")[0] == euclid

    @pytest.mark.parametrize("command, receiver, want_kernels", [
        ("separation", [(0, 0), (1000, 1), (1000, 200), (0, 200)], (30, 0, 0, 0)),
        ("enclosing", [(0, 0), (1000, 1), (1000, -200), (0, -200)], (0, 0, 30, 0)),
    ])
    def test_projection_at_a_near_perpendicular_crossing_polygons(self, tmp_path, command, receiver, want_kernels):
        """The same kernel difference in a polygon check (pre-existing, not of the edge route)."""
        import _gdsgen as g
        import _layoutgen
        import klayout.db as kdb

        partner = [(30, -3), (300, -3), (300, 31), (30, 31)]
        path = _layoutgen.write(str(tmp_path / "cross.gds"), g.library(g.structure(
            "TOP", g.boundary(1, 0, receiver) + g.boundary(2, 0, partner))))
        ly = kdb.Layout()
        ly.read(path)
        ka, kb = (kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(n, 0))) for n in (1, 2))  # loop-ok: two
        ref = sorted(((p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
                      (p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))
                     for p in getattr(ka, command + "_check")(kb, 30, False, kdb.Metrics.Projection).each())
        assert ref == [((30, 0, 30, 0), (30, -3, 30, 0))]
        lay = davinci.Layout(path)
        got = _ordered_pairs(getattr(lay.read_layer(1, 0), command)(
            lay.read_layer(2, 0), 0.03, davinci.projection))
        assert got == [(want_kernels, (30, -3, 30, 0))]

    def test_near_collinear_edges_are_not_merged(self, _like):
        """KNOWN DIFFERENCE of the route: it is exact.

        The reference merges edges that lie within rounding of one line as
        collinear: (0,0)-(1000,1) is absorbed into (0,0)-(1998,2), whose
        direction is (999,1), and nothing pairs. Exactly, the two are
        different lines, and the (1000,1) edge keeps its collinear touch
        with the partner -- the pair the reference itself answers for that
        edge alone.
        """
        a, b = [(0, 0, 1998, 2), (0, 0, 1000, 1)], [(2000, 2, 1000, 1)]
        touch = [((970, 1, 1000, 1), (1030, 1, 1000, 1))]
        assert _klayout("separation_check", a, b, 30, False, "Euclidian") == []
        assert _klayout("separation_check", a[1:], b, 30, False, "Euclidian") == touch
        assert _ours(_like, "separation", a, b, 30, False, "euclidean")[0] == touch

    @pytest.mark.parametrize("receiver, partner, reference", [
        ([(0, 0, 0, 0)], [(10, 0, 10, 20)], [((0, 0, 0, 0), (10, 0, 10, 20))]),
        ([(0, 0, 50, 0)], [(20, 10, 20, 10)], [((0, 0, 48, 0), (20, 10, 20, 10))]),
    ])
    def test_an_isolated_zero_length_edge_is_checked(self, _like, receiver, partner, reference):
        """Lone points reach the scanner and match the reference answers."""
        assert _klayout("separation_check", receiver, partner, 30, False, "Euclidian") == reference
        assert _ours(_like, "separation", receiver, partner, 30, False, "euclidean")[0] == reference

    @pytest.mark.parametrize("receiver, partner", [
        ([(0, 0, 100, 0), (40, 0, 40, 0)], [(60, 10, 60, 30)]),
        ([(0, 0, 100, 0)], [(0, 10, 100, 10), (40, 10, 40, 10)]),
    ])
    def test_a_zero_length_edge_on_an_edge_is_merged_away(self, _like, receiver, partner):
        """A zero-length edge lying on another edge disappears in the merge: the route is the
        reference's."""
        ref = _klayout("separation_check", receiver, partner, 30, False, "Euclidian")
        assert ref == []
        assert _ours(_like, "separation", receiver, partner, 30, False, "euclidean")[0] == ref


class TestWhatIsNotRouted:
    """An edge receiver against polygons is refused."""

    @pytest.mark.parametrize("route", pinned_routes("cpp"))
    def test_a_polygon_partner_is_refused_alike(self, request, _one_box, route):
        polygons = davinci.Layout(_one_box).read_layer(1, 0)
        with pytest.raises(TypeError) as caught:
            polygons.to_edges().enclosed(polygons, 0.03)
        # the frozen message is the refusal
        got, want = FROZEN.expect(request, str(caught.value), route=route)
        assert got == want
