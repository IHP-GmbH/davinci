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
"""``width`` -- edges of ONE polygon facing each other closer than the value.

Every stored answer is KLayout 0.30.9's, on both containers, and the
kernel behind it is exact integer arithmetic: the parallel-edge compare
is the reference's own ROUNDED distance (``4 x**2 >= (2 r - 1)**2 L**2``),
the angle criterion a cosine compared as a fraction, the near part a
rational interval. Width is the reference's SINGLE-POLYGON check: two
polygons never pair, and its result is a raw container that keeps the
two degenerate markers a pinch vertex makes.
"""

import davinci
import pytest

import _cmdpairs as cp
import _zerodistance as zdm


ORACLE = cp.load("width")


@pytest.fixture(scope="module", params=cp.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, with its four receivers."""
    root = tmp_path_factory.mktemp("g7" + request.param)
    return cp.receivers(ORACLE, cp.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", cp.answers(ORACLE), ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    got = cp.pairs_of(cp.call(record, case), record["unordered"])
    assert got == record["pairs"], (
        f"{record[chr(99)+chr(97)+chr(116)+chr(101)+chr(103)+chr(111)+chr(114)+chr(121)]}: {len(got)} pairs against {record[chr(99)+chr(111)+chr(117)+chr(110)+chr(116)]}")


class TestTheWires:
    """The first block: 0.4, 0.6 and exactly 0.5 wide."""

    def test_only_the_narrow_wire_violates(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].width(0.5)), "wires")
        assert len(rows) == 1
        assert rows[0][1] in (0, 400) and rows[0][6] in (0, 400)

    def test_the_tie_is_no_violation(self, case):
        assert cp.block_count(case["a"].width(0.4), "wires") == 0

    def test_every_pair_is_symmetric(self, case):
        array = case["a"].width(0.5).edge_pair_array
        assert bool(array.symmetric.all())

    def test_whole_edges_reports_the_full_edges(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].width(0.5, davinci.whole_edges)), "wires")
        assert rows == [[2000, 0, 0, 0, "|", 0, 400, 2000, 400]]

    def test_the_edge_receiver_answers_asymmetric_pairs(self, case):
        got = case["ae"].width(0.5)
        assert got.lay_type == "edge_pair"
        assert not bool(got.edge_pair_array.symmetric.any())


class TestTheCorner:
    """An L with a concave right angle, and an acute triangle."""

    def test_the_angle_limit_admits_the_right_angle(self, case):
        at_90 = cp.block_count(case["a"].width(0.5), "corner")
        at_180 = cp.block_count(case["a"].width(0.5, davinci.angle_limit(180)), "corner")
        assert at_180 > at_90

    def test_the_keyword_spelling_is_the_marker(self, case):
        assert cp.pairs_of(case["a"].width(0.5, angle_limit=180)) == \
            cp.pairs_of(case["a"].width(0.5, davinci.angle_limit(180)))


def _stub(layer):
    """The pairs of the 300 x 400 stub: its vertical sides project 400 on
    each other, its horizontal sides 300."""
    return [r for r in cp.in_block(cp.pairs_of(layer), "proj") if r[1] >= 4000]


class TestTheProjectionWindow:
    """``projection_limits`` on a 300 x 400 stub."""

    def test_the_lower_bound_drops_the_short_projection(self, case):
        assert len(_stub(case["a"].width(0.5))) == 2
        one = _stub(case["a"].width(0.5, davinci.projection_limits(0.35, None)))
        assert one == [[140000, 4000, 140000, 4400, "|", 140300, 4400, 140300, 4000]]
        assert _stub(case["a"].width(0.5, davinci.projection_limits(0.45, None))) == []

    def test_the_upper_bound_is_exclusive(self, case):
        assert len(_stub(case["a"].width(0.5, davinci.projection_limits(None, 0.4)))) == 1
        assert len(_stub(case["a"].width(0.5, davinci.projection_limits(None, 0.401)))) == 2
        assert len(_stub(case["a"].width(0.5, davinci.projection_limits(0.0, 0.3)))) == 0

    def test_the_range_spelling(self, case):
        assert cp.pairs_of(case["a"].width(0.5, davinci.projection_limits((0.35, None)))) == \
            cp.pairs_of(case["a"].width(0.5, projection_limits=(0.35, None)))


@pytest.fixture(scope="module")
def zd(tmp_path_factory):
    """Every zero-distance scene, written once and read by both engines."""
    return zdm.scenes(tmp_path_factory.mktemp("zd"))


# INSIDE the kissing pair: one polygon touching itself at (1000, 1000),
# where the inner sides meet end to end along both axes (KLayout 0.30.9).
KISS = [((500, 1000, 1000, 1000), (1500, 1000, 1000, 1000)),
        ((1000, 1000, 1000, 500), (1000, 1000, 1000, 1500))]

# A notch whose two sides close to the point (1000, 500): inside, that
# point is a DEGENERATE edge paired with itself (KLayout 0.30.9).
POINT = [((1000, 500, 1000, 500), (1000, 500, 1000, 500))]


class TestTheZeroDistanceModes:
    """The modes inside a polygon, through the command, against KLayout."""

    def test_a_degenerate_edge_against_itself_needs_always(self, zd):
        notch = zd["one"]["notch"]
        assert notch.ask("width", "never") == []
        assert notch.ask("width", "overlapping") == []
        assert notch.ask("width", "touching") == []
        assert notch.ask("width", "collinear_touching") == []
        assert notch.ask("width", "always") == POINT

    def test_the_kissing_pair_inside(self, zd):
        kiss = zd["one"]["kiss"]
        assert kiss.ask("width", "never") == []
        assert kiss.ask("width", "overlapping") == []
        assert kiss.ask("width", "touching") == KISS
        assert kiss.ask("width", "collinear_touching") == KISS
        assert kiss.ask("width", "always") == KISS

    def test_the_literals_are_klayouts(self, zd):
        for word in zdm.MODES:                       # loop-ok: modes
            for name in ("notch", "kiss"):           # loop-ok: scenes
                assert zd["one"][name].ask("width", word) == \
                    zd["one"][name].reference("width", word)

    @pytest.mark.parametrize("word", list(zdm.MODES))
    @pytest.mark.parametrize("scene", sorted(zdm.ONE_LAYER))
    def test_every_scene_matches_klayout(self, zd, scene, word):
        got = zd["one"][scene].ask("width", word)
        assert got == zd["one"][scene].reference("width", word)


class TestTheNegativeOutput:
    """``negative`` answers what the check did NOT find.

    The parts of the subject region's own edges no marker covers, each
    as a degenerate pair carrying the edge and its reverse -- the
    reference's own shape for it (``put_negative``,
    ``dbRegionCheckUtils.h:299``). The expression form reaches the same
    machinery through ``drc(width >= v)``, where this group's own
    oracle pins it; the numbers below are KLayout 0.30.9's answer for
    the DIRECT spelling on this corpus, measured once with the KLayout
    binary, because the width corpus's committed fixture belongs to the
    positive check.
    """

    def test_the_wires_block_is_the_two_wires_that_pass(self, case):
        rows = cp.in_block(
            cp.pairs_of(case["a"].width(0.5, davinci.negative)), "wires")
        assert rows == [
            [0, 1000, 0, 1600, "/", 0, 1600, 0, 1000],
            [0, 1600, 2000, 1600, "/", 2000, 1600, 0, 1600],
            [0, 2000, 0, 2500, "/", 0, 2500, 0, 2000],
            [0, 2500, 2000, 2500, "/", 2000, 2500, 0, 2500],
            [2000, 1000, 0, 1000, "/", 0, 1000, 2000, 1000],
            [2000, 1600, 2000, 1000, "/", 2000, 1000, 2000, 1600],
            [2000, 2000, 0, 2000, "/", 0, 2000, 2000, 2000],
            [2000, 2500, 2000, 2000, "/", 2000, 2000, 2000, 2500],
        ]

    def test_the_narrow_wire_is_cancelled_WHOLE(self, case):
        """Not one of the 0.4 wire's four edges survives, ends included.

        Its two long edges are covered by the violation, which is
        ordinary. Its two SHORT edges are 0.4 apart from nothing at all
        -- no edge faces them within the value -- and they are gone
        too, which is the second pass: the violation quadrangle's two
        CONNECTING edges ARE this wire's ends, and the reference feeds
        them back into the scanner where they cancel the real edges
        they lie on (``dbRegionCheckUtils.cc:233-249``). A negative
        output built without that pass keeps both ends.
        """
        rows = cp.in_block(
            cp.pairs_of(case["a"].width(0.5, davinci.negative)), "wires")
        assert not [r for r in rows if 0 in (r[1], r[3]) or 400 in (r[1], r[3])]

    def test_the_whole_corpus_is_the_reference_count(self, case):
        assert len(cp.pairs_of(case["a"].width(0.5, davinci.negative))) == 82


class TestTheRefusals:
    """A guard raises rather than answering something else."""

    def test_a_negative_value(self, case):
        with pytest.raises(ValueError):
            case["a"].width(-0.5)

    def test_no_value(self, case):
        with pytest.raises(TypeError):
            case["a"].width(davinci.euclidian)

    def test_the_value_twice(self, case):
        with pytest.raises(TypeError):
            case["a"].width(0.5, 0.6)

    def test_a_bare_bool(self, case):
        with pytest.raises(TypeError):
            case["a"].width(0.5, True)

    def test_an_unknown_keyword(self, case):
        with pytest.raises(TypeError):
            case["a"].width(0.5, sideways=True)

    def test_a_property_constraint(self, case):
        # props_eq/props_ne are refused on width -- an INTRA-polygon
        # check -- exactly as the reference refuses them there; only
        # props_copy is allowed, and it needs a net-carrying layer.
        with pytest.raises(TypeError, match="intra-polygon"):
            case["a"].width(0.5, davinci.props_eq)
        with pytest.raises(TypeError, match="intra-polygon"):
            case["a"].width(0.5, prop_constraint=davinci.props_ne)

    def test_negative_output_on_an_edge_receiver(self, case):
        with pytest.raises(TypeError):
            case["ae"].width(0.5, davinci.negative)

    def test_shielding_on_an_edge_receiver(self, case):
        with pytest.raises(TypeError):
            case["ae"].width(0.5, davinci.transparent)

    def test_a_distance_past_the_checked_range(self, case):
        with pytest.raises(OverflowError):
            case["a"].width(1073741.825)

    def test_a_distance_at_the_checked_range_is_taken(self, case):
        assert case["a"].width(1073741.824).size >= 0
