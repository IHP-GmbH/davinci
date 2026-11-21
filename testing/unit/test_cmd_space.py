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
"""``space`` -- outside sides facing each other, INTRA and inter polygon.

The reference runs it under the foreign scheme: one scanner per subject
polygon holding the polygons within the distance, same-polygon pairs
allowed (the notch), and shielding by default -- a polygon between two
edges hides their pair. Every stored answer is KLayout 0.30.9's on both
containers; the blocks below isolate one predicate each.
"""

import davinci
import pytest

import _cmdpairs as cp
import _zerodistance as zdm


ORACLE = cp.load("space")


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


class TestTheBlocks:
    """One predicate per block."""

    def test_the_wires_gap_of_400(self, case):
        assert cp.block_count(case["a"].space(0.5), "wires") == 1
        assert cp.block_count(case["a"].space(0.4), "wires") == 0

    def test_the_notch_is_an_intra_polygon_pair(self, case):
        assert cp.block_count(case["a"].space(0.5), "notch") == 1
        assert cp.block_count(case["a"].isolated(0.5), "notch") == 0

    def test_shielding_hides_the_outer_pair(self, case):
        shielded = cp.in_block(cp.pairs_of(case["a"].space(1.0)), "shield")
        seen = cp.in_block(cp.pairs_of(case["a"].space(1.0, davinci.transparent)), "shield")
        assert len(shielded) == 2 and len(seen) == 3
        outer = [r for r in seen if r not in shielded]
        assert outer == [[120400, 300, 123800, 300, "|", 123800, 1200, 120400, 1200]]
        assert cp.block_count(case["a"].space(1.0, davinci.shielded), "shield") == 2
        assert cp.block_count(case["a"].space(1.0, transparent=True), "shield") == 3
        assert cp.block_count(case["a"].space(1.0, shielded=False), "shield") == 3

    def test_the_metric_decides_the_corner_to_corner_pair(self, case):
        assert cp.block_count(case["a"].space(0.5), "metric") >= 1
        assert cp.block_count(case["a"].space(0.5, davinci.projection), "metric") == 0
        assert cp.block_count(case["a"].space(0.5, davinci.square), "metric") >= 1
        assert cp.pairs_of(case["a"].space(0.5, metric="square")) == \
            cp.pairs_of(case["a"].space(0.5, davinci.square))
        assert cp.pairs_of(case["a"].space(0.5, "euclidean")) == cp.pairs_of(case["a"].space(0.5))

    def test_projecting_is_the_open_upper_limit(self, case):
        both = cp.block_count(case["a"].space(0.5), "proj")
        long_only = cp.block_count(case["a"].space(0.5, davinci.projecting >= 0.3), "proj")
        assert both == 2 and long_only == 1
        assert cp.pairs_of(case["a"].space(0.5, davinci.projecting >= 0.3)) == \
            cp.pairs_of(case["a"].space(0.5, davinci.projection_limits(0.3, None)))
        assert cp.block_count(case["a"].space(0.5, davinci.projecting < 0.3), "proj") == 1

    def test_the_sloped_bars_round_to_the_rule(self, case):
        assert cp.block_count(case["a"].space(0.5), "sloped") == 0
        assert cp.block_count(case["a"].space(0.501), "sloped") >= 1

    def test_whole_edges(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].space(0.5, davinci.whole_edges)), "wires")
        assert sorted(r[:4] for r in rows) + sorted(r[5:] for r in rows) == \
            sorted([[0, 1600, 2000, 1600]]) + sorted([[2000, 2000, 0, 2000]])


@pytest.fixture(scope="module")
def zd(tmp_path_factory):
    """Every zero-distance scene, written once and read by both engines."""
    return zdm.scenes(tmp_path_factory.mktemp("zd"))


# THE KISSING PAIR: two boxes corner to corner, one polygon once merged.
# Outside it, two collinear edges meet end to end at (1000, 1000), along
# both axes; KLayout 0.30.9 answers this, cut to the rule's reach.
KISS = [((500, 1000, 1000, 1000), (1500, 1000, 1000, 1000)),
        ((1000, 1000, 1000, 500), (1000, 1000, 1000, 1500))]

# THE ABUTTING PAIR: two boxes sharing their whole side x = 1000. They
# merge on one layer, so the pair is two layers asked of `separation`,
# the same distance check between two coincident, anti-parallel edges.
ABUT = [((1000, 0, 1000, 1000), (1000, 1000, 1000, 0))]


class TestTheZeroDistanceModes:
    """The modes on an abutting and on a kissing pair, through the commands.

    The words are the deck's; :mod:`_zerodistance` holds the scenes and
    reads KLayout's answer for every one of them from the same file.
    """

    def test_touching_takes_both(self, zd):
        assert zd["one"]["kiss"].ask("space", "touching") == KISS
        assert zd["two"]["abut"].ask("separation", "touching") == ABUT

    def test_never_takes_neither(self, zd):
        assert zd["one"]["kiss"].ask("space", "never") == []
        assert zd["two"]["abut"].ask("separation", "never") == []

    def test_overlapping_takes_the_abutting_pair_only(self, zd):
        assert zd["two"]["abut"].ask("separation", "overlapping") == ABUT
        assert zd["one"]["kiss"].ask("space", "overlapping") == []

    def test_always(self, zd):
        assert zd["one"]["kiss"].ask("space", "always") == KISS
        assert zd["two"]["abut"].ask("separation", "always") == ABUT

    def test_collinear_touching_takes_both(self, zd):
        assert zd["one"]["kiss"].ask("space", "collinear_touching") == KISS
        assert zd["two"]["abut"].ask("separation", "collinear_touching") == ABUT

    def test_collinear_touching_drops_a_sloped_touch(self, zd):
        # the triangle's sloped edge leaves the touching point: `touching`
        # keeps that pair, `collinear_touching` keeps only the collinear one
        tri = zd["one"]["tri_kiss"]
        collinear = [((1000, 1000, 1000, 500), (1000, 1000, 1000, 1500))]
        assert tri.ask("space", "collinear_touching") == collinear
        assert tri.ask("space", "touching") == sorted(
            collinear + [((1000, 1000, 1000, 1000), (1312, 1390, 1000, 1000))])

    def test_the_literals_are_klayouts(self, zd):
        for word in zdm.MODES:                       # loop-ok: modes
            assert zd["one"]["kiss"].ask("space", word) == \
                zd["one"]["kiss"].reference("space", word)
            assert zd["two"]["abut"].ask("separation", word) == \
                zd["two"]["abut"].reference("separation", word)

    @pytest.mark.parametrize("word", list(zdm.MODES))
    @pytest.mark.parametrize("scene", sorted(zdm.ONE_LAYER))
    def test_every_scene_matches_klayout(self, zd, scene, word):
        got = zd["one"][scene].ask("space", word)
        assert got == zd["one"][scene].reference("space", word)

    def test_the_keyword_reaches_the_kernel(self, case):
        assert cp.pairs_of(case["a"].space(0.5, zero_distance="never")) == \
            cp.pairs_of(case["a"].space(0.5, davinci.without_touching_edges))


class TestTheResult:
    """What a space answer is."""

    def test_it_is_an_owning_edge_pair_layer(self, case):
        got = case["a"].space(0.5)
        assert got.lay_type == "edge_pair"
        assert got.size == len(cp.pairs_of(got))
        assert bool(got.edge_pair_array.symmetric.all())

    def test_the_edge_receiver_has_no_shielding(self, case):
        with pytest.raises(TypeError):
            case["ae"].space(0.5, davinci.shielded)

    def test_the_near_part_is_what_lies_inside_the_circle(self, case):
        # corner to corner, 300 across and 300 up: the part of each edge
        # within 500 of the other box's corner is 100 long
        rows = cp.in_block(cp.pairs_of(case["a"].space(0.5)), "metric")
        assert rows == [[160900, 1000, 161000, 1000, "|", 161400, 1300, 161300, 1300],
                        [161000, 1000, 161000, 900, "|", 161300, 1300, 161300, 1400]]
