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
"""``separation`` -- the space check between TWO layers.

The first edge of every marker is the receiver's, the second the other
layer's, and the pairs are not symmetric. The reference's scanner holds
one subject polygon with the OTHER layer's polygons near it, so a
polygon of the receiver's own layer between the two edges does not
shield -- measured, and the driver follows it. The zero-distance
markers name what a touching pair does: ``without_touching_corners``
keeps an abutting edge and drops a kissing corner,
``without_touching_edges`` drops both.
"""

import davinci
import pytest

import _cmdpairs as cp
import _zerodistance as zdm


ORACLE = cp.load("separation")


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


class TestTheZeroDistance:
    """The fourth block: 0.3 apart, 0.7 apart, kissing, abutting."""

    def test_the_default_reports_the_gap_the_kiss_and_the_abutment(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 0.5)), "separation")
        assert any(r[1] < 2000 for r in rows), "the 0.3 gap"
        assert not any(2000 <= r[1] < 4000 for r in rows), "the 0.7 gap is clean"
        # the kiss: two collinear pairs touching at the corner, each near
        # part 500 long -- the reference's circle around the touching point
        kiss = sorted(r for r in rows if 4000 <= r[1] < 7000)
        assert kiss == [[100500, 5000, 101000, 5000, "/", 101500, 5000, 101000, 5000],
                        [101000, 5000, 101000, 4500, "/", 101000, 5000, 101000, 5500]]
        assert [r for r in rows if r[1] >= 7000] == \
            [[101000, 8000, 101000, 7000, "/", 101000, 7000, 101000, 8000]], "the abutment"

    def test_without_touching_corners_drops_the_kiss(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 0.5, davinci.without_touching_corners)), "separation")
        assert not any(4000 <= r[1] < 7000 for r in rows)
        assert any(r[1] >= 7000 for r in rows)

    def test_without_touching_edges_keeps_the_gap_only(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 0.5, davinci.without_touching_edges)), "separation")
        assert len(rows) == 1 and rows[0][1] < 2000

    def test_the_keyword_spellings(self, case):
        assert cp.pairs_of(case["a"].separation(case["b"], 0.5, without_touching_edges=True)) == \
            cp.pairs_of(case["a"].separation(case["b"], 0.5, davinci.without_touching_edges))


@pytest.fixture(scope="module")
def zd(tmp_path_factory):
    """Every zero-distance scene, written once and read by both engines."""
    return zdm.scenes(tmp_path_factory.mktemp("zd"))


class TestTheZeroDistanceWords:
    """All five ``zero_distance`` words on two-layer touching scenes.

    Abutting (whole side and part of one), kissing, a T-touch, and the
    pairs that are NOT zero-distance pairs (overlapping, inside, abutting
    from inside): each is KLayout's ``separation_check`` with the matching
    mode, on the same file.
    """

    @pytest.mark.parametrize("word", list(zdm.MODES))
    @pytest.mark.parametrize("scene", sorted(zdm.TWO_LAYER))
    def test_every_scene_matches_klayout(self, zd, scene, word):
        got = zd["two"][scene].ask("separation", word)
        assert got == zd["two"][scene].reference("separation", word)

    def test_overlapping_keeps_an_abutment_and_drops_a_kiss(self, zd):
        assert len(zd["two"]["abut_part"].ask("separation", "overlapping")) == 1
        assert zd["two"]["kiss"].ask("separation", "overlapping") == []
        assert len(zd["two"]["kiss"].ask("separation", "touching")) == 2

    def test_collinear_touching_drops_a_sloped_touch(self, zd):
        tri = zd["two"]["tri"]
        assert len(tri.ask("separation", "touching")) == 2
        assert tri.ask("separation", "collinear_touching") == [
            ((1000, 1000, 1000, 500), (1000, 1000, 1000, 1500))]


class TestTheRoles:
    """Which edge is first, and what the marker is."""

    def test_the_first_edge_is_the_receivers(self, case):
        rows = cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 0.5)), "separation")
        assert all(r[4] == "/" for r in rows)
        assert all(r[0] <= 101000 for r in rows) and all(r[5] >= 101000 for r in rows)

    def test_the_marker_before_the_value(self, case):
        assert cp.pairs_of(case["a"].separation(case["b"], davinci.transparent, 0.5)) == \
            cp.pairs_of(case["a"].separation(case["b"], 0.5, davinci.transparent))

    def test_sep_is_the_same_command(self, case):
        assert cp.pairs_of(case["a"].sep(case["b"], 0.5)) == \
            cp.pairs_of(case["a"].separation(case["b"], 0.5))

    def test_the_edge_form(self, case):
        got = case["ae"].separation(case["be"], 0.5)
        assert got.lay_type == "edge_pair"
        assert cp.block_count(got, "separation") >= 3

    def test_its_own_layer_never_shields(self, case):
        # the enclosure block's metals are the receiver's own layer: with
        # A between A and B nothing is hidden, so shielded == transparent
        assert cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 3.0)), "enclosure") == \
            cp.in_block(cp.pairs_of(case["a"].separation(case["b"], 3.0, davinci.transparent)), "enclosure")


class TestTheRefusals:
    def test_the_other_must_be_a_layer(self, case):
        with pytest.raises(TypeError):
            case["a"].separation(0.5, 0.5)

    def test_the_kinds_must_match(self, case):
        with pytest.raises(TypeError):
            case["a"].separation(case["be"], 0.5)
        with pytest.raises(TypeError):
            case["ae"].separation(case["b"], 0.5)

    def test_shielding_on_edges(self, case):
        with pytest.raises(TypeError):
            case["ae"].separation(case["be"], 0.5, transparent=True)
