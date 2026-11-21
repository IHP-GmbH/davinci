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
"""``inside_part`` and its three siblings -- FOUR splits of one cut.

THE COMMAND IS NOT ``inside``. ``inside`` keeps WHOLE edges that lie in
the region; this CUTS each edge at the boundary and returns the pieces,
so an edge half in and half out contributes nothing to the first and
one piece to this. A rule that used the wrong one would differ
silently, which is why the two are measured side by side below.

AND IT IS NOT ``&`` EITHER. The reference splits the boundary TWO
DIFFERENT WAYS, measured on an edge laid exactly along a box's side:

    ``&``             KEEPS the on-outline piece
    ``-``             DROPS it
    ``inside_part``   DROPS it
    ``outside_part``  KEEPS it

So ``&`` is not ``inside_part``, ``-`` is not ``outside_part``, and
neither pair is the other's complement. Both pairs DO partition the
same cut, which is what makes the boundary a decision rather than an
accident.

THE PIECES ARE NOT JOINED. An edge laid across a notched region comes
back in THREE pieces cut at the notch's two vertices, even though two
of them are on the same side -- the reference's own granularity,
measured, and re-merging it would be wrong.

THE CUT IS THE REGION'S VERTICES PLUS THE PROPER CROSSINGS. Every other
transition along an edge happens at a vertex, so those two sets are the
whole of it; a crossing that is not PROPER is a vertex touch and is
already there.

THE ARGUMENT IS MERGED AND THE RECEIVER IS NOT. A region's interior is
only defined once it is merged, which is the argument; the receiver is
the caller's own rows, by the standing invariant.
"""

import pytest

import _cmdedges as ce

ORACLE = ce.load("inside_part")

# The nine clip tiles, by the x of their 100 000 dbu column. Every
# subject sits at y = 200 000 so it cannot meet another family's rows.
COINCIDENT, INSIDE, STRADDLE, OUTSIDE = 0, 100000, 200000, 300000
NOTCH, TOUCH_ABOVE, SLOPED, TWO_BOXES, ABUTTING = (400000, 500000, 600000,
                                                   700000, 800000)


@pytest.fixture(scope="module")
def layers(tmp_path_factory):
    """The committed case's five source layers."""
    root = str(tmp_path_factory.mktemp("g14_clip"))
    return ce.receivers(ORACLE, ce.opened(ORACLE, root, "gds"))


def tile(layer, x):
    """One answer restricted to one tile, as a sorted edge list.

    THE TILE IS THE NEAREST COLUMN TO THE EDGE'S MIDPOINT, not the one
    its first x falls in: two subjects deliberately overhang their own
    column so a crossing has somewhere to be, and a half-open window
    on one endpoint puts those pieces in the neighbour.
    """
    return sorted(e for e in ce.edges_of(layer)
                  if round((e[0] + e[2]) / 200000) * 100000 == x)


class TestTheBoundary:
    """(1) The four commands differ, and only on the outline."""

    def test_an_edge_on_the_outline_is_kept_by_and(self, layers):
        assert len(tile(layers["se_raw"] & layers["r"], COINCIDENT)) == 4

    def test_and_dropped_by_inside_part(self, layers):
        assert tile(layers["se_raw"].inside_part(layers["r"]),
                    COINCIDENT) == []

    def test_it_is_kept_by_outside_part(self, layers):
        assert len(tile(layers["se_raw"].outside_part(layers["r"]),
                        COINCIDENT)) == 4

    def test_and_dropped_by_the_subtraction(self, layers):
        assert tile(layers["se_raw"] - layers["r"], COINCIDENT) == []


class TestThePartitions:
    """(2) Each pair covers the same cut exactly once."""

    def test_the_part_pair_partitions_the_cut(self, layers):
        both = (ce.edges_of(layers["se_raw"].inside_part(layers["r"]))
                + ce.edges_of(layers["se_raw"].outside_part(layers["r"])))
        whole = ce.edges_of(layers["se_raw"] & layers["r"]) + \
            ce.edges_of(layers["se_raw"] - layers["r"])
        assert sorted(both) == sorted(whole)

    def test_inside_part_is_contained_in_the_intersection(self, layers):
        part = ce.edges_of(layers["se_raw"].inside_part(layers["r"]))
        clip = ce.edges_of(layers["se_raw"] & layers["r"])
        assert all(e in clip for e in part)

    def test_the_subtraction_is_contained_in_outside_part(self, layers):
        rest = ce.edges_of(layers["se_raw"] - layers["r"])
        part = ce.edges_of(layers["se_raw"].outside_part(layers["r"]))
        assert all(e in part for e in rest)

    def test_the_two_pairs_are_not_the_same_split(self, layers):
        assert (ce.edges_of(layers["se_raw"].inside_part(layers["r"]))
                != ce.edges_of(layers["se_raw"] & layers["r"]))


class TestTheCut:
    """(3) Where an edge is cut, and where it is not."""

    def test_a_notch_cuts_one_edge_into_three(self, layers):
        got = tile(layers["se_raw"] & layers["r"], NOTCH)
        assert len([e for e in got if e[1] == e[3] == 200600]) == 3

    def test_the_notch_floor_is_not_strictly_inside(self, layers):
        got = tile(layers["se_raw"].inside_part(layers["r"]), NOTCH)
        assert len([e for e in got if e[1] == e[3] == 200600]) == 2

    def test_a_sloped_crossing_rounds_to_the_grid(self, layers):
        got = tile(layers["se_raw"].inside_part(layers["r"]), SLOPED)
        assert [600000, 200000, 600777, 200233] in got

    def test_an_edge_wholly_outside_is_never_cut(self, layers):
        got = tile(layers["se_raw"].outside_part(layers["r"]), OUTSIDE)
        assert len(got) == 4

    def test_an_edge_wholly_inside_is_never_cut(self, layers):
        got = tile(layers["se_raw"].inside_part(layers["r"]), INSIDE)
        assert len(got) == 4


class TestAgainstWholeEdgeInside:
    """(4) The clip is not the whole-edge relation."""

    def test_a_straddling_edge_is_clipped_but_not_selected(self, layers):
        clipped = tile(layers["se_raw"].inside_part(layers["r"]), STRADDLE)
        selected = tile(layers["se_raw"].inside(layers["r"]), STRADDLE)
        assert clipped and len(clipped) > len(selected)

    def test_the_clip_owns_its_coordinates(self, layers):
        got = layers["se_raw"].inside_part(layers["r"])
        assert not got.is_ref

    def test_the_merged_receiver_loses_the_shared_wall(self, layers):
        raw = tile(layers["se_raw"] & layers["r"], ABUTTING)
        merged = tile(layers["se"] & layers["r"], ABUTTING)
        assert len(merged) < len(raw)


class TestTheRefusals:
    """(5) What the four commands will not do."""

    def test_a_polygon_receiver_is_refused(self, layers):
        with pytest.raises(TypeError):
            layers["r"].inside_part(layers["r"])

    def test_an_edge_argument_is_refused(self, layers):
        with pytest.raises(TypeError):
            layers["se_raw"].outside_part(layers["se_raw"])

    def test_an_edge_to_edge_boolean_is_a_different_command(self, layers):
        """It is no longer refused, and it is not the clip either.

        This asserted `NotImplementedError` when the clip was written.
        The edge booleans landed one step before it and implement
        exactly that pair -- `edges & edges` is the COINCIDENT parts,
        by a per-line scan -- so the refusal is now false. What is
        still true, and is what this file cares about, is that the
        boolean is not the clip: the clip needs a POLYGON argument and
        answers with pieces cut at the region boundary.
        """
        got = layers["se_raw"].and_(layers["se_raw"])
        assert got.lay_type == "edge"
        with pytest.raises(TypeError):
            layers["se_raw"].inside_part(layers["se_raw"])
