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
"""``extended`` -- each edge extruded into a quadrilateral.

The sides are the reference's: looking from an edge's start to its end,
the INSIDE is to the right and the OUTSIDE to the left. The store's
winding puts material to the right, so ``inside`` really is into the
polygon the edge came from -- which is what makes the answer here
differ from its mirror image rather than merely from zero.

The keyword spelling is the DECK'S, not the reference's. KLayout names
the four keys ``:begin``, ``:end``, ``:out`` and ``:in``, and ``in``
cannot be a Python keyword argument at all.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('extended')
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
    """The stored answers, replayed in both containers.

    THE STORED FORM IS THE MERGED ONE. The reference's ``extended``
    hands back one quadrilateral per edge, unmerged -- seventeen here,
    measured at 0.30.9 -- and so does this engine; the quads of two
    edges meeting at a corner overlap, and the stored answer is what
    both engines make of them once merged: four rings.
    """

    def test_the_four_positional_form_matches(self, case):
        _a, _b, edges = case
        got, want = cb.agrees(edges.extended(0.0, 0.0, 0.5, 0.5).merged(),
                              VARIANTS["11/0"])
        assert got == want

    def test_the_keyword_form_matches(self, case):
        _a, _b, edges = case
        got, want = cb.agrees(edges.extended(inside=0.5).merged(),
                              VARIANTS["12/0"])
        assert got == want


class TestTheSpellings:
    """The forms a deck writes, and that they mean one thing."""

    def test_keyword_and_positional_agree(self, case):
        _a, _b, edges = case
        assert int(edges.extended(0, 0, 0, 0.5).area().value) == \
            int(edges.extended(inside=0.5).area().value)

    def test_a_missing_distance_defaults_to_zero(self, case):
        _a, _b, edges = case
        assert int(edges.extended(0.5).area().value) == \
            int(edges.extended(0.5, 0, 0, 0).area().value)

    def test_inside_and_outside_are_different_sides(self, case):
        _a, _b, edges = case
        inside = edges.extended(inside=0.5)
        outside = edges.extended(outside=0.5)
        # THE AREAS NO LONGER MATCH, and the post-merge is why. Before
        # it, one edge gave one quad on each side and the two totals
        # were equal by symmetry. Merged, the INWARD quads of a convex
        # outline converge and overlap each other far more than the
        # outward ones do, so the inward total is the smaller of the
        # two -- 109,952,000 against 113,910,000 here. The symmetry was
        # a property of the unmerged answer.
        assert int(inside.area().value) < int(outside.area().value)
        # The sides are still opposite, which the BOX is what shows: an
        # outward extrusion leaves the ring's own extent and an inward
        # one cannot. (They are not disjoint: at a sharp corner one
        # edge's outward quad reaches across its neighbour's inward
        # one, which is a fact about the extrusion and not about the
        # side.)
        assert outside.bbox.width > inside.bbox.width
        assert outside.bbox.height > inside.bbox.height

    def test_the_answer_is_one_row_per_edge_merged_by_the_next_command(
            self, case):
        # ONE ROW PER EDGE, as the reference writes it: every edge is
        # extruded along its OWN line, so the quads of two edges meeting
        # at a corner overlap there, and the answer keeps them apart --
        # seventeen edges, seventeen rows. The merge is the next
        # command's, or `merged()`, which joins them into four rings.
        _a, _b, edges = case
        got = edges.extended(inside=0.5)
        assert edges.size == 17
        assert got.size == 17
        assert got.merged().size == 4

    def test_a_zero_extrusion_has_no_area(self, case):
        _a, _b, edges = case
        assert int(edges.extended(0, 0, 0, 0).area().value) == 0


class TestRefusals:
    """What `extended` will not accept."""

    def test_a_polygon_receiver_is_refused(self, case):
        a, _b, _edges = case
        with pytest.raises(TypeError, match="needs an edge layer"):
            a.extended(0, 0, 0, 0.5)

    def test_an_unknown_keyword_is_refused(self, case):
        _a, _b, edges = case
        with pytest.raises(TypeError, match="unknown distances"):
            edges.extended(inward=0.5)

    def test_a_distance_given_twice_is_refused(self, case):
        _a, _b, edges = case
        with pytest.raises(TypeError, match="both"):
            edges.extended(0.5, begin=0.5)

    def test_too_many_positionals_are_refused(self, case):
        _a, _b, edges = case
        with pytest.raises(TypeError, match="at most 4"):
            edges.extended(0, 0, 0, 0, 0)

    def test_a_non_numeric_distance_is_refused(self, case):
        _a, _b, edges = case
        with pytest.raises(TypeError, match="distance in microns"):
            edges.extended(inside=object())
