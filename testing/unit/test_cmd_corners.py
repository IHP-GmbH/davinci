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
"""``corners`` -- square markers on the corners whose turn matches.

Two things decide every answer here, and both were measured.

THE RECEIVER IS MERGED, and a merge CHANGES THE VERTEX SET: it creates
vertices where two shapes cross and it makes a hole a real ring instead
of a cut line. Counting corners on the stored rings finds six concave
ones where the reference finds seven, and three convex ones it does
not have.

THE SIGN IS THE REFERENCE'S: polygons are wound clockwise, so a
POSITIVE angle is a CONCAVE (inner) corner and a negative one is
convex. Every angle this command accepts has a rational tangent, so
the test is an integer comparison and never an angle.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('corners')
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

    def test_concave_corners_match(self, case):
        a, _b, _edges = case
        got, want = cb.agrees(a.corners(90.0), VARIANTS["10/1"])
        assert got == want

    def test_convex_corners_match(self, case):
        a, _b, _edges = case
        got, want = cb.agrees(a.corners(-90.0), VARIANTS["10/2"])
        assert got == want


class TestTheSignConvention:
    """Which way round concave and convex are."""

    def test_a_box_has_four_convex_corners_and_no_concave_ones(self, case):
        a, _b, _edges = case
        one = a.select([0])
        assert one.corners(-90.0).size == 4
        assert one.corners(90.0).size == 0

    def test_an_ell_has_one_concave_corner(self, case):
        a, _b, _edges = case
        assert a.select([9]).corners(90.0).size == 1
        assert a.select([9]).corners(-90.0).size == 5

    def test_a_generated_layer_answers_like_a_read_one(self, case):
        a, _b, _edges = case
        one = a.select([0])
        assert (one | one).corners(-90.0).size == one.corners(-90.0).size

    def test_a_hole_contributes_concave_corners(self, case):
        a, _b, _edges = case
        assert a.select([4]).corners(90.0).size == 4


class TestTheMarker:
    """What a corner marker is."""

    def test_every_marker_is_a_two_by_two_dbu_box(self, case):
        a, _b, _edges = case
        markers = a.corners(-90.0)
        assert set(markers.sizes.tolist()) == {4}
        assert int(markers.area().value) == 4 * markers.size

    def test_a_range_selects_every_angle_inside_it(self, case):
        a, _b, _edges = case
        both = a.corners(-90.0, 90.0)
        assert both.size >= a.corners(90.0).size + a.corners(-90.0).size

    def test_an_empty_receiver_gives_an_empty_layer(self, case):
        a, _b, _edges = case
        assert a.select([]).corners(90.0).size == 0


class TestRefusals:
    """Which angles have no integer test."""

    def test_an_angle_without_a_rational_tangent_raises(self, case):
        a, _b, _edges = case
        with pytest.raises(NotImplementedError, match="rational tangent"):
            a.corners(30.0)

    def test_three_bounds_are_refused(self, case):
        a, _b, _edges = case
        with pytest.raises(TypeError, match="one angle or two"):
            a.corners(0.0, 45.0, 90.0)
