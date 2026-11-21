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
"""``holes`` -- the holes inside a layer's polygons, as polygons.

MERGED SEMANTICS IS NOT OPTIONAL. Neither file format has a hole
record: a hole arrives as a cut line stitched from the outer boundary
to the inner one, so a hole is not a ring of its own until a merge
makes it one. The case carries both kinds -- one hole written that way
by the file, and one that only exists after a subtraction.
"""

import pytest

import _cmdbuilders as cb


ORACLE = cb.load('holes')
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
    """The stored answer, replayed in both containers."""

    def test_holes_match(self, case):
        a, _b, _edges = case
        got, want = cb.agrees(a.holes(), VARIANTS["16/0"])
        assert got == want


class TestWhatCountsAsAHole:
    """Which rings come back, and which do not."""

    def test_a_hole_the_file_wrote_as_a_cut_line_is_found(self, case):
        a, _b, _edges = case
        keyhole = a.select([4])
        got = keyhole.holes()
        assert got.size == 1
        assert int(got.area().value) == 100000000

    def test_a_hole_a_subtraction_created_is_found(self, case):
        a, b, _edges = case
        ring = a.select([2]) - b.select([2])
        assert ring.holes().size == 1

    def test_a_layer_with_no_hole_gives_nothing(self, case):
        a, _b, _edges = case
        assert a.select([0, 1]).holes().size == 0

    def test_the_hole_is_a_positive_polygon(self, case):
        a, _b, _edges = case
        assert int(a.holes().area().value) > 0

    def test_the_hole_is_where_the_material_is_not(self, case):
        a, _b, _edges = case
        hole = a.holes()
        keyhole = a.select([4])
        # It sits inside the outer BOUNDARY and outside the material,
        # which is what makes it a hole rather than a second lobe.
        assert int((hole & keyhole).area().value) == 0
        assert int((hole - keyhole.extents()).area().value) == 0

    def test_holes_chain_into_the_area_filter(self, case):
        a, _b, _edges = case
        # `.holes().area(0.0, v)` is a deck idiom at four sites.
        assert a.holes().area(0.0, 200.0).size == 1
        assert a.holes().area(0.0, 1.0).size == 0

    def test_an_empty_receiver_gives_an_empty_layer(self, case):
        a, _b, _edges = case
        assert a.select([]).holes().size == 0
