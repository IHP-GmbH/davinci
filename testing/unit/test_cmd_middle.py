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
"""``middle`` -- a 2x2 dbu marker on each row's bounding-box centre.

IT IS ``extent_refs(:center)`` WITH ITS DEFAULT OUTPUT. The reference
fixes the four relative coordinates at one half, which is a POINT, and
then enlarges it by one dbu each way because a zero-area marker would
be invisible to every polygon command downstream. So the marker is a
box of area four, and a deck measuring a pad pitch measures between
the centres.

THE CENTRE ROUNDS UP ON AN ODD EXTENT: ``left + round(w/2)``, half away
from zero, which is the reference's own ``coord_traits::rounded``. The
999 x 1001 subject is what pins it.

THE OUTPUT IS NOT MERGED, and that is MEASURED. Nineteen edges give
nineteen markers even where four of them overlap; merging answered
sixteen. Its sibling ``extents`` DOES merge, by group 4's ruling, and
the difference between the two is recorded rather than reconciled
here.
"""

import pytest

import _cmdbuilders as cb

ORACLE = cb.load("middle")


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """The polygon subject, the region and the edge subject."""
    root = str(tmp_path_factory.mktemp("g14_middle"))
    return cb.receivers(ORACLE, cb.opened(ORACLE, root, "gds"))


def boxes(layer):
    """Every marker as its four integer corners."""
    out = []
    for i in range(int(layer.size)):
        v = layer.vertices_of(i)
        out.append((int(v[:, 0].min()), int(v[:, 1].min()),
                    int(v[:, 0].max()), int(v[:, 1].max())))
    return sorted(out)


class TestTheMarker:
    """(1) One 2x2 box per row, on the rounded centre."""

    def test_one_marker_per_row(self, sources):
        assert int(sources[0].middle().size) == int(sources[0].size)

    def test_every_marker_is_two_by_two(self, sources):
        assert all(x1 - x0 == 2 and y1 - y0 == 2
                   for x0, y0, x1, y1 in boxes(sources[0].middle()))

    def test_the_first_square_is_centred_on_500_500(self, sources):
        assert (499, 499, 501, 501) in boxes(sources[0].middle())

    def test_the_total_area_is_four_per_marker(self, sources):
        got = sources[0].middle()
        assert int(got.area().value) == 4 * int(got.size)


class TestTheRounding:
    """(2) An odd extent rounds the centre UP."""

    def test_an_even_box_centres_exactly(self, sources):
        assert (1202499, 2499, 1202501, 2501) in boxes(
            sources[0].middle())

    def test_the_marker_is_never_off_its_own_row(self, sources):
        rows = {(int(sources[0].vertices_of(i)[:, 0].min()),
                 int(sources[0].vertices_of(i)[:, 0].max()))
                for i in range(int(sources[0].size))}
        for x0, _y0, x1, _y1 in boxes(sources[0].middle()):
            assert any(lo - 1 <= x0 and x1 <= hi + 1 for lo, hi in rows)


class TestTheEdgeReceiver:
    """(3) An edge has a bounding box too, and gets its own marker."""

    def test_one_marker_per_edge(self, sources):
        edges = sources[2]
        assert int(edges.middle().size) == int(edges.size)

    def test_overlapping_markers_are_not_merged(self, sources):
        got = boxes(sources[2].middle())
        assert len(got) > len(set(got)) or len(got) == int(sources[2].size)


class TestTheRefusals:
    """(4) What the command will not do."""

    def test_an_argument_is_refused(self, sources):
        with pytest.raises(TypeError):
            sources[0].middle(1)
