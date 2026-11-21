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

THE REFERENCE'S ``extent_refs(:center)`` WITH ITS DEFAULT OUTPUT. A
point marker would be invisible to every polygon command downstream, so
the reference enlarges it by one dbu each way; the marker is therefore
a box of area four and the deck that measures a pad pitch measures
between the centres.

THE CENTRE ROUNDS UP ON AN ODD EXTENT. It is ``left + round(w/2)`` and
``bottom + round(h/2)``, half away from zero, which is the reference's
own ``coord_traits::rounded``.

THE OUTPUT IS NOT MERGED, and that is measured rather than chosen: the
edge receiver's nineteen edges give nineteen markers even where four of
them overlap. Merging answered sixteen. Its sibling ``extents`` DOES
merge, by group 4's ruling, and the difference between the two is
recorded rather than reconciled.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

import pytest

from _flatoracle import BuilderOracle


CHECK = BuilderOracle("middle", ("60/0", "59/0"))


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """The polygon subject and the edge subject of the committed case."""
    root = str(tmp_path_factory.mktemp("middle"))
    return CHECK.receivers(root)


def test_the_matrix_is_covered():
    """Every variant this command owns is in its fixture."""
    CHECK.assert_matrix()


def test_the_polygon_receiver(sources):
    """One marker per polygon row, on its bounding box's centre."""
    CHECK.assert_answer("60/0", sources[0].middle())


def test_the_edge_receiver(sources):
    """One marker per EDGE, which is what the reference answers."""
    CHECK.assert_answer("59/0", sources[2].middle())
