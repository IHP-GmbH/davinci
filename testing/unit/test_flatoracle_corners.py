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
"""``corners`` -- the flat command matrix: the committed answer.

VAR 10 of group 4, both angles. The receiver is merged and SPLIT first
-- a per-vertex command cannot read a keyhole's cut line -- so the cost
is a union plus one integer predicate per vertex, and the marker count
is arithmetic on a subject whose corners are known.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_corners.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import BuilderOracle
import _cmdbuilders as cb

CHECK = BuilderOracle("corners", ("10/1", "10/2"))


@pytest.fixture(params=cb.CONTAINERS)
def case(request, tmp_path):
    """The committed case in one container, with its three receivers.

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
    return CHECK.receivers(str(tmp_path), request.param)


def test_the_fixture_covers_every_variant():
    CHECK.assert_matrix()


class TestAgainstKLayout:
    """The stored answers, replayed in both containers."""

    def test_concave_corners_match(self, case):
        a, _b, _edges = case
        CHECK.assert_answer("10/1", a.corners(90.0))

    def test_convex_corners_match(self, case):
        a, _b, _edges = case
        CHECK.assert_answer("10/2", a.corners(-90.0))
