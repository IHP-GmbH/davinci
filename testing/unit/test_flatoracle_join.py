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
"""``join`` -- the flat command matrix: the committed answer.

VAR 3 and VAR 4 of group 4. The correctness half replays the committed
KLayout 0.30.9 record in both containers; the cost half concatenates
two layers of sixty thousand overlapping pairs each.

CONCATENATION IS THE CHEAPEST THING IN THE GROUP and the budget says
so: no interaction map, no union, one concatenation per column. A `join`
that had quietly started merging would blow this bound long before it
blew a correctness test.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_join.py``,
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

CHECK = BuilderOracle("join", ("3/0", "4/0"))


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

    def test_polygon_join_matches(self, case):
        a, b, _edges = case
        CHECK.assert_answer("3/0", a.join(b))

    def test_edge_join_matches(self, case):
        _a, b, edges = case
        CHECK.assert_answer("4/0", edges.join(b.to_edges()), edges=True)
