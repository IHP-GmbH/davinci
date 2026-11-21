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
"""``extents`` -- the flat command matrix: the committed answer.

VAR 14 and VAR 15 of group 4. The polygon form MERGES its receiver
first -- measured against the reference, not read off a page -- so its
cost is a union plus four segment reductions. The edge form does not:
an edge's box is its two endpoints, and there is nothing to merge.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_extents.py``,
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

CHECK = BuilderOracle("extents", ("14/0", "15/0"))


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

    def test_polygon_extents_match(self, case):
        # `.merged()` OUT LOUD, because the oracle's receiver is
        # `input(55, 0)` and a KLayout input is merged already, while
        # `read_layer` is the stored rows by ruling. The two answers
        # differ: 9 boxes over 2,585,000,000 dbu^2 raw against 9 over
        # 2,635,000,000 merged.
        a, _b, _edges = case
        CHECK.assert_answer("14/0", a.merged().extents())

    def test_edge_extents_match(self, case):
        _a, _b, edges = case
        # the stored form is the merged one -- see test_cmd_extents
        CHECK.assert_answer("15/0", edges.extents().merged())
