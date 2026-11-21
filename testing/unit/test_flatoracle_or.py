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
"""``or`` -- the flat command matrix: the committed answer.

VAR 18 and VAR 19 of group 4. The union is the CHEAPEST of the three
booleans: neither operand needs merging first, because `w_A + w_B >= 1`
is true at any multiplicity, so it is one winding pass over the
combined ring set and nothing else.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_or.py``,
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

CHECK = BuilderOracle("or", ("18/0", "19/0"))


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

    def test_union_matches(self, case):
        a, b, _edges = case
        CHECK.assert_answer("18/0", a | b)

    def test_edge_union_matches(self, case):
        _a, b, edges = case
        CHECK.assert_answer("19/0", edges | b.to_edges(), edges=True)
