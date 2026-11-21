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
"""``extended_in`` -- the flat command matrix: the committed answer.

VAR 13 of group 4. It IS `extended(0, 0, 0, d)` -- one call, not a
second construction -- so the budget is the same shape as its sibling's
and the at-scale test uses the deck's own two-dbu distance.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_extended_in.py``,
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

CHECK = BuilderOracle("extended_in", ("13/0",))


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
    """The stored answer, replayed in both containers."""

    def test_inward_extrusion_matches(self, case):
        _a, _b, edges = case
        # the stored form is the merged one -- see test_cmd_extended
        CHECK.assert_answer("13/0", edges.extended_in(0.5).merged())
