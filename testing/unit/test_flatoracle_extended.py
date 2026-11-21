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
"""``extended`` -- the flat command matrix: the committed answer.

VAR 11 and VAR 12 of group 4. This one is pure M3: one pass over the
edge rows, four integer offsets each, no interaction map and no union
-- so its budget is the tightest in the group and a regression that
introduced a merge would be unmissable.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_extended.py``,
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

CHECK = BuilderOracle("extended", ("11/0", "12/0"))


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

    def test_the_four_positional_form_matches(self, case):
        _a, _b, edges = case
        # the stored form is the merged one -- see test_cmd_extended
        CHECK.assert_answer("11/0", edges.extended(0.0, 0.0, 0.5, 0.5).merged())

    def test_the_keyword_form_matches(self, case):
        _a, _b, edges = case
        CHECK.assert_answer("12/0", edges.extended(inside=0.5).merged())
