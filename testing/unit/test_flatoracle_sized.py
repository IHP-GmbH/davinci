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
"""``sized`` -- the flat command matrix: the committed answer.

VARs 21 to 25 of group 4, six variants over five corner modes. It is
the most expensive command in the group by construction: a merge to
split the holes out, a per-edge offset, and a second winding pass to
remove the self-intersections the offset created.

Two variants are held to a RECORDED difference rather than to equality.
Both are on a sloped edge, where
the true offset is irrational; every rectilinear shape agrees exactly.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_sized.py``,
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

CHECK = BuilderOracle(
    "sized",
    ("21/0", "21/1", "22/0", "23/0", "24/0", "25/0"),
    adjudicated={"22/0": 604_585, "25/0": 1_001})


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

    @pytest.mark.parametrize("key,args", [
        ("21/0", (0.5,)), ("21/1", (-0.3,)), ("22/0", (0.5, 0.25)),
        ("23/0", (0.5, "square_limit")),
        ("24/0", (0.5, "diamond_limit")),
        ("25/0", (0.5, "octagon_limit"))])
    def test_variant_matches(self, case, key, args):
        a, _b, _edges = case
        CHECK.assert_answer(key, a.sized(*args))
