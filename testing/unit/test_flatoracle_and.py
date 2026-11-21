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
"""``and`` -- the flat command matrix: the committed answer.

VAR 9 of group 4. The cost half is the expensive one in this group: the
intersection merges BOTH operands and then makes a third winding pass
with a frame per interaction group, so its budget is three unions'
worth and is written down as such rather than guessed from the
difference.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_and.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

import pytest

from _flatoracle import BuilderOracle, EdgeBooleanOracle, EdgeOracle
import _cmdbuilders as cb

CHECK = BuilderOracle("and", ("9/0",))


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

    def test_intersection_matches(self, case):
        a, b, _edges = case
        CHECK.assert_answer("9/0", a & b)


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 6 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/and/klayout_0_30_9_edges.json`. The polygon
# half above is group 4's and is untouched.

EDGE_BOOL_CHECK = EdgeBooleanOracle(
    'and',
    ('layer_200_0', 'layer_201_0', 'layer_210_0', 'layer_220_0', 'layer_221_0'))


class TestTheEdgeReceiverWithAnEdgeArgument:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_and.py::test_the_edge_arm_matches_the_reference`` -- the
    same records, receivers and comparison, so a second replay here
    asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_BOOL_CHECK.assert_matrix()


# --------------------------------------------------- the EDGE receiver
#
# GROUP 14 GAVE THIS COMMAND AN EDGE RECEIVER WITH A POLYGON ARGUMENT,
# which the reference reads as CLIPPING and not as the polygon boolean.
# The answer is a different question with a different oracle: the edge
# SET, direction included, out of `data/and/klayout_0_30_9_edges.json`.
# The polygon half above is group 1's and is untouched.
#
# `&` KEEPS a piece lying ON the region's outline, which
# `inside_part` drops -- measured on a box laid along its own
# region, where this returns four edges and `inside_part` none.

CLIP_CHECK = EdgeOracle("and", ('layer_32_0', 'layer_35_0'))


class TestTheEdgeReceiverWithARegionArgument:
    """The stored edge-against-region oracle, replayed."""

    def test_the_matrix_is_covered(self):
        CLIP_CHECK.assert_matrix()

    def test_the_stored_answers_replay(self, tmp_path):
        CLIP_CHECK.assert_answers(CLIP_CHECK.receivers(str(tmp_path)))
