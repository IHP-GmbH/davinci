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
"""``with_angle`` -- the flat command matrix: an edge's angle.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout oracle for one command replayed over small
generated structures. ``with_angle`` is one of group 5's four
genuinely new commands -- the other ten it owns were group 1 methods
extended to an edge receiver, and their edge halves live beside their
polygon ones.

THE ANGLE IS NEVER FORMED. The engine compares CROSS and DOT products
between two integer directions, so nothing here depends on a float and
a 45-degree edge at coordinate magnitude is classified exactly.

THE RECEIVER IS MERGED FIRST, measured: two abutting edges are one
edge before the filter runs. The at-scale subject is built from
overlapping pairs, so that merge is real work rather than a pass-through
and the bound below covers it.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_with_angle.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. Anything above about a BUDGET, a CALIBRATION or an
AT-SCALE subject describes that other half and is kept for context --
nothing here times anything.
"""

from _flatoracle import EdgeOracle


# ----------------------------------------------------- the EDGE receiver
#
# GROUP 5 EXTENDED THIS COMMAND TO AN EDGE RECEIVER, and the answer is a
# different question with a different oracle: the edge SET, direction
# included, out of `data/with_angle/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = EdgeOracle(
    'with_angle',
    ('layer_23_0', 'layer_24_0', 'layer_25_0'))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_with_angle.py::test_matches_the_reference`` -- the same
    records, receivers and comparison, so a second replay here asserted
    nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
