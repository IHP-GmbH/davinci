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
"""``without_angle`` -- the flat command matrix: the committed answer. 406 deck sites.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout oracle for one command replayed over small
generated structures.

THIS IS THE CAMPAIGN'S LARGEST COMMAND BY USE, and 401 of its 406 deck
sites are one chain --
``.edges.without_angle(0).without_angle(45).without_angle(90)`` -- so
the cost that matters is a filter over every edge of a layer, three
times over. The bound is on one pass; the chain is three of them and a
merge each.

IT IS NOT THE COMPLEMENT OF ``with_angle`` OVER ALL ROWS. A zero-length
edge is in neither, measured on the reference, so the two partition only
the live rows.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_without_angle.py``,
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
# included, out of `data/without_angle/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = EdgeOracle(
    'without_angle',
    ('layer_29_0', 'layer_30_0', 'layer_129_0', 'layer_130_0'))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_without_angle.py::test_matches_the_reference`` -- the
    same records, receivers and comparison, so a second replay here
    asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
