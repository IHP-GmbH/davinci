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
"""``with_length`` -- the flat command matrix: an edge's length.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout oracle for one command replayed over small
generated structures.

THE LENGTH IS THE REFERENCE'S ROUNDED INTEGER, formed with ``isqrt``
and never a float (user ruling of 2026-09-04; ``test_cmd_with_length``
holds the sloped edges where that decides the verdict). The window is
half-open and a single bound is an EXACT match -- both measured against
the reference at the tie, on bars of 499, 500 and 501 dbu.

THIS FIXTURE WAS REGENERATED under the ruling, on 2026-09-04, against
KLayout 0.30.9 by binary path, and came back byte-identical: the case's
three sloped edges are 14,142, 14,142 and 11,180 dbu long and its one
bound is 500, so no answer here could move. The sloped edges that can
are in the hand-built edge table beside it.

THE MERGE COMES FIRST and it is not a formality here: two ABUTTING
5-micron edges are ONE 10-micron edge before the filter, so
``with_length(5.0)`` selects neither. That case is what told the two
orders apart.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_with_length.py``,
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
# included, out of `data/with_length/klayout_0_30_9_edges.json`. The polygon
# half above is group 1's and is untouched.

EDGE_CHECK = EdgeOracle(
    'with_length',
    ('layer_26_0', 'layer_28_0', 'layer_126_0'))


class TestTheEdgeReceiver:
    """The stored edge oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_with_length.py::test_matches_the_reference`` -- the same
    records, receivers and comparison, so a second replay here asserted
    nothing new.
    """

    def test_the_matrix_is_covered(self):
        EDGE_CHECK.assert_matrix()
