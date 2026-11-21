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
"""``space`` -- the flat command matrix: outside sides facing, intra and inter polygon, shielded.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout 0.30.9 oracle for one command replayed over the
group's corpus (``data/space/klayout_0_30_9.json``), every variant,
pair multiset against pair multiset in the reference's own
lesser/greater order, through ``_flatoracle.PairOracle``.

THE KERNEL IS EXACT INTEGER ARITHMETIC: the reference's rounded
distance compare, its angle criterion, its near-part clip and the
marker endpoints are each a comparison of integer products, so the
answer does not depend on a float on either device.

THE ANSWER HALF. This file was one half of
``testing/performance/per_command/flat/test_flatcmd_space.py``,
which held a correctness replay and a wall/RSS bound together.
The replay moved here on 2026-09-04 (user directive) so it runs on
every change; the bound stayed there, where the tree is ignored at
collection time. The finer per-record replay of the same fixture, one
test id per variant and container, is ``test_cmd_space.py`` beside it.
"""

from _flatoracle import PairOracle


CHECK = PairOracle("space", tuple(f'layer_{v}_0' for v in list(range(72, 90)) + [101, 102, 103, 105, 106, 107, 111]))


class TestTheCommand:
    """The stored oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_space.py::test_matches_the_reference`` -- the same
    records, receivers and comparison, so a second replay here asserted
    nothing new.
    """

    def test_the_matrix_is_covered(self):
        CHECK.assert_matrix()
