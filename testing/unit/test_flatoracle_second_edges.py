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
"""``second_edges`` -- the flat command matrix: the second edge of every pair, as an edge layer.

WHAT THIS FILE IS. One of the per-command files the unit suite holds,
the committed KLayout 0.30.9 oracle for one command replayed over
group 7's corpus (``data/second_edges/klayout_0_30_9.json``), twenty
producers, through ``_flatoracle.PairConversionOracle``.

WHICH EDGE IS THE second ONE is the producer's convention, and the
fixture says per category what the two engines can agree on: a
two-layer check's pairs put the receiver's edge first on both engines
and compare exactly; a symmetric check's pairs are split lesser /
greater here -- the order both engines REPORT them in -- while the
reference's own accessor answers its scanner's order; a single-layer
edge-receiver check is scanner order on both, and only the union is
comparable. The reasoning is in ``_flatdivergence``.
"""

from _flatoracle import PairConversionOracle


CHECK = PairConversionOracle(
    "second_edges", tuple(f"layer_{201 + 8 * p + 7}_0" for p in range(20)))


class TestTheCommand:
    """The stored oracle's matrix.

    The stored answers are replayed record by record, in both containers,
    by ``test_cmd_second_edges.py::test_matches_the_reference`` -- the same
    records, the same per-process receivers and the same comparison, so
    the two whole replays here (GDS and OASIS) asserted nothing new.
    """

    def test_the_matrix_is_covered(self):
        CHECK.assert_matrix()
