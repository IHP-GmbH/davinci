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
"""``centers`` -- a LENGTH and a FRACTION, in that order.

THE FIRST ARGUMENT IS NOT A FRACTION. The reference's own signature
is ``centers(unsigned int length, double fraction)`` and the part is
``max(|e| * fraction, length)`` long, centred on the edge's midpoint.
Both PDKs spell it ``centers(0, 0.95)``, which is the middle 95 per
cent; ``centers(0.1)`` is a tenth of a micron regardless of the edge.

EVERY EDGE ANSWERS, whatever the arguments. ``centers(0, 0.0)`` is the
midpoint as a degenerate edge and ``centers(0, 1.0)`` is the edge
itself; the reference emits both rather than dropping them.

ODD LENGTHS AND SLOPED EDGES ARE THE POINT of the fixture's subjects: a
999-by-1001 box, a hypotenuse of irrational length and a three-dbu
edge, so the endpoint rounding is exercised where it can differ.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

from _flatoracle import EdgeOracle


CHECK = EdgeOracle("centers", ('layer_40_0', 'layer_41_0', 'layer_42_0', 'layer_43_0', 'layer_44_0', 'layer_45_0', 'layer_46_0'))


def test_the_matrix_is_covered():
    """Every variant this command owns is in its fixture."""
    CHECK.assert_matrix()


def test_the_stored_answers_replay(tmp_path):
    """Reproduce every immutable KLayout answer."""
    CHECK.assert_answers(CHECK.receivers(str(tmp_path)))
