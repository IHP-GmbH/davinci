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
"""``outside_part`` -- everything ``inside_part`` did not keep.

THE EXACT COMPLEMENT ON THE SAME CUT, which is what makes the
boundary a decision and not an accident: a piece lying ON the region's
outline is not strictly inside, so it lands here -- and that is exactly
where it differs from ``-``, which drops it from both sides.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

from _flatoracle import EdgeOracle


CHECK = EdgeOracle("outside_part", ('layer_31_0',))


def test_the_matrix_is_covered():
    """Every variant this command owns is in its fixture."""
    CHECK.assert_matrix()


def test_the_stored_answers_replay(tmp_path):
    """Reproduce every immutable KLayout answer."""
    CHECK.assert_answers(CHECK.receivers(str(tmp_path)))
