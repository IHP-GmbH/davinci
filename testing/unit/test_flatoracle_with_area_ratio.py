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
"""``with_area_ratio`` -- the BOX's area over the POLYGON's.

THE RATIO IS BIGGER FOR A WORSE FIT, and the direction is measured
rather than guessed: a rectangle reads 1, an L reads 25/16, a triangle
and a diamond read 2, a 64-gon reads about 1.2753 and a vertex-first
octagon about 1.4142. The decks' own circle test is the window (1.270, 1.276), and
this fixture carries a shape inside it and one outside.

THE WINDOW CLOSES AT BOTH ENDS, which the length filters' does not.
The reference registers its ratio filters with ``min_included`` and
``max_included`` both defaulting to true, so the exact form and the
two-bound form are the same comparison and ``with_area_ratio(2)``
keeps the triangle.

NO FLOAT IS FORMED. The measurement stays a fraction of integers and
the bound is read from its printed digits, so the comparison is a
cross-multiplication through ``wideint``.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

import pytest

from _flatoracle import SelectOracle


CHECK = SelectOracle("with_area_ratio", (1, 2, 3, 4, 21))


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_all_variant_rows_are_measured():
    """Require the owned MATRIX rows in the oracle."""
    CHECK.assert_matrix()


@pytest.mark.parametrize("pair", CHECK.answers, ids=CHECK.ids())
def test_stored_klayout_answer(pair, replays):
    """Reproduce one immutable KLayout answer."""
    CHECK.assert_answer(pair, replays)
