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
"""``without_bbox_height`` -- the Y extent, complemented.

THE COMPLEMENT OF THE HALF-OPEN WINDOW, which is what separates it
from the ratio filters' complement: a row whose height is exactly the
upper bound is OUTSIDE the window and therefore KEPT here.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

import pytest

from _flatoracle import SelectOracle


CHECK = SelectOracle("without_bbox_height", (20,))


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
