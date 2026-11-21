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
"""S10 gate for both ``with_perimeter`` variant rows.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_with_perimeter.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

from _group1_batch import CommandCheck


# Conservative row-filter source, S8 VAR 6: 7.11 s and 3.6505 GiB.
CHECK = CommandCheck("with_perimeter", (25, 26),
                     "shared row filter, MATRIX VAR 6: 7.11s,3.6505G",
                     4_082_861, 7.11, 3.6505)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_fixture_scale_performance(replays):
    """Apply the scaled S8 wall and RSS bounds."""
    CHECK.assert_performance(replays)
