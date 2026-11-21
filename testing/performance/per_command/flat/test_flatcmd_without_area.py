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
"""S10 gate for both ``without_area`` variant rows.

THE COST HALF. The correctness replay this file used to carry moved
to ``testing/unit/test_flatoracle_without_area.py`` on 2026-09-04 (user
directive). What is left is the wall and RSS bound alone.
"""

import pytest

from _group1_batch import CommandCheck


# S8 VAR 27: 36.39 s and 6.927 GiB over 18,393,431 subject rows.
CHECK = CommandCheck("without_area", (27, 28),
                     "MATRIX VAR 27: dv=36.39s,6.927G",
                     18_393_431, 36.39, 6.927)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_fixture_scale_performance(replays):
    """Apply the scaled S8 wall and RSS bounds."""
    CHECK.assert_performance(replays)
