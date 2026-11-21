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
"""S10 gate for ``without_bbox_aspect_ratio``.

THE COST HALF. The correctness replay lives in
``testing/unit/test_flatoracle_without_bbox_aspect_ratio.py`` and runs on every change;
what is left here is the wall and RSS bound alone.

HISTORICAL CALIBRATION OF THE REMOVED TORCH ROUTE.
THE CALIBRATION WAS SINGLE-THREADED, ON PURPOSE. The P5 baseline was
taken on a machine carrying five live agents at a load average near
280 on 24 cores. With torch fanning every tensor op out to 22 threads
that never get scheduled together, ``with_area_ratio`` over these same
78 400 rows measured 122 SECONDS; on ONE thread it is 0.159 s. A
multi-threaded number would have measured the other agents, so the
bound below is derived from the one-thread figure and the holder's own
margin absorbs the difference.
"""

import pytest

from _group1_batch import CommandCheck


# P5 2026-09-04, one thread, 78 400 rows of
# `generated/group_14_selectors/perf.gds`: 0.038 s, 0.0205 GiB.
CHECK = CommandCheck("without_bbox_aspect_ratio", (10,),
                     "group 14 P5: dv=0.038s,0.0205G at 78,400 rows, "
                     "one thread", 78400, 0.038, 0.0205)


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_fixture_scale_performance(replays):
    """Apply the scaled P5 wall and RSS bounds."""
    CHECK.assert_performance(replays)
