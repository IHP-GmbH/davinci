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
"""The timing guards of ``testing/unit/test_wave_c_strict_counted_merge.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_strict_counted_merge as unit  # noqa: E402

_box = unit._box
_raw = unit._raw
native = unit.native


def test_counted_merge_work_scales_with_the_layer():
    """N and 10 N abutting pairs on one baseline: the swept work grows 10x, no sweep grows.

    Counts what ran (the vertices handed to the counted sweeps and the largest
    single sweep), not a wall time: a sweep is quadratic in the horizontal edges
    one scanline holds, so the work is bounded by banding the layer. Measured
    before the bands: 3,000 pairs 0.48 s, 30,000 pairs 126 s.
    """
    fed, largest = [], []
    for n in (2000, 20000):  # loop-ok: two sizes
        rows = [_box(30 * i + d, 0, 30 * i + d + 20, 20) for i in range(n) for d in (0, 10)]
        before = _kernel.port_p2_coverage_work()[0]
        got = _kernel.port_p2_merge(_raw(rows, 32), 2)
        after, most = _kernel.port_p2_coverage_work()
        fed.append(after - before)
        largest.append(most)
        assert got.count() == n
    assert 9 * fed[0] <= fed[1] <= 12 * fed[0], fed     # linear: about 10x for 10x the rows
    assert largest[1] <= 2 * 2048 + 64, largest         # every sweep stays one band
