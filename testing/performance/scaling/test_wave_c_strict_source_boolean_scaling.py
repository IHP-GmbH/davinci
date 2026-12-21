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
"""The timing guards of ``testing/unit/test_wave_c_strict_source_boolean.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import klayout.db as kdb
import numpy as np
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_strict_source_boolean as unit  # noqa: E402

_box = unit._box
_raw = unit._raw
native = unit.native


def test_large_argument_work_scales_with_the_rows():
    """N and 10 N small raw rows under one many-vertex argument: no per-row boolean with it.

    Counts what ran (W324): the whole-layer engine calls one source boolean makes
    are the same for 10x the rows -- the per-row form made one boolean per row,
    each with the 2,000-vertex argument.
    """
    circle = kdb.Polygon(kdb.Box(-20000, -20000, 20000, 20000)).round_corners(0, 19000, 2000)
    calls = []
    for n in (400, 4000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        rows = [_box(-9000 + 30 * i, -9000 + 30 * j, -8980 + 30 * i, -8980 + 30 * j)
                for i, j in ((k % side, k // side) for k in range(n))]
        a, b = _raw(rows, 32), _raw([circle], 32)
        before = _kernel.port_p2_source_boolean_engine_calls()
        got = _kernel.port_p2_source_boolean(a, b, "not")
        calls.append(_kernel.port_p2_source_boolean_engine_calls() - before)
        assert got.count() == 0                        # every row lies inside the circle
    assert calls[0] == calls[1] == 3, calls
