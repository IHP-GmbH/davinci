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
"""The timing guards of ``testing/unit/test_wave_c_strict_expression.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import klayout.db as kdb
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_strict_expression as unit  # noqa: E402

_layer = unit._layer
native = unit.native


def _donuts(n):
    """n keyhole donuts in a row (each 1 hole), and n plain boxes beside them."""
    out = []
    for i in range(n):  # loop-ok: fixture
        donut = kdb.Polygon(kdb.Box(3000 * i, 0, 3000 * i + 2000, 2000))
        donut.insert_hole(kdb.Box(3000 * i + 500, 500, 3000 * i + 1500, 1500))
        out += [donut, kdb.Polygon(kdb.Box(3000 * i, 5000, 3000 * i + 1000, 6000))]
    return out


def test_hole_loops_work_scales_with_the_rows(tmp_path):
    """N and 10 N rows: the runs the hole count links grow exactly 10x (W324, counted)."""
    work = []
    for n in (100, 1000):  # loop-ok: two sizes
        layer = _layer(tmp_path, _donuts(n), merged=False)
        before = _kernel.port_hole_loop_work()
        assert layer.split_if("shape.holes == 1")[0].size == n
        work.append(_kernel.port_hole_loop_work() - before)
    assert work[1] == 10 * work[0] > 0, work
