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
"""The timing guards of ``testing/unit/test_wave_c_strict_inside.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import klayout.db as kdb
import numpy as np
import pytest
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_strict_inside as unit  # noqa: E402

_box = unit._box
_merged = unit._merged
_polygons = unit._polygons
native = unit.native


@pytest.mark.parametrize("sloped", [False, True])
def test_huge_argument_work_scales_with_the_receiver(sloped):
    """One die-wide argument against N and 10 N small receivers: no exact pair test
    when it is rectilinear, one per receiver when it is an octagon; answers exact."""
    pairs = []
    for n in (500, 5000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        cells = [(i % side, i // side) for i in range(n)]
        receiver = [_box(100 + 40 * i, 100 + 40 * j, 120 + 40 * i, 120 + 40 * j) for i, j in cells]
        receiver += [_box(-500 - 40 * i, 100 + 40 * j, -480 - 40 * i, 120 + 40 * j) for i, j in cells]
        span = 200 + 40 * side
        if sloped:
            cut = 50
            argument = [kdb.Polygon([kdb.Point(*p) for p in (
                (cut, 0), (span - cut, 0), (span, cut), (span, span - cut),
                (span - cut, span), (cut, span), (0, span - cut), (0, cut))])]
        else:
            argument = [_box(0, 0, span, span)]
        mine, theirs = _merged(receiver, 32), _merged(argument, 32)
        before = _kernel.port_p3_inside_exact_pairs()
        answered = _kernel.port_p3_inside_area_answers()
        got = _kernel.port_p3_relation(mine, theirs, "inside")
        pairs.append(_kernel.port_p3_inside_exact_pairs() - before)
        assert _kernel.port_p3_inside_area_answers() == answered + 1
        assert len(got) == n
        rows = _polygons(mine)
        assert all(rows[int(r)].bbox().left >= 0 for r in got)
    if sloped:
        assert pairs == [500, 5000]
    else:
        assert pairs == [0, 0]
