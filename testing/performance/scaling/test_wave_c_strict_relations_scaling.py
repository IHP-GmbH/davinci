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
"""The timing guards of ``testing/unit/test_wave_c_strict_relations.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_strict_relations as unit  # noqa: E402

_box = unit._box
_region = unit._region
native = unit.native


def test_whole_layer_work_scales_with_the_receiver():
    """N and 10 N receivers against one die-wide argument: one call each, exact counts."""
    for n in (500, 5000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        receiver = [_box(100 + 40 * i, 100 + 40 * j, 120 + 40 * i, 120 + 40 * j)
                    for i, j in ((k % side, k // side) for k in range(n))]
        span = 200 + 40 * side
        mine, theirs = _region(receiver, 32), _region([_box(0, 0, span, span)], 32)
        before = _kernel.port_p3_relation_whole_answers()
        assert len(_kernel.port_p3_relation(mine, theirs, "overlapping")) == n
        assert len(_kernel.port_p3_relation(mine, theirs, "outside")) == 0
        assert len(_kernel.port_p3_relation(theirs, mine, "covering", 1, 2**63 - 1)) == 1
        assert _kernel.port_p3_relation_whole_answers() == before + 3
