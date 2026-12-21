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
"""The timing guards of ``testing/unit/test_wave_c_strict_identity.py``, moved here: performance, not correctness.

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

import test_wave_c_strict_identity as unit  # noqa: E402

_raw = unit._raw
_rotated = unit._rotated
native = unit.native


def test_identity_scales_with_the_columns():
    """N and 10 N rows of repeated values answer by value, not by pairs."""
    for n in (1000, 10000):  # loop-ok: two sizes
        rings = [_rotated([(10 * (i % 7), 0), (10 * (i % 7), 5), (10 * (i % 7) + 5, 5), (10 * (i % 7) + 5, 0)], i % 4)
                 for i in range(n)]
        got = _kernel.port_p2_identity(_raw(rings), _raw(rings[:3]), False)
        assert len(got) == sum(1 for i in range(n) if i % 7 < 3)
