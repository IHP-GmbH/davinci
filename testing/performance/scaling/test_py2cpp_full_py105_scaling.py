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
"""The timing guards of ``testing/unit/test_py2cpp_full_py105.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py105 as unit  # noqa: E402

audit_of = unit.audit_of
counters = unit.counters
pytestmark = unit.pytestmark


def test_decide_meets_scales_linearly():
    def prepare(size):
        _audit, native = audit_of([[20 * i, 0, 20 * i + 10, 10] for i in range(size)])
        rows = np.asarray(native.clean())[::-1].copy()
        bits = np.random.default_rng(5).integers(0, 3, size=size).astype(np.uint8)
        keep = (_audit, native)

        def call():
            return _kernel.selection_decide_meets(keep[1], rows, bits, False, 1.0)

        return call

    assert_scaling(prepare, 1 << 15)
