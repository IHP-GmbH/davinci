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
"""The timing guards of ``testing/unit/test_py2cpp_full_py062.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_py062 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def spread(count, shift):
    side = int(count ** 0.5) + 1
    at = np.arange(count, dtype=np.int64)
    x0, y0 = (at % side) * 20 + shift, (at // side) * 20 + shift
    x = np.stack([x0, x0, x0 + 10, x0 + 10], axis=1).ravel()
    y = np.stack([y0, y0 + 10, y0 + 10, y0], axis=1).ravel()
    return _kernel.Region.from_rings(1, x, y, np.full(count, 4, dtype=np.int64), merge=True)


def test_the_gates_and_the_overlap_scale_linearly(monkeypatch):
    def work(n):
        whole, other = spread(n, 0), spread(max(n // 8, 1), 5)

        def call():
            picked = _kernel._operand_parted_gate(whole, other, 0)
            return _kernel._operand_parted_overlap(picked[0], picked[1], 1.0, picked[2])
        return call

    assert_scaling(work, 4000)
