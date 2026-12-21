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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy68.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_cy19_scaling import scaling
from test_py2cpp_full_cy21_scaling import box_stream

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy68 as unit  # noqa: E402

cpu = unit.cpu


@pytest.mark.parametrize("op", ["cross", "coverage", "join", "pairs"])
def test_predicate_scaling(op):
    def prepare(n):
        if op == "cross":
            # Distinct vertices on the two long sides of a narrow rectangle.
            half = np.arange(n // 2, dtype=np.int32)
            x = np.r_[half, half[::-1]]
            y = np.repeat(np.array([0, 1], np.int32), len(half))
            return lambda: kernel._ring_crosses_itself(x, y)
        stream = box_stream(n)
        if op == "coverage":
            return lambda: kernel.source_coverage(*stream)
        if op == "join":
            return lambda: kernel._join_at_points(*stream, stitch=False)
        ids = np.arange(n, dtype=np.int64)
        return lambda: kernel.ring_pairs_sharing_area(*stream, *stream, ids, ids)
    ceiling = {"cross": 1_280_000, "coverage": 640_000, "join": 80_000, "pairs": 160_000}
    scaling(prepare, 2000, max_rows=ceiling[op])
