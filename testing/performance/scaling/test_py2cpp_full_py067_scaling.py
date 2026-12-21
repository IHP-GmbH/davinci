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
"""The scaling guard of ``testing/unit/test_py2cpp_full_py067.py``: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file, whose
helpers and fixture are bound below under their own names.
"""

import os
import sys

import numpy as np

from davinci import _kernel
from davinci.expressions import compile_expression

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py067 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def boxes(n):
    rng = np.random.default_rng(67)
    x0, y0 = rng.integers(-50000, 50000, n), rng.integers(-50000, 50000, n)
    w, h = rng.integers(1, 900, n), rng.integers(1, 900, n)
    x = np.stack([x0, x0, x0 + w, x0 + w], axis=1).ravel().astype(np.int32)
    y = np.stack([y0, y0 + h, y0 + h, y0], axis=1).ravel().astype(np.int32)
    return _kernel.Region.from_rings(1 << 16, x, y, np.full(n, 4, dtype=np.int64), merge=False)


def test_expression_partition_scaling():
    tree = compile_expression("var p = shape.perimeter; p > 1.5 && shape.area < 0.4").tree

    def prepare(n):
        region = boxes(n)
        return lambda: _kernel.port_p2_expression_partition(region, tree, None, None, 1000)

    assert_scaling(prepare, 4000)
