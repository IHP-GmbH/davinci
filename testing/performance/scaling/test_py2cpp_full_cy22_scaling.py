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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy22.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_cy19_scaling import scaling
from test_py2cpp_full_cy21_scaling import box_stream

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy19 import KEY  # noqa: E402
import test_py2cpp_full_cy22 as unit  # noqa: E402

cpu = unit.cpu


@pytest.mark.parametrize("op", ["area", "edges", "distance"])
def test_check_scaling(op):
    def prepare(n):
        stream = box_stream(n)
        source = kernel.Region.from_merged_rings(KEY, *stream)
        partner = kernel.Region.from_merged_rings(KEY, stream[0] + 4, stream[1], stream[2])
        return {"area": lambda: source.rows_sharing_area(partner, False), "edges": source.kernel_edges,
                "distance": lambda: source.distance_pairs(partner, "empty", "empty", "two_layer", 1,
                                                          False, True, "projection", 90., "never",
                                                          0, -1, False, True, False)}[op]
    scaling(prepare, 1000)
