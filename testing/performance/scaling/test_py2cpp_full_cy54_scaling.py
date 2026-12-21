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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy54.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as core

from test_py2cpp_full_cy50_scaling import check_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy50 import refusal  # noqa: E402
import test_py2cpp_full_cy54 as unit  # noqa: E402

cpu = unit.cpu
plan = unit.plan
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["copy", "reals", "slots"])
def test_retention_scaling(operation):
    def prepare(n):
        if operation == "slots":
            cols = [core.PortP5Column([7])] * n
            return lambda: core.PortP5Columns(cols)[:]
        if operation == "reals":
            values = np.ones(n * 2, np.float32)[::2]
            return lambda: core.port_p5_unit_magnification(values)
        values = np.arange(2*n, dtype=">i2")[::-2]
        return lambda: core.PortP5Column(values)

    check_scaling(prepare, 8192)


def test_compact_column_construction_scaling():
    def prepare(n):
        columns = [np.broadcast_to(np.int32(-7), (n,))] * n
        return lambda: core.PortP5Columns(columns)

    check_scaling(prepare, 1024)


@pytest.mark.parametrize("case", ["sequence", "float_snapshot", "alias"])
def test_column_admission_scaling(case):
    def prepare(n):
        if case == "sequence":
            values = list(range(n))
            return lambda: core.PortP5Column(values)
        if case == "alias":
            values = [np.array([1, 2], np.int32)] * n
            return lambda: core.PortP5Columns(values)
        p = plan()
        p["ct_angle"] = np.zeros(n, dtype=np.float64)
        x = np.empty(0, np.int32)
        return lambda: refusal(ValueError, "merge interaction groups: invalid lift columns",
                               core.port_p5_lift_groups, p, x, x, [], [], [], [], threads=1)

    check_scaling(prepare, 4096)
