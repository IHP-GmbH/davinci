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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy66.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

import numpy as np
import pytest
from davinci import _kernel, expressions
from davinci.writer import lyrdb_calibration as cal

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy66 as unit  # noqa: E402

cpu = unit.cpu
import_numbers = unit.import_numbers


def scale_call(operation, n):
    numbers = np.arange(n, dtype=np.int32)
    if operation == "property":
        return partial(import_numbers, numbers[::-1], n)
    if operation == "attribution":
        return partial(_kernel.facade_attributed_rows, numbers, numbers[::-1], 0)
    if operation == "generated":
        return partial(_kernel.facade_generated_rows, numbers, numbers, np.ones(n, np.uint32), numbers, numbers, 1)
    if operation == "truth":
        return partial(expressions._truth, np.resize(np.array([None, 0, "text"], object), n), n)
    if operation == "input":
        ctx = expressions.Context(n, keyed={"area": {"metal": np.resize(np.array([None, 2, "x"], object), n)}})
        return partial(expressions.compile_expression("area(metal)").run, ctx)
    if operation == "orders":
        return partial(cal.balanced_orders, tuple(range(n)))
    if operation == "median":
        return partial(cal._median_int, range(n, 0, -1))
    if operation == "measure":
        return partial(_kernel.facade_calibration_measure, tuple(i % 10 for i in range(n)), 1, lambda *_: (1, 2))
    if operation == "select":
        return partial(cal.select_width, {"median_ns": {i: n - i for i in range(n)}}, {})
    return partial(_kernel.facade_calibration_availability, tuple(range(n)))


@pytest.mark.parametrize("operation", ["property", "attribution", "generated", "truth", "input",
                                       "orders", "median", "measure", "select", "availability"])
def test_column_scaling(operation):
    assert_scaling(lambda n: scale_call(operation, n), 2000)


@pytest.mark.parametrize("call", [cal._median_int, _kernel.facade_calibration_availability])
def test_pinned_calibration_scaling(call):
    def prepare(size):
        values = _kernel.facade_column(np.arange(size, dtype=np.uint64) + np.uint64(2**63), _native=True)
        return partial(call, values)

    assert_scaling(prepare, 2000)
