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
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>.
"""The timing guards of ``testing/unit/test_py2cpp_full_cy32.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci._kernel import NumericProps

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy32 as unit  # noqa: E402

cpu_route = unit.cpu_route


class _ForeignName(str):
    def __hash__(self):
        return str.__hash__(self)


def _timed_operation(method, size):
    props = NumericProps(size)
    rows = np.arange(size, dtype=np.int64)[::-1].copy()
    props.put(_ForeignName("x") if method == "foreign_join" else "x", rows)
    props.put("text", np.resize(np.array(["", None, "longer string for a property column"], object), size))
    groups = rows % (size // 2)
    call = {"copy": props.copy, "select": lambda: props.select(rows),
            "concat": lambda: props.concat(props), "join_max": lambda: props.join_max(groups, size // 2),
            "foreign_join": lambda: props.join_max(groups, size // 2)}[method]
    return call


@pytest.mark.parametrize("method", ["copy", "select", "concat", "join_max", "foreign_join"])
def test_tenfold_row_scaling(method):
    assert_scaling(lambda n: _timed_operation(method, n), 6000)
