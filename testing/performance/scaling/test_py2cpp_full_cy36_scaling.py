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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy36.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from functools import partial

import numpy as np
import pytest
from davinci import _kernel as kernel
from davinci.props import Props

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy36 as unit  # noqa: E402

_box = unit._box
_region = unit._region
cpu = unit.cpu


def _timed(method, n):
    if method == "property":
        call = partial(kernel.port_p2_property_column, 3., n)
    elif method == "numbers":
        call = partial(kernel.port_p2_property_column, np.arange(2*n, dtype="i4")[::-2], n)
    elif method == "holes":
        sizes = np.zeros(n, dtype="i8")
        call = partial(kernel.port_row_hole_loops, [], [], sizes)
    elif method == "join":
        x = np.arange(n, dtype="i8") * 2
        y = x + 1
        call = partial(kernel.port_p2_join_indices, x, y)
    else:
        source = _region([_box(8*i, 8*i+4) for i in range(n)])
        merged, held = kernel.port_p2_merge_groups(source)
        props = Props(n)
        props.put("num", np.arange(n))
        props.put("text", "k")
        call = {"columns": held.columns, "merge": lambda: kernel.port_p2_merge_groups(source),
                "identity": lambda: kernel.port_p2_identity(source, source),
                "properties": lambda: kernel.port_p2_merged_properties(source, merged, props, False, held)}[method]
    return call


@pytest.mark.parametrize("method,n", [("property", 20000), ("numbers", 20000), ("holes", 12000), ("join", 16000),
                                      ("columns", 1000), ("identity", 300), ("merge", 200), ("properties", 600)])
def test_tenfold_rows(method, n):
    if method == "columns":
        assert_access_scaling(lambda count: _timed(method, count), n)
    else:
        assert_scaling(lambda count: _timed(method, count), n)
