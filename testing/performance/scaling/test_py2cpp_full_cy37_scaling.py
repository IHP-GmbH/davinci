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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy37.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy37 as unit  # noqa: E402

_cpu = unit._cpu
boxes = unit.boxes
pytestmark = unit.pytestmark


@pytest.mark.parametrize("kind", ["number", "unicode", "object", "scalar", "syntax", "arguments"])
def test_compiler_and_column_scaling(kind):
    def prepare(n):
        # With no projected rows each sample measures admission and compilation.
        region = boxes(0)
        values = np.arange(n) % 3
        if kind == "unicode":
            values = values.astype("U1")
        elif kind == "object":
            values = values.astype(object)
        elif kind == "scalar":
            values = np.array("4", object)
        args = {"v": values}
        tree = ("name", "v")
        if kind == "arguments":
            args = {f"v{i}": i for i in range(n)}
            tree = ("name", "v0")
        if kind == "syntax":
            args = {"v": 1}
            tree = ("seq", [("var", f"v{i}", ("call", "put", [("name", "v"), tree])) for i in range(n)])
        return lambda: _kernel.port_p2_expression_rows(region, tree, None, args, 1, original=[], stored_rows=n)

    assert_scaling(prepare, 512)
