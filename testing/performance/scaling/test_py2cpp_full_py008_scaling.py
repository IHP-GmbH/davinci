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
"""The timing guards of ``testing/unit/test_py2cpp_full_py008.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel
from davinci._port_p8_cmds import flat_owner, retain_read_lifetime
from davinci.layer import Layer

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
from test_py2cpp_full_f0 import _open  # noqa: E402
import test_py2cpp_full_py008 as unit  # noqa: E402

pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["flat", "facts"])
def test_polygon_columns_scale(operation):
    def command(n):
        sizes = np.full(n, 3, "i8")
        x = np.tile(np.array([0, 2, 1], "i4"), n)
        y = np.tile(np.array([0, 0, 1], "i4"), n)
        like = Layer("polygon", 1, 0, layout=Registry())
        if operation == "flat":
            return lambda: flat_owner(like, x, y, sizes)
        owner = flat_owner(like, x, y, sizes)
        rows = np.arange(0, n, 2, dtype="i8")
        return lambda: owner.select(rows).polygon_array.ring

    assert_scaling(command, 8192)


def test_read_lookup_scales(tmp_path):
    def command(n):
        layout = _open(tmp_path).core
        pin = _kernel.facade_column([0], "int32", _native=True)
        store = layout.store
        for i in range(n):
            store.register(i, 0, "polygon", pin, pin, None, None, None)
        unrelated = Layer.from_vertices(0, 0, np.array([4], "i4"), np.array([4], "i4"), [1])
        unrelated._layout = layout
        return lambda: retain_read_lifetime(unrelated)

    assert_access_scaling(command, 8192)
