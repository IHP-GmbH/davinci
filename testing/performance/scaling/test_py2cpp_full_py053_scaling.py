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
"""The timing guards of ``testing/unit/test_py2cpp_full_py053.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from davinci import _cppresolve, _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py052 import cpu  # noqa: E402, F401
import test_py2cpp_full_py053 as unit  # noqa: E402

pytestmark = unit.pytestmark


@pytest.mark.parametrize("name", ["sides", "cells", "turns"])
def test_lift_scaling(monkeypatch, name):
    monkeypatch.setattr(_cppresolve, "LIFT_MIN_COPIES", 0)

    def make(n):
        cells = np.arange(n, dtype=np.int64) % 7
        zeros = np.zeros(n, np.int64)
        if name == "cells":
            pins = _kernel.facade_column(zeros, _native=True)
            identities = np.arange(7)
            return lambda: _kernel.frame_cell_metadata(identities, cells, pins)
        if name == "turns":
            data = dict(cell=cells, angle=zeros.astype(float), mag=np.ones(n), mirror=zeros)
            core = SimpleNamespace(cell_count=7, cell_trans_columns=lambda: data)
            return lambda: _cppresolve._turns(core)
        offsets = np.arange(n + 1, dtype=np.int64)
        sizes = np.ones(n, np.int64)
        side = SimpleNamespace(_host_row_vertices=lambda: (cells, cells, sizes, offsets)), {"cell": cells}
        plan = {"_flat_multiplicity": np.ones(7, np.int64)}
        return lambda: _cppresolve._lift_sides("and", side, side, plan)

    assert_scaling(make, 2048)
