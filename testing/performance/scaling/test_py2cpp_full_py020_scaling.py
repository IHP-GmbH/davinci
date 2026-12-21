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
"""The timing guards of ``testing/unit/test_py2cpp_full_py020.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from davinci import flatweight
from davinci import _port_p8_cmds as commands

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py020 as unit  # noqa: E402

cpu = unit.cpu
design = unit.design
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["variant_matrix", "native_plan", "identity_frames", "weighted_flat_totals"])
def test_column_and_plan_scaling(tmp_path, operation):
    def prepare(n):
        core = design(tmp_path / "scale.gds", copies=n)
        core.read_layer(1, 0)
        ct = dict(cell=np.zeros(n, "i4"), angle=np.full(n, 45.), mag=np.ones(n), mirror=np.zeros(n, "u1"))
        layer = SimpleNamespace(layout=SimpleNamespace(cell_count=1, cell_trans_columns=lambda: ct))
        plan = commands.native_plan(core)
        cells = np.arange(n, dtype="i8") % plan["n_cells"]
        calls = {"variant_matrix": lambda: commands.variant_matrix(ct), "native_plan": lambda: commands.native_plan(core),
                 "identity_frames": lambda: commands.identity_frames(layer, np.arange(n)),
                 "weighted_flat_totals": lambda: flatweight.weighted_flat_totals(plan, cells, cells)}
        return calls[operation]

    assert_scaling(prepare, 256)
