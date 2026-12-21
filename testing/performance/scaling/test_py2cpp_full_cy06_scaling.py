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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy06.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _core
from davinci.arrays import EdgePairArray
from davinci.layer import Layer

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy05 import design  # noqa: E402
import test_py2cpp_full_cy06 as unit  # noqa: E402

calibration = unit.calibration
cpu = unit.cpu
pytestmark = unit.pytestmark


def test_dispatch_scaling(tmp_path, monkeypatch):
    core = design(tmp_path)
    calibration(monkeypatch)
    path = tmp_path / "scale.lyrdb"

    def prepare(n):
        z = np.arange(n, dtype=np.int32)
        layer = Layer("edge_pair", 4, 0, layout=core, edge_pair_array=EdgePairArray(*([z] * 8)))

        def write():
            report = _core.Report(path, core, threads=1)
            assert report.add_output(layer, notes=None) == n
        return write

    assert_scaling(prepare, 4096)
