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
"""The timing guards of ``testing/unit/test_wave_c_interacting_kernel.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from math import ceil, sqrt
from pathlib import Path

import pytest
import davinci

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_interacting_kernel as unit  # noqa: E402

_scene = unit._scene
native_route = unit.native_route


@pytest.mark.performance
def test_tenfold_scene_stays_near_linear(tmp_path):
    """Ten times the receivers and argument vertices: the per-receiver time stays flat (the per-group form was quadratic)."""
    @contextmanager
    def prepare(receivers):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            _scene(folder / "scale.gds", ceil(sqrt(receivers)), "flat")
            layout = davinci.Layout(str(folder / "scale.gds"))
            mine, theirs = layout.read_layer(1, 0), layout.read_layer(2, 0)
            mine.interacting(theirs).size  # noqa: B018 -- warm the merged views
            yield lambda: mine.not_interacting(theirs).size
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 160, fresh=True, max_size=16000)
