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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy55.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel
from davinci.props import Props
from davinci.writer import density_notes

from test_py2cpp_full_cy46_scaling import assert_linear

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy55 as unit  # noqa: E402

cpu_route = unit.cpu_route
rectangle = unit.rectangle


@pytest.mark.parametrize("kind", ["boxes", "grid", "pack", "density"])
def test_density_scaling(kind):
    def prepare(n):
        if kind == "boxes":
            offsets = np.arange(n+1, dtype=np.int64)
            points = np.arange(n, dtype=np.int32)
            arrays = (None, offsets, offsets, points, points)
            return lambda: density_notes.polygon_boxes(arrays, _native=True)
        if kind == "density":
            region = rectangle(None)
            return lambda: _kernel.port_p6_density(region, None, (1, 1), (1, 1), (0, 0), (n, 1),
                                                   None, None, _properties=True)
        props = Props(n)
        for name, value in zip(("density_num2", "density_den2", "density_lo_ppm", "density_hi_ppm", "density_mode"),
                               (1, 4, 0, 500000, 1)):
            props.put(name, value)
        boxes = [np.arange(n, dtype=np.int64)]*4
        return lambda: density_notes._local_density_notes(props, boxes, 1000, packed=kind == "pack")

    assert_linear(prepare, 512 if kind in ("grid", "pack") else 16384)
