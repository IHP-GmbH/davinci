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
"""The timing guards of ``testing/unit/test_py2cpp_full_py043.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cpphier as hier

from test_py2cpp_full_py042_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py042 import read, rectangle  # noqa: E402
import test_py2cpp_full_py043 as unit  # noqa: E402

Part = unit.Part
cpu = unit.cpu
pytestmark = unit.pytestmark


def test_projection_scaling(tmp_path):
    def prepare(n):
        _, layer = read(tmp_path / f"scale{n}.gds", [rectangle()], copies=n)
        part = hier._note_projection(Part(), layer._source, np.array([0], dtype=np.int64))
        return lambda: hier._exact_stream(part)
    scaling(prepare, 2400, max_size=32_000)


def test_selection_and_image_scaling():
    from test_port_p7_rows import _audit

    def prepare(n):
        # Collinear separated boxes leave all stored IDs in the clean selection.
        boxes = [(3*i, 0, 3*i+2, 4) for i in range(n)]
        impl, _ = _audit(boxes)
        cells = np.zeros(n, dtype=np.int64)

        def call():
            audit = hier._Audit(impl, cells)
            return audit.images()
        return call
    scaling(prepare, 1600)
