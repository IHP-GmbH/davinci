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
"""The timing guards of ``testing/unit/test_py2cpp_full_py013.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci.layer import Layer
from davinci.results import Box

from test_py2cpp_full_py010_scaling import column_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_layer import Registry  # noqa: E402
import test_py2cpp_full_py013 as unit  # noqa: E402

pytestmark = unit.pytestmark


def test_kept_forget_cost_is_independent_of_vertex_count():
    def command(n):
        x = np.arange(n, dtype="i4")
        layer = Layer.from_vertices(4, 0, x, x, [n])
        layer._kept_as_view = True
        return layer.forget
    column_scaling(command, 32768, constant=True)


def test_rectangle_cost_is_independent_of_source_size():
    def command(n):
        x = np.arange(n, dtype="i4")
        owner = Layer.from_vertices(1, 0, x, x, [n], layout=Registry())
        return lambda: Box((0, 0, 1, 1), 1000, 32, (owner.layout, 1, 0)).to_polygon_set()
    column_scaling(command, 32768, constant=True)
