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
"""The timing guard of ``testing/unit/test_py2cpp_full_py064.py``: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file, whose
helpers and fixture are bound below under their own names.
"""

import os
import sys

import numpy as np

from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py064 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def test_edge_xor_scaling():
    def prepare(n):
        rng = np.random.default_rng(64)
        mine = unit.edges(unit.random_rows(rng, n, span=4 * int(np.sqrt(n)) + 20))
        theirs = unit.edges(unit.random_rows(rng, n, span=4 * int(np.sqrt(n)) + 20))
        return lambda: _kernel.port_p2_edges(mine, theirs, "xor")

    assert_scaling(prepare, 4000)
