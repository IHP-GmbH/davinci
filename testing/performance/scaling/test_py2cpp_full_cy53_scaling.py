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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy53.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as core

from test_py2cpp_full_cy50_scaling import check_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy53 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["admit", "export"])
def test_text_scaling(operation):
    def prepare(n):
        words = ["λ", ""] * (n // 2)
        ids = np.arange(n, dtype=np.int32)
        if operation == "admit":
            return lambda: core.port_p5_take_texts(words, ids, own=True)
        held = core.port_p5_take_texts(words, ids, own=True)
        return lambda: core.port_p5_take_texts(held, ids)

    check_scaling(prepare, 4096)
