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
"""The timing guards of ``testing/unit/test_py2cpp_full_py057.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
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

import _cmdnets as cn  # noqa: E402
from test_cmd_connect_more import TestConnectImplicitExplicit as _Labels  # noqa: E402
import test_py2cpp_full_py057 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark


def test_stack_gate_scaling(tmp_path):
    layout = cn.opened(str(tmp_path))
    a = cn.layers(layout)[2]

    def prepare(n):
        netter = layout.connectivity()
        for _ in range(n):
            copy = a.select([0])
            netter.connect(copy, copy)
        pairs = _kernel._stack_declarations(netter)
        before = tuple(netter._layers), pairs

        def call():
            netter._any_deep()
            assert netter._extends(before, pairs)
        return call
    assert_scaling(prepare, 80)


def test_name_declaration_scaling(tmp_path):
    layout, metal, labels = _Labels._with_labels(tmp_path, "scaling")

    def prepare(n):
        conn = layout.connectivity()
        names = ["VDD", "CLK"] * n

        def call():
            conn.clear_connections()
            conn.connect(metal, labels)
            conn.connect_explicit(names)
            np.testing.assert_array_equal(conn.nets(metal).net_ids, [0, 0, 0])
        return call
    assert_scaling(prepare, 1024)
