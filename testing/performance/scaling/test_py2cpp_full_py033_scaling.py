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
"""The timing guards of ``testing/unit/test_py2cpp_full_py033.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
from davinci import _cppcmds as cmds, _kernel as kernel
from davinci.cpproute import CppLayer

from test_py2cpp_full_py030_scaling import scaling
from test_py2cpp_full_scaling import assert_access_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_cmd_edges import _source  # noqa: E402
from test_py2cpp_full_py030 import box  # noqa: E402
import test_py2cpp_full_py033 as unit  # noqa: E402

cpu = unit.cpu
pytestmark = unit.pytestmark
region = unit.region


def _edge_table(n):
    x = np.arange(n, dtype=np.int32)
    return np.column_stack((x, x, x + 1, x))


def test_edge_selection_and_endpoint_scaling():
    def selection(n):
        table = _edge_table(n)
        whole, picked = kernel.Edges.from_rows(0, table), kernel.Edges.from_rows(0, table[::2])
        layer = CppLayer.born("edge", _source([]), whole)
        return lambda: layer._cpp_selection("select", whole, picked)

    def endpoints(n):
        whole = kernel.Edges.from_rows(0, _edge_table(n))
        owner = CppLayer.born("edge", _source([]), whole)
        ref = owner._cpp_selection("select", whole, whole)
        return lambda: ref.edge_array
    scaling(selection, 50_000)
    scaling(endpoints, 80_000)


def test_size_access_and_ring_size_scaling():
    def prepare(n):
        x = (np.arange(n, dtype=np.int64)[:, None] * 8 + [0, 0, 5, 5]).ravel()
        y = np.tile([0, 5, 5, 0], n).astype(np.int64)
        whole = kernel.Region.from_rings(0, x, y, np.full(n, 4, dtype=np.int64), merge=False)
        owner = CppLayer.born("polygon", _source([]), whole)
        ref = owner._cpp_selection("select", whole, whole)
        return lambda: ref.sizes
    scaling(prepare, 8_000)

    def access(n):
        layer = CppLayer.born("edge", _source([]), kernel.Edges.from_rows(0, _edge_table(n)))
        return lambda: layer.size
    assert_access_scaling(access, 3_000, constant=True)


def test_near_gate_and_hollow_release_access_scaling(monkeypatch):
    monkeypatch.setattr(cmds, "_NEAR_PARTNER", True)
    monkeypatch.setattr(cmds, "_NEAR_SHARE", 4)
    monkeypatch.setattr(cmds, "_SPLIT_MIN_ROWS", 4)

    def prepare(n):
        partner = CppLayer.adopt(_source([box(i * 8) for i in range(n)]))
        shapes = region([box(-20)])
        normal = CppLayer.born("polygon", partner, shapes)

        def read():
            assert normal._cpp_small_beside(partner) is shapes
            assert CppLayer.born("polygon", normal, shapes).forget() is True
        return read
    assert_access_scaling(prepare, 1_000, constant=True)
