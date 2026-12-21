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
"""The timing guards of ``testing/unit/test_py2cpp_full_py019.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager
from functools import lru_cache

import pytest
from davinci import Layout

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_py019 as unit  # noqa: E402

HOLE = unit.HOLE
TRI = unit.TRI
_file = unit._file
cpu = unit.cpu
pytestmark = unit.pytestmark


@pytest.mark.parametrize("override", [False, True])
def test_tenfold_scoped_reads(tmp_path, override):
    @lru_cache(maxsize=1)
    def source(n):
        rows = [[TRI] * n, [HOLE] * n, [], []]
        layout = Layout(_file(tmp_path, rows, [(3, 1, 0, 0)]), top_cell="root")
        if override:
            layout.core.set_read_scope(None)
        return layout

    @contextmanager
    def prepare(n):
        layout = source(n)
        layer = None

        def read():
            nonlocal layer
            layer = layout.read_layer(5, 1)

        yield read
        assert layer.size == n and layout.core._forget(5, 1, "polygon")

    assert_scaling(prepare, 256, fresh=True)


def test_tenfold_lazy_csr(tmp_path):
    @lru_cache(maxsize=1)
    def graph_file(n):
        return _file(tmp_path, [[]] * n, [(0, i, 0, 0) for i in range(1, n)], [f"C{i}" for i in range(n)])

    @contextmanager
    def prepare(n):
        layout = Layout(graph_file(n))
        yield lambda: layout.cell_graph
        assert layout.cell_graph.nnz == n - 1

    assert_scaling(prepare, 256, fresh=True)
