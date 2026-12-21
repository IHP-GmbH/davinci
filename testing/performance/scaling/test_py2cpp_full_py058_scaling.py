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
"""The timing guards of ``testing/unit/test_py2cpp_full_py058.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import davinci

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _cmdnets as cn  # noqa: E402
import _gdsgen as g  # noqa: E402
import test_py2cpp_full_py058 as unit  # noqa: E402

_generated = unit._generated
cpu = unit.cpu
pytestmark = unit.pytestmark


def test_extraction_scaling(tmp_path):
    layout = cn.opened(str(tmp_path))
    like = cn.layers(layout)[0]

    def prepare(n):
        rings = [cn.box(4 * i, 0, 4 * i + 1, 1) for i in range(n)]
        layer = _generated(4, rings, np.int32, like)
        conn = layout.connectivity()

        def call():
            conn.connect(layer, layer)
            answer = conn.nets(layer)
            assert len(answer.net_ids) == n
        return call
    assert_scaling(prepare, 1536)


def test_partition_scaling_with_layer_count(tmp_path):
    layout = cn.opened(str(tmp_path))

    def prepare(n):
        layers = [_generated(i, [], np.int32) for i in range(n)]
        conn = layout.connectivity()
        for layer in layers:
            conn.connect(layer, layer)

        def call():
            conn.connect(layers[-1], layers[-1])
            conn.extract()
            assert len(conn._labels) == n and conn._n_nets == 0
        return call
    assert_scaling(prepare, 64)


def test_copy_reader_binding_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(davinci.settings, "flat_ratio_force_flattening", 0.99)

    def prepare(n):
        path = tmp_path / f"array-{n}.gds"
        leaf = g.structure("LEAF", g.boundary(1, 0, cn.box(0, 0, 4, 4)))
        path.write_bytes(g.library(leaf + g.structure("TOP", g.aref("LEAF", 0, 0, n, 1, 20, 20))))
        layout = davinci.Layout(str(path), top_cell="TOP")
        layer = layout.read_layer(1, 0)
        conn = layout.connectivity()
        conn.connect(layer, layer)
        conn.extract()
        assert conn._deep and conn._n_nets == n
        return lambda: conn._answer_rings(0)
    assert_access_scaling(prepare, 512, constant=True, max_size=32_000)
