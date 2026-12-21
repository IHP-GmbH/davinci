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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy40.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy40 as unit  # noqa: E402

KEY = unit.KEY
_box = unit._box
_columns = unit._columns
_cpu = unit._cpu
_edge_set = unit._edge_set
_layout = unit._layout
_resolve_in_top = unit._resolve_in_top
pytestmark = unit.pytestmark


def _timed(core, variant, name, n):
    if name == "sizing":
        plan = dict(ct_angle=np.zeros(n), ct_mag=np.ones(n))
        return lambda: _kernel.port_p2_regular_sizing(plan, 10, 20)
    if name == "cell":
        plan = dict(cell_of=[1], ident=[-1, 0], _flat_multiplicity=[0, 1], top=0)
        owners = np.zeros(n, dtype=np.int64)
        return lambda: _kernel.port_p2_single_cell(plan, owners, owners)
    ring = _box(0, 10)
    x, y, sizes = _columns([[(a + 16 * i, b) for a, b in ring] for i in range(n)])
    idx = np.arange(n, dtype=np.int64)
    if name == "generated":
        raw = _kernel.Region.from_rings(KEY, x, y, sizes, merge=False)
        cols = _kernel._p2_region_pins(raw)
        frames = _kernel.port_p2_constant(n, 0, owned=True)
        return lambda: _kernel._p2_generated_columns(*cols, [0], frames, True, 1)
    if name == "labelled":
        return lambda: _kernel.port_p2_labelled_merge(KEY, x, y, sizes, idx, idx, idx, 1, owned=True)
    if name in ("resolver32", "resolver64"):
        return _resolve_in_top(core, x, y, sizes, 4 if name == "resolver32" else 8)
    if name == "slopes":
        return lambda: _kernel.port_p2_rows_sloped(x, y, sizes)
    region = _kernel.Region.from_rings(KEY, x, y, sizes, merge=False)
    if name == "project":
        return lambda: _kernel.port_p2_project_region(core, region, variant)
    edges = _edge_set([(16 * i - 3, 2, 16 * i + 12, 2) for i in range(n)])
    op = _kernel.port_p2_clip_prepare if name == "prepare" else _kernel.port_p2_clip_rows
    return lambda: op(edges, (x, y, sizes), "inside_part", region)


@pytest.mark.parametrize("name", [
    "labelled", "slopes", "project", "rows", "prepare", "cell", "sizing", "generated", "resolver32", "resolver64",
])
def test_tenfold_work(tmp_path, name):
    core, variant = _layout(tmp_path)
    assert_scaling(lambda n: _timed(core, variant, name, n), 64)
