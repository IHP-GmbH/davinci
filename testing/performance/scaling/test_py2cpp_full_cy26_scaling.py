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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy26.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy26 as unit  # noqa: E402

_box = unit._box
_cpu = unit._cpu
_hier = unit._hier
_rows = unit._rows
pytestmark = unit.pytestmark


def _timing(name, n):
    h = _hier()
    rows = _rows([_box(12 * i) for i in range(n)])
    empty = _rows([])
    ids = np.arange(n)
    if name == "build":
        return lambda: kernel.HierMergeAudit(h, rows, threads=1)
    if name == "lift":
        return lambda: kernel.lift_clip(h, rows, empty, 0, threads=1, narrow=True, _native=True)
    if name == "halo":
        return lambda: kernel.halo_map(h, rows, 0, 12, threads=1, _native=True)
    audit = kernel.HierMergeAudit(h, rows, threads=1)
    if name == "markers":
        return lambda: audit.polygon_markers(ids, grid=True, gx=7, gy=7)
    if name == "counts":
        return lambda: audit.polygon_vertex_counts(ids)
    return lambda: (audit.row_dirty(), audit.row_boxes(_native=True), audit.row_kinds(), audit.row_area2(),
                    audit.axis_classes())


@pytest.mark.parametrize("name", ["build", "lift", "halo", "markers", "counts", "columns"])
def test_tenfold_audit_work(name):
    if name in ("columns", "counts"):
        assert_access_scaling(lambda n: _timing(name, n), 1024)
    else:
        assert_scaling(lambda n: _timing(name, n), 128)
