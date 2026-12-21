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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy27.py``, moved here: performance, not correctness.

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

import test_py2cpp_full_cy27 as unit  # noqa: E402

BOXES = unit.BOXES
_audit = unit._audit
_cpu = unit._cpu
_hier = unit._hier
_rect = unit._rect
_region = unit._region
_rows = unit._rows
pytestmark = unit.pytestmark


def _timing(name, n):
    rows = np.arange(n, dtype=np.int64)
    if name == "copy":
        geom = _rows([_rect((10 * i, 0, 10 * i + 4, 4)) for i in rows])
        return kernel.HierMerge(_hier(), geom, 0, threads=1).merged
    if name == "columns":
        h = _hier() | {"cell_count": n}
        audit = kernel.HierMergeAudit(h, _rows([]), threads=1)
        return lambda: (audit.multiplicity(), audit.twin_groups(_native=True), audit.image_box())
    audit = _audit(BOXES)
    ids = rows % len(BOXES)
    windows = np.array(BOXES, np.int64)[ids]
    if name == "placed":
        return lambda: audit.placed_rows_touching(windows, cap=n, _native=True)
    region = _region()
    return lambda: audit.relate_to(region, query_rows=ids, query_boxes=windows, threads=1, _native=True)


@pytest.mark.parametrize("name", ["columns", "placed", "relate", "copy"])
def test_tenfold_query_and_export_work(name):
    if name in ("columns", "copy"):
        assert_access_scaling(lambda n: _timing(name, n), 2048)
    else:
        assert_scaling(lambda n: _timing(name, n), 256)
