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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy20.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci._kernel import Region

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy20 as unit  # noqa: E402

BUILDERS = unit.BUILDERS
EXPORTS = unit.EXPORTS
KEY = unit.KEY
_box = unit._box
_columns = unit._columns
_cpu = unit._cpu
pytestmark = unit.pytestmark


def _timed_operation(name, n):
    """Prepare disjoint hulls outside the timed region."""
    rows = [_box(i * 16, 0, i * 16 + 9, 8) for i in range(n)]
    cols = _columns(rows, np.int32 if name in ("rings32", "spans32") else np.int64, np.uint32)
    if name == "rings32":
        return lambda: Region.from_rings(KEY, *cols)
    if name.startswith("spans"):
        return lambda: Region.from_spans(KEY, *cols)
    if name in BUILDERS:
        return lambda: getattr(Region, name)(KEY, *cols)
    region = Region.from_merged_rings(KEY, *cols)
    if name == "select":
        wanted = np.arange(n, dtype=np.int64)
        return lambda: region.select(wanted)
    if name == "split":
        partner = Region.empty(KEY)
        return lambda: Region.split_spans_by_reach(KEY, *cols, partner, 0)
    return getattr(region, name)


@pytest.mark.parametrize("name", ["rings32", "from_rings", "from_merged_rings", "spans32", "spans64",
                                  "split", "select", *EXPORTS])
def test_tenfold_region_work(name):
    """Time each admission, construction, subset and export on N and 10N hulls."""
    assert_scaling(lambda n: _timed_operation(name, n), 96)
