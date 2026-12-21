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
"""The timing guards of ``testing/unit/test_port_perf_fix2.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import klayout.db as kdb
import numpy as np
import pytest
from davinci import _kernel

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_port_perf_fix2 as unit  # noqa: E402

_region = unit._region
native = unit.native


@pytest.mark.parametrize("mode", ["inside", "outside", "overlapping", "covering", "interacting"])
@pytest.mark.parametrize("dense", [False, True])
def test_relation_candidate_work_scales_with_column(mode, dense):
    """Ten times the rows cannot cause a hundred times the measured native work."""
    work = []
    dense_queries = 0
    for n in (1000, 10000):
        height = 100000 if dense else 10
        # Keep each polygon's geometry fixed as the row count grows, and
        # permute long boxes so index quality cannot rely on row order.
        order = np.random.default_rng(13).permutation(n)
        a = [kdb.Polygon(kdb.Box(int(i) * 20, 0, int(i) * 20 + 10, height)) for i in order]
        b = [kdb.Polygon(kdb.Box(int(i) * 20 + 2, 2, int(i) * 20 + 8, 8)) for i in order]
        primary, secondary = _region(a, 64), _region(b, 64)
        before, old_dense = _kernel.port_p3_relation_work()
        # Index the tall boxes for ordinary interactions and for other forms.
        args = (primary, secondary) if mode == "interacting" else (secondary, primary)
        selected = _kernel.port_p3_relation(*args, mode)
        assert len(selected) == (0 if mode in ("outside", "covering") else n)
        after, new_dense = _kernel.port_p3_relation_work()
        work.append(after - before)
        dense_queries += new_dense - old_dense
    assert 0 < work[0] and work[1] < 35 * work[0], work
    if dense:
        assert dense_queries > 0
