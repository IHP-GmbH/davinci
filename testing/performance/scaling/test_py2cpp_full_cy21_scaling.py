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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy21.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel as kernel

from test_py2cpp_full_cy19_scaling import scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_cy19 import KEY  # noqa: E402
import test_py2cpp_full_cy21 as unit  # noqa: E402

cpu = unit.cpu


def box_stream(n):
    ids = np.arange(n, dtype=np.int32)[:, None]
    side = max(1, int(n**0.5))
    x = 16 * (ids % side) + np.array([0, 0, 4, 4], np.int32)
    y = 16 * (ids // side) + np.array([0, 4, 4, 0], np.int32)
    return x.ravel(), y.ravel(), np.full(n, 4, np.uint32)


@pytest.mark.parametrize("op", ["counts", "windows", "extent", "select", "rows", "selection", "near", "reach", "labels"])
def test_region_scaling(op):
    def prepare(n):
        stream = box_stream(n)
        if op == "counts":
            return kernel.Region.from_spans(KEY, *stream).build_counts
        owner = kernel.Region.from_merged_rings(KEY, *stream)
        ids = np.arange(0, n, 5, dtype=np.int64)
        selected = owner.select(ids)
        labels = np.arange(n, dtype=np.int64)
        return {"windows": lambda: owner.window_areas((0, 0), (1, 1), (n * 16, 4), (1, 1)),
                "extent": lambda: owner.extent_rows("width", 3, 8, False, False),
                "select": lambda: owner.select(ids), "rows": lambda: owner.rows_of(selected),
                "selection": lambda: owner.selection_rows(selected), "near": lambda: owner.rows_near(selected),
                "reach": lambda: owner.rows_in_reach(selected, 0, -1, False),
                "labels": lambda: owner.labels_from_rings(*stream, labels)}[op]
    scaling(prepare, 1200, constant=op == "counts", max_rows=96_000 if op == "labels" else None)
