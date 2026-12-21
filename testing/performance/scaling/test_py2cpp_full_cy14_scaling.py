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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy14.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy14 as unit  # noqa: E402

_box_inputs = unit._box_inputs
_open = unit._open
pytestmark = unit.pytestmark


@pytest.mark.parametrize("operation", ["live_edges", "live_rows", "carries", "nonorthogonal_parts", "variant_boxes"])
def test_tree_column_scaling(tmp_path, operation):
    def prepare(n):
        db, tree = _open(tmp_path, prune=True, count=n, skew=True)
        flags = np.ones(db.cell_count, np.uint8)
        box, has, matrix, ids, cell = _box_inputs(db, np.int64)
        calls = {"live_edges": tree.live_edges, "live_rows": tree.live_rows,
                 "carries": lambda: tree.carries(flags), "nonorthogonal_parts": tree.nonorthogonal_parts,
                 "variant_boxes": lambda: tree.variant_boxes(box, has, matrix, ids, cell)}
        return lambda: (db, calls[operation]())

    assert_scaling(prepare, 64)
