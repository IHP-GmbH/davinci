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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy02.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_cy09_scaling import assert_hierarchy_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy02 as unit  # noqa: E402

layout_file = unit.layout_file
pytestmark = unit.pytestmark
rectangle = unit.rectangle


@pytest.mark.parametrize("field", ["probe_counts", "_probe_point_columns", "layer_totals", "totals"])
def test_sparse_probe_scaling(tmp_path, field):
    def prepare(n):
        cells = [([(1, rectangle(0, 0))], [], [])] * n
        db = _core.Layout(layout_file(tmp_path, cells))
        m = np.ones(n, dtype=np.int64)
        return (lambda: db.layer_totals(m)) if field == "layer_totals" else getattr(db, field)

    assert_hierarchy_scaling(prepare, 2500)
