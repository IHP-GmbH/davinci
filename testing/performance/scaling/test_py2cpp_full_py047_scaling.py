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
"""The timing guards of ``testing/unit/test_py2cpp_full_py047.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _cpphier as hier, _cpphier_join

from test_py2cpp_full_py045_scaling import check_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

from test_py2cpp_full_py042 import read, rectangle  # noqa: E402
import test_py2cpp_full_py047 as unit  # noqa: E402

cpu = unit.cpu
operands = unit.operands
pytestmark = unit.pytestmark
region_layer = unit.region_layer


@pytest.mark.parametrize("op", ["relate", "partial", "join"])
def test_relation_and_partition_scaling(tmp_path, monkeypatch, op):
    view, other, _, _ = operands(tmp_path / "scale.gds", False)
    monkeypatch.setattr(_cpphier_join, "_DEFER_RELATE", [False])
    apart = region_layer(view, [(800, 80, 810, 85)])
    marks = np.array([1, 2, 1, 2], np.uint8)

    def prepare(n):
        rows = np.arange(n, dtype=np.int64) % 4
        subset = view._hier_subset(rows, None)
        if op == "relate":
            return lambda: subset._hier_relate_piece(other, rows)
        if op == "join":
            return lambda: subset.join(apart)
        return lambda: subset._hier_partial(other, "and", None, marks)
    check_scaling(prepare, 120_000)


def test_growing_partner_boundary(tmp_path):
    _, layer = read(tmp_path / "boundaries.gds", [rectangle()])
    view = hier.hier_view(layer)
    rows = view._hier_rows()

    def prepare(n):
        boxes = [(4*(i % 128), 4*(i // 128), 4*(i % 128)+2, 4*(i // 128)+2) for i in range(n)]
        partner = region_layer(view, boxes, np.int32)
        return lambda: view._hier_relate_piece(partner, rows)
    check_scaling(prepare, 2400)
