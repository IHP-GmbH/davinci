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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy12.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys
from contextlib import contextmanager

import numpy as np
import pytest
from davinci import _core

from test_py2cpp_full_scaling import assert_access_scaling
from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
import test_py2cpp_full_cy12 as unit  # noqa: E402

RECT = unit.RECT
_layout = unit._layout
cpu = unit.cpu
pytestmark = unit.pytestmark


def _row_call(tree, ids, n, name):
    x, y = np.array(RECT, dtype=np.int32).T
    starts = np.zeros(n, np.int64)
    sizes = np.full(n, len(x), np.int64)
    owners = np.full(n, ids["TOP"], np.uint32)
    cols = (x, y, starts, sizes, owners)
    assert tree.frame_filter(*cols, "area", (0, None, False, False), ids["TOP"])["positions"].size == n
    return {"frames": lambda: tree.frames_of_variants(owners),
            "filter": lambda: tree.frame_filter(*cols, "area", (0, None, False, False), ids["TOP"]),
            "partition": lambda: tree.check_partition(cols, None, 0)}[name]


@contextmanager
def _cell_call(tmp_path, n, op):
    leaf = gds.boundary(1, 0, RECT)
    cells = b"".join(gds.structure(f"L{k}", leaf) for k in range(n))
    top = gds.structure("TOP", b"".join(gds.sref(f"L{k}", k, 0) for k in range(n)))
    name = tmp_path / f"cell-growth-{n}.gds"
    name.write_bytes(gds.library(cells + top))
    db = _core.Layout(name)
    tree = _core.PlacementTree(db, db.cells.names.index("TOP"))
    assert tree.cell_frames().size == n + 1
    yield getattr(tree, op)


@pytest.mark.parametrize("name", ["frames", "filter", "partition", "multiplicity_columns", "cell_frames"])
def test_frame_commands_scale(tmp_path, name):
    if name in ("multiplicity_columns", "cell_frames"):
        assert_access_scaling(lambda n: _cell_call(tmp_path, n, name), 1024, minimum=256)
    else:
        db, tree, _, ids = _layout(tmp_path)
        assert_scaling(lambda n: _row_call(tree, ids, n, name), 500)
