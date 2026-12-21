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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy01.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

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
import test_py2cpp_full_cy01 as unit  # noqa: E402

RULES = unit.RULES
_totals = unit._totals
pytestmark = unit.pytestmark


def _layout_call(tmp_path, n, name):
    if name == "classify":
        inputs = _totals(n)
        return lambda: _core.classify_layers(inputs, RULES)
    path = tmp_path / f"cells_{n}.gds"
    path.write_bytes(gds.library(b"".join(gds.structure(f"C{i}", b"") for i in range(n))))
    if name == "open":
        return lambda: _core.Layout(path)
    if name == "choose mode":
        return lambda: _core.choose_image_mode(path, 1)
    db = _core.Layout(path)
    if name == "scope":
        # One flag per padded record exercises the full scope import in one call.
        flags = np.zeros((n, 128), dtype=np.bool_)[:, 0]
        flags[::2] = True
        return lambda: db.set_read_scope(flags)
    if name.startswith("tops "):
        ids = list(range(n - 1, -1, -1))
        db.chosen_top_cells = ids
        if name == "tops set":
            return lambda: setattr(db, "chosen_top_cells", ids)
        return lambda: db.chosen_top_cells
    return {
        "names": lambda: db.cells.names,
        "polygon counts": lambda: db.cells.local_polygons,
        "vertex counts": lambda: db.cells.local_vertices,
        "present geometry": lambda: db._cells_with_geometry(1, 0),
        "present labels": lambda: db._cells_with_labels(1, 0),
    }[name]


@pytest.mark.parametrize("name", [
    "open", "choose mode", "classify", "tops set", "tops get", "scope", "names",
    "polygon counts", "vertex counts", "present geometry", "present labels",
])
def test_layout_and_classifier_scale(tmp_path, name):
    def prepare(n):
        return _layout_call(tmp_path, n, name)

    if name in ("choose mode", "tops get", "present geometry", "present labels"):
        assert_access_scaling(prepare, 1024, constant=True)
    else:
        assert_scaling(prepare, 512)
