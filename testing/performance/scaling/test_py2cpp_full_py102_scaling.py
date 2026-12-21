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
"""The timing guards of ``testing/unit/test_py2cpp_full_py102.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from davinci import Layout

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import _gdsgen as gds  # noqa: E402
from test_py2cpp_full_py048 import cpu  # noqa: E402, F401
import test_py2cpp_full_py102 as unit  # noqa: E402

lent_regions_released = unit.lent_regions_released
pytestmark = unit.pytestmark


def grid_edges(folder, n):
    """The edge layer of ``n`` rectangles on a grid, merged once so only the filter is timed."""
    body = b"".join(gds.boundary(1, 0, [(x, y), (x, y + 5), (x + 10, y + 5), (x + 10, y)])
                    for x, y in ((i % 300 * 20, i // 300 * 20) for i in range(n)))
    (folder / "g.gds").write_bytes(gds.library(gds.structure("TOP", body)))
    edges = Layout(str(folder / "g.gds")).read_layer(1, 0).to_edges()
    edges._cpp_length("with_length", (0.005,), False)  # noqa: SLF001
    return edges


def test_cpp_length_scales_linearly(tmp_path):
    @contextmanager
    def prepare(n):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            edges = grid_edges(folder, n)
            assert edges._cpp_length("with_length", (0.005,), False).size > 0  # noqa: SLF001
            yield lambda: edges._cpp_length("with_length", (0.005,), False)  # noqa: SLF001
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 1 << 13, cached=True)
