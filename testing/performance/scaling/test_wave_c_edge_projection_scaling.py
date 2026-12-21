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
"""The timing guards of ``testing/unit/test_wave_c_edge_projection.py``, moved here: performance, not correctness.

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

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_c_edge_projection as unit  # noqa: E402

_layout = unit._layout
_native = unit._native
native_route = unit.native_route


def test_projection_scales_with_the_placed_edges(tmp_path):
    """N vs 10N lattice columns: the cost follows the placed edges, not a walk per image."""
    _, small = _layout(tmp_path, "quarter", columns=200)
    _, large = _layout(tmp_path, "quarter", columns=2000)
    got_small, _ = _native(small)
    got_large, _ = _native(large)
    assert len(got_large) > 9 * len(got_small)

    @contextmanager
    def prepare(columns):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            _, layout = _layout(folder, "quarter", columns=columns)
            unit._VARIANT.pop(id(layout), None)    # a layout freed earlier may have left its id here
            _native(layout)
            yield lambda: _native(layout)
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 16, max_size=2000, cached=True)
