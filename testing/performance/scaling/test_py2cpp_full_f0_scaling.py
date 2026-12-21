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
"""The timing guards of ``testing/unit/test_py2cpp_full_f0.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

from test_py2cpp_full_scaling import assert_access_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_f0 as unit  # noqa: E402

_open = unit._open
pytestmark = unit.pytestmark


def _span_calls(tmp_path, repeats):
    """Hold the same native read while measuring acquisition or its linear control."""
    layout = _open(tmp_path, repeats)
    n = layout.read_layer(1).sizes.size
    make = layout._column_token
    token = make(1, 0, "sizes")

    def view():
        return make(1, 0, "sizes")._view("uint32", 4, 0, n)

    return n, view, token._vertex_count


def test_constant_time_view(tmp_path):
    """Acquiring a full span has bounded cost as its length grows tenfold.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Fixture directory.
    """
    n, _, scan_short = _span_calls(tmp_path, 1024)
    m, _, scan_long = _span_calls(tmp_path, 10240)
    assert m == 10 * n and scan_long() > 2 * scan_short()

    def prepare(rows):
        return _span_calls(tmp_path, rows)[1]

    assert_access_scaling(prepare, 1024, constant=True)
