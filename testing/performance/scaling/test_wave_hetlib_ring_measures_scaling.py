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
"""The timing guards of ``testing/unit/test_wave_hetlib_ring_measures.py``, moved here: performance, not correctness.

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

from hiercorpus.compare import snapshot

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_hetlib_ring_measures as unit  # noqa: E402

_donut = unit._donut
_written = unit._written
native_route = unit.native_route
pytestmark = unit.pytestmark


def _donuts(count):
    return [_donut((i % 100) * 6000, (i // 100) * 6000, 4000, 1000) for i in range(count)]


def test_ten_times_the_rows_costs_about_ten_times(tmp_path):
    """No per-row engine call: the time per donut stays flat as the donuts grow tenfold."""
    large, large_ref = _written(tmp_path, "large", _donuts(10000))
    assert len(snapshot(large.with_holes(), properties=False)[1]) == 10000
    assert large.perimeter().value == large_ref.perimeter()

    @contextmanager
    def prepare(count):
        folder = Path(tempfile.mkdtemp(dir=tmp_path))
        try:
            layer, _ = _written(folder, "rows", _donuts(count))
            yield lambda: (layer.with_holes(), layer.with_perimeter(0, 20))
        finally:
            shutil.rmtree(folder)

    assert_scaling(prepare, 1000, cached=True)
