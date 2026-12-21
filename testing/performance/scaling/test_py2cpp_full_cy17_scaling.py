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
"""The timing guards of ``testing/unit/test_py2cpp_full_cy17.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import numpy as np
import pytest
from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_py2cpp_full_cy17 as unit  # noqa: E402

_lift_inputs = unit._lift_inputs
_markers = unit._markers
_parallel_edges = unit._parallel_edges
_rect = unit._rect
cpu = unit.cpu
pytestmark = unit.pytestmark


def _scaling_call(what, n):
    """Prepare once, then time only the public operation that exercises each primitive."""
    if what == "stream":
        x = np.arange(n, dtype=">i8")[::-1]
        sizes = np.ones(n, np.uint32)
        return lambda: _kernel.check_stream(x, x, sizes)
    if what == "unique":
        rows = np.random.default_rng(72).integers(-20, 20, size=(n, 4))
        return lambda: _kernel.unique_box_rows(rows)
    if what in ("pairs", "unsigned_pairs"):
        first, second = _parallel_edges(n, np.int32)
        if what == "unsigned_pairs":
            first = tuple(np.ascontiguousarray(c + 2, dtype=">u8") for c in first)
            second = tuple(np.ascontiguousarray(c + 2, dtype=">u8") for c in second)
        return lambda: _kernel.pair_polygons(first, second, 1)
    if what == "nets":
        a = _kernel.Region.from_rings(0, *_rect(0, 100), merge=True)
        b = _kernel.Region.from_rings(1, *_rect(105, 200), merge=True)
        nets = np.arange(n, dtype=np.int64)
        return lambda: _markers(a, b, nets, nets, False)
    # A single noninteracting polygon with many vertices keeps the geometry cost linear.
    x = np.r_[0, 0, np.arange(1, n + 1), n]
    y = np.r_[0, 2, np.full(n, 2), 0]
    h, rows, empty = _lift_inputs(x, y, [len(x)])
    return lambda: _kernel.lift_clip(h, rows, empty, 0, narrow=what == "take32", threads=1)


@pytest.mark.parametrize("what", ["stream", "unique", "pairs", "unsigned_pairs", "nets", "take32", "take64"])
def test_column_scaling(what):
    assert_scaling(lambda n: _scaling_call(what, n), 10000)
