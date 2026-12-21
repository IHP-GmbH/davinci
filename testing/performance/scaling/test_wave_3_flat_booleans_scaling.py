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
"""The timing guards of ``testing/unit/test_wave_3_flat_booleans.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file. The guards
read that module's helpers and fixtures, bound below under their own names (pytest finds a
fixture by its name in the test's module).
"""

import os
import sys

import klayout.db as db
import pytest
import davinci
from hiercorpus.compare import assert_equal, kl_snapshot, snapshot

# THE UNIT SUITE'S HELPERS: the performance tree has no conftest of its own putting
# testing/unit on the path.
UNIT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "unit"))
if UNIT not in sys.path:
    sys.path.insert(0, UNIT)

import test_wave_3_flat_booleans as unit  # noqa: E402

_oracle = unit._oracle
native = unit.native
pytestmark = unit.pytestmark


def _grid_layout(tmp_path, n, octagon):
    """`n` x `n` small squares on layer 1 and one huge octagon (sloped) or box on layer 2, flat."""
    layout = db.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    squares, big = layout.layer(1, 0), layout.layer(2, 0)
    for i in range(n):  # loop-ok: fixture
        for j in range(n):  # loop-ok: fixture
            top.shapes(squares).insert(db.Box(i * 400, j * 400, i * 400 + 200, j * 400 + 200))
    side = n * 400
    cut = side // 4
    if octagon:
        top.shapes(big).insert(db.Polygon([db.Point(x, y) for x, y in (
            (cut, -100), (-100, cut), (-100, side - cut), (cut, side), (side - cut, side), (side, side - cut),
            (side, cut), (side - cut, -100))]))
    else:
        top.shapes(big).insert(db.Box(-100, -100, side, side))
    path = tmp_path / f"grid_{n}_{int(octagon)}.gds"
    layout.write(str(path))
    return path


@pytest.mark.parametrize("octagon", [False, True], ids=["box", "octagon"])
def test_contour_boolean_scales_with_the_layer(tmp_path, octagon):
    """A huge argument polygon against many small receivers: the answer is KLayout's, and the work COUNTED -- the
    vertices the exact tasks hand to the clipping passes -- grows with the rows, never with their square: ten times
    the rows is at most fifteen times the vertices (plus the argument's own few, a pass or two each)."""
    from davinci import _kernel

    work = []
    for n in (40, 126):  # loop-ok: two sizes, 1,600 and 15,876 squares
        path = _grid_layout(tmp_path, n, octagon)
        a, b = _oracle(path, 1, 2)
        native = davinci.Layout(str(path), top_cell="TOP")
        first, second = native.read_layer(1, 0), native.read_layer(2, 0)
        tasks, vertices = _kernel._boolean_task_counts()
        answer = first & second
        answer.count()
        after_tasks, after_vertices = _kernel._boolean_task_counts()
        work.append((n * n, after_tasks - tasks, after_vertices - vertices))
        assert_equal(snapshot(answer, properties=False, merged=True), kl_snapshot(a & b, merged=True))
    (small_rows, small_tasks, small), (big_rows, big_tasks, big) = work
    assert big <= 1.5 * small * big_rows / small_rows + 64, work
    assert big_tasks <= 1.5 * small_tasks * big_rows / small_rows + 4, work
    if octagon:   # the sloped argument is swept as drawn: real work, counted
        assert small > 0, work
