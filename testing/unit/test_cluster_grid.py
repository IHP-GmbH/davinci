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
"""The clustering of boxes keeps its cells about square on the layout, so a long thin extent stays linear.

Every merge and split boolean groups its rings by touching boxes on a grid of n / 2 cells (at most 2048 x 2048).
The grid was g x g whatever the extent's shape: over one row of boxes (a long thin extent) each cell was a sliver
as tall as the row, holding n / g boxes, and every pair in it was tested -- quadratic in the boxes. Now the same
budget is split between the axes as their extents ask. Counted here (W324): the box pairs tested inside cells grow
linearly with the boxes for one row, for the same row turned 90 degrees, and for a square field. The merged answer
cannot change (each label is the minimum index of its group of touching boxes); pinned on the same materials.
"""
import numpy as np
import pytest

from davinci import _kernel


def _pairs_row(pairs, turned=False):
    """Pairs of overlapping boxes (the second at +50, +50), the pairs 300 apart along one row."""
    base = (300 * np.arange(pairs)).astype(np.int64)
    ox = np.stack((base, base + 50), axis=1).reshape(-1)
    oy = np.tile(np.array([0, 50], dtype=np.int64), pairs)
    x = np.stack((ox, ox, ox + 100, ox + 100), axis=1).reshape(-1)
    y = np.stack((oy, oy + 100, oy + 100, oy), axis=1).reshape(-1)
    if turned:     # each ring reversed as well, so it keeps its winding
        x, y = y.reshape(-1, 4)[:, ::-1].reshape(-1).copy(), x.reshape(-1, 4)[:, ::-1].reshape(-1).copy()
    return x, y, np.full(2 * pairs, 4, dtype=np.int64)


def _field(side):
    """A square field of separate boxes, side x side."""
    gx, gy = np.meshgrid(np.arange(side) * 20, np.arange(side) * 20)
    ox, oy = gx.reshape(-1).astype(np.int64), gy.reshape(-1).astype(np.int64)
    x = np.stack((ox, ox, ox + 10, ox + 10), axis=1).reshape(-1)
    y = np.stack((oy, oy + 10, oy + 10, oy), axis=1).reshape(-1)
    return x, y, np.full(side * side, 4, dtype=np.int64)


def _merge(material):
    before = _kernel._cluster_cell_pair_tests()
    region = _kernel.Region.from_rings(1 << 16, *material, merge=True)
    return region, _kernel._cluster_cell_pair_tests() - before


@pytest.mark.parametrize("turned", [False, True])
def test_one_row_of_boxes_tests_neighbours_only(turned):
    """One row of overlapping pairs: the pairs tested inside cells grow linearly -- at most a few per box, at 4,000
    and at 40,000 boxes alike (the g x g grid tested n / g boxes against each other in every cell)."""
    small = _merge(_pairs_row(2_000, turned))
    large = _merge(_pairs_row(20_000, turned))
    assert small[0].count() == 2_000 and large[0].count() == 20_000
    assert large[1] <= 10 * 40_000
    assert large[1] <= 12 * small[1]


def test_a_square_field_stays_linear():
    """A square field: the same cell budget as before, still a few pairs per box."""
    region, tested = _merge(_field(200))
    assert region.count() == 40_000
    assert tested <= 10 * 40_000


def test_the_merged_row_is_each_pair_as_one_octagon():
    """The answer itself: each overlapping pair merged into one 8-vertex polygon, in row order."""
    region, _ = _merge(_pairs_row(5_000))
    x, y, sizes = region.rings()
    assert np.asarray(sizes).tolist() == [8] * 5_000
    assert int(np.asarray(x).min()) == 0 and int(np.asarray(x).max()) == 300 * 4_999 + 150
