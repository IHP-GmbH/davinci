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
"""The merged reading's first step, "does anything merge?", against the whole merge.

``Edges.merged()`` first checks, over the set's rows read in place, which
lines change under the merge -- one partition of lines at a time, under a
byte budget -- and then answers None (nothing changes), merges only the
changing lines' edges, or merges a copy of every edge. ``merged(budget=0)``
skips the check and merges a copy of every edge: the reference.

Oracle: the reference, ROW FOR ROW (order included) and None for None, on
every budget from one probe per partition to one partition for all -- over
random sets crowded onto few lines (duplicates, overlaps, reverses, end to
end meetings both ways, sloped lines, lone points) and over a contact grid,
where nothing merges, with a few changing lines added.
"""

import numpy as np
import pytest

from davinci import _kernel

# The merge runs in the flat C++ core, on the host.
pytestmark = pytest.mark.host

KEY = (17 << 16) | 0

#: Budgets in bytes: 16 B is one probe per partition (one partition per
#: edge), then a few lines per partition, then all lines in one.
BUDGETS = (16, 48, 160, 1 << 12, None)

_SLOPES = ((1, 1), (1, -1), (2, 1), (3, -2), (1, 2))


def _random_rows(seed, count, lines, span, sloped_share, point_share):
    """``count`` random edges crowded onto ``lines`` lines of each kind.

    Parameters
    ----------
    seed : int
        The generator's seed.
    count : int
        How many edges.
    lines : int
        Offsets per orientation: few lines make many collinear edges.
    span : int
        Positions along a line are drawn from ``[0, span)``.
    sloped_share, point_share : float
        The shares of sloped and zero-length edges.

    Returns
    -------
    numpy.ndarray
        ``(count, 4)`` int64 rows x1, y1, x2, y2.
    """
    rng = np.random.default_rng(seed)
    rows = np.empty((count, 4), dtype=np.int64)
    for e in range(count):
        kind = rng.random()
        a, b = (int(v) for v in rng.choice(span, size=2, replace=False))
        offset = int(rng.integers(lines)) * 7
        if kind < point_share:
            rows[e] = (a, offset, a, offset)
        elif kind < point_share + sloped_share:
            ux, uy = _SLOPES[int(rng.integers(len(_SLOPES)))]
            rows[e] = (offset + a * ux, a * uy, offset + b * ux, b * uy)
        elif rng.random() < 0.5:
            rows[e] = (a, offset, b, offset)
        else:
            rows[e] = (offset, a, offset, b)
    return rows


def _contact_grid(count_x, count_y, size=10, pitch=25):
    """The four edges of each box of a grid of separate boxes (contacts).

    Parameters
    ----------
    count_x, count_y : int
        Boxes per row and per column.
    size, pitch : int
        The box's side and the grid's pitch (pitch > size: no box meets
        another, so many edges share a line and none touches another).

    Returns
    -------
    numpy.ndarray
        ``(4 * count_x * count_y, 4)`` int64 rows, clockwise per box.
    """
    rows = []
    for i in range(count_x):
        for j in range(count_y):
            x, y = i * pitch, j * pitch
            rows += [(x, y, x, y + size), (x, y + size, x + size, y + size),
                     (x + size, y + size, x + size, y), (x + size, y, x, y)]
    return np.asarray(rows, dtype=np.int64)


def _same_as_reference(rows):
    """Asserts every budget answers the reference row for row.

    Parameters
    ----------
    rows : numpy.ndarray
        ``(n, 4)`` edge rows.

    Returns
    -------
    numpy.ndarray or None
        The reference's merged rows, None when nothing merges.
    """
    reference = _kernel.Edges.from_rows(KEY, rows).merged(budget=0)
    expected = None if reference is None else reference.rows()
    for budget in BUDGETS:
        answer = _kernel.Edges.from_rows(KEY, rows).merged(budget=budget)
        if expected is None:
            assert answer is None, f"budget {budget}: a new set where nothing merges"
        else:
            assert answer is not None, f"budget {budget}: None where the reference merges"
            np.testing.assert_array_equal(answer.rows(), expected, err_msg=f"budget {budget}")
    return expected


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("sloped_share,point_share", [(0.0, 0.0), (0.3, 0.0), (0.2, 0.05)])
def test_random_sets_match_the_whole_merge(seed, sloped_share, point_share):
    # few lines and a short span: most lines change, the whole merge is taken
    _same_as_reference(_random_rows(seed, 300, 6, 40, sloped_share, point_share))
    # many lines, few edges each: some lines change, only those are merged
    _same_as_reference(_random_rows(1000 + seed, 300, 400, 60, sloped_share, point_share))


def test_a_contact_grid_merges_nothing():
    rows = _contact_grid(9, 7)
    assert _same_as_reference(rows) is None


def test_corner_touching_boxes_merge_nothing():
    # two boxes meeting at a corner: their edges meet end to end running
    # opposite ways on the shared lines, and the merge keeps both
    rows = np.asarray([(0, 0, 0, 10), (0, 10, 10, 10), (10, 10, 10, 0), (10, 0, 0, 0),
                       (10, 10, 10, 20), (10, 20, 20, 20), (20, 20, 20, 10), (20, 10, 10, 10)],
                      dtype=np.int64)
    assert _same_as_reference(rows) is None


@pytest.mark.parametrize("extra,merged_rows", [
    # a duplicate of the first box's bottom edge: dropped
    ((10, 0, 0, 0), 4 * 63),
    # a joining edge running the same way as the first box's bottom edge
    ((20, 0, 10, 0), 4 * 63),
    # an overlapping reversed edge: cancels part of the bottom edge
    ((5, 0, 10, 0), 4 * 63),
    # a sloped edge and its reverse cancel
    ((300, 300, 310, 320), 4 * 63),
])
def test_a_few_changing_lines_in_a_grid(extra, merged_rows):
    grid = _contact_grid(9, 7)
    if extra[0] == 300:
        rows = np.vstack([grid, [extra, (310, 320, 300, 300)]])
    else:
        rows = np.vstack([grid, [extra]])
    expected = _same_as_reference(rows)
    assert expected is not None
    assert len(expected) == merged_rows
    # the rows on unchanged lines keep their place
    np.testing.assert_array_equal(expected[4:60], grid[4:60])


@pytest.mark.parametrize("budget", [1 << 16, 1 << 20, None])
def test_a_grid_past_the_parallel_grain(budget):
    # 69,696 edges: the check's scans and sorts run on the thread team,
    # 17 partitions at 64 KiB
    grid = _contact_grid(132, 132)
    reference = _kernel.Edges.from_rows(KEY, grid).merged(budget=0)
    assert reference is None
    assert _kernel.Edges.from_rows(KEY, grid).merged(budget=budget) is None
    # a duplicate, a join onto the first box's left edge (short of the next
    # box), a sloped edge and its reverse: as many rows as the grid
    rows = np.vstack([grid, [(10, 0, 0, 0), (0, 10, 0, 20), (300, 300, 310, 320), (310, 320, 300, 300)]])
    expected = _kernel.Edges.from_rows(KEY, rows).merged(budget=0).rows()
    answer = _kernel.Edges.from_rows(KEY, rows).merged(budget=budget)
    np.testing.assert_array_equal(answer.rows(), expected)
    assert len(expected) == len(grid)


def test_points_only_where_held():
    # a lone point kept once, a point on an edge dropped
    rows = np.asarray([(0, 0, 10, 0), (5, 0, 5, 0), (50, 50, 50, 50), (50, 50, 50, 50)], dtype=np.int64)
    expected = _same_as_reference(rows)
    np.testing.assert_array_equal(expected, [(0, 0, 10, 0), (50, 50, 50, 50)])


def test_an_empty_set_and_a_negative_budget():
    assert _kernel.Edges.from_rows(KEY, np.zeros((0, 4), dtype=np.int64)).merged() is None
    with pytest.raises(ValueError):
        _kernel.Edges.from_rows(KEY, _contact_grid(1, 1)).merged(budget=-1)
