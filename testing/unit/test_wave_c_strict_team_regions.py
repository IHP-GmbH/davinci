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
"""Thread-team regions the C++ route opens: counted, not timed (W324).

The GF180 caravel comp table opened 4,217 thread-team regions on this
engine against 1.2.0's 1,469. Three of the sources are counted here:

- a column copy (``facade_column``, p8 ``convert``) takes one thread a
  65,536 rows (``threads_for``), so a team only from 131,072 rows; short and
  empty columns -- most of a check's answers -- copy on the calling thread,
  the same bytes;
- a route layer's rows are its ring stream's own arrays (as 1.2.0 kept
  them), not a second copy;
- ring clustering (``cluster_boxes``, every exact boolean's grouping) opens
  ONE team region per call, not one per pass;
- a net join's layer preparation (and the cell-frame certificate that calls
  it per cell) and p7's coordinate narrowing take threads by the same grain,
  so a small layer or column opens no team.

Every answer is compared with numpy or klayout.db.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel
from hiercorpus.compare import flat_difference

pytestmark = [pytest.mark.host]


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    pass


@pytest.mark.parametrize("rows", [0, 1, 17, 65_535, 131_071])
@pytest.mark.parametrize("dtype", ["int32", "int64", "float64"])
def test_a_short_column_copies_without_a_team(rows, dtype):
    values = (np.arange(rows, dtype=np.int64) * 7 - 3).astype(dtype)
    before = _kernel.port_p8_convert_teams()
    same = _kernel.facade_column(values)
    widened = _kernel.facade_column(values, "float64")
    gathered = _kernel.facade_column(values, rows=np.arange(rows)[::-1].copy())
    assert _kernel.port_p8_convert_teams() == before
    assert same.dtype == values.dtype and np.array_equal(same, values)
    assert np.array_equal(widened, values.astype(np.float64))
    assert np.array_equal(gathered, values[::-1])


def test_a_long_column_copies_on_one_team():
    """One thread a 65,536 rows (``threads_for``): from 131,072 rows a copy takes a team, once."""
    values = np.arange(1 << 18, dtype=np.int64) - 5
    strided = values[::2]
    before = _kernel.port_p8_convert_teams()
    same = _kernel.facade_column(values)
    assert _kernel.port_p8_convert_teams() == before + 1
    assert np.array_equal(same, values)
    assert np.array_equal(_kernel.facade_column(strided), strided)  # 131,072 rows, strided: the team copy
    assert _kernel.port_p8_convert_teams() == before + 2
    narrowed = _kernel.facade_column(values, "int32")  # a narrowing is checked row by row, no team
    assert _kernel.port_p8_convert_teams() == before + 2
    assert np.array_equal(narrowed, values.astype(np.int32))


def _boxes(tmp_path, count, name):
    """Layer 1: ``count`` boxes on a grid; layer 2: the same grid shifted half a box (every box cut)."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    side = int(np.ceil(np.sqrt(count)))
    for k in range(count):
        x, y = (k % side) * 300, (k // side) * 300
        top.shapes(layout.layer(1, 0)).insert(kdb.Box(x, y, x + 200, y + 200))
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(x + 100, y + 50, x + 250, y + 150))
    path = tmp_path / name
    layout.write(str(path))
    reference = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)))
    partner = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)))
    return path, reference, partner, layout


def test_a_route_layer_keeps_its_ring_stream_arrays(tmp_path):
    """A hollow answer's rings (160,000 vertices, past the team copy's 131,072) are copied on no team."""
    from davinci.cpproute import CppLayer

    path, a, b, keep = _boxes(tmp_path, 40_000, "rings.gds")
    engine = davinci.Layout(str(path), top_cell="TOP")
    answer = engine.read_layer(1, 0) & engine.read_layer(2, 0)
    assert isinstance(answer, CppLayer) and answer._cpp_hollow()
    before = _kernel.port_p8_convert_teams()
    rings = answer._cpp_rings()
    assert _kernel.port_p8_convert_teams() == before
    assert all(column.dtype == np.int64 for column in rings) and rings[0].size == 4 * 40_000
    assert flat_difference(answer, a & b) is None
    assert keep.top_cell() is not None


def test_ring_clustering_opens_one_team_region_a_call(tmp_path):
    """An exact boolean over 6,000 rings clusters them on a team: one region for all its passes."""
    path, a, b, keep = _boxes(tmp_path, 3_000, "cluster.gds")
    engine = davinci.Layout(str(path), top_cell="TOP")
    calls, regions = _kernel._cluster_team_counts()
    got = engine.read_layer(1, 0) - engine.read_layer(2, 0)
    assert flat_difference(got, a - b) is None
    after_calls, after_regions = _kernel._cluster_team_counts()
    assert after_calls > calls
    assert after_regions - regions == after_calls - calls
    assert keep.top_cell() is not None


def _touching_pairs(pairs):
    """``pairs`` pairs of 100 x 100 boxes, the two of a pair sharing an edge, pairs 100 apart: ring i is net i // 2."""
    k = np.arange(pairs, dtype=np.int64)
    x0 = (k % 1000) * 400
    y0 = (k // 1000) * 200
    xs = np.stack([x0, x0 + 100]).T.reshape(-1)  # ring 2k at x0, ring 2k + 1 at x0 + 100: they share an edge
    ys = np.repeat(y0, 2)
    x = np.stack([xs, xs, xs + 100, xs + 100], axis=1).reshape(-1)
    y = np.stack([ys, ys + 100, ys + 100, ys], axis=1).reshape(-1)
    return x, y, np.full(2 * pairs, 4, dtype=np.int64)


@pytest.mark.parametrize("pairs, passes", [(150, 0), (70_000, 3)])
def test_a_net_join_prepares_by_the_grain(pairs, passes):
    """A layer's preparation takes a team only from 131,072 rings: none for 300 (a cell-frame certificate's
    size), three passes (boxes, the tree's two) for 140,000; the nets are the touching pairs either way."""
    x, y, sizes = _touching_pairs(pairs)
    before = _kernel._net_prepare_team_regions()
    labels, stats = _kernel.net_components([(x, y, sizes)], [(0, 0)])
    assert _kernel._net_prepare_team_regions() - before == passes
    assert stats["nets"] == pairs
    assert np.array_equal(labels, np.arange(2 * pairs) // 2)


@pytest.mark.parametrize("values, teams", [(0, 0), (1_000, 0), (131_071, 0), (131_072, 1)])
def test_a_narrowing_takes_threads_by_the_grain(values, teams):
    """p7's int64 -> int32 narrowing: a team only from 131,072 values; the values unchanged either way."""
    column = (np.arange(values, dtype=np.int64) * 3 - 70_000)
    before = _kernel._p7_narrow_teams()
    got = _kernel._p7_narrow(column)
    assert _kernel._p7_narrow_teams() - before == teams
    assert got.dtype == np.int32 and np.array_equal(got, column)
