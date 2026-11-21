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
"""Interaction groups merged by ONE union, whatever the group count.

1.2.0 resolved every group of a hierarchy level with one grouped union
(hier/merge.py _resolve_level). The compiled merge packs the groups apart
along x and unions them in one engine call: the work counter shows N and 10 N
groups make the same calls, and groups resolving in different cells at the
same local coordinates stay apart, each klayout.db's union of its own rings.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel


@pytest.fixture(autouse=True)
def native(monkeypatch):
    """The compiled route, one thread."""
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _write(tmp_path, cells, top_shapes=()):
    """A layout: cells {name: [boxes]} placed apart in TOP, plus TOP's own boxes; the read layer 1/0."""
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    index = layout.layer(1, 0)
    for k, (name, boxes) in enumerate(cells.items()):  # loop-ok: fixture
        cell = layout.create_cell(name)
        for box in boxes:  # loop-ok: fixture
            cell.shapes(index).insert(kdb.Box(*box))
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(100000 * (k + 1), 0)))
    for box in top_shapes:  # loop-ok: fixture
        top.shapes(index).insert(kdb.Box(*box))
    path = tmp_path / "groups.gds"
    layout.write(str(path))
    return davinci.Layout(str(path)).read_layer(1, 0)


def _regions(result):
    """Each group's answer rings as one klayout region, keyed by group."""
    out, start = {}, 0
    for size, group in zip(result["sizes"].tolist(), result["group"].tolist()):  # loop-ok: answer rings
        xs = result["x"][start:start + size].tolist()
        ys = result["y"][start:start + size].tolist()
        ring = [kdb.Point(int(x), int(y)) for x, y in zip(xs, ys)]
        out.setdefault(group, kdb.Region()).insert(kdb.Polygon(ring))
        start += size
    return out


def _pairs(n):
    """n pairs of overlapping boxes in TOP, each pair one interaction group."""
    return [box for i in range(n) for box in ((3000 * i, 0, 3000 * i + 1500, 1000),
                                              (3000 * i + 1000, 0, 3000 * i + 2000, 1000))]


def test_group_count_does_not_grow_the_union_calls(tmp_path):
    """N and 10 N groups: the same union calls (W324, counted), each group its pair's union."""
    calls = []
    for n in (40, 400):  # loop-ok: two sizes
        layer = _write(tmp_path, {}, _pairs(n))
        before = _kernel.port_p5_group_union_calls()
        result = layer.merge_interaction_groups(overlap=1)
        calls.append(_kernel.port_p5_group_union_calls() - before)
        regions = _regions(result)
        assert len(regions) == n
        for region in regions.values():  # loop-ok: answer groups
            assert region.count() == 1 and region.area() == 2000 * 1000
    assert calls[0] == calls[1] == 1, calls


def test_groups_of_different_cells_at_the_same_coordinates_stay_apart(tmp_path):
    """Two cells with overlapping boxes at identical local coordinates: two groups, two unions."""
    first = [(0, 0, 1500, 1000), (1000, 0, 2000, 1000)]
    second = [(0, 0, 1500, 1000), (1000, 500, 2500, 1500)]
    layer = _write(tmp_path, {"A": first, "B": second})
    regions = _regions(layer.merge_interaction_groups(overlap=1))
    assert len(regions) == 2
    wanted = sorted(kdb.Region([kdb.Box(*b) for b in boxes]).merged().area() for boxes in (first, second))
    assert sorted(region.merged().area() for region in regions.values()) == wanted
    for region in regions.values():  # loop-ok: two groups
        candidates = [kdb.Region([kdb.Box(*b) for b in boxes]).merged() for boxes in (first, second)]
        assert any((region ^ want).is_empty() for want in candidates)


@pytest.mark.parametrize("overlap", [2, 3])
def test_counted_groups_in_one_sweep(tmp_path, overlap):
    """Counted forms: one coverage sweep for every group, each klayout's counted merge."""
    boxes = [(0, 0, 2000, 1000), (500, 0, 2500, 1000), (1000, 0, 3000, 1000),
             (10000, 0, 12000, 1000), (11000, 0, 13000, 1000)]
    layer = _write(tmp_path, {}, boxes)
    before = _kernel.port_p5_group_union_calls()
    regions = _regions(layer.merge_interaction_groups(overlap=overlap))
    assert _kernel.port_p5_group_union_calls() - before == 1
    got = kdb.Region()
    for region in regions.values():  # loop-ok: answer groups
        got += region
    want = kdb.Region([kdb.Box(*b) for b in boxes]).merged(False, overlap)   # coverage >= overlap
    assert (got ^ want).is_empty()
    assert np.isfinite(got.area())
