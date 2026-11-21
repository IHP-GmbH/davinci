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
"""Counted merges (an overlap count above one) in one coverage sweep.

Every source winds 0 or 1 and count - 1 negative boxes lower the baseline, so
the positive fill is the region covered by at least that many sources: one
sweep over the whole layer (``merged(N)``) or over each interaction group
(``merge_interaction_groups(overlap=N)``), where per-source boolean strata were
built row by row and a sloped group refused to the old body. Checked against
klayout.db's counted merge, as the existing counted-merge test reads it.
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


def _raw(polygons, width):
    """An unmerged region, one keyhole ring per row."""
    rings = [[(p.x, p.y) for p in polygon.to_simple_polygon().each_point()] for polygon in polygons]
    return _kernel.Region.from_rings(
        0, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def _region(region):
    """A compiled answer as a klayout region."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: answer rows
        out.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
        at += n
    return out


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


def _triangle(*points):
    return kdb.Polygon([kdb.Point(*p) for p in points])


CASES = {
    "boxes": [_box(0, 0, 100, 100), _box(50, 0, 150, 100), _box(80, 0, 120, 100), _box(500, 0, 600, 100)],
    "holes": [_donut((0, 0, 300, 300), (100, 100, 200, 200)), _box(50, 50, 250, 250), _box(120, 120, 180, 180)],
    "sloped": [_triangle((0, 0), (300, 0), (0, 301)), _triangle((10, 7), (310, 3), (305, 290)),
               _triangle((3, 290), (299, 11), (150, 150))],          # crossings off the grid
    "touching": [_box(0, 0, 100, 100), _box(100, 0, 200, 100), _box(0, 0, 200, 50)],
}


def _equal(got, want, sloped):
    """NOT both ways empty; with sloped edges, within the gate's 1-dbu opening.

    A crossing of sloped edges lands on the grid by rounding, and klayout is not
    consistent with itself there: on the "sloped" case its counted merge covers
    20,247 dbu^2 where the union of the pairwise intersections covers 20,236
    (a 213 dbu^2 needle along a hypotenuse). The correctness gate opens a
    difference by 1 dbu before judging it; rectilinear cases stay exact.
    """
    if not sloped:
        return (got - want).is_empty() and (want - got).is_empty()
    return (got ^ want).sized(-1).is_empty()


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("count", [2, 3])
def test_counted_merge_equals_klayout(width, case, count):
    """One sweep answers klayout's counted merge (NOT both ways empty)."""
    got = _region(_kernel.port_p2_merge(_raw(CASES[case], width), count))
    want = kdb.Region(CASES[case])
    want.merge(False, count)
    assert _equal(got, want, case == "sloped")


def test_more_than_the_sources_is_empty():
    """A count above the number of sources covers nothing."""
    assert _kernel.port_p2_merge(_raw(CASES["boxes"], 64), 5).count() == 0


@pytest.mark.parametrize("count", [2, 3])
def test_banded_counted_merge_equals_klayout(count):
    """Above one band: the bands' answers, fused at the seams, are klayout's counted merge.

    Overlapping boxes, donuts and long rows that cross many bands, one baseline
    shared by most rows (the case the bands exist for).
    """
    rng = np.random.default_rng(7)
    rows = []
    for i in range(1500):  # loop-ok: fixture rows
        x0 = int(rng.integers(0, 60000))
        y0 = int(rng.integers(0, 4)) * 50
        w, h = int(rng.integers(20, 400)), int(rng.integers(20, 200))
        rows.append(_box(x0, y0, x0 + w, y0 + h))
        if i % 50 == 0:
            rows.append(_donut((x0, y0, x0 + 300, y0 + 300), (x0 + 100, y0 + 100, x0 + 200, y0 + 200)))
    for k in range(6):  # loop-ok: long rows across the bands
        rows.append(_box(0, 40 * k, 60000, 40 * k + 30))
    before = _kernel.port_p2_coverage_work()[1]
    got = _region(_kernel.port_p2_merge(_raw(rows, 32), count))
    assert _kernel.port_p2_coverage_work()[1] >= before    # the counters moved through the bands
    want = kdb.Region(rows)
    want.merge(False, count)
    assert not want.is_empty()
    assert (got - want).is_empty() and (want - got).is_empty()


def test_counted_merge_work_scales_with_the_layer():
    """N and 10 N abutting pairs on one baseline: the swept work grows 10x, no sweep grows.

    Counts what ran (the vertices handed to the counted sweeps and the largest
    single sweep), not a wall time: a sweep is quadratic in the horizontal edges
    one scanline holds, so the work is bounded by banding the layer. Measured
    before the bands: 3,000 pairs 0.48 s, 30,000 pairs 126 s.
    """
    fed, largest = [], []
    for n in (2000, 20000):  # loop-ok: two sizes
        rows = [_box(30 * i + d, 0, 30 * i + d + 20, 20) for i in range(n) for d in (0, 10)]
        before = _kernel.port_p2_coverage_work()[0]
        got = _kernel.port_p2_merge(_raw(rows, 32), 2)
        after, most = _kernel.port_p2_coverage_work()
        fed.append(after - before)
        largest.append(most)
        assert got.count() == n
    assert 9 * fed[0] <= fed[1] <= 12 * fed[0], fed     # linear: about 10x for 10x the rows
    assert largest[1] <= 2 * 2048 + 64, largest         # every sweep stays one band


@pytest.mark.parametrize("count", [2, 3])
def test_group_merge_with_sloped_groups_stays_native(tmp_path, count):
    """merge_interaction_groups(overlap=N) answers a sloped group natively, as klayout counts it."""
    layout = kdb.Layout()
    leaf = layout.create_cell("LEAF")
    for polygon in CASES["sloped"] + CASES["boxes"]:  # loop-ok: fixture
        leaf.shapes(layout.layer(1, 0)).insert(polygon)
    top = layout.create_cell("TOP")
    for k in range(2):  # loop-ok: placements
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(k, False, 5000 * k, 0)))
    path = tmp_path / "counted.gds"
    layout.write(str(path))
    davinci.settings.flat_ratio_force_flattening = 0.99
    try:
        opened = davinci.Layout(str(path))
        layer = opened.read_layer(1, 0)
        got = layer.merge_interaction_groups(overlap=count)
    finally:
        davinci.settings.flat_ratio_force_flattening = 0.0
    assert got is not None
    want = kdb.Region(leaf.begin_shapes_rec(layout.layer(1, 0)))
    want.merge(False, count)
    region = kdb.Region()
    x, y, sizes = (np.asarray(got[k]) for k in ("x", "y", "sizes"))
    at = 0
    for n in sizes.tolist():  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
        at += n
    assert region.area() > 0
    assert _equal(region.merged(), want, True)
