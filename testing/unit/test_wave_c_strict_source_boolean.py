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
"""Booleans with a raw or reference side: KLayout's merged answer, one clustered boolean.

klayout.db answers a boolean of raw rows -- overlapping ones included, deep or
flat -- with the boolean of the two operands' unions, its pieces merged. The
compiled answer is checked piece for piece against it (rectilinear and sloped
partners, holes, all four operations, int32 and int64), on the kernel and on the
public deep raw boolean, and N vs 10 N rows against one large argument bound
the work.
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
    """An unmerged region over klayout polygons (keyhole rings, one per row)."""
    rings = [[(p.x, p.y) for p in polygon.to_simple_polygon().each_point()] for polygon in polygons]
    return _kernel.Region.from_rings(
        1, np.array([p[0] for r in rings for p in r], dtype=f"int{width}"),
        np.array([p[1] for r in rings for p in r], dtype=f"int{width}"),
        np.array([len(r) for r in rings], dtype=np.int64), merge=False)


def _pieces(region):
    """An answer's polygons, each as its own merged text, sorted."""
    x, y, sizes = region.rings()
    out, at = [], 0
    for n in sizes.tolist():  # loop-ok: answer rows
        out.append(str(kdb.Region(kdb.Polygon([kdb.Point(int(x[k]), int(y[k]))
                                              for k in range(at, at + n)])).merged()))
        at += n
    return sorted(out)


def _klayout(a, b, op):
    """klayout.db's answer for raw operands, each piece as its own merged text, sorted."""
    ra, rb = kdb.Region(a), kdb.Region(b)
    ra.merged_semantics = rb.merged_semantics = False
    got = {"and": ra & rb, "not": ra - rb, "or": ra | rb, "xor": ra ^ rb}[op]
    return sorted(str(kdb.Region(p).merged()) for p in got.each())


def _box(*c):
    return kdb.Polygon(kdb.Box(*c))


def _donut(outer, inner):
    polygon = kdb.Polygon(kdb.Box(*outer))
    polygon.insert_hole(kdb.Box(*inner))
    return polygon


OCTAGON = kdb.Polygon([kdb.Point(*p) for p in (
    (300, 0), (700, 0), (1000, 300), (1000, 700), (700, 1000), (300, 1000), (0, 700), (0, 300))])
SUBJECT = [_box(0, 0, 100, 100), _box(50, 0, 150, 100),          # overlapping raw rows
           _box(300, 0, 400, 100), _donut((2000, 0, 2200, 200), (2050, 50, 2150, 150)),
           _box(5000, 0, 5010, 10)]                               # far from every partner
PARTNERS = {"rectilinear": [_box(80, -10, 120, 110), _box(320, 20, 340, 40), _box(2100, -10, 2300, 210)],
            "sloped": [_box(80, -10, 120, 110), OCTAGON.moved(250, -200)]}


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("op", ["and", "not", "or", "xor"])
@pytest.mark.parametrize("partners", ["rectilinear", "sloped"])
def test_raw_boolean_pieces_equal_klayout(width, op, partners):
    """Overlapping raw rows answer as their union: klayout's pieces, one by one."""
    got = _kernel.port_p2_source_boolean(_raw(SUBJECT, width), _raw(PARTNERS[partners], width), op)
    assert _pieces(got) == _klayout(SUBJECT, PARTNERS[partners], op)


@pytest.mark.parametrize("op", ["and", "not", "or", "xor"])
def test_empty_operands(op):
    """An empty side answers as the merged boolean does."""
    empty = _raw([], 64)
    full = _raw(SUBJECT, 64)
    assert _pieces(_kernel.port_p2_source_boolean(empty, full, op)) == _klayout([], SUBJECT, op)
    assert _pieces(_kernel.port_p2_source_boolean(full, empty, op)) == _klayout(SUBJECT, [], op)


def test_large_argument_work_scales_with_the_rows():
    """N and 10 N small raw rows under one many-vertex argument: no per-row boolean with it.

    Counts what ran (W324): the whole-layer engine calls one source boolean makes
    are the same for 10x the rows -- the per-row form made one boolean per row,
    each with the 2,000-vertex argument.
    """
    circle = kdb.Polygon(kdb.Box(-20000, -20000, 20000, 20000)).round_corners(0, 19000, 2000)
    calls = []
    for n in (400, 4000):  # loop-ok: two sizes
        side = int(np.ceil(np.sqrt(n)))
        rows = [_box(-9000 + 30 * i, -9000 + 30 * j, -8980 + 30 * i, -8980 + 30 * j)
                for i, j in ((k % side, k // side) for k in range(n))]
        a, b = _raw(rows, 32), _raw([circle], 32)
        before = _kernel.port_p2_source_boolean_engine_calls()
        got = _kernel.port_p2_source_boolean(a, b, "not")
        calls.append(_kernel.port_p2_source_boolean_engine_calls() - before)
        assert got.count() == 0                        # every row lies inside the circle
    assert calls[0] == calls[1] == 3, calls


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("command", ["raw_boolean", "andnot"])
def test_native_fixture_answers_equal_klayout(tmp_path, deep, command):
    """The p2 native fixture's raw boolean and andnot equal klayout deep's, flattened.

    The same layout (overlapping rows on both sides, turned, mirrored and arrayed
    placements) as ``test_port_p2_native``. The oracle is klayout.db DEEP run on
    the hierarchical input, both answers flattened and compared by NOT both ways
    (area): klayout deep answers overlapping placements with overlapping
    per-placement pieces, its flat form with their union, both the same area.
    """
    from test_port_p2_native import _write

    path = _write(tmp_path, deep)
    davinci.settings.mode = "deep"
    opened = davinci.Layout(path)
    a, b = opened.read_layer(1, 0), opened.read_layer(2, 0)
    got = a.raw() & b.raw() if command == "raw_boolean" else a.andnot(b)
    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    dss = kdb.DeepShapeStore() if deep else None
    regions = [kdb.Region(top.begin_shapes_rec(layout.layer(n, 0)), dss) if deep
               else kdb.Region(top.begin_shapes_rec(layout.layer(n, 0))) for n in (1, 2)]  # loop-ok: two
    if command == "raw_boolean":
        for region in regions:  # loop-ok: two
            region.merged_semantics = False
        want = [regions[0] & regions[1]]
    else:
        want = list(regions[0].andnot(regions[1]))
    got = got if isinstance(got, tuple) else (got,)
    for mine, theirs in zip(got, want):  # loop-ok: one or two answers
        flat = theirs.dup().flatten() if deep else theirs
        ours = _flat_region(mine)
        assert (ours - flat).is_empty() and (flat - ours).is_empty()
        assert not flat.is_empty()


def _flat_region(layer):
    """A layer's flat projection as a klayout region (projection allowed for the read)."""
    was = davinci.settings.flat_ratio_force_flattening
    davinci.settings.flat_ratio_force_flattening = 0.0
    try:
        x, y, sizes, off = layer.as_flat()._host_row_vertices()
    finally:
        davinci.settings.flat_ratio_force_flattening = was
    region = kdb.Region()
    for n, at in zip(sizes.tolist(), off.tolist()):  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
    return region


@pytest.mark.parametrize("op", ["and", "not"])
def test_public_deep_raw_boolean_equals_klayout_deep(tmp_path, op):
    """The deck command on a placed raw layer projects to klayout deep's answer."""
    layout = kdb.Layout()
    leaf = layout.create_cell("LEAF")
    for polygon in SUBJECT:  # loop-ok: fixture
        leaf.shapes(layout.layer(1, 0)).insert(polygon)
    for polygon in PARTNERS["rectilinear"]:  # loop-ok: fixture
        leaf.shapes(layout.layer(2, 0)).insert(polygon)
    top = layout.create_cell("TOP")
    for k in range(3):  # loop-ok: placements
        top.insert(kdb.CellInstArray(leaf.cell_index(), kdb.Trans(k, k == 2, 20000 * k, 0)))
    path = tmp_path / "raw_boolean.gds"
    layout.write(str(path))
    davinci.settings.flat_ratio_force_flattening = 0.99
    try:
        opened = davinci.Layout(str(path))
        a, b = opened.read_layer(1, 0).raw(), opened.read_layer(2, 0).raw()
        got = a & b if op == "and" else a - b
        davinci.settings.flat_ratio_force_flattening = 0.0
        x, y, sizes, off = got.as_flat()._host_row_vertices()
    finally:
        davinci.settings.flat_ratio_force_flattening = 0.0
    region = kdb.Region()
    for n, at in zip(sizes.tolist(), off.tolist()):  # loop-ok: answer rows
        region.insert(kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(at, at + n)]))
    dss = kdb.DeepShapeStore()
    ra = kdb.Region(top.begin_shapes_rec(layout.layer(1, 0)), dss)
    rb = kdb.Region(top.begin_shapes_rec(layout.layer(2, 0)), dss)
    ra.merged_semantics = rb.merged_semantics = False
    want = (ra & rb) if op == "and" else (ra - rb)
    assert (region ^ want.dup().flatten()).is_empty()
    assert region.merged().count() == want.dup().flatten().merged().count()
