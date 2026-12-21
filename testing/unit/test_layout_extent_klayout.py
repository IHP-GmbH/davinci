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
"""``Layout.extent`` is the reference's ``extent``, case by case.

The reference's DRC ``extent`` is its top cell's bounding box over every
layer, texts as their points, children through their placements. Each scene
below is built with the reference's own Python module (the pinned ``klayout``
wheel), written into the run's temporary directory as GDS and as OASIS, read
back by the reference, and its top cell's box is the expected answer -- the
oracle is the reference itself, never a number written here. Davinci answers
by probing (no layer read): the extent is asked on a fresh open.

What each scene is for
----------------------
PLACEMENTS  every quarter turn and off-quarter angle, with and without a
            magnification and a mirror: the box is carried by its corners,
            each rounded half away from zero, the displacement added after.
NESTED      an angled cell inside an angled cell: the reference rounds at
            each level (box of the carried box), not once through the
            composed transformation.
PER LAYER   a placement off the quarter turn carries each LAYER's box, so a
            child whose two layers sit in opposite corners gives a smaller box
            than its union carried.
ARRAYS      a lattice adds its extreme sites, quarter turn and angled.
PATHS       flush, extended, diagonal, bent, ROUND (bounded with square ends,
            as the reference bounds them), a one-point path, an odd width, a
            zero width.
TEXTS       a text far off the drawing, a text in a rotated child: points.
EMPTY       an empty child cell placed far away adds nothing; an empty top
            is an empty box.
DEGENERATE  a boundary of collinear points (zero area) still counts.
OASIS       circles, trapezoids and repetitions, written natively.
"""

import pytest

import klayout.db as kdb

from davinci.layout import Layout


def _box(cell):
    bb = cell.bbox()
    return None if bb.empty() else (bb.left, bb.bottom, bb.right, bb.top)


def _child(ly, name, box=(-37, 11, 1003, 413), layer=(1, 0)):
    c = ly.create_cell(name)
    c.shapes(ly.layer(*layer)).insert(kdb.Box(*box))
    return c


def _new():
    ly = kdb.Layout()
    ly.dbu = 0.001
    return ly, ly.create_cell("TOP")


def _scene_placement(angle, mag, mirror):
    ly, top = _new()
    c = _child(ly, "C")
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.ICplxTrans(mag, angle, mirror, kdb.Vector(5001, -2999))))
    return ly


def _scene_nested():
    ly, top = _new()
    g = _child(ly, "G", box=(1, 1, 999, 501))
    c = ly.create_cell("C")
    c.insert(kdb.CellInstArray(g.cell_index(), kdb.ICplxTrans(1.3, 17, True, kdb.Vector(-101, 53))))
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.ICplxTrans(0.9, 61, False, kdb.Vector(17, 3))))
    return ly


def _scene_per_layer():
    ly, top = _new()
    c = ly.create_cell("C")
    c.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 1000, 10))
    c.shapes(ly.layer(2, 0)).insert(kdb.Box(0, 990, 10, 1000))
    c.shapes(ly.layer(63, 0)).insert(kdb.Text("T", kdb.Trans(kdb.Vector(1000, 1000))))
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.ICplxTrans(1.0, 45, False, kdb.Vector(0, 0))))
    o = ly.create_cell("O")              # an orthogonal level between: the per-layer boxes pass through it
    o.insert(kdb.CellInstArray(c.cell_index(), kdb.Trans(kdb.Trans.R90, kdb.Vector(333, 0))))
    top.insert(kdb.CellInstArray(o.cell_index(), kdb.ICplxTrans(1.0, 30, False, kdb.Vector(9000, 0))))
    return ly


def _scene_arrays():
    ly, top = _new()
    c = _child(ly, "C", box=(0, 0, 300, 200))
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.ICplxTrans(1.0, 30, False, kdb.Vector(0, 0)),
                                 kdb.Vector(1000, 0), kdb.Vector(0, 700), 3, 4))
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.Trans(kdb.Trans.R90, kdb.Vector(-5000, 0)),
                                 kdb.Vector(-1000, 300), kdb.Vector(200, -900), 5, 2))
    return ly


PATHS = [
    ([(0, 0), (1000, 0)], 100, 0, 0, False),
    ([(0, 0), (1000, 0)], 102, 50, 50, False),
    ([(0, 0), (1000, 1000)], 100, 0, 0, False),
    ([(0, 0), (700, 300), (700, 900)], 78, 13, -20, False),
    ([(0, 0), (1000, 0)], 100, 50, 50, True),
    ([(0, 0), (600, 800)], 200, 100, 100, True),
    ([(0, 0), (500, 0), (500, 500), (0, 500)], 60, 0, 30, False),
    ([(0, 0), (400, 0), (380, 10)], 40, 0, 0, False),
]


def _scene_paths():
    ly, top = _new()
    layer = ly.layer(2, 0)
    for i, (pts, w, bx, ex, rnd) in enumerate(PATHS):
        top.shapes(layer).insert(kdb.Path([kdb.Point(x + 3000 * i, y) for x, y in pts], w, bx, ex, rnd))
    return ly


def _scene_odd_paths():
    ly, top = _new()
    layer = ly.layer(2, 0)
    top.shapes(layer).insert(kdb.Path([kdb.Point(0, 0), kdb.Point(1000, 0)], 101, 50, 50, False))
    top.shapes(layer).insert(kdb.Path([kdb.Point(0, 3000), kdb.Point(1000, 4001)], 33, 0, 0, False))
    top.shapes(layer).insert(kdb.Path([kdb.Point(-900, 0), kdb.Point(-900, -800)], 0, 0, 0, False))
    top.shapes(layer).insert(kdb.Path([kdb.Point(5000, 5000)], 300, 150, 150, True))
    return ly


def _scene_texts():
    ly, top = _new()
    top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 100, 100))
    top.shapes(ly.layer(63, 63)).insert(kdb.Text("FAR", kdb.Trans(kdb.Vector(-50000, 70000))))
    c = ly.create_cell("T")
    c.shapes(ly.layer(63, 0)).insert(kdb.Text("ROT", kdb.Trans(kdb.Trans.R90, kdb.Vector(9000, -4000))))
    top.insert(kdb.CellInstArray(c.cell_index(), kdb.ICplxTrans(1.0, 30, False, kdb.Vector(100, 100))))
    return ly


def _scene_empty_child():
    ly, top = _new()
    top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 100, 100))
    e = ly.create_cell("E")
    top.insert(kdb.CellInstArray(e.cell_index(), kdb.Trans(kdb.Vector(99999, 99999))))
    return ly


def _scene_degenerate():
    ly, top = _new()
    top.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 100, 100))
    top.shapes(ly.layer(3, 0)).insert(kdb.SimplePolygon([kdb.Point(0, 0), kdb.Point(5000, 0), kdb.Point(9000, 0)], True))
    return ly


def _scene_oasis_shapes():
    ly, top = _new()
    c = ly.create_cell("C")
    c.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 100, 100))
    for i in range(6):                   # a row the writer turns into one record with a repetition
        top.insert(kdb.CellInstArray(c.cell_index(), kdb.Trans(kdb.Vector(1000 * i, 0))))
    top.shapes(ly.layer(4, 0)).insert(kdb.Polygon([kdb.Point(0, 2000), kdb.Point(800, 2000),
                                                   kdb.Point(600, 2300), kdb.Point(200, 2300)]))
    top.shapes(ly.layer(5, 0)).insert(kdb.Path([kdb.Point(-3000, -3000)], 400, 200, 200, True))
    return ly


SCENES = [(f"placement_a{a}_m{m}_r{int(r)}", lambda a=a, m=m, r=r: _scene_placement(a, m, r))
          for a in (0, 30, 45, 90, 135, 210, 333.3) for m in (1.0, 1.5, 0.7) for r in (False, True)]
SCENES += [("nested", _scene_nested), ("per_layer", _scene_per_layer), ("arrays", _scene_arrays),
           ("paths", _scene_paths), ("texts", _scene_texts), ("empty_child", _scene_empty_child),
           ("degenerate", _scene_degenerate), ("oasis_shapes", _scene_oasis_shapes)]
GDS_ONLY = [("odd_paths", _scene_odd_paths)]   # OASIS stores half widths: no odd width


@pytest.mark.parametrize("ext", ["gds", "oas"])
@pytest.mark.parametrize("name,build", SCENES, ids=[s[0] for s in SCENES])
def test_extent_is_the_references_top_box(tmp_path, name, build, ext):
    path = str(tmp_path / f"{name}.{ext}")
    build().write(path)
    back = kdb.Layout()
    back.read(path)
    want = _box(back.top_cell())
    got = Layout(path).extent
    assert (None if got.empty else tuple(got.coords_dbu)) == want


@pytest.mark.parametrize("name,build", GDS_ONLY, ids=[s[0] for s in GDS_ONLY])
def test_extent_is_the_references_top_box_gds_only(tmp_path, name, build):
    path = str(tmp_path / f"{name}.gds")
    build().write(path)
    back = kdb.Layout()
    back.read(path)
    got = Layout(path).extent
    assert (None if got.empty else tuple(got.coords_dbu)) == _box(back.top_cell())


def test_extent_never_reads_and_never_moves(tmp_path):
    path = str(tmp_path / "texts.gds")
    _scene_texts().write(path)
    layout = Layout(path)
    first = tuple(layout.extent.coords_dbu)
    layout.read_layer(1, 0)
    assert tuple(layout.extent.coords_dbu) == first
    assert tuple(layout.file_extent.coords_dbu) == first


def test_empty_top_is_an_empty_box(tmp_path):
    path = str(tmp_path / "empty.gds")
    ly, _ = _new()
    ly.write(path)
    assert Layout(path).extent.empty is True


def test_extent_is_a_chip_rectangle(tmp_path):
    path = str(tmp_path / "chip.gds")
    _scene_texts().write(path)
    layout = Layout(path)
    chip = layout.extent.to_polygon_set().sized(0.0)
    assert chip.size == 1
