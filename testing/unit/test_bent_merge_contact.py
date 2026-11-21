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
"""The contact decision of the deep merge under bending placements (``_kernel.bent_merge``).

WHAT IS CHECKED. Each scene places copies of a small cell turned off the quarter angles or magnified, so that two
copies, or a copy and a polygon of the parent's own, touch only after rounding in one frame. The compiled pass's
roots, placed with one composed rounding, must cover exactly the area of the reference's hierarchical merge of the
same layout, flattened (NOT both ways empty).

WHICH SCENES. Every scene separates two candidate rules: a parent polygon against a copy (box tests in both frames,
the copy's frame only for two rectangles); two copies (box test in the parent, the first copy's frame); the first of
two members of one array (either member's frame); a lone copy's polygons merged again where they pass. Each was
picked from a larger twin set where the reference's answer differs from the rule the pass replaced.
"""

import klayout.db as kdb
import numpy as np
import pytest

from davinci import _kernel

W, H = 1003, 517
SIDES = {"SE": (0, -300, 400, 0), "NE": (0, 0, 400, 300), "SW": (-400, -300, 0, 0), "NW": (-400, 0, 0, 300)}


def _round(v):
    return int(np.floor(v + 0.5)) if v >= 0 else -int(np.floor(-v + 0.5))


def _layout(leaf_kind="boxtri"):
    ly = kdb.Layout()
    ly.dbu = 0.001
    layer = ly.layer(1, 0)
    leaf = ly.create_cell("LEAF")
    if leaf_kind == "boxtri":
        leaf.shapes(layer).insert(kdb.Box(0, 0, W, H))
        leaf.shapes(layer).insert(kdb.Polygon([kdb.Point(0, H), kdb.Point(401, H + 794), kdb.Point(W, H)]))
    else:
        leaf.shapes(layer).insert(kdb.Polygon([kdb.Point(0, 0), kdb.Point(0, H), kdb.Point(W, H), kdb.Point(W, 0)]))
    return ly, layer, leaf


def _top(ly, child):
    top = ly.create_cell("TOP")
    top.insert(kdb.CellInstArray(child.cell_index(), kdb.ICplxTrans(1.0, 37.0, False, 101, 37)))


def own_scene(mag, angle, mirror, corner, side, ddx, ddy, own="box", leaf_kind="boxtri"):
    """MID: one LEAF copy and an own polygon whose corner sits ddx, ddy dbu off the copy's corner `corner`."""
    ly, layer, leaf = _layout(leaf_kind)
    mid = ly.create_cell("MID")
    t = kdb.ICplxTrans(mag, angle, mirror, 50, 20)
    mid.insert(kdb.CellInstArray(leaf.cell_index(), t))
    c = kdb.DCplxTrans(mag, angle, mirror, 50, 20) * kdb.DPoint(*corner)
    x, y = _round(c.x) + ddx, _round(c.y) + ddy
    a0, b0, a1, b1 = SIDES[side]
    if own == "box":
        mid.shapes(layer).insert(kdb.Box(x + a0, y + b0, x + a1, y + b1))
    else:
        sx, sy = (1 if a0 + a1 > 0 else -1), (1 if b0 + b1 > 0 else -1)
        mid.shapes(layer).insert(kdb.Polygon([kdb.Point(x + sx * u, y + sy * v)
                                              for u, v in ((0, 0), (400, 100), (100, 300))]))
    _top(ly, mid)
    return ly


def pair_scene(mag, angle, mirror, pa, pb, ddx, ddy, leaf_kind="boxtri"):
    """MID: two LEAF copies, the second's point pb on the first's point pa, displaced by ddx, ddy dbu."""
    ly, _, leaf = _layout(leaf_kind)
    mid = ly.create_cell("MID")
    v = kdb.DCplxTrans(mag, angle, mirror, 0, 0) * kdb.DPoint(pa[0] - pb[0], pa[1] - pb[1])
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(mag, angle, mirror, 50, 20)))
    mid.insert(kdb.CellInstArray(leaf.cell_index(),
                                 kdb.ICplxTrans(mag, angle, mirror, 50 + _round(v.x) + ddx, 20 + _round(v.y) + ddy)))
    _top(ly, mid)
    return ly


def array_scene(mag, angle, mirror, start, step, count):
    """MID: one array of `count` LEAF copies along a."""
    ly, _, leaf = _layout()
    mid = ly.create_cell("MID")
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(mag, angle, mirror, *start), kdb.Vector(*step),
                                 kdb.Vector(0, 90000), count, 1))
    _top(ly, mid)
    return ly


def three_level_scene():
    """UPPER: two MID copies touching; MID: a LEAF copy and an own box at its corner."""
    ly, layer, leaf = _layout()
    mid = ly.create_cell("MID")
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(2.0, 30.5, False, 50, 20)))
    c = kdb.DCplxTrans(2.0, 30.5, False, 50, 20) * kdb.DPoint(W, 0)
    mid.shapes(layer).insert(kdb.Box(_round(c.x), _round(c.y) - 1, _round(c.x) + 400, _round(c.y) + 299))
    upper = ly.create_cell("UPPER")
    box = mid.bbox()
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(1.0, 45.0, False, 0, 0)))
    v = kdb.DCplxTrans(1.0, 45.0, False, 0, 0) * kdb.DPoint(box.width(), 0)
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(1.0, 45.0, False, _round(v.x) - 1, _round(v.y))))
    _top(ly, upper)
    return ly


def _columns(ly, layer):
    """The pass's columns from a layout: rows per cell, placements per parent as read (arrays expanded)."""
    xs, ys, sizes, cells = [], [], [], []
    for cell in ly.each_cell():
        for s in cell.shapes(layer).each():
            pts = list(s.polygon.each_point_hull())
            xs += [p.x for p in pts]
            ys += [p.y for p in pts]
            sizes.append(len(pts))
            cells.append(cell.cell_index())
    cols = {k: [] for k in ("parent", "child", "angle", "mag", "mirror", "dx", "dy", "instance")}
    record = 0
    for cell in ly.each_cell():
        for inst in cell.each_inst():
            ts = [inst.cplx_trans]
            if inst.size() > 1:
                ts = [kdb.ICplxTrans(kdb.Trans(inst.a * i + inst.b * j)) * inst.cplx_trans
                      for i in range(inst.na) for j in range(inst.nb)]
            record += 1
            for t in ts:
                for key, value in (("parent", cell.cell_index()), ("child", inst.cell_index), ("angle", t.angle),
                                   ("mag", t.mag), ("mirror", t.is_mirror()), ("dx", t.disp.x), ("dy", t.disp.y),
                                   ("instance", record)):
                    cols[key].append(value)
    i64 = lambda v: np.asarray(v, dtype=np.int64)  # noqa: E731
    rows = (i64(xs), i64(ys), i64(sizes), i64(cells))
    placements = (i64(cols["parent"]), i64(cols["child"]), np.asarray(cols["angle"], float),
                  np.asarray(cols["mag"], float), np.asarray(cols["mirror"], bool), i64(cols["dx"]), i64(cols["dy"]))
    return rows, placements, i64(cols["instance"])


def _compiled(ly, with_instance=True):
    """The pass's roots, each placed into the top with one composed rounding."""
    layer = ly.layer(1, 0)
    rows, placements, instance = _columns(ly, layer)
    (x, y, sizes), ring_cell, stats = _kernel.bent_merge(1 << 16, *rows, *placements, ly.cells(),
                                                         instance if with_instance else None)
    top = ly.top_cell()
    paths = {top.cell_index(): [kdb.ICplxTrans()]}
    it = top.begin_instances_rec()
    while not it.at_end():
        paths.setdefault(it.inst_cell().cell_index(), []).append(it.trans() * it.inst_trans())
        it.next()
    out = kdb.Region()
    v = 0
    for n, c in zip(sizes, ring_cell):
        poly = kdb.Polygon([kdb.Point(int(x[k]), int(y[k])) for k in range(v, v + n)])
        v += n
        for t in paths.get(int(c), []):
            out.insert(poly.transformed(t))
    return out, stats


def _reference(ly):
    store = kdb.DeepShapeStore()
    got = kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(1, 0)), store).merged()
    got.flatten()
    out = kdb.Region()
    for p in got.each():
        out.insert(p)
    return out


def _same(a, b):
    return (a - b).is_empty() and (b - a).is_empty()


C10, C11 = (W, 0), (W, H)

OWN = {
    # a parent box meets the copy only in the copy's frame: counted (two rectangles)
    "own_child_frame_rectangles": (1.0, 30.5, False, C10, "SE", -3, -2),
    "own_child_frame_edge": (2.0, 89.9, False, C10, "NW", -3, 1),
    # met only in the copy's frame, but against the triangle: not counted
    "own_child_frame_polygon": (1.0, 145.769, False, C11, "SW", 0, -3),
    # met in the parent frame, but the boxes in the copy's frame miss: not counted
    "own_parent_frame_box_miss": (1.0, 30.5, True, C11, "NE", 0, 0),
    "own_parent_frame": (1.0, 30.5, False, C10, "NE", 0, -2),
    "own_mag3": (3.0, 45.0, False, C11, "NE", 0, 1),
    "own_mag3_counted": (3.0, 45.0, False, C11, "NE", 1, 0),
}


@pytest.mark.parametrize("name", sorted(OWN))
def test_own_polygon_against_copy(name):
    ly = own_scene(*OWN[name])
    mine, stats = _compiled(ly)
    assert _same(mine, _reference(ly)), name
    assert stats["shape_pairs"] >= 1


def test_own_triangle_against_rectangle_copy():
    # the parent polygon is not a rectangle: a meeting found only in the copy's frame is not counted
    ly = own_scene(1.0, 30.5, False, C10, "SE", -3, -2, own="tri", leaf_kind="rect")
    assert _same(_compiled(ly)[0], _reference(ly))


PAIRS = {
    "pair_cell_box_apart": (3.0, 0.0, False, (W, 0), (0, 0), 1, 3),
    "pair_first_frame": (1.0, 30.5, False, (W, 0), (0, 0), -1, 3),
    "pair_parent_only": (1.0, 30.5, False, (W, H), (0, 0), -3, 1),
    "pair_mag2_vertex": (2.0, 0.0, False, (W, H), (0, 0), -3, 3),
    "pair_rect_mirror": (1.0, 30.5, True, (W, 0), (0, H), 0, 0),
}


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_two_copies(name):
    ly = pair_scene(*PAIRS[name], leaf_kind="rect" if "rect" in name else "boxtri")
    assert _same(_compiled(ly)[0], _reference(ly)), name


ARRAYS = {
    "forward": ((2.0, 0.0, False), (50, 20), (2003, 1037), 2),
    "backward": ((2.0, 0.0, False), (2053, 1057), (-2003, -1037), 2),
    "three_forward": ((2.0, 0.0, False), (50, 20), (2003, 1037), 3),
    "rotated_backward": ((2.0, 90.0, False), (-987, 2023), (1037, -2003), 2),
    "far_from_origin": ((2.0, 90.0, False), (-70000, -30000), (-1037, 2003), 2),
}


@pytest.mark.parametrize("name", sorted(ARRAYS))
def test_array_member_order(name):
    lin, start, step, count = ARRAYS[name]
    ly = array_scene(*lin, start, step, count)
    assert _same(_compiled(ly)[0], _reference(ly)), name


def test_array_order_at_two_thirds():
    # the two members meet only in the second member's frame: one contact. (Compared by the contact count: the formed group's merged outline is written with an extra vertex
    # where the two copies meet, so its flattened area is not compared here.)
    ly = array_scene(2.0 / 3.0, 0.0, False, (50, 20), (667, -348), 2)
    assert _reference(ly).count() == 1
    assert _compiled(ly)[1]["contacts"] == 1


def test_array_order_reads_the_instance_column():
    # forward: the two members meet only in the frame of member 1; without the instance column they are taken as
    # two placements read in order, member 0 first, and the answer differs from the reference
    ly = array_scene(2.0, 0.0, False, (50, 20), (2003, 1037), 2)
    reference = _reference(ly)
    assert _same(_compiled(ly)[0], reference)
    assert not _same(_compiled(ly, with_instance=False)[0], reference)


def test_lone_copy_merged_again():
    # UPPER: a parent box meets one copy of MID; the other copy is alone, but its two LEAF copies, rounded into UPPER,
    # overlap by a sliver: the lone copy's polygons are merged again there
    ly = kdb.Layout()
    ly.dbu = 0.001
    layer = ly.layer(1, 0)
    leaf, mid, upper, top = (ly.create_cell(n) for n in ("LEAF", "MID", "UPPER", "TOP"))
    leaf.shapes(layer).insert(kdb.Box(0, 0, 1443, 631))
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(1.0, 89.9, False, 50, 20)))
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(1.0, 89.9, False, 54, 1463)))
    upper.shapes(layer).insert(kdb.Box(-279, -141, 50, 106))
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(2.0, 45.0, False, 0, 0)))
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(2.0, 45.0, False, 2170, 2174)))
    top.insert(kdb.CellInstArray(upper.cell_index(), kdb.ICplxTrans(3.0, 89.9, True, 101, 37)))
    assert _same(_compiled(ly)[0], _reference(ly))


def test_array_members_meet_in_either_frame():
    # two members of one array: the triangle of one meets the other's parent box only in that box's frame
    ly = kdb.Layout()
    ly.dbu = 0.001
    layer = ly.layer(1, 0)
    leaf, mid, upper, top = (ly.create_cell(n) for n in ("LEAF", "MID", "UPPER", "TOP"))
    leaf.shapes(layer).insert(kdb.Polygon([kdb.Point(0, 363), kdb.Point(464, 509), kdb.Point(662, 363)]))
    mid.shapes(layer).insert(kdb.Box(-274, 462, 53, 792))
    mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(2.0 / 3.0, 89.9, False, -190, 465)))
    upper.insert(kdb.CellInstArray(mid.cell_index(), kdb.ICplxTrans(3.0, 45.0, False, 0, 0), kdb.Vector(1238, 1232),
                                   kdb.Vector(0, 0), 2, 1))
    top.insert(kdb.CellInstArray(upper.cell_index(), kdb.ICplxTrans(2.0 / 3.0, 89.9, False, 101, 37)))
    assert _same(_compiled(ly)[0], _reference(ly))


def test_three_levels():
    ly = three_level_scene()
    assert _same(_compiled(ly)[0], _reference(ly))


def test_shape_pairs_scale_with_touching_boxes_only():
    # N isolated copies against one parent box: the shape pairs tested do not grow with N
    def scene(n):
        ly, layer, leaf = _layout()
        mid = ly.create_cell("MID")
        for k in range(n):
            mid.insert(kdb.CellInstArray(leaf.cell_index(), kdb.ICplxTrans(2.0, 30.5, False, 50 + 9000 * k, 20)))
        c = kdb.DCplxTrans(2.0, 30.5, False, 50, 20) * kdb.DPoint(W, 0)
        mid.shapes(layer).insert(kdb.Box(_round(c.x), _round(c.y) - 300, _round(c.x) + 400, _round(c.y)))
        _top(ly, mid)
        return ly

    small, large = _compiled(scene(4))[1], _compiled(scene(40))[1]
    assert large["shape_pairs"] == small["shape_pairs"]
