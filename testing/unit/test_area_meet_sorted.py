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
"""The C++ route's area meet when a few large receivers lie over a dense partner.

``not_outside`` / ``outside`` of a receiver layer (1/0) against a partner
layer (2/0) sort the partner polygons near each receiver by their boxes
before any edge is read: a rectilinear partner wholly inside answers at once,
partners wholly outside are not read, and only those within 2 units of the
receiver's boundary go to the exact test -- unless a sloped partner is near,
when every edge is read as before. The partner holds more than 16,384
polygons, so the receivers also run in parallel though they are few.

Every case of that sort is planted, each in its own receiver, and the
answer is held polygon for polygon to KLayout 0.30.9's on the same file:

  inside      a receiver over a lattice of partner boxes (an early answer)
  ring        a frame whose hole holds partner boxes (outside) and one box
              touching its inner edge (outside: no area is shared)
  sliver      a frame that one partner box overlaps by a single unit
  notch       an L whose box holds partner boxes only in its notch
  sloped in   a receiver holding a sloped partner (every edge read)
  sloped out  an L with a sloped partner in its notch (every edge read)
  covered     a receiver inside one large partner polygon
  stairs      receivers of more than 256 edges (the clip path), one with a
              partner box inside, one whose only partner overlaps a step
"""

import pytest

import davinci
from davinci import cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

RECEIVER = (1, 0)
PARTNER = (2, 0)


def _staircase(x0, y0, steps, rise):
    """A rectilinear staircase polygon of ``2 * steps + 2`` edges.

    Parameters
    ----------
    x0, y0 : int
        Its low-left corner, dbu.
    steps : int
        The number of steps.
    rise : int
        Each step's width and height, dbu.

    Returns
    -------
    list of tuple
        The vertices, counter-clockwise.
    """
    points = [(x0, y0), (x0 + steps * rise, y0)]
    for k in range(steps, 0, -1):  # loop-ok: fixture
        points.append((x0 + k * rise, y0 + (steps - k + 1) * rise))
        points.append((x0 + (k - 1) * rise, y0 + (steps - k + 1) * rise))
    return points


def _write(path):
    """Write the layout of the module's cases.

    Parameters
    ----------
    path : str
        The GDS file.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    rec = top.shapes(layout.layer(*RECEIVER))
    par = top.shapes(layout.layer(*PARTNER))

    def poly(shapes, points, holes=()):
        p = kdb.Polygon([kdb.Point(x, y) for x, y in points])
        for h in holes:  # loop-ok: fixture
            p.insert_hole([kdb.Point(x, y) for x, y in h])
        shapes.insert(p)

    # the dense partner: 150 x 120 small boxes far from every receiver
    for i in range(150):  # loop-ok: fixture
        for j in range(120):  # loop-ok: fixture
            par.insert(kdb.Box(i * 400, -100000 + j * 400, i * 400 + 200, -100000 + j * 400 + 200))
    # inside: a receiver over a 20 x 20 lattice of partner boxes
    rec.insert(kdb.Box(0, 0, 10000, 10000))
    for i in range(20):  # loop-ok: fixture
        for j in range(20):  # loop-ok: fixture
            par.insert(kdb.Box(500 + i * 450, 500 + j * 450, 700 + i * 450, 700 + j * 450))
    # ring: a frame, partner boxes in its hole, one touching its inner edge
    poly(rec, [(20000, 0), (30000, 0), (30000, 10000), (20000, 10000)],
         [[(21000, 1000), (21000, 9000), (29000, 9000), (29000, 1000)]])
    for i in range(10):  # loop-ok: fixture
        par.insert(kdb.Box(22000 + i * 600, 4000, 22300 + i * 600, 4300))
    par.insert(kdb.Box(21000, 6000, 21500, 6500))
    # sliver: a frame one partner box overlaps by one unit
    poly(rec, [(40000, 0), (50000, 0), (50000, 10000), (40000, 10000)],
         [[(41000, 1000), (41000, 9000), (49000, 9000), (49000, 1000)]])
    par.insert(kdb.Box(40999, 5000, 43000, 5500))
    # notch: an L whose box holds partner boxes only in the notch
    poly(rec, [(60000, 0), (70000, 0), (70000, 2000), (62000, 2000), (62000, 10000), (60000, 10000)])
    for i in range(5):  # loop-ok: fixture
        par.insert(kdb.Box(64000 + i * 1000, 4000, 64500 + i * 1000, 4500))
    # sloped in: a receiver holding a sloped partner (and boxes outside it)
    rec.insert(kdb.Box(80000, 0, 90000, 10000))
    poly(par, [(84000, 4000), (86000, 4000), (85000, 5000)])
    par.insert(kdb.Box(91000, 1000, 91500, 1500))
    # sloped out: an L with a sloped partner in its notch
    poly(rec, [(100000, 0), (110000, 0), (110000, 2000), (102000, 2000), (102000, 10000), (100000, 10000)])
    poly(par, [(105000, 5000), (107000, 5000), (106000, 6000)])
    # covered: a receiver inside one large partner polygon
    par.insert(kdb.Box(119000, -1000, 131000, 11000))
    rec.insert(kdb.Box(120000, 0, 130000, 10000))
    # stairs: 302 edges (past the snapped test's 256); one holds a partner box,
    # one only a box straddling a step's riser
    poly(rec, _staircase(140000, 0, 150, 100))
    par.insert(kdb.Box(140100, 100, 140400, 400))
    poly(rec, _staircase(160000, 0, 150, 100))
    par.insert(kdb.Box(160000 + 149 * 100 - 50, 50, 160000 + 149 * 100 + 50, 150))
    # a staircase no partner reaches, its box holding a partner box above the steps
    poly(rec, _staircase(180000, 0, 150, 100))
    par.insert(kdb.Box(192000, 7000, 192500, 7500))
    layout.write(path)


def _kl(path, name):
    """KLayout's answer: the boxes of the receiver polygons ``name`` keeps, and their area.

    Parameters
    ----------
    path : str
        The GDS file.
    name : str
        ``not_outside`` or ``outside``.

    Returns
    -------
    tuple
        ``(boxes, area)``: each kept polygon's box ``(x0, y0, x1, y1)``,
        sorted, and the summed area in dbu^2.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    rec = kdb.Region(top.begin_shapes_rec(layout.layer(*RECEIVER)))
    par = kdb.Region(top.begin_shapes_rec(layout.layer(*PARTNER)))
    kept = getattr(rec, name)(par)
    boxes = sorted((b.left, b.bottom, b.right, b.top) for b in (p.bbox() for p in kept.each()))  # loop-ok: fixture
    return boxes, kept.area()


def _ours(layer):
    """Our answer's rings, as vertex lists (hulls wound one way, holes the other).

    Parameters
    ----------
    layer : Layer
        A route answer.

    Returns
    -------
    list of list
        One ``[(x, y), ...]`` per ring.
    """
    region = cpproute.CppLayer.adopt(layer)._cpp_region()
    x, y, sizes = region.rings()
    rings, start = [], 0
    for n in sizes.tolist():  # loop-ok: fixture
        rings.append(list(zip(x[start:start + n].tolist(), y[start:start + n].tolist())))
        start += n
    return rings


def _boxes_and_area(rings):
    """The kept polygons' boxes (a hull's box; a hole lies inside one) and their area.

    Parameters
    ----------
    rings : list of list
        As :func:`_ours` answers.

    Returns
    -------
    tuple
        ``(boxes, area)`` as :func:`_kl` answers them.
    """
    def box(ring):
        xs, ys = [p[0] for p in ring], [p[1] for p in ring]
        return (min(xs), min(ys), max(xs), max(ys))

    def twice_area(ring):
        return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1]))  # loop-ok: fixture

    # hulls wind one way and holes the other: the largest ring is a hull
    areas = [twice_area(r) for r in rings]  # loop-ok: fixture
    if not areas:
        return [], 0
    hull_sign = 1 if max(areas, key=abs) > 0 else -1
    hulls = [box(r) for r, a in zip(rings, areas) if a * hull_sign > 0]  # loop-ok: fixture
    return sorted(hulls), abs(sum(areas)) // 2


@pytest.fixture
def cpp_route():
    """The C++ route for one test, the session's afterwards.

    Yields
    ------
    None
        Nothing.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.mark.parametrize("name", ["not_outside", "outside", "overlapping", "not_overlapping"])
def test_the_sorted_meet_is_klayouts(tmp_path, cpp_route, name):
    path = str(tmp_path / "sorted.gds")
    _write(path)
    layout = davinci.Layout(path)
    receiver = layout.read_layer(*RECEIVER)
    partner = layout.read_layer(*PARTNER)
    got = getattr(receiver, name)(partner)
    # overlapping keeps not_outside's rows, not_overlapping outside's
    kl_name = {"overlapping": "not_outside", "not_overlapping": "outside"}.get(name, name)
    want_boxes, want_area = _kl(path, kl_name)
    got_boxes, got_area = _boxes_and_area(_ours(got))
    assert want_boxes, "the fixture keeps something"
    assert got_boxes == want_boxes
    assert got_area == want_area
    assert got.size == len(want_boxes)


def test_the_expected_receivers_are_kept(tmp_path, cpp_route):
    # the planted verdicts, by each receiver's low-left corner
    path = str(tmp_path / "sorted.gds")
    _write(path)
    layout = davinci.Layout(path)
    got = layout.read_layer(*RECEIVER).not_outside(layout.read_layer(*PARTNER))
    kept = {(b[0], b[1]) for b in _boxes_and_area(_ours(got))[0]}  # loop-ok: fixture
    # inside, sliver, sloped in, covered and the two stairs with a partner
    for corner in ((0, 0), (40000, 0), (80000, 0), (120000, 0), (140000, 0), (160000, 0)):  # loop-ok: six
        assert corner in kept, corner
    # ring (hole and inner-edge touch), notch, sloped out, the bare staircase
    for corner in ((20000, 0), (60000, 0), (100000, 0), (180000, 0)):  # loop-ok: four
        assert corner not in kept, corner
