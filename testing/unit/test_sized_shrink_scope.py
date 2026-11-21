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
"""A large shrink of many small shapes: each shape resolves alone.

The GF180 deck finds over-wide diffusion as
``(comp - mos_cap_mk).sized(-50).sized(50)``. On a block of standard
cells nearly every shape is far narrower than the 100 um the shrink
consumes, and an inward offset of 50 um turns each of them into loops
about 100 um across. Those loops cross the loops of every neighbour,
so when the self-union paired rings of different shapes, the whole
block became one component and the union's crossings grew with the
square of the local shape count: the GF180 housekeeping block (8,946
non-box shapes left after the box pre-drop, 191,324 offset vertices)
went past 12 GiB inside that one union, from 0.66 GiB before it.

WHY ONE SHAPE ALONE IS THE ANSWER. Under a shrink no axis grows, so
what a merged shape keeps lies inside that shape, and the pieces two
shapes keep are strictly apart (each lies more than the shrink inside
its own shape, and two merged shapes share no area). Each shape's own
self-union is therefore the answer, and pairing it with a neighbour's
loops can only add work.

The layout: a dense cluster of small L shapes (each vanishes), a plate
with a hole that survives with a small L inside the hole and more
beside it, a U whose base collapses next to the cluster, and on a
second layer small and large sloped shapes. Answers are compared with
KLayout 0.30.9 in process, as geometry (a zero XOR), flat and deep.
"""

import klayout.db as kdb
import pytest

import davinci
from davinci import (acute_limit, diamond_limit, no_limit, octagon_limit,
                     square_limit)
from davinci.settings import settings

U = 1000                        # dbu per micron
SHRINK = 5 * U                  # the shrink, in dbu: 10 um consumed
MODES = {square_limit: 2, diamond_limit: 0, octagon_limit: 1,
         acute_limit: 3, no_limit: 4}
#: Placements of the leaf for the deep form: turned, mirrored, far apart.
PLACEMENTS = (kdb.Trans(0, False, 0, 0), kdb.Trans(1, True, 400 * U, 0),
              kdb.Trans(2, False, 800 * U, 200 * U))


def _ell(x0, y0, side, notch):
    """An L: a ``side`` square without its top-right ``notch`` square."""
    return [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side - notch),
            (x0 + side - notch, y0 + side - notch),
            (x0 + side - notch, y0 + side), (x0, y0 + side)]


def _octagon(cx, cy, r, cut):
    """An octagon of half-width ``r`` whose corners are cut by ``cut``."""
    return [(cx - r + cut, cy - r), (cx + r - cut, cy - r), (cx + r, cy - r + cut),
            (cx + r, cy + r - cut), (cx + r - cut, cy + r), (cx - r + cut, cy + r),
            (cx - r, cy + r - cut), (cx - r, cy - r + cut)]


def _shapes():
    """The leaf's shapes per layer, as ``(hull, holes)`` in dbu.

    Returns
    -------
    dict
        ``{1: [...], 2: [...]}`` -- layer 1 rectilinear, layer 2 sloped.
    """
    rect = []
    # the cluster: 12 x 12 L shapes, 1.5 um, at a 2 um pitch
    for i in range(12):                              # loop-ok: fixture
        for j in range(12):                          # loop-ok: fixture
            rect.append((_ell(i * 2 * U, j * 2 * U, 1500, 800), []))
    # a plate with a hole that survives, an L in the hole, Ls beside it
    rect.append(([(40 * U, 0), (90 * U, 0), (90 * U, 40 * U), (40 * U, 40 * U)],
                 [[(60 * U, 15 * U), (60 * U, 27 * U), (72 * U, 27 * U), (72 * U, 15 * U)]]))
    rect.append((_ell(65 * U, 20 * U, 1500, 800), []))
    rect.append((_ell(36 * U, 10 * U, 1500, 800), []))
    rect.append((_ell(92 * U, 30 * U, 1500, 800), []))
    # a U whose 4 um base collapses and whose 13.5 um arms survive
    rect.append(([(0, 30 * U), (30 * U, 30 * U), (30 * U, 50 * U), (16500, 50 * U),
                  (16500, 34 * U), (13500, 34 * U), (13500, 50 * U), (0, 50 * U)], []))
    sloped = [(_octagon(5 * U + 7 * U * k, -10 * U, 1000, 300), []) for k in range(6)]
    sloped.append((_octagon(30 * U, -20 * U, 15 * U, 4 * U), []))
    return {1: rect, 2: sloped}


def _write(path, placements):
    """Write the leaf, placed once at the origin or as ``placements``.

    Returns
    -------
    tuple
        ``({1: region, 2: region}, layout)`` -- the regions read back, and
        the layout they read from, which must outlive them (a region over
        a layout's shapes reads them lazily).
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    leaf = top if placements is None else ly.create_cell("LEAF")
    for ln, shapes in _shapes().items():             # loop-ok: fixture
        for hull, holes in shapes:                   # loop-ok: fixture
            poly = kdb.Polygon([kdb.Point(*p) for p in hull])
            for hole in holes:                       # loop-ok: fixture
                poly.insert_hole([kdb.Point(*p) for p in hole])
            leaf.shapes(ly.layer(ln, 0)).insert(poly)
    for t in placements or ():                       # loop-ok: fixture
        top.insert(kdb.CellInstArray(leaf.cell_index(), t))
    ly.write(path)
    ly = kdb.Layout()
    ly.read(path)
    return {ln: kdb.Region(ly.top_cell().begin_shapes_rec(ly.layer(ln, 0)))
            for ln in (1, 2)}, ly


@pytest.fixture(scope="module", params=["flat", "deep"])
def case(request, tmp_path_factory):
    """The file's path, the reference regions, and the route it must take."""
    form = request.param
    path = str(tmp_path_factory.mktemp("shrinkscope") / f"{form}.gds")
    regions, layout = _write(path, None if form == "flat" else PLACEMENTS)
    yield path, regions, form
    del layout


def _layer(path, ln, form):
    """Read layer ``ln`` routed as ``form`` asks (the deep route forced)."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99 if form == "deep" else was
    try:
        layer = davinci.Layout(path).read_layer(ln, 0)
        if form == "deep":
            from davinci import flatness
            assert flatness.prefers_deep(layer), "routed flat; the case tests nothing"
        return layer, was
    except BaseException:
        settings.flat_ratio_force_flattening = was
        raise


def _region_of(layer):
    """A davinci polygon layer's FLAT projection as a merged KLayout region.

    A deep answer's own rows are stored rows in their cells' frames, so the
    projection the route builds (``cpproute.region_of``) is what is compared.
    """
    from davinci.cpproute import region_of

    x, y, sizes = (v.tolist() for v in region_of(layer).rings())
    region, off = kdb.Region(), 0
    for n in sizes:                                  # loop-ok: rows
        region.insert(kdb.SimplePolygon([kdb.Point(x[off + i], y[off + i])
                                         for i in range(n)], True))
        off += n
    return region.merged()


def _shrunk(path, ln, form, mode):
    """Both engines' answer to ``layer.sized(-SHRINK, mode)``, as regions."""
    layer, was = _layer(path, ln, form)
    try:
        got = _region_of(layer.sized(-SHRINK / U, mode))
    finally:
        settings.flat_ratio_force_flattening = was
    return got


@pytest.mark.parametrize("mode", list(MODES), ids=str)
def test_a_large_shrink_of_rectilinear_shapes_is_the_reference(case, mode):
    """The cluster vanishes, the plate keeps its holed core, the U its arms."""
    path, regions, form = case
    got = _shrunk(path, 1, form, mode)
    want = regions[1].sized(-SHRINK, -SHRINK, MODES[mode]).merged()
    assert want.count() > 0
    assert (got ^ want).area() == 0


def test_a_large_shrink_of_sloped_shapes_is_the_reference(case):
    """The small octagons vanish, the large one keeps its core."""
    path, regions, form = case
    got = _shrunk(path, 2, form, square_limit)
    want = regions[2].sized(-SHRINK, -SHRINK, 2).merged()
    assert want.count() > 0
    assert (got ^ want).area() == 0
