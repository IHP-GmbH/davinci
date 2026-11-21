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
"""``A & B`` and ``A - B`` where B is a chip-sized polygon with many holes.

The IHP deck's ``ptap = pactiv & pwell`` reads ``pwell`` as the chip less
every nwell region: one polygon spanning the chip whose holes are the
nwells (plus a few islands), against millions of small ``pactiv``
polygons. The exact boolean splits such a cluster into one task per A
polygon, and each task once handed Clipper2 every hole of the big B
polygon -- work A polygons x B holes, more than an hour on basilisk. A task
now reads the B polygon's hull and only the holes whose box meets its A
polygons' box; a hole away from that box shares no point with them.

Held here against KLayout 0.30.9, exactly (rectilinear and 45-degree
edges, so every crossing lands on the grid): A polygons wholly in the
material, inside a hole, across a hole's edge, touching a hole from either
side, at the corner where two holes kiss, at a hole that opens onto the
hull; B as one polygon (the per-A-polygon split for a few B polygons) and
as that polygon plus 80 islands (the split through a grid of B's boxes);
with few holes (no index) and many. On the merged regions directly, and
on layers read flat and deep, with B made the deck's way (the chip's
extent less the nwell layer).
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _kernel
from davinci.settings import settings

KEY = 5 << 16
PITCH = 1000
A_KEY, NWELL_KEY = (1, 0), (31, 0)

pytestmark = pytest.mark.host


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a counter-clockwise ring."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c`` (45-degree edges)."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _cell(x, y, kiss, at_edge):
    """One grid cell's nwell holes and A polygons, its lower left corner at (x, y).

    Holes: one in the cell's upper part -- opening onto the chip's left edge
    with ``at_edge`` (a notch of the hull, not a hole) -- and with ``kiss``
    a square kissing it at its upper right corner. A polygons, disjoint,
    eight: in the material a rectangle and an L shape; across the hole's
    lower edge a rectangle and an octagon; touching that edge from below;
    inside the hole touching it; wholly inside the hole; and across the
    kissing corner (with ``kiss``) or in the material.
    """
    holes = [_rect(x if at_edge else x + 100, y + 500, x + 700, y + 900)]
    rows = [_rect(x + 50, y + 50, x + 250, y + 200),
            [(x + 300, y + 50), (x + 600, y + 50), (x + 600, y + 120), (x + 380, y + 120),
             (x + 380, y + 300), (x + 300, y + 300)],
            _rect(x + 650, y + 300, x + 700, y + 600),
            _octagon(x + 450, y + 500, 60, 20),
            _rect(x + 150, y + 400, x + 250, y + 500),
            _rect(x + 150, y + 500, x + 250, y + 560),
            _rect(x + 300, y + 650, x + 400, y + 750)]
    if kiss:
        holes.append(_rect(x + 700, y + 900, x + 850, y + 980))
        rows.append(_rect(x + 650, y + 850, x + 750, y + 950))
    else:
        rows.append(_rect(x + 750, y + 300, x + 900, y + 400))
    return holes, rows


def _grid(cells):
    """The nwell holes and A polygons of a ``cells`` x ``cells`` grid: every third cell kisses."""
    holes, rows = [], []
    for i in range(cells):  # loop-ok: fixture
        for j in range(cells):  # loop-ok: fixture
            cell_holes, cell_rows = _cell(i * PITCH, j * PITCH, (i + j) % 3 == 0, i == 0)
            holes += cell_holes
            rows += cell_rows
    return holes, rows


def _islands(cells, count):
    """``count`` nwell frames right of the grid, each round a pwell island, and the A squares on them."""
    frames, squares = [], []
    x0 = cells * PITCH + 500
    for k in range(count):  # loop-ok: fixture
        y = k * 600
        frames += [_rect(x0, y, x0 + 500, y + 100), _rect(x0, y + 400, x0 + 500, y + 500),
                   _rect(x0, y + 100, x0 + 100, y + 400), _rect(x0 + 400, y + 100, x0 + 500, y + 400)]
        squares.append(_rect(x0 + 150, y + 150, x0 + 350, y + 350) if k % 2 else
                       _rect(x0 + 50, y + 150, x0 + 250, y + 350))
    return frames, squares


def _stream(rings):
    """``(x, y, sizes)`` int64 columns of ``rings``."""
    xs = np.array([p[0] for r in rings for p in r], dtype=np.int64)
    ys = np.array([p[1] for r in rings for p in r], dtype=np.int64)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    return xs, ys, sizes


def _kl(rings):
    """A KLayout region over raw rings."""
    region = kdb.Region()
    for ring in rings:  # loop-ok: test oracle
        region.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    return region


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (stitched rings)."""
    x, y, sizes = region.rings()
    out, at = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.SimplePolygon([kdb.Point(int(px), int(py))
                                      for px, py in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _scene(cells, islands):
    """A, the nwell and the chip as raw rings: the chip spans the grid and the islands."""
    frames, squares = _islands(cells, islands)
    holes, rows = _grid(cells)
    top = max(cells * PITCH, islands * 600)
    chip = _rect(0, 0, cells * PITCH + 1500, top)
    return rows + squares, holes + frames, chip


@pytest.mark.parametrize("islands", [0, 80])
@pytest.mark.parametrize("cells", [6, 12])
@pytest.mark.parametrize("op", ["and", "not"])
def test_the_regions_answer_klayouts(op, cells, islands):
    """The merged regions' boolean against KLayout 0.30.9, exactly."""
    a_rings, nwell_rings, chip = _scene(cells, islands)
    a = _kernel.Region.from_rings(KEY, *_stream(a_rings), merge=True)
    b_kl = _kl([chip]) - _kl(nwell_rings)
    b = _kernel.Region.from_rings(KEY, *_stream([chip]), merge=True).boolean(
        _kernel.Region.from_rings(KEY, *_stream(nwell_rings), merge=True), "not")
    # the partner is what the deck's pwell is: one big polygon with its holes
    # (and the islands), the hole count past the index's threshold at 12 cells
    assert b.count() == 1 + islands
    assert (_kl_of(b) ^ b_kl).is_empty()
    pieces, view = a.boolean_split(b, op)
    want = _kl(a_rings) & b_kl if op == "and" else _kl(a_rings) - b_kl
    assert not want.is_empty()
    assert (_kl_of(pieces) ^ want).is_empty(), (_kl_of(pieces).area(), want.area())
    if view is not None:
        assert (_kl_of(view) ^ want).is_empty()


def _write(path, cells, islands, deep):
    """Write the scene's A and nwell layers.

    With ``deep`` the grid's first column (whose holes open onto the chip's
    edge) is drawn in the top cell and the rest is one kissing cell placed
    as an array, upright, and a mirrored copy of the cell placed above the
    grid. Returns A and the nwell as KLayout reads them, flat, and the top
    cell's box.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    a, nwell = layout.layer(*A_KEY), layout.layer(*NWELL_KEY)
    top = layout.create_cell("TOP")
    frames, squares = _islands(cells, islands)
    if deep:
        unit = layout.create_cell("UNIT")
        unit_holes, unit_rows = _cell(0, 0, True, False)
        for layer, rings in ((a, unit_rows), (nwell, unit_holes)):  # loop-ok: two
            for ring in rings:  # loop-ok: fixture
                unit.shapes(layer).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
        top.insert(kdb.CellInstArray(unit.cell_index(), kdb.Trans(0, False, PITCH, 0),
                                     kdb.Vector(PITCH, 0), kdb.Vector(0, PITCH), cells - 1, cells))
        top.insert(kdb.CellInstArray(unit.cell_index(), kdb.Trans(0, True, PITCH, (cells + 1) * PITCH)))
        flat_nwell, flat_a = [], []
        for j in range(cells):  # loop-ok: fixture
            cell_holes, cell_rows = _cell(0, j * PITCH, j % 3 == 0, True)
            flat_nwell += cell_holes
            flat_a += cell_rows
    else:
        flat_nwell, flat_a = _grid(cells)
    for ring in flat_a + squares:  # loop-ok: fixture
        top.shapes(a).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    for ring in flat_nwell + frames:  # loop-ok: fixture
        top.shapes(nwell).insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in ring], True))
    layout.write(path)
    a_kl, nwell_kl = kdb.Region(), kdb.Region()
    a_kl.insert(top.begin_shapes_rec(a))  # copied now: the layout dies with this call
    nwell_kl.insert(top.begin_shapes_rec(nwell))
    return a_kl, nwell_kl, top.bbox()


def _as_klayout(layer):
    """Our polygon answer as a merged KLayout region, read through its rows."""
    flat = layer.merged() if layer.is_ref else layer
    x, y, sizes, _ = flat.flatten().row_vertices()
    x, y, sizes = (np.asarray(column) for column in (x, y, sizes))  # loop-ok: three
    region, at = kdb.Region(), 0
    for size in sizes.tolist():  # loop-ok: test oracle
        region.insert(kdb.SimplePolygon([kdb.Point(int(x[k]), int(y[k]))
                                         for k in range(at, at + size)], True))
        at += size
    return region.merged()


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("islands", [0, 80])
def test_the_decks_ptap_answers_klayouts(tmp_path, deep, islands):
    """``pactiv & pwell`` and ``pactiv - pwell``, pwell the extent less the nwell, against KLayout 0.30.9."""
    path = str(tmp_path / "ptap.gds")
    a_kl, nwell_kl, bbox = _write(path, 12, islands, deep)
    pwell_kl = kdb.Region(bbox) - nwell_kl
    before = settings.mode
    settings.mode = "deep"
    try:
        layout = davinci.Layout(path)
        pactiv, nwell = layout.read_layer(*A_KEY), layout.read_layer(*NWELL_KEY)
        pwell = layout.extent.to_polygon_set().sized(0.0) - nwell
        have_and, have_not = _as_klayout(pactiv & pwell), _as_klayout(pactiv - pwell)
    finally:
        settings.mode = before
    want_and, want_not = (a_kl & pwell_kl).merged(), (a_kl - pwell_kl).merged()
    assert not want_and.is_empty() and not want_not.is_empty()
    assert (have_and ^ want_and).is_empty(), (have_and.area(), want_and.area())
    assert (have_not ^ want_not).is_empty(), (have_not.area(), want_not.area())
