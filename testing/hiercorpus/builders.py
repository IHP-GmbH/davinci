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
"""Deterministic synthetic hierarchy; all lengths are integer database units."""

import math
import random
from pathlib import Path

import klayout.db as db

# Verified against the IHP rule_decks/layers_def.py, without importing a deck.
IHP = dict(Activ=(1, 0), GatPoly=(5, 0), Cont=(6, 0), nSD=(7, 0),
           Metal1=(8, 0), Metal2=(10, 0), Via1=(19, 0), pSD=(14, 0),
           NWell=(31, 0), TopMetal1=(126, 0))
FAMILIES = ("deep", "orientations", "arrays", "rows", "overlaps", "reuse",
            "twins", "mixed", "offgrid", "angles", "curves", "holes",
            "empty", "labels", "frames", "fill", "vias", "extremes",
            "magnified", "oblique")


def _box(layout, cell, name, *xy):
    cell.shapes(layout.layer(*IHP[name])).insert(db.Box(*xy))


def _poly(layout, cell, name, points):
    cell.shapes(layout.layer(*IHP[name])).insert(
        db.Polygon([db.Point(*p) for p in points]))


def _place(parent, child, x=0, y=0, rot=0, mirror=False, mag=1, angle=None):
    trans = db.ICplxTrans(mag, rot * 90 if angle is None else angle,
                          mirror, x, y)
    parent.insert(db.CellInstArray(child.cell_index(), trans))


def _array(parent, child, nx, ny, dx, dy, x=0, y=0, rot=0):
    parent.insert(db.CellInstArray(child.cell_index(), db.Trans(rot, False, x, y),
                                   db.Vector(dx, 0), db.Vector(0, dy), nx, ny))


def _motif(layout, cell):
    _box(layout, cell, "Activ", 0, 0, 400, 200)
    _box(layout, cell, "Activ", 500, 100, 900, 500)
    _box(layout, cell, "Metal1", 100, -100, 600, 300)
    _box(layout, cell, "Metal1", 700, 0, 1000, 600)
    for name in ("GatPoly", "Cont", "Via1", "Metal2", "TopMetal1"):
        _box(layout, cell, name, 200, 50, 250, 150)
    for name in ("nSD", "pSD", "NWell"):
        _box(layout, cell, name, -20, -20, 1020, 620)


def _deep(layout, top, leaf, n, rng):
    current = leaf
    for level in range(7):
        parent = layout.create_cell(f"DEPTH_{level}")
        _place(parent, current, 2100, 1900, level % 4, bool(level % 2))
        _place(parent, leaf, -2000 * (level + 1), 0, (level + 1) % 4)
        current = parent
    _array(top, current, n, 1, 40000, 0)


def _orientations(layout, top, leaf, n, rng):
    group = layout.create_cell("ORIENTATION_GROUP")
    for mirror in (False, True):
        for rot in range(4):
            parent = layout.create_cell(f"ORIENT_{rot}_{int(mirror)}")
            _place(parent, leaf, 1000, 2000, rot, mirror)
            _place(group, parent, (rot + 4 * mirror) * 5000, 0,
                   (rot + 1) % 4, not mirror)
            _place(group, leaf, (rot + 4 * mirror) * 5000, 10000, rot, mirror)
    _array(top, group, n // 2, 1, 80000, 0)


def _arrays(layout, top, leaf, n, rng):
    # Abutting, overlapping and gapped lattices; degenerate AREF axes too.
    _box(layout, leaf, "NWell", 0, 1200, 1000, 1300)
    for i, step in enumerate((1000, 750, 1400)):
        parent = layout.create_cell(f"LATTICE_{step}")
        _array(parent, leaf, n + 1, 1, step, 0)
        _array(parent, leaf, 1, n + 1, 0, step, 0, 3000)
        _array(parent, leaf, n, n, step, step, 4000, 0)
        _array(top, parent, 2, 2, 15000, 18000, i * 40000, 0, i)


def _rows(layout, top, leaf, n, rng):
    _place(top, leaf, -3000, -3000)
    cell = layout.create_cell("STANDARD_CELL")
    for name in ("Activ", "nSD", "pSD", "NWell", "Metal1"):
        _box(layout, cell, name, 0, 0, 1000, 100)
        _box(layout, cell, name, 0, 700, 1000, 800)
    _box(layout, cell, "GatPoly", 450, 50, 550, 750)
    _box(layout, cell, "Cont", 475, 50, 525, 100)
    for row in range(n + 2):
        parent = layout.create_cell(f"ROW_{row}")
        _array(parent, cell, n * 2, 1, 1000, 0)
        _place(top, parent, 0, (row + (row % 2)) * 800, mirror=bool(row % 2))


def _overlaps(layout, top, leaf, n, rng):
    other = layout.create_cell("DIFFERENT")
    _motif(layout, other)
    _box(layout, other, "Activ", 250, 100, 750, 700)
    for i in range(n + 1):
        _place(top, leaf, i * 300, 0)
        _place(top, leaf, i * 300, 0)
        _place(top, other, i * 300 + 150, 100, i % 4)


def _reuse(layout, top, leaf, n, rng):
    # Same cell once and 1,024 times, with empty space between images.
    _place(top, leaf, -5000, 0)
    side = 32 if n == 2 else 64
    _array(top, leaf, side, side, 2000, 2000)


def _twins(layout, top, leaf, n, rng):
    _motif(layout, top)
    _place(top, leaf)
    parent = layout.create_cell("TWIN_PARENT")
    _motif(layout, parent)
    _place(parent, leaf)
    _array(top, parent, n, 1, 3000, 0, 3000)


def _mixed(layout, top, leaf, n, rng):
    _array(top, leaf, n + 2, 2, 1000, 1000)
    _box(layout, top, "Activ", -100, 100, (n + 2) * 1000, 250)
    _box(layout, top, "Metal1", 350, -100, 750, 2500)


def _offgrid(layout, top, leaf, n, rng):
    _poly(layout, leaf, "Activ", [(1003, 17), (1511, 17), (1497, 513),
                                  (1201, 507), (1201, 211), (1003, 211)])
    for i in range(n + 2):
        _place(top, leaf, 2001 * i + 3, rng.randrange(1, 5), i % 4, bool(i % 2))


def _angles(layout, top, leaf, n, rng):
    for i, points in enumerate(([(0, 0), (500, 500), (1000, 0)],
                               [(0, 0), (1200, 173), (29, 400)],
                               [(0, 0), (1400, 7), (13, 83)])):
        _poly(layout, leaf, "Activ", [(x + i * 1700, y + 1200) for x, y in points])
    _array(top, leaf, n, 2, 6500, 4000)


def _curves(layout, top, leaf, n, rng):
    ring = db.Polygon([db.Point(round(1500 * math.cos(t * math.tau / 96)),
                                round(1500 * math.sin(t * math.tau / 96)))
                       for t in range(96)])
    ring.insert_hole([db.Point(round(1200 * math.cos(t * math.tau / 96)),
                               round(1200 * math.sin(t * math.tau / 96)))
                      for t in range(96)])
    leaf.shapes(layout.layer(*IHP["Activ"])).insert(ring.moved(3000, 3000))
    _poly(layout, leaf, "Metal1", [(0, 2000), (1500, 2183), (3000, 2391), (3000, 2411), (1500, 2287), (0, 2200)])
    _array(top, leaf, n, 2, 6500, 6500)


def _holes(layout, top, leaf, n, rng):
    donut = db.Polygon(db.Box(1500, 0, 3000, 1500))
    donut.insert_hole(db.Box(1700, 200, 2100, 800))
    donut.insert_hole(db.Box(2400, 400, 2800, 1200))
    leaf.shapes(layout.layer(*IHP["Activ"])).insert(donut)
    # A ring whose inner contour touches its outer contour at one vertex.
    _poly(layout, leaf, "Activ", [(3500, 0), (5000, 0), (5000, 1500),
                                  (3500, 1500), (3500, 0), (3800, 300),
                                  (3800, 1000), (4600, 1000), (4600, 300),
                                  (3800, 300), (3500, 0)])
    _array(top, leaf, n, 2, 6000, 3000)


def _empty(layout, top, leaf, n, rng):
    leaf.clear()
    empty = layout.create_cell("EMPTY_CHILD")
    _place(leaf, empty)
    _array(top, leaf, n, 2, 3000, 3000)


def _labels(layout, top, leaf, n, rng):
    for cell, x, label in ((leaf, 200, "signal"), (top, 200, "supply")):
        cell.shapes(layout.layer(8, 25)).insert(db.Text(label, db.Trans(x, 100)))
    parent = layout.create_cell("LABEL_PARENT")
    parent.shapes(layout.layer(8, 25)).insert(db.Text("signal", db.Trans(200, 100)))
    _place(parent, leaf)
    _array(top, parent, n + 2, 2, 2000, 2000)


def _frames(layout, top, leaf, n, rng):
    for name in ("Activ", "Metal1", "TopMetal1"):
        poly = db.Polygon(db.Box(-1000, -1000, 5000, 5000))
        poly.insert_hole(db.Box(-700, -700, 4700, 4700))
        leaf.shapes(layout.layer(*IHP[name])).insert(poly)
    _array(top, leaf, n, 2, 6000, 6000)


def _fill(layout, top, leaf, n, rng):
    tiny = layout.create_cell("TINY_FILL")
    _box(layout, tiny, "Activ", 0, 0, 7, 7)
    _box(layout, tiny, "Metal1", 3, 3, 10, 10)
    parent = layout.create_cell("FILL_ARRAY")
    _array(parent, tiny, n * 4, n * 4, 20, 20)
    _array(top, parent, n, n, 500, 500, rot=1)
    _place(top, leaf, -2000, -2000)


def _vias(layout, top, leaf, n, rng):
    parent = layout.create_cell("STACK_PARENT")
    _place(parent, leaf)
    for name in ("Via1", "Metal2", "TopMetal1"):
        _box(layout, parent, name, 190, 40, 260, 160)
    _array(top, parent, n + 1, 2, 1600, 1600)
    # This parent metal bridges contacts belonging to two child instances.
    _box(layout, top, "Metal1", 200, 60, 1900, 140)


def _extremes(layout, top, leaf, n, rng):
    # Stay inside signed int32 even after sizing and rotations.
    for x, y in ((2147475000, 2147475000), (-2147475000, -2147475000)):
        for i in range(n // 2):
            shift = i * 10000 * (-1 if x > 0 else 1)
            _place(top, leaf, x + shift, y)
            _place(top, leaf, x + shift + 2000, y, rot=2)


def _magnified(layout, top, leaf, n, rng):
    for i, mag in enumerate((0.5, 1.5, 2.0) * (n // 2)):
        _place(top, leaf, i * 5000, 0, mag=mag)


def _oblique(layout, top, leaf, n, rng):
    for i, angle in enumerate((30, 45, 137) * (n // 2)):
        _place(top, leaf, i * 5000, 0, angle=angle, mirror=bool(i % 2))


def build(family, size="small", seed=130):
    """Return a seeded layout; small has at most 20,000 placed shapes.

    Parameters
    ----------
    family : str
        A name from FAMILIES.
    size : str
        ``small`` for unit tests, ``large`` for slow tests.
    seed : int
        Local random seed; does not change process-global random state.
    """
    if family not in FAMILIES or size not in ("small", "large"):
        raise ValueError((family, size))
    layout = db.Layout()
    layout.dbu = 0.001
    top, leaf = layout.create_cell("TOP"), layout.create_cell("SHARED_LEAF")
    _motif(layout, leaf)
    layout.layer(200, 0)  # An explicitly empty layer, including nonempty cases.
    globals()["_" + family](layout, top, leaf, 2 if size == "small" else 8,
                            random.Random(seed))
    return layout


def write(root, family, size="small", seed=130):
    """Write hierarchy and an independently read, fully flattened copy.

    Returns
    -------
    tuple of pathlib.Path
        Hierarchical file followed by flat file; no in-memory engine flatten.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    hier, flat = root / "hier.gds", root / "flat.gds"
    build(family, size, seed).write(str(hier))
    reference = db.Layout()
    reference.read(str(hier))
    reference.cell("TOP").flatten(-1, True)
    reference.write(str(flat))
    return hier, flat
