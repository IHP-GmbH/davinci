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
"""Write the small layouts the documentation's examples open.

    pip install klayout==0.30.9          # the writer; already in requirements-test.txt
    python docs/fixtures/make_doc_fixtures.py <directory>

Writes four files into ``<directory>`` (default: the current one), then run
the examples -- or ``sphinx-build -b doctest`` -- from that directory:

``demo.gds`` / ``demo.oas``
    The two-cell layout every tutorial and guide page uses (dbu 1 nm)::

        TOP
        +-- CHILD           placed at (0, 0) and at (5, 0) um
        +-- CHILD [2 x 2]   an array reference at (0, 3) um, pitch 2 um

    8/0 metal1 -- CHILD: one 1 x 1 um square.  TOP: bar A (10 x 1 um), bar B
    (10 x 0.8 um, 0.2 um above A), a neck whose bridge is 0.1 um wide, a donut
    (2 x 2 um with a 1 x 1 um hole).  19/0 via -- CHILD: one via enclosed by
    0.4 um, one whose right-hand enclosure is 0.05 um.  30/0 poly -- TOP: a
    strip crossing both bars, an isolated square, a 45-degree triangle.
    31/0 nwell -- TOP: one rectangle around the bars and the strip.  63/0
    labels -- TOP: "VDD" on bar A, "VSS" on bar B, "net1" on the square.

``flat.gds``
    ``demo.gds`` with every placement expanded into TOP, for the pages that
    show a command which has no deep form yet.

``merge.gds``
    A layout whose shapes touch across the hierarchy (``demo.gds`` has none),
    for the interaction map, the groups and the hierarchical merge::

        TOP
        +-- CHILD           placed at (0, 0) and at (2, 0) um
        +-- CHILD [3 x 1]   an array at (0, 3) um, pitch 1 um: images abut

    8/0 -- CHILD: rectangles A (0,0)-(0.6,0.4) and B (0.4,0)-(1.0,0.4),
    overlapping, and a lone square (0,0.8)-(0.3,1.1).  TOP: a bridge
    (0.9,0.1)-(2.1,0.3) overlapping B of the image at (0,0) and A of the image
    at (2,0), and a lone box (5,0)-(5.5,0.5).  5 stored rows, 17 flat.

The drawings are tiny and hand-placed so that every count the documentation
prints can be checked by eye.
"""

from __future__ import annotations

import sys
from pathlib import Path

import klayout.db as kdb


def _box(x1: int, y1: int, x2: int, y2: int) -> kdb.Box:
    """A box from its corners in dbu (1 nm)."""
    return kdb.Box(x1, y1, x2, y2)


def build_demo() -> kdb.Layout:
    """Assemble demo.gds as the module docstring describes it."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    child = ly.create_cell("CHILD")
    metal1, via, poly = ly.layer(8, 0), ly.layer(19, 0), ly.layer(30, 0)
    nwell, labels = ly.layer(31, 0), ly.layer(63, 0)

    # CHILD: a metal square with two vias, one of them badly enclosed.
    child.shapes(metal1).insert(_box(0, 0, 1000, 1000))
    child.shapes(via).insert(_box(400, 400, 600, 600))
    child.shapes(via).insert(_box(750, 400, 950, 600))

    # TOP: two single placements and one 2 x 2 array of CHILD.
    ci = child.cell_index()
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(0, 0))))
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(5000, 0))))
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(0, 3000)),
                                 kdb.Vector(2000, 0), kdb.Vector(0, 2000), 2, 2))

    # TOP metal1: bar A, bar B, the neck, the donut.
    top.shapes(metal1).insert(_box(0, -3000, 10000, -2000))
    top.shapes(metal1).insert(_box(0, -1800, 10000, -1000))
    neck = [(12000, -3000), (13000, -3000), (13000, -2550), (14000, -2550),
            (14000, -3000), (15000, -3000), (15000, -2000), (14000, -2000),
            (14000, -2450), (13000, -2450), (13000, -2000), (12000, -2000)]
    top.shapes(metal1).insert(kdb.Polygon([kdb.Point(x, y) for x, y in neck]))
    donut = kdb.Polygon(_box(16000, -3000, 18000, -1000))
    donut.insert_hole(_box(16500, -2500, 17500, -1500))
    top.shapes(metal1).insert(donut)

    # TOP poly: the strip across the bars, the lone square, the triangle.
    top.shapes(poly).insert(_box(300, -3500, 600, -500))
    top.shapes(poly).insert(_box(20000, 0, 21000, 1000))
    top.shapes(poly).insert(kdb.Polygon([kdb.Point(22000, 0), kdb.Point(23000, 0),
                                         kdb.Point(22000, 1000)]))

    # TOP nwell and labels.
    top.shapes(nwell).insert(_box(-1000, -4000, 11000, 0))
    for text, x, y in (("VDD", 5000, -2500), ("VSS", 5000, -1400), ("net1", 20500, 500)):
        top.shapes(labels).insert(kdb.Text(text, kdb.Trans(kdb.Vector(x, y))))
    return ly


def build_merge() -> kdb.Layout:
    """Assemble merge.gds as the module docstring describes it."""
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    child = ly.create_cell("CHILD")
    metal1 = ly.layer(8, 0)
    child.shapes(metal1).insert(_box(0, 0, 600, 400))
    child.shapes(metal1).insert(_box(400, 0, 1000, 400))
    child.shapes(metal1).insert(_box(0, 800, 300, 1100))
    ci = child.cell_index()
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(0, 0))))
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(2000, 0))))
    top.insert(kdb.CellInstArray(ci, kdb.Trans(kdb.Vector(0, 3000)),
                                 kdb.Vector(1000, 0), kdb.Vector(0, 1000), 3, 1))
    top.shapes(metal1).insert(_box(900, 100, 2100, 300))
    top.shapes(metal1).insert(_box(5000, 0, 5500, 500))
    return ly


def main(argv: list[str]) -> int:
    """Write demo.gds, demo.oas, flat.gds and merge.gds into argv[1] (default '.')."""
    out = Path(argv[1] if len(argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    demo = build_demo()
    demo.write(str(out / "demo.gds"))
    demo.write(str(out / "demo.oas"))
    demo.top_cell().flatten(True)
    demo.write(str(out / "flat.gds"))
    build_merge().write(str(out / "merge.gds"))
    for name in ("demo.gds", "demo.oas", "flat.gds", "merge.gds"):
        print(f"wrote {out / name} ({(out / name).stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
