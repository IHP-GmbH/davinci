#!/usr/bin/env python3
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
# -*- coding: utf-8 -*-
"""
gen_mixed_fill.py -- MIXED flat/hier layout generator (benchmark design-type #3).

Takes a hierarchical OASIS/GDS and ADDS *legal* fill on one or more layers. Per
fill spec a dedicated fill cell (FILL_L<layer>D<dt>, holding a single fill box)
is created and instantiated directly under the TOP cell at every legal grid
site, so the design gains a large population of top-level fill instances next
to the original hierarchy. A distance check then spans the two -- the
correctness-critical case for deep+tiled evaluation (a top-level fill instance
near a repeated cell gives each instance a DIFFERENT context, so those
instances cannot be deduplicated and must be promoted to per-instance/halo
evaluation).

PROPER FILL (not a random grid): fill is placed only in FREE SPACE with a
keep-out >= the layer's fill-to-circuit spacing, so the fill itself introduces
NO violations (exactly how real fill is inserted). Per spec, with klayout.db
Region booleans:
  * source layer -> deep Region (merged, no flatten)
  * blocked = source.sized(keep-out) + global avoid layers (each sized by its
    own distance -- e.g. gf180 DMn.8 marker layers, ndmy exclude regions)
  * free = top-cell extent - blocked
  * fill_region tiles free space with the fill cell at the given pitch; only
    sites whose whole pitch tile lies inside free space are placed.
The pitch guarantees fill-to-fill spacing >= gap, and the keep-out guarantees
fill-to-circuit spacing, so the added fill is DRC-clean by construction.

Single-layer (legacy) example:
  python gen_mixed_fill.py --in design.oas --fill-layer 34 --fill-datatype 0 \
      --size-um 1.0 --min-space-um 0.23 --out /tmp/mixed.gds

Multi-layer example -- gf180 dummy fill on all 5 metals (DM rules: 2um to
circuit metal, >=0.98um fill-to-fill, 6um to fuse/marker layers, no fill in
ndmy exclude regions), written to the dummy datatype /4:
  python gen_mixed_fill.py --in design.oas --out filled.oas \
      --size-um 1.0 --gap-um 1.0 \
      --fill 34 0 4 2.0 --fill 36 0 4 2.0 --fill 42 0 4 2.0 \
      --fill 46 0 4 2.0 --fill 81 0 4 2.0 \
      --avoid 75 0 6 --avoid 220 0 6 --avoid 96 1 6 \
      --avoid 152 5 6 --avoid 122 5 6 --avoid 173 5 6 --avoid 111 5 0
"""
from __future__ import annotations

import argparse
from pathlib import Path


def build(args) -> None:
    import sys
    import time
    import klayout.db as db

    def mark(msg, t0):
        sys.stderr.write(f"[fill] {msg}: {time.perf_counter() - t0:.2f}s\n")
        sys.stderr.flush()
        return time.perf_counter()

    t = time.perf_counter()
    ly = db.Layout()
    ly.read(str(args.inp))
    dbu = ly.dbu
    top = ly.top_cell()
    if top is None:
        raise SystemExit("no top cell")

    # fill specs: (layer, keep-out source datatype, output datatype, space_um)
    specs = args.fill or [[args.fill_layer, args.fill_datatype, args.fill_datatype, args.min_space_um]]
    size = int(round(args.size_um / dbu))
    t = mark("read", t)

    dss = db.DeepShapeStore()
    extent = db.Region(top.bbox())

    # Global keep-outs (marker/exclude layers), shared by every fill spec.
    avoid = db.Region()
    for spec in (args.avoid or []):
        l, d, dist = int(spec[0]), int(spec[1]), float(spec[2])
        li = ly.find_layer(l, d)
        if li is None:
            continue
        r = db.Region(top.begin_shapes_rec(li), dss)
        if r.is_empty():
            continue
        grow = int(round(dist / dbu))
        avoid += r.sized(grow) if grow > 0 else r
    t = mark(f"avoid keep-outs ({len(args.avoid or [])} layers)", t)

    summary = []
    for spec in specs:
        l, sdt, odt, sp = int(spec[0]), int(spec[1]), int(spec[2]), float(spec[3])
        keep = int(round(sp / dbu))
        gap = int(round(args.gap_um / dbu)) if args.gap_um else 2 * keep
        pitch = int(round(args.pitch_um / dbu)) if args.pitch_um else (size + gap)
        if pitch < size + gap:
            pitch = size + gap

        # 1) grow the source metal by the keep-out. DEEP region -> no flatten.
        blocked = avoid.dup()
        li_src = ly.find_layer(l, sdt)
        if li_src is not None:
            m = db.Region(top.begin_shapes_rec(li_src), dss)
            if not m.is_empty():
                blocked += m.sized(keep)

        # 2) free space = design extent NOT the grown metal / avoid regions.
        free = extent - blocked
        t = mark(f"free space {l}/{sdt} (keep {sp}um)", t)

        # 3) native fill: a dedicated per-layer fill cell instanced directly
        #    under the top cell at every legal pitch-grid site.
        est = free.area() // (pitch * pitch) if not free.is_empty() else 0
        fc = ly.create_cell(f"FILL_L{l}D{odt}")
        fc.shapes(ly.layer(l, odt)).insert(db.Box(0, 0, size, size))
        top.fill_region(free, fc.cell_index(), db.Box(0, 0, pitch, pitch))
        if fc.parent_cells() == 0:
            # nothing placed: drop the empty cell so it cannot become a stray
            # second top cell
            ly.delete_cell(fc.cell_index())
            est = 0
        summary.append(f"{l}/{odt}~{est}")
        t = mark(f"fill_region {l}/{odt} (~{est} sites)", t)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ly.write(str(out))
    mark("write", t)
    print(f"wrote {out}  size {args.size_um}um  fill cells under top cell: {', '.join(summary)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="input OASIS/GDS (hierarchical)")
    ap.add_argument("--fill", nargs=4, action="append", metavar=("LAYER", "SRC_DT", "OUT_DT", "SPACE_UM"),
                    help="fill spec: keep SPACE_UM clear of LAYER/SRC_DT, write fill boxes to "
                         "LAYER/OUT_DT via a FILL_L<layer>D<dt> cell instanced under the top cell; "
                         "repeatable. Overrides the legacy single-layer flags below.")
    ap.add_argument("--avoid", nargs=3, action="append", metavar=("LAYER", "DT", "DIST_UM"),
                    help="global keep-out: no fill within DIST_UM of LAYER/DT (0 = just outside "
                         "the shapes); repeatable")
    ap.add_argument("--gap-um", type=float, default=None,
                    help="min fill-to-fill gap (um); default = 2*SPACE_UM of each spec")
    ap.add_argument("--fill-layer", type=int, default=34, help="legacy: M1 layer (gf180 metal1=34)")
    ap.add_argument("--fill-datatype", type=int, default=0, help="legacy: source+output datatype")
    ap.add_argument("--min-space-um", type=float, default=0.23, help="legacy: design min space to respect")
    ap.add_argument("--size-um", type=float, default=1.0, help="fill box edge (um)")
    ap.add_argument("--pitch-um", type=float, default=None, help="fill grid pitch (um); default = size+gap")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
