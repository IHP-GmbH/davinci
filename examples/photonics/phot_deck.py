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
"""A 40-rule curved-shape check deck for photonic layouts -- the Davinci form.

Its twin is ``phot.drc`` (the same 40 rules, in the same order, with the same
values, for KLayout), so the two reports can be compared rule by rule.

    python phot_deck.py --input <layout.gds|.oas> --report <out.lyrdb> \
        --la 1/0 --lb 68/0 [--topcell <name>] [--threads 12]

Most one-layer rules use the primary layer (``--la``). PH.MRG2 and PH.W3 use
the secondary layer (``--lb``), also used in the two-layer rules. Lengths are
in microns, areas in square microns and angles in degrees. Counts and area
ratios are dimensionless. The rules cover width / space / notch / isolated checks (euclidean,
projection and square metrics), separation / enclosure / overlap, edge pairs
as polygons, sizing (grow, shrink, closing, opening), the four booleans,
interacting / inside / outside selections, area / hole / extent filters, edge
angle and length filters, corner angles, off-grid vertices and circle
recognition.

Successful rules print ``RULE <id> <markers> <seconds>``. A failed rule prints
a RULE record with ERROR, and the deck continues. Check the SAVED error count
and the exit status before using the report. Status 0 means all rules ran,
including rules that found markers.

Supply --topcell for a layout with several top cells. To reuse a layer for
both roles, give --la and --lb the same numeric layer and datatype.
"""
import argparse
import sys
import time
import traceback

import davinci
from davinci.report import report


def get_circle(polygons):
    """Return the polygons of ``polygons`` that are circles.

    Require a square bounding box, no holes, at least 16 vertices and a
    box-to-area ratio from 1.260 through 1.290, inclusive. A circle has
    ratio 4/pi. A regular 32-gon gives about 1.2815 with vertices on the
    coordinate axes or 1.2691 after a half-step rotation. The native vertex-count
    filter selects the candidate rings.
    """
    maybe_circle = polygons.area_ratio(1.260, 1.290).without_holes().bbox_aspect_ratio(1, 1)
    return maybe_circle.select(maybe_circle.rows_with_vertices(at_least=16))


def parse_layer(spec):
    """Turn ``"<layer>/<datatype>"`` into a pair of integers."""
    layer, datatype = (int(x) for x in spec.split("/"))
    return layer, datatype


def build_rules(A, B):
    """Return the 40 rules as (id, description, build) triples; ``build()`` returns the markers."""
    euclid = davinci.euclidean
    return [
        # the read itself (merged)
        ("PH.MRG1", "the primary layer as read, merged", lambda: A.merged()),
        ("PH.MRG2", "the secondary layer as read, merged", lambda: B.merged()),
        # one-layer distance checks
        ("PH.W1", "width < 0.55 um, euclidian", lambda: A.width(0.55, metric=euclid)),
        ("PH.W2", "width < 0.55 um, projection", lambda: A.width(0.55, metric=davinci.projection)),
        ("PH.W4", "width < 0.5 um, euclidian (chords of a 0.5 um arc)", lambda: A.width(0.5, metric=euclid)),
        ("PH.S1", "space < 0.25 um, euclidian", lambda: A.space(0.25, metric=euclid)),
        ("PH.S2", "space < 0.25 um, square", lambda: A.space(0.25, metric=davinci.square)),
        ("PH.N1", "notch < 0.6 um", lambda: A.notch(0.6, metric=euclid)),
        ("PH.I1", "isolated < 0.25 um", lambda: A.isolated(0.25, metric=euclid)),
        ("PH.W3", "secondary width < 1.0 um", lambda: B.width(1.0, metric=euclid)),
        # two-layer distance checks
        ("PH.SEP1", "separation primary-secondary < 0.3 um", lambda: A.separation(B, 0.3, metric=euclid)),
        ("PH.ENC1", "primary enclosed by secondary < 0.5 um", lambda: A.enclosed(B, 0.5, metric=euclid)),
        ("PH.ENC2", "secondary enclosing primary < 0.5 um", lambda: B.enclosing(A, 0.5, metric=euclid)),
        ("PH.OVL1", "primary overlap of secondary < 0.3 um", lambda: A.overlap(B, 0.3, metric=euclid)),
        # polygons built from edge pairs
        ("PH.EPP1", "space < 0.25 um as polygons", lambda: A.space(0.25, metric=euclid).polygons()),
        # sizing
        ("PH.SZ1", "grown by 0.05 um", lambda: A.sized(0.05)),
        ("PH.SZ2", "shrunk by 0.15 um", lambda: A.sized(-0.15)),
        ("PH.SZ3", "gaps closed by 0.15 um sizing, minus the layer", lambda: A.sized(0.15).sized(-0.15) - A),
        ("PH.SZ4", "opened by 0.2 um", lambda: A.sized(-0.2).sized(0.2)),
        # booleans
        ("PH.AND", "primary and secondary", lambda: A & B),
        ("PH.NOT", "primary not secondary", lambda: A - B),
        ("PH.OR", "primary or secondary", lambda: A | B),
        ("PH.XOR", "primary xor secondary", lambda: A.xor(B)),
        # relational selections
        ("PH.INT", "primary interacting secondary", lambda: A.interacting(B)),
        ("PH.NINT", "secondary not interacting primary", lambda: B.not_interacting(A)),
        ("PH.INS", "primary inside secondary", lambda: A.inside(B)),
        ("PH.OUTS", "secondary outside primary", lambda: B.outside(A)),
        # row filters
        ("PH.AREA", "primary area in [40, 500) um2", lambda: A.with_area(40.0, 500.0)),
        ("PH.HOLE1", "holes of the primary", lambda: A.holes()),
        ("PH.HOLE2", "primary polygons with holes", lambda: A.with_holes()),
        ("PH.NONR", "non-rectilinear primary polygons, area < 100 um2",
         lambda: A.non_rectilinear().with_area(0, 100.0)),
        ("PH.EXT", "primary extents", lambda: A.extents()),
        # edges and angles
        ("PH.ANG90", "non-orthogonal primary edges >= 0.05 um",
         lambda: A.to_edges().without_angle(0, True).without_angle(90, True).with_length(0.05, None)),
        ("PH.ANGW", "primary edges at [20, 70) degrees", lambda: A.to_edges().with_angle(20.0, 70.0)),
        ("PH.LEN", "primary edges shorter than 0.1 um", lambda: A.to_edges().with_length(None, 0.1)),
        ("PH.ACUTE", "primary corners sharper than 89.9 degrees", lambda: A.with_angle(0.0, 89.9)),
        ("PH.CORN", "primary corners in [150, 179.7) degrees", lambda: A.with_angle(150.0, 179.7)),
        # off-grid vertices
        ("PH.GRID", "primary vertices off the 5 nm grid", lambda: A.ongrid(0.005)),
        # circles
        ("PH.CIRC1", "circles of the primary", lambda: get_circle(A)),
        ("PH.GRIDNC", "primary vertices off grid, circles excluded", lambda: (A - get_circle(A)).ongrid(0.005)),
    ]


def main():
    """Read the layout, run the 40 rules into one report, save it; return the exit status."""
    ap = argparse.ArgumentParser(description="40-rule curved-shape check deck (Davinci)")
    ap.add_argument("--input", required=True, help="the layout (GDSII or OASIS)")
    ap.add_argument("--report", required=True, help="the report to write (.lyrdb)")
    ap.add_argument("--la", type=parse_layer, required=True, help="primary layer, <layer>/<datatype>")
    ap.add_argument("--lb", type=parse_layer, required=True, help="secondary layer, <layer>/<datatype>")
    ap.add_argument("--topcell", help="top cell name (required when the layout has several tops)")
    ap.add_argument("--threads", type=int, default=12, help="worker threads (default 12)")
    args = ap.parse_args()

    t_start = time.time()
    davinci.settings.threads = args.threads
    layout = davinci.Layout(args.input, top_cell=args.topcell)
    rep = report(args.report, layout, description="40-rule curved-shape check deck")
    A = layout.read_layer(*args.la)
    B = A if args.lb == args.la else layout.read_layer(*args.lb)
    print(f"READ {time.time() - t_start:.3f}", flush=True)

    errors = 0
    for rule, desc, build in build_rules(A, B):
        t0 = time.time()
        try:
            n = build().output(rule, desc)
            print(f"RULE {rule} {n} {time.time() - t0:.3f}", flush=True)
        except Exception as exc:  # noqa: BLE001 -- report the failing rule and run the rest
            errors += 1
            print(f"RULE {rule} ERROR {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            traceback.print_exc(file=sys.stderr)
    total = rep.save()
    print(f"SAVED {total} errors={errors} total_s={time.time() - t_start:.3f}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
