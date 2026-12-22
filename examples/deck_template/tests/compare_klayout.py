# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two marker databases rule by rule: a Davinci report and a KLayout one.

    python tests/compare_klayout.py davinci.lyrdb klayout.lyrdb

Every marker of one tool must touch a marker of the other for the same rule. Counts are printed
but not compared: the tools may split one violation into several markers. KLayout must run in flat
mode: its deep reports do not list every placement of a cell.
Exit status: 0 = the reports agree, 1 = they differ or cannot be compared.
"""
import sys

import klayout.db as kdb
import klayout.rdb as rdb

DBU = 0.001
TOUCH = 2  # each marker grows by this many database units, so edges and points have an area


def placements(db, cell):
    """Every placement of a report cell in the top cell."""
    refs = list(cell.each_reference())
    if not refs:
        return [kdb.DCplxTrans()]
    return [outer * ref.trans for ref in refs for outer in placements(db, db.cell_by_id(ref.parent_cell_id))]


def shapes_of(value):
    """The polygons that cover one marker value."""
    if value.is_edge_pair():
        return [value.edge_pair().polygon(TOUCH * DBU)]
    if value.is_edge():
        edge, half = value.edge(), TOUCH * DBU
        return [kdb.DPath([edge.p1, edge.p2], 2 * half, half, half).polygon()]
    if value.is_box():
        return [kdb.DPolygon(value.box())]
    return [value.polygon()] if value.is_polygon() else []


def read_markers(path, flat=False):
    """Read a report: {rule: list of regions, one per placed marker}. flat: refuse markers inside subcells."""
    db = rdb.ReportDatabase()
    db.load(path)
    markers = {category.name(): [] for category in db.each_category()}
    for item in db.each_item():
        cell = db.cell_by_id(item.cell_id())
        if flat and any(True for _ in cell.each_reference()):
            sys.exit(f"{path}: this is a deep-mode report. Run KLayout in flat mode.")
        polygons = [p for value in item.each_value() for p in shapes_of(value)]
        if not polygons:
            raise ValueError(f"{path}: a marker without geometry this script can read")
        for trans in placements(db, cell):
            region = kdb.Region([(trans * p).to_itype(DBU) for p in polygons])
            markers[db.category_by_id(item.category_id()).name()].append(region.sized(TOUCH))
    return markers


def unmatched(markers, others):
    """How many markers touch none of the other tool's."""
    covered = kdb.Region()
    for region in others:
        covered += region
    covered.merge()
    return sum(region.interacting(covered).is_empty() for region in markers)


def main():
    """Print one line per rule and return the exit status."""
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    davinci, klayout = read_markers(sys.argv[1]), read_markers(sys.argv[2], flat=True)
    failed = False
    print(f"{'rule':<10} {'davinci':>8} {'klayout':>8} {'only davinci':>13} {'only klayout':>13}")
    for rule in sorted(davinci.keys() | klayout.keys()):
        if rule not in davinci or rule not in klayout:
            print(f"{rule:<10} missing in the {'davinci' if rule not in davinci else 'klayout'} report")
            failed = True
            continue
        a, b = davinci[rule], klayout[rule]
        only_a, only_b = unmatched(a, b), unmatched(b, a)
        failed |= bool(only_a or only_b)
        print(f"{rule:<10} {len(a):>8} {len(b):>8} {only_a:>13} {only_b:>13}")
    print("DIFFERENT" if failed else "EQUAL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
