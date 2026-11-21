<!--
Davinci
Copyright (C) 2026 Davinci Authors

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <http://www.gnu.org/licenses/>.
-->

# Hierarchical correctness corpus

All fixtures are generated in test temporary space with the in-process layout
database module. There are no committed layouts or reference-result binaries,
external layout processes, DRC scripts, downloads, or golden-file generators.
The layer table was checked against the IHP layer definitions.

`build(family, size="small", seed=130)` returns a layout; `write(root, family,
size="small", seed=130)` writes `hier.gds` and `flat.gds`. The flat file is read
anew from the hierarchical file, flattened by the independent layout database,
and written anew. Default small fixtures contain at most 20,000 placed shapes.
The builders have no process-global random state.

The default `--hier-corpus=ci` selection runs every command and connectivity
variant on **deep, arrays, holes**. Every family also runs `flatten`, `merged`,
`to_edges`, `width`, and `__and__`, including their available deep references
and report comparisons, plus `connect`, `antenna_check`, and `evaluate_nets`.
Structural checks, projection checks and independent connectivity references
run on every family. The remaining matrix cases are **deselected**, never
skipped; their strict failure ledger is unchanged.

Run the exhaustive small-input matrix with:

```sh
python -m pytest testing/unit/test_hier_equiv_*.py --hier-corpus=full \
  -q -n 2 --dist loadfile --worker-threads 1
```

Omit `--hier-corpus=full` for the CI cross. The engine has one route (C++), so
every case runs once, in CI's one session as in a standalone run.

`--hier-corpus=full` uses **small layouts only**. Large projections additionally
require `--hier-corpus-large` and retain the suite's `slow` marker; they are
deselected otherwise, even when no `-m` filter is supplied. An unrestricted
large-fixture run can use both options; `-m 'not slow'` still excludes them.
The explicit projection test uses `flatten()`: `as_flat()` is a guarded
fallback and correctly refuses deep inputs at the normal routing threshold.
The same assertion runs on small inputs in CI. The existing extreme-coordinate
run-width limitation remains a named strict xfail, including in projection
tests; the inputs are not shrunk into the supported coordinate range.

| Family | Coverage |
| --- | --- |
| deep | Seven nested levels, shared leaf at every depth, compositions |
| orientations | All eight rotations/reflections and their compositions |
| arrays | 1xN, Nx1, NxM, arrays of arrays, rotated parents, abut/overlap/gap |
| rows | Abutting rails and implants, alternating flipped standard-cell rows |
| overlaps | Coincident and overlapping copies of the same and different cells |
| reuse | Shared cell once plus 1,024 placements; 4,096 at large size |
| twins | Identical geometry in parent and child at multiple depths |
| mixed | Top geometry crosses array-instance boundaries |
| offgrid | Seeded off-grid translations and vertices |
| angles | 45-degree, arbitrary slopes and acute triangles |
| curves | 96-vertex ring with a hole and a piecewise taper |
| holes | Multiple holes and a self-touching keyhole contour |
| empty | Empty cells, empty references and empty drawing layers |
| labels | Labels at leaf, intermediate and top levels, on metal text layer |
| frames | Seal-ring-like frames on three IHP layers |
| fill | Arrays of arrays of tiny squares in a rotated parent |
| vias | Contact/metal/via stack and a parent bridge between child contacts |
| extremes | Positive and negative coordinates near signed int32 limits |
| magnified | Half, fractional and doubled magnifications |
| oblique | 30, 45 and 137-degree placements, including reflection |

The matrix inventories every public `Layer` method and seven operators, and
fails if a new public method lacks a case. Each family crosses the inventory
for hierarchical-versus-flat markers and separately for exported report content. Where
the database API has the operation, a third matrix uses a live `DeepShapeStore`.
Connectivity tests compare exact net partitions, per-net property values,
antenna markers and a separately extracted hierarchical netlist oracle.

Small-input routing thresholds are lowered in a restoring fixture so the corpus
exercises deep routes. This changes no production setting or source. Inputs are
opened afresh for each command to respect the engine's read-once contract.

Representation APIs need their own contracts: `hier_count` is checked against
the deep stored count, then its projection is compared with the flat count;
row/vertex arrays and literal-array constructors use explicitly flattened input
streams; interaction tables use local ids, so their observable merged geometry
is compared; `edges()` is a structural tuple accessor, whereas `to_edges()` is
the boundary command. Fill inputs are clipped to a small window before lattice
enumeration, and density uses an explicit 2x2 tile grid, including extreme cases.

Reports store markers in their owning cells. Comparisons project each item
through every source-layout placement, preserving array multiplicity. Decimal
report coordinates are converted back to integer database units without float
conversion. Polygons normalize contour start, winding, holes and collinear seams
one marker at a time. `AREA_COMMANDS` explicitly lists polygon booleans, sizing,
pulls, merges, edge extensions and polygon conversions consumed as covered area.
Those results compare merged integer geometry separately within each property
group. All other results keep exact marker multisets: duplicate markers, both
directed edges of a pair, pair symmetry, properties and one-dbu differences.
Edge and edge-pair fragmentation always remains part of the answer.

`test_report_order` retains its ledger ids but compares order-free projected
content. The writer preserves row order for a fixed layout
(`src/core/io/lyrdb_dump.hpp`, `src/core/io/lyrdb_dump.cpp`); flattening changes the
source-cell traversal, so it need not preserve that order across layouts.
The IHP deck regression compares geometry per rule and tagged values
as multisets (`testing/run_regression.py` in the deck repository). Its
`check_runner.py` additionally checks ordered serial/parallel output for the
*same* layout. The engine's existing `test_report.py` keeps that deterministic
writer contract. The corpus applies the same polygon-area policy to its report
content comparison as to its layer comparison.

Net ids are compared as partitions, with the resolution frame's
placement distinguishing independent images of a cell-level net.

`known_failures.json` is a static discrepancy ledger. Its entries name the exact
test, command, family and first differing marker or refusal. Each is applied as
`xfail(strict=True)`. New discrepancies fail; repaired cases fail as strict
XPASS until the ledger is reviewed. The test run never rewrites the ledger or
turns an observed exception into an expected failure automatically.
