# `klayout_read_evaluation/` — what KLayout finds in the flat corpora, and what reading them costs

An audit of the **flattened** benchmark corpora, taken with KLayout
itself so the numbers are the reference tool's own: per design, which
layers exist and how much geometry each carries; and per file, what a
plain read costs in time and peak memory. It is the baseline the
engine's own reader numbers are judged against, and the layer table is
what the per-command benches use to pick subjects.

## Layout

```
klayout_read_evaluation/
    kl_read_eval.drc    the ONE script -- a plain KLayout DRC deck
    GF/                 results: gf180mcu/mpw0_flat        (40 designs)
    IHP/                results: ihp130/flat_versions
    photonics/          results: photonics/flat_versions
```

This directory ships the single-layout `kl_read_eval.drc` deck and the
recorded CSV results. The deck loops the layers of one file and only
prints `KRE ...` log lines. The batch driver that looped the designs and
assembled those CSVs is not included: the two commands below reproduce
one layout's load and count passes, and batch scheduling, caps, timeouts
and CSV assembly are yours to provide.

Each variant folder holds two recorded CSV files:

**`read_metrics.csv`** — one row per design:

| column | meaning |
|---|---|
| `design` | path under the corpus root, without `.oas` |
| `size_mb`, `dbu` | the file, and its database unit |
| `cells`, `tops`, `insts` | live cells, top cells, instances anywhere |
| `single_cell`, `is_flat` | `cells == 1`; **`insts == 0`** — the flatness verdict |
| `load_s` | elapsed time around the deck's `source($src)` call, measured in-process — the read plus its source setup |
| `load_peak_rss_mb` | peak RSS of the pure-load run (`/usr/bin/time -v`) |
| `count_s`, `count_peak_rss_mb` | the counting pass's own cost, for the record |
| `status` | `ok`, or which pass failed and why |

**`read_counts.csv`** — one row per (design, layer, datatype):
`polygons` (boxes and paths count as the polygons they are), `edges`
(a ring closes implicitly, so a polygon's edge count is its point
count, holes included) and `texts`.

## How the numbers are taken

The deck runs **twice per design**, so the load numbers are never
polluted by the counting work:

```bash
/usr/bin/time -v klayout -b -r kl_read_eval.drc \
    -rd src=<design.oas> -rd mode=load
/usr/bin/time -v klayout -b -r kl_read_eval.drc \
    -rd src=<design.oas> -rd mode=count
```

- **`load`** reads the layout, times the read, and prints the
  hierarchy summary. Peak memory is the process's maximum resident set
  size as `/usr/bin/time -v` reports it.
- **`count`** reads again, then walks the layer list with plain DRC
  commands — per layer it is `input → count → edges.count → forget`,
  plus `labels → count → forget` for the texts. **`raw` is pinned**:
  clean (merged) semantics would merge the layer before counting its
  edges, reporting the merged outline's edges and paying a full
  boolean per layer. `forget` the moment a layer's numbers are taken
  is the read-use-forget lifecycle, so memory ratchets down across the
  loop instead of accumulating copies.

Everything the deck learns comes out as `KRE key=value` log lines —
the deck writes no files. Flat mode is the default, so on a
single-cell flat design the counts are exactly the stored content; a
design that fails the flatness check is still counted, but its counts
are then per-placement and its `is_flat=False` row says not to trust
them as stored-shape numbers.

The recorded results were taken with designs run **in parallel**
(per-variant job counts; serial load-then-count within a design). Peak
RSS is per-process and stays exact under parallelism; wall and load
times can carry mild contention noise at high job counts. Each klayout
process ran under an address-space cap and a timeout, so a pathological
file was recorded in `status` rather than stopping the batch.

## Where the corpora come from

| variant | corpus | produced by |
|---|---|---|
| `GF` | `gf180mcu/mpw0_flat/` | `build_dataset.py` stage `flat` |
| `IHP` | `ihp130/flat_versions/` | `build_dataset.py` stage `ihp_flat` — every design under `ihp130/hier/`, flattened to single-cell OASIS, tree mirrored |
| `photonics` | `photonics/flat_versions/` | `build_dataset.py` stage `photonics_flat` — same, over the photonics corpus |

The flattening itself is dataset-building work and lives with the
dataset builder (`../build_dataset.py`, worker
`../_flatten_worker.py`), not here: this folder only reads what those
stages produced. Results in these folders were taken with
**KLayout 0.30.9**.

## Coverage and the two known failure classes

| variant | evaluated | ok | notes |
|---|---:|---:|---|
| `GF` | 40 | 40 | all single-cell, flat |
| `IHP` | 232 | 232 | all single-cell, flat; 1.72e9 polygons / 7.49e9 edges |
| `photonics` | 4,263 | 4,227 | see below |

Two failure classes, both **properties of the source corpus**, not of
the tooling, each visible in `status`:

1. **36 multi-top template files** (photonics: PDK docs/template GDS
   holding several independent top cells). The flatten keeps every top
   — correctly — and the DRC deck's `source()` then refuses the
   multi-top result, by KLayout's own `Layout::top_cell` semantics.
   Recorded as `load_fail`; no counts for those designs.
2. **27 photonics sources that cannot be flattened to writable
   OASIS**: their flatten produces off-grid coordinates
   (`... DBU) in Layout.write` — fractional-DBU results of magnified /
   rotated placements), which the OASIS writer refuses rather than
   snapping. They have no `flat_versions/` entry and so do not appear
   in the CSVs; the flatten log records each. Snapping them is a
   policy decision, deliberately not taken here.
