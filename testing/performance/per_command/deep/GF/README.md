# `deep/GF/` — GF180MCU production subject

This directory contains documentation only. No runnable minified command decks
are shipped; the generated-input cost tests are in
`testing/performance/per_command/flat/`.

**Subject:** one of the 40 MPW-0 designs, `caravel_*.oas`. In the committed
flattened audit (`testing/performance/klayout_read_evaluation/GF/read_counts.csv`),
`caravel_1800105a` has:

| layer | what | polygons |
|---|---|---:|
| `33/0` | contact | 9,084,874 |
| `34/0` | metal1 | 1,811,145 |
| `38/0` | — | 1,886,512 |

The smallest audited design is `caravel_180014fb`, with 35,574,104 polygons
across its layers — the natural fallback when a run on a larger one is too slow.
These values describe the audited flattened inputs, not stored hierarchical
rows.

Choosing a layer and measuring a command: see `per_command/README.md`.
