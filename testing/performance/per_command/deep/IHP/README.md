# `deep/IHP/` — IHP SG13G2 production subject

This directory contains documentation only. No runnable minified command decks
are shipped; the generated-input cost tests are in
`testing/performance/per_command/flat/`.

**Subject:** `basilisk.gds` from the `TO_May2024` drop. The committed flattened
basilisk audit records its per-layer counts in
`testing/performance/klayout_read_evaluation/IHP/read_counts.csv`: contact `6/0`
has 44,854,307 polygons — the large end, useful as the ceiling when judging what
an intermediate layer is — and the seven metal layers `8/0 10/0 30/0 50/0 67/0
126/0 134/0` (Metal1–Metal5, TopMetal1, TopMetal2) total 70,269,899 polygons.
These counts describe the audited flattened input; they are not a census of
stored hierarchical rows.

Choosing a layer and measuring a command: see `per_command/README.md`.
