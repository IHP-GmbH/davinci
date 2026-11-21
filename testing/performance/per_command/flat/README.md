# per_command/flat -- the per-command flat COST bounds

The engine's own per-command wall-time and peak-RSS bounds for the flat
command surface, one file per implemented command, beside the deck
templates they calibrate against. They live in the performance tree
because the tree is ignored at COLLECTION time without `--performance`,
so an ordinary run of the suite never pays for them.

These command-cost tests use generated single-cell inputs: 78 test
modules, 174 test cases once parametrised. Six shared holders (below)
subclass the correctness suite's oracle classes and add only
`assert_cost`, so nothing is duplicated and the two cannot drift; the
correctness replays themselves live in
`testing/unit/test_flatoracle_<command>.py`.

```bash
pytest testing/performance/per_command/flat --performance
```

They are optional performance checks and are not collected by the
default correctness run. What each file holds:

- PERFORMANCE: wall time and peak memory asserted under bounds DERIVED
  from the command's measured numbers at implementation time, scaled to
  the test's case size, with >= 2x safety margin. The margin reduces
  sensitivity to ordinary noise but does not guarantee a pass on different
  hardware or a contended machine; reproduce a failure on a quiet one. The bounds are baked into the file as literals
  with a comment naming their source measurement.
- The at-scale ANSWER assertions that go with them: a budget met by
  returning nothing is not a budget met, so each timed call still
  asserts what it produced.

Rules: self-contained (no network, no corpus layouts -- committed
fixtures and generated operands only); one command per file.

## Six holders, because there are six kinds of answer

A command's result decides what there is to compare, so the shared
machinery is six siblings rather than one file with six modes.
None of them is a fork of another: each replays a different fixture
shape against a different result kind, and the `assert_cost` half is
the same job in all six.

| holder | unit-suite base | result kind |
|---|---|---|
| `_group1_batch.CommandCheck` | `_flatoracle.SelectOracle` | a REFERENCE over the receiver's rows |
| `_scalar_batch.ScalarCheck` | `_flatoracle.ScalarOracle` | a scalar, a box or a bool |
| `_builder_batch.BuilderCheck` | `_flatoracle.BuilderOracle` | a LAYER that owns its coordinates |
| `_edgeselect_batch.EdgeSelectCheck` | `_flatoracle.EdgeOracle` | a set of EDGES, direction included |
| `_pair_batch.PairCheck` | `_flatoracle.PairOracle` | a multiset of EDGE PAIRS, the distance checks' markers |
| `_conv_batch.ConversionCheck` | `_flatoracle.PairConversionOracle` | a check's answer CONVERTED -- `polygons`, `first_edges`, `second_edges` -- on a SEEDED generated subject (`write_case(path, cells, seed)`), the check outside the timer |

`_builder_batch`'s at-scale subject is built from OVERLAPPING PAIRS on
purpose. A corpus of disjoint rectangles puts every ring in a group of
one and never enters the union, so a budget measured on it would bound
the carry-through and nothing else.

`BuilderOracle` also takes `adjudicated=`: a variant whose difference
from the reference is RECORDED (measured and adjudicated) is
held to that measured difference rather than to equality, so it cannot
grow without failing. It is not a waiver — the row count and the
bounding box still have to match exactly. The adjudication itself --
which side matches what the constructed geometry predicts -- is
`davinci/testing/unit/_flatdivergence.py`.
