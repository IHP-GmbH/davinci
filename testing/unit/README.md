# The correctness suite

**756 test modules** in the Davinci 1.4.0 tree; **34,815 tests** were collected on
the 1.3.1 tree, then 503 modules (`pytest testing/unit --collect-only -q`, a CPU run; the few tests that carry the `gpu` marker are
deselected there, and the hierarchy corpus outside its default selection is not
collected without `--hier-corpus=full`). Collect the tree you have for its own
totals. It needs no corpus and no network: every layout it tests against is
generated, or unpacked from a few small committed inputs, into a temp directory
at session start. It needs no torch either: every command runs on the C++ route.

```bash
pytest testing/unit -q                    # all of it
pytest testing/unit/test_layout.py        # one module
pytest testing/unit -k malformed          # one theme
pytest testing/unit -k deep               # the hierarchical execution suite
```

---

## The groups at a glance

Counted from `pytest testing/unit --collect-only -q` per module, grouped by file name:

| group | modules | tests | what it exercises |
|---|---:|---:|---|
| Reading a file | 11 | 675 | `test_layout*`, the readers — both containers, every record, and the malformed cases |
| The command matrix | 126 | 6,281 | `test_cmd_<command>` — one module per command |
| The KLayout oracle replay | 81 | 1,366 | `test_flatoracle_<command>`, `test_pair_rules*` — the stored 0.30.9 answers |
| **Deep execution** | **15** | **615** | `test_deep_*` — every deep command against the flattened answer |
| The C++ route | 87 | 5,366 | `test_cpproute*`, `test_cpp*`, `*_host.py` — the commands answered in C++ |
| The native ports | 91 | 14,777 | `test_port_*`, `test_wave_*`, `test_p*_` — each ported command held to its frozen 1.2.0 answer or to KLayout |
| Edges and edge pairs | 9 | 1,060 | edge cover and merge, distance shielding and end points, two-layer pairs |
| Exact merges and booleans | 22 | 641 | holes, slivers, pinched voids, winding, rounding at ties |
| The hierarchy | 19 | 2,331 | the placement tree, interaction map, lift, halo map, references |
| The Layer and its arrays | 10 | 369 | `test_layer*`, `test_arrays`, selections, released reads, results |
| Output and configuration | 11 | 397 | the report, the writers, settings, the installer's planner, the README example, the docs |
| Runtime, refusals and the code rules | 21 | 937 | threads, memory, temp folders, the native guard, `test_refusals`, `test_code_rules` |
| **total** | **503** | **34,815** | |

---

## Deep execution — 15 modules, 615 tests

A hierarchical answer and the answer on the same design flattened must
agree, so **the flattened design is the oracle**: each module runs the
command on a hierarchical fixture and on the same design flattened, and
compares the answers exactly.

| module | tests | covers |
|---|---:|---|
| `test_deep_lift.py` | 17 | the lifting `&` / `-` on random three-level hierarchies, against KLayout's flat booleans |
| `test_deep_sized.py` | 63 | every corner mode and both signs, under turns and mirrors |
| `test_deep_clip.py` | 12 | the subtractive `and` / `not` per subject item, against KLayout's flat booleans |
| `test_deep_checks.py` | 44 | the distance checks resolved per halo group, markers expanded per placement |
| `test_deep_edges.py` | 25 | the edge stream, the winding merge, the booleans, `centers` and the anchored segments |
| `test_deep_nets.py` | 28 | net extraction as a touch graph, partition-equal to the flat netter |
| `test_deep_merged.py` | 22 | the merge itself, compared as maximal collinear boundary segments |
| `test_deep_rect_filter.py` | 18 | the rectangle error filter on a deep receiver (the IHP via endcap rules) |
| `test_deep_scalars.py` | 8 | `area`, `perimeter`, `count`, `hier_count` by attribution, never by flattening |
| `test_deep_bbox_turns.py` | 7 | bounding boxes under quarter turns and mirrors |
| `test_deep_report.py` | 5 | a deep answer projected through its placements as it is written |
| `test_deep_union_host.py` | 1 | the union of deep-generated operands on the host |

Where the two routes legitimately differ — a half-dbu tie that rounds
in the cell's frame rather than the top's — **KLayout arbitrates**, and
the test asks it rather than picking a side.

---

## The groups in detail

Reading them in this order is roughly reading the engine bottom-up.

### 1. Reading a file

Everything about turning bytes into arrays. A reader that guesses
produces a complete, plausible, **wrong** answer, and there is no later
stage that can notice.

| module | covers |
|---|---|
| `test_layout.py` | Opening a file, and everything the open settles: the format decided by magic rather than by name, the top cell, the cell graph, hierarchy depth, the placement tables, `dbu`, coordinate width |
| `test_layout_records.py` | Every record both formats define, and the encodings inside them — repetitions, CTRAPEZOIDs, TRAPEZOIDs, reals, CBLOCK compression, inline cell names |
| `test_layout_malformed.py` | Files that are wrong, and what the reader may do about them: truncated records, a length that cannot be true, missing `ENDEL`/`ENDSTR`/`ENDLIB`, odd coordinate counts, cyclic and self-referencing cells, bad magic, bad point lists |

### 2. The Layer and its arrays

| module | covers |
|---|---|
| `test_layer.py` | What a Layer holds and what it refuses to hand over |
| `test_layer_internals.py` | The flatten schedule, and its refusals |
| `test_layer_forget.py` | What `forget` releases, and what it must leave alone |
| `test_arrays.py` | The five column blocks |
| `test_layer_types.py` | The three Layer types that are not polygons |

### 3. The run's machinery

| module | covers |
|---|---|
| `test_common_runtime.py` | The run's setup — thread budgets, free-memory readings, device selection |

### 4. The hierarchy

| module | covers |
|---|---|
| `test_lazy_merge.py` | Which stored polygons interact, found hierarchically — checked against an independent flat expansion |
| `test_hier.py` | What a layout's cell structure *is*: the cell graph, the depths, the top |
| `test_hier_merge.py` | Every interaction group unioned where it belongs, by covered area |
| `test_flatness.py` | The router itself: which receiver kinds go deep, which flatten, which refuse |

The deep execution suite that sits on top of these has its own section
above.

### 5. Transforms

`test_transform.py` — the plan-shaped helpers, and the exact
integer angle algebra underneath them.

### 6. Output and configuration

| module | covers |
|---|---|
| `test_settings.py` | Everything except the finding policies |
| `test_report.py` | The run's declared report, and what `add_output` refuses |
| `test_settings_findings.py` | What the reader says when a file is not clean |
| `test_writer.py` | The OASIS writer's python face |

### 7. The command matrix and the KLayout oracle

`test_cmd_<command>.py` is one module per command — the kernel, the
refusals, and the signature. `test_flatoracle_<command>.py` beside it
replays the stored **KLayout 0.30.9** answer for that command in BOTH
containers over small generated structures.

Correctness replays live here, in `test_flatoracle_*.py`; the matching cost
bounds live in `testing/performance/per_command/flat/`, so a correctness check
runs on every change without waiting on a slow benchmark.

| module | tests | covers |
|---|---:|---|
| `test_flatoracle_<command>.py` | 546 | One per implemented command. The stored answer in GDS and OASIS, the fixture's own provenance (that it names its oracle version, that every check cites the line it came from, that every signature and operand mode is represented), and each command's declared divergences |
| `test_flatoracle_divergences.py` | 42 | The divergence REGISTRY (`_flatdivergence.py`: 15 active records across eight commands): that each is attributed to a side, that the set is closed over every fixture in both directions, and that no `davinci_defect` is merely recorded |

Six helpers carry the shared machinery, one per kind of answer --
`_flatoracle.py`'s `SelectOracle`, `ScalarOracle`, `BuilderOracle`,
`EdgeOracle`, `PairOracle` (an edge-pair multiset, the distance
checks' answer) and `PairConversionOracle` (a check's answer CONVERTED:
`polygons`, `first_edges`, `second_edges`, replayed through
`_cmdpairconv.py` over group 7's corpus -- one polygon per pair as
exact rings, the merged command answer as three integers, one edge per
pair under the split its producer allows). The performance tree's six
holders SUBCLASS them and add only the cost half, so the two halves
cannot drift apart. The nine distance checks and the three conversions
also keep a finer replay of the same fixture in `test_cmd_<command>.py`
-- one test id per variant and container -- beside the kernel and
refusal tests; `test_flatoracle_<command>.py` is the holder-level half
the performance tree inherits. The conversions' corpus, producers and
merged answers are built ONCE per process (`_cmdpairconv.session_receivers`):
a distance check over the corpus costs a second or two, a conversion's
kernel milliseconds, and six modules replay the same twenty checks.

`test_cmd_polygons.py` also replays `data/polygons/klayout_0_30_9_pairs.json`:
1,034 HAND-BUILT edge pairs -- every degenerate shape (coincident,
collinear, point, shared endpoint, crossing, sloped) and three seeded
random batches -- through the reference's own scripting API at six
enlargements, compared as exact vertex sequences.

`test_cmd_with_length.py` and `test_cmd_without_length.py` replay the
PAIR form of the length filters the same two ways: the corpus
projection `data/with_length/klayout_0_30_9.json` (twenty producers x
fifteen filters, `both` included, every answer an edge-pair multiset)
and the same 1,034 hand-built pairs through `RBA::EdgePairs#with_length`
/ `#with_length_both` over 23 windows in
`data/with_length/klayout_0_30_9_pairs.json`, with the reference's own
integer length of every edge beside the verdicts. The EDGE form has the
same table beside it, `klayout_0_30_9_edge_table.json`: the pairs' 1,857
distinct live edges through `RBA::Edges#with_length` over the same
windows. The reference's length is a ROUNDED INTEGER, and since
2026-09-04 it is the contract for both forms (`isqrt`, no float): each
table recounts from its stored lengths the verdicts the exact squares
once read the other way -- 665 and 628 -- and davinci matches the
reference on every row. The divergence the pair table carried in
`_flatdivergence` is RETIRED there, not re-pinned.

**Three commands carry their own replay helper**, because their answer
is a shape none of those six holds:

| helper | command | the answer it replays |
|---|---|---|
| `_cmddrc.py` | `drc` | TWO kinds, and which one depends on the OPERATOR: edge PAIRS for `<`, `<=`, `>` and `>=`, EDGES for `==` and `!=` |
| `_cmdtexts.py` | `texts` | a polygon multiset, each ring rotated to its own smallest vertex with the winding kept |
| `_cmddensity.py` | `with_density` | the same, over the WINDOWS a tiled scan selects -- a multiset, because windows overlap when the step is smaller than the size |

Each replays 38, 13 and 20 stored variants in both containers, and each
asserts what the CONSTRUCTED corpus predicts beside what KLayout
answered -- three bars 0.4, exactly 0.5 and 0.6 wide for the six
comparison operators, a label whose own name holds a `*` for the glob,
and a fill whose density is a round fraction for the range's ends.

`_flatdivergence.py` is the registry the second module asserts: for each
disagreement, what the constructed geometry PREDICTS and why, what each
engine answered, and the verdict that follows -- `klayout_not_correct`,
`convention`, `not_adjudicable`, or `davinci_defect`, which is a legal
verdict and not a legal state. Nothing in it is self-resolved.

---

## The fixtures

`_layoutgen.py` returns **111 named fixtures backed by 110 paths** at
session start, in `DAVINCI_TEST_TMP` (default: a directory under the system
temp): 108 files generated or unpacked there, and two committed compressed
photonics inputs. The generated ones total a few kilobytes and cost
milliseconds, which is why they are generated rather than committed.
Individual tests also write their own fixtures, and `examples/example.gds` is a
committed input.

| built by | why |
|---|---|
| KLayout (`_layoutgen.py`) | Ordinary hierarchies — nesting, siblings, skipped levels, fractional magnification, rotation, mirrors, multiple tops, labels — and three photonics designs, two of them curved |
| committed (`PHOTONICS_FIXTURES`) | Two small photonics layouts written by other tools, `.gz`, unpacked at session start; origin and licence in `NOTICE` |
| `_gdsgen.py` | What KLayout will not emit: the malformed GDSII cases |
| `_oasisgen.py` | Every OASIS record and repetition type, and the malformed OASIS cases |

**Roughly a third are malformed on purpose.** Refusing bad input is a
feature, so it has tests like any other.

**The hierarchical ones are worth knowing by name**, because the deep
suite is written against them and a refusal message often quotes what
they contain:

| fixture | what makes it interesting |
|---|---|
| `nest` | three cells — the workhorse for hierarchy tests |
| `hier` | an AREF and a magnified placement, where the area arithmetic gets interesting |
| `promo` · `promo2` | sibling subtrees whose geometry abuts, which a downward walk alone never brings into one frame |
| `skiplev` | a placement that skips a level |
| `sibs` | siblings side by side |
| `twins` | two differently-named cells with byte-identical contents |
| `lifted` | a cell reached through a mirror, so a copy's winding is turned back |
| `edgemix` | one cell placed at identity, R90, R180 and a mirror at once |
| `mirrorall` | a cell placed **only** through mirrors, so a mirror-only answer is measurable |

**Every fixture is unconditionally available.** `_layoutgen.py` drives
`klayout.db` — the wheel, a declared test requirement — rather than
shelling out to a `klayout` binary installed best-effort, so a missing
binary cannot quietly turn tests into skips.

---

## How these tests are written

- **A property, not a snapshot.** Say what must be true and why. A
  golden file nobody can explain is a liability the first time it
  changes.
- **Independent oracles.** The hierarchical walk is checked against a
  flat expansion written in plain Python — a recursion and a
  quarter-turn table written out — that shares no code with it.
  Asserting a walk against itself proves nothing.
- **Exact integers.** Areas and counts are compared exactly. Where a
  tolerance is unavoidable it is *derived* and stated, never chosen.
- **Names are sentences.** `test_a_group_is_resolved_at_its_highest_member`
  says what broke before you open the file.
- **The docstring carries the reasoning** — what is pinned, and which
  class of defect it catches.
- **A vacuous pass is a failure.** An equality between two empty sets
  passes and measures nothing, so counts are pinned alongside the
  properties.
- **A passing suite is not coverage.** Two functions once passed the whole
  suite while being replaced by `raise`. If you are not sure a test
  reaches the code, mutate the code and watch it fail.
