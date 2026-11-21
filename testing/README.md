# The test tree

| | `unit/` and `tools/` | `performance/` | `gpu/` |
|---|---|---|---|
| asks | is the answer **right**; does the shipped command-line tool work | is it **fast enough**, and did it regress | did a GPU run really use the device |
| needs | nothing — the suite writes its own fixture layouts | most need a corpus of real layouts (see below) | a machine with a GPU |
| collected by default | **yes** | no — needs `--performance` | no — needs `--device=gpu` |
| holds | 504 modules in `unit/`, 2 in `tools/` | 80 modules | 5 modules |
| status | **required**: CI runs it on every change | run by hand, before a performance claim | **optional**, for GPU machines |

```bash
pytest testing -n auto                           # the whole correctness suite, in parallel: what CI runs
pytest testing/unit -k deep                      # one theme
pytest testing/unit/test_examples.py             # one module: here, the README's quick start
pytest testing --performance --perf-group=core   # one benchmark group (what needs the corpus skips without it)
pytest testing --device gpu                      # optional: the suite on a GPU, plus testing/gpu/
```

**Davinci 1.3.1**, `pytest testing --collect-only -q` on a CPU run: **34,918 tests** collected;
7,774 deselected -- the cases of the hierarchy corpus outside its default selection
(`--hier-corpus=full` collects them) and the `gpu`-marked tests. The benchmarks are not collected
without `--performance` (227 tests with it). 120 of the collected tests are expected failures
(`unit/_nativegaps.py` holds the strict ones); none skips, and CI fails on any skip.

## The rule decks

The IHP SG13G2 and GF180MCU decks drive the engine end to end, each regressed against golden
references in its own repository (`testing/check_rule_style.py`, `testing/run_regression.py`,
`testing/check_rule_inventory.py --regression`); each deck's `testing/README.md` says what its
regression checks and what passing proves. On whole tapeouts the decks' reports are compared rule by rule with KLayout
0.30.9's: the main README's *Results*.

## How the tests are written

| principle | in practice |
|---|---|
| **a property, not a snapshot** | a golden file nobody can explain is a liability the first time it changes |
| **independent oracles** | the hierarchical interaction walk is checked against a flat expansion in plain Python that shares no code with it |
| **equality, not containment** | wherever it can be had, including against two real photonics designs |
| **a passing suite is not coverage** | two functions once passed the whole suite while replaced by `raise`; reaching code is verified by mutating it |
| **a vacuous pass is a failure** | an equality between two empty sets measures nothing, so counts are pinned beside the properties |
| **malformed input is tested** | refusing is a feature |
| **corpus-scale invariants** | pairs ordered and distinct, indices in range, geometric facts that hold for any design |
| **a unit test is small** | as large as a threshold makes it and no larger; one case per code path; scale belongs in `performance/` |

| when this happens | it means |
|---|---|
| a unit test fails | the engine is wrong: no tolerance to adjust; the oracles are independent and the integers exact |
| a benchmark misses its ratio | read it twice: one timing on a busy machine is weather, a reproduction is a measurement |
| a benchmark skips | its corpus is absent, which is a normal state for a checkout |

<details>
<summary><b>How CI runs it</b></summary>

CI (`.github/workflows/ci.yml`) builds the engine once and runs the whole suite in one session,
on the C++ route. The session must report **zero skips**, and the run must reach a floor
on the number of tests, so a suite that silently shrinks fails. Lint (`flake8`,
`pylint --errors-only`) and the documentation build run beside it.

`-n auto` sizes the workers from the cores idle at that moment and the available memory (about
1.5 GiB per worker). Each worker has its own temporary folder, runs the engine on two threads
(CI passes `--worker-threads 1`) and keeps whole files (`--dist loadfile`): keep a module
short, or it is the run's long pole.

</details>

<details>
<summary><b>Nothing skips, and a run leaves nothing behind</b></summary>

CI fails on **any** skip, because a skip looks like a pass in a summary line. The device is a
property of the **run** (`--device`), not of a test; the reference implementation comes from
the `klayout` wheel in `requirements-test.txt`, so every fixture is always available; a
deep-execution test whose fixture stops being hierarchical **fails** instead of skipping. The
few tests that need two devices carry the `gpu` marker and are **deselected** on a CPU run. A
benchmark that needs the corpus skips when it is absent, naming the path it looked under.

`-p no:cacheprovider` is in `pytest.ini` and the temporary folder is redirected in
`conftest.py`, so a run leaves the working tree byte-for-byte unchanged.

</details>

<details>
<summary><b>GPU runs are optional</b></summary>

`pytest testing --device gpu` runs the same correctness tests with `settings.device = "gpu"`,
the C++ route's OpenCL lane set up on one GPU for the whole run, and adds `testing/gpu/`,
which checks what re-running cannot: that the lane really did its work (the C++ kernels
answer every call it does not, with the same rows). An answer must never depend on the
device; a disagreement is a defect. Every test's lane work is traced (`_devicetrace.py`).

The two GPU checks run both, in order, capped, with a PASS / FAIL / SKIP verdict each --
by hand on a machine with a GPU; CI does not run them:

```bash
python -m testing.gpu_checks [gpuprobe|unitsgpu-full|all] [--log-dir DIR]
```

</details>

<details>
<summary><b>What is in each directory</b></summary>

```text
testing/
  conftest.py              the switches (--performance, --perf-group, --perf-heavy, --device,
                           --device-trace-json, --fast), the worker sizing and the
                           temp-folder redirection that keeps a run out of the tree
  _devicetrace.py _runtemp.py _fastsel.py   helpers for the above
  _gpulane.py              which OpenCL GPU a --device=gpu run uses, and setting its lane up
  gpu_checks.py            the two GPU checks (gpuprobe, unitsgpu-full); run by hand, not by CI
  fast_selection.txt       the pinned --fast subset (kept, but nothing runs it)

  unit/                    THE CORRECTNESS SUITE (see unit/README.md)
    _layoutgen.py            writes the fixture layouts at session start
    _gdsgen.py _oasisgen.py  hand-written GDSII and OASIS, malformed cases included
    _flatoracle.py           replays the stored KLayout 0.30.9 answers
    data/                    small committed inputs: stored KLayout answers, API tables
    test_cmd_*.py            one module per command (126)
    test_flatoracle_*.py     the KLayout 0.30.9 replay beside them (79)
    test_deep_*.py           hierarchical execution against the flattened answer (19)
    test_hier_equiv_*.py     the hierarchy corpus (../hiercorpus/): hierarchical answers
                             against the flattened copy and KLayout 0.30.9's deep mode
    test_cpproute*.py        the C++ route
    test_refusals.py         every public command's refusals, held to the frozen release baseline
    _nativegaps.py           the forms the engine refuses today, held as strict expected failures
    test_examples.py         the README's quick start, run as written
    test_code_rules.py       the code rules, read from the source: function length and
                             nesting, NumPy docstrings, the licence header, file length

  tools/                   davinci-lyrdb2layout, the installed program

  performance/             THE BENCHMARKS (see performance/README.md)
    download_ihp_layouts.py  the public IHP SG13G2 tapeout layouts (DOWNLOAD_IHP.md)
    download_dataset.py      the whole reference corpus, and the derived arrays
    build_dataset.py         the GF180MCU shuttle corpus and its derived variants
    manifests/               what the corpus is: sources, ids, checksums
    core/                    kernel benchmarks
    breadth/                 the unit suite's later random draws
    per_command/             one real foundry rule per command, timed against KLayout

  gpu/                     optional device checks, collected only with --device=gpu
```

</details>

<details>
<summary><b>Markers</b></summary>

| marker | meaning |
|---|---|
| `performance` | a benchmark, not a correctness test; needs `--performance` |
| `gpu` | needs two devices to exist; deselected unless `--device=gpu` |
| `host` | the host is its subject in any run (a NumPy builder, an explicit cpu) |
| `slow` | takes more than a few seconds |

`--strict-markers` is on, so a misspelt marker is an error, not a test that never runs.

</details>

<details>
<summary><b>The corpus behind the benchmarks</b></summary>

The benchmarks measure real tapeout data, which is **not** in the repository: the public IHP
SG13G2 tapeout layouts with `performance/download_ihp_layouts.py`
([DOWNLOAD_IHP.md](performance/DOWNLOAD_IHP.md)), the whole reference corpus (IHP, GF180MCU
shuttles, photonics) with `performance/download_dataset.py`. Point `DAVINCI_LAYOUTS` at your
copy: [performance/README.md](performance/README.md).

</details>

<details>
<summary><b>The hierarchical merge against KLayout</b></summary>

Every merged result is checked against the covered area of the flattened layer (flatten, union,
total; then the hierarchical result with each ring counted once per placement of its cell).
Integer areas, no tolerance: that catches every error that changes the covered area, though a
shape displaced without overlap keeps its area. Against KLayout, merged polygon counts on the
same layer:

<table>
<tr><th>KLayout</th><th>Davinci</th></tr>
<tr><td>

```ruby
source($input)
deep
m = input($lay.to_i, $dt.to_i).merged
puts "merged=#{m.count}"
```

</td><td>

```python
import davinci

layout = davinci.Layout(path)            # inputs: path, lay, dt
layer = layout.read_layer(lay, dt)
layer.find_polygon_interactions()
layer.find_interaction_groups()
m = layer.merge_interaction_groups()
print(f"merged={len(m['sizes'])}")
```

</td></tr></table>

| Layer | Stored rings | KLayout | Davinci | |
|---|---:|---:|---:|---|
| `basilisk` 126/0 | 45,516 | 67,296 | 67,296 | ✅ identical |
| `basilisk` 67/0 | 1,047,805 | 224,562 | 224,562 | ✅ identical |

These two counts were taken on an earlier build and are not re-measured for 1.3.1.

</details>

<details>
<summary><b>Ideas that would strengthen the suite</b></summary>

The suite already round-trips geometry through the writers (`testing/unit/test_writer.py`). In
rough order of value: a **sanitizer build** (ASan/UBSan over the C++ core), **fuzzing** the two
readers against malformed input, wider **round-trip coverage**, and an **automated
differential** against KLayout across the whole corpus.

</details>

## Known open issues

- **An intermittent `TypeError` in a deck run, seen once.** The IHP SG13G2 deck's `Padb.f` raised
  `TypeError: layer 41/36 is a 'edge_ref' layer, not 'polygon'` in one run on 2026-09-05 and
  passed in another on the same commit with an identical engine build. It stays open until the
  cause is found.
