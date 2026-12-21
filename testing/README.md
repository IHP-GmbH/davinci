# The test tree

| | `unit/` and `tools/` | `performance/` | `gpu/` |
|---|---|---|---|
| asks | is the answer **right**; does the shipped command-line tool work | is it **fast enough**, and did it regress | did a GPU run really use the device |
| needs | development dependencies, both engine extensions and the converter. The tests create their fixture layouts | most need a corpus of real layouts (see below) | a machine with a GPU |
| collected by default | **yes** | use `--performance` for all groups or `--perf-group PATH` for one group | use `--device=gpu` |
| holds | 756 modules in `unit/`, 2 in `tools/` | 251 modules | 11 modules |
| status | required on eligible CI runs | run by hand before a performance claim | optional on GPU machines |

The module counts in this table are those of the Davinci 1.4.0 tree, counted
recursively as `test_*.py` files in each directory; counts further below were
taken on 2026-11-23 at `62d857a6` by matching the listed filename patterns
within `unit/`.

```bash
pytest testing -n auto                           # local CPU correctness run
pytest testing/unit -k deep                      # one theme
pytest testing/unit/test_examples.py             # one module: here, the README's quick start
pytest testing --performance --perf-group=core   # one benchmark group (what needs the corpus skips without it)
pytest testing --device gpu                      # optional: the suite on a GPU, plus testing/gpu/
```

On 2026-11-23 at `62d857a6`, the CPU suite ran **36,103 tests**. Of those,
36,030 passed and 73 were expected failures, with zero skips. CI used Python
3.14, the development dependencies in `requirements-test.txt`, and
`python -m pytest testing` with its worker budget. CI requires at least
34,908 tests to run. CI run 45124287568, suite job (in the development repository)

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
| a unit test fails | read the assertion and traceback to identify an engine answer, fixture, tool, code rule or environment failure |
| a benchmark misses its ratio | read it twice: one timing on a busy machine is weather, a reproduction is a measurement |
| a benchmark skips | its corpus is absent, which is a normal state for a checkout |

<details>
<summary><b>How CI runs it</b></summary>

CI runs the CPU correctness suite on pushes to `main` and `dev`, pull
requests from the same repository, and manual runs. It checks for zero skips
and a minimum number of tests run. Lint runs separately. The documentation
job builds on a cache miss.

CI calculates its worker count from available CPUs and memory and passes
`--worker-threads 1`. With at least two workers it passes the count to
`-n` and keeps whole modules together with `--dist loadfile`. Otherwise it
uses `-n auto`. The local `-n auto` command uses the test harness's sizing.
See [the CI workflow](../.github/workflows/ci.yml).

</details>

<details>
<summary><b>Nothing skips, and a run leaves nothing behind</b></summary>

CI fails on **any** skip, because a skip looks like a pass in a summary line. The device is a
property of the **run** (`--device`), not of a test; the reference implementation comes from
the `klayout` wheel in `requirements-test.txt`, so every fixture is always available; a
deep-execution test whose fixture stops being hierarchical **fails** instead of skipping. The
few tests that need two devices carry the `gpu` marker and are **deselected** on a CPU run. A
benchmark that needs the corpus skips when it is absent, naming the path it looked under.

`-p no:cacheprovider` is in `pytest.ini`, and `conftest.py` redirects the temporary folder
and the byte code (`sys.pycache_prefix`, and `PYTHONPYCACHEPREFIX` for every interpreter the
run starts) to the run's root; the one file pytest compiles before that can happen, the
conftest's own byte code, is removed at the end of the session. So a run leaves the working
tree byte-for-byte unchanged.

</details>

<details>
<summary><b>GPU runs are optional</b></summary>

`pytest testing --device gpu` runs the same correctness tests with `settings.device = "gpu"`,
the C++ route's OpenCL lane set up on one GPU for the whole run, and adds `testing/gpu/`,
which checks what re-running cannot: that the lane really did its work (the C++ kernels
answer every call it does not, with the same rows). An answer must never depend on the
device; a disagreement is a defect. Every test's lane work is traced (`_devicetrace.py`).

A CPU run names the CPU path (`settings.device = "cpu"`, `settings.gpu = "off"`), and with
it nothing sets a device lane up: not the product, which asks first, and not a test that reaches
the lane's admission itself (`_cppgpu.lane_ready` sets nothing up on a host-only run). The one
exception is deliberate: the lane's own tests (`test_cpplane*.py`, `test_cppnetlane.py`,
`test_cppgpu.py`, `test_cpphier_distance.py`) configure the lane EXPLICITLY on any OpenCL device,
a CPU one included, because the lane's kernels are their subject and their rows must equal the
CPU kernels' in every run. On a CI runner that device is the CPU's OpenCL driver; on a machine
with a GPU it is the GPU, so a CPU run there still reports lane calls answered on it.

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
    _deliberate.py           what a test does on purpose that Python or NumPy warn about:
                             an in-place shape / dtype edit, a fork of the test process
    data/                    small committed inputs: stored KLayout answers, API tables
    test_cmd_*.py            one module per command (126)
    test_flatoracle_*.py     the KLayout 0.30.9 replay beside them (79)
    test_deep_*.py           hierarchical execution against the flattened answer (15)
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
    scaling/                 the unit modules' scaling guards and wall-time bounds

  gpu/                     optional device checks, collected only with --device=gpu
```

</details>

<details>
<summary><b>Markers</b></summary>

| marker | meaning |
|---|---|
| `performance` | a benchmark selected with `--performance` or `--perf-group PATH` |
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
