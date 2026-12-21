# Performance tests

Benchmarks. **Not** collected by an ordinary `pytest` run — they read
multi-gigabyte arrays and take minutes, so a default run that included
them would stop being something anyone runs often.

```
pytest                                              # correctness only
pytest --performance                                # + every benchmark
pytest --performance --perf-group=core              # one group
pytest --performance --perf-group=core/lazy_merge   # one sub-group
pytest --performance --perf-group=per_command/flat --device=gpu -k sep
pytest --performance --perf-group=core/lazy_merge --perf-heavy
```

Every command runs on the C++ route. `--device=gpu` runs the same
benchmarks as a GPU run (`settings.device = "gpu"`): the C++ route plus
the OpenCL lane some distance checks take. Its wall budgets are
recorded, not asserted, because they were calibrated on the CPU
(`per_command/flat/_devicecost.py`).

The tree is ignored at **collection** time, not skipped at run time: a
skipped test still has to be imported, and these modules resolve their
data at import. Nothing under `performance/` is read unless asked for.

`--perf-group` matches the path under `testing/performance/`, so a
group is any directory level — `core`, `core/lazy_merge`, `breadth`,
`per_command`, `per_command/flat`. Everything collected here is also
marked `performance`, so `-m performance` works too.

`--perf-heavy` adds cells that are deliberately opt-in: the two largest
bench subjects of `core/lazy_merge` (`basilisk`, `ebeam_2024_05`), which
cost an order of magnitude more time and memory than the rest.

---

## `DATASET_PATH` — where the stored arrays live

**No benchmark in this tree reads `DATASET_PATH`.** `core/lazy_merge`
reads layouts through `DAVINCI_LAYOUTS` (below); the breadth and
per-command cost tests use generated fixtures. The unit suite does not
need it either: its tracked samples in `testing/unit/data/` are 1% of
each stored array, so the arrays are the samples' source and nothing
reads them at test time. No corpus file is stored inside this
repository.

| | |
|---|---|
| variable | `DATASET_PATH` |
| holds | the flat polygon arrays, `<layer>_{x,y,sizes}.npy` |
| samples | `$DATASET_PATH/sample5` — 5% of each layer, for a quicker sweep |

**Why it is not in the repo.** The arrays are 2.8 GB:

| layer | polygons | vertices | on disk |
|---|---|---|---|
| `m1` | 36,595,079 | 188,983,774 | 1.7 G |
| `m2` | 22,423,221 | 90,879,330 | 865 M |
| `m4` | 3,380,774 | 13,523,152 | 129 M |
| `no1` | 2,000,000 | 8,499,419 | 81 M |
| `no2` | 400,000 | 1,739,505 | 17 M |

Committing them would add 2.8 GB to every clone, permanently and
irreversibly. `x` and `y` are `int32`; `sizes` is `int64`.

`m1`, `m2` and `no1` are first operands; `m4` and `no2` are second
operands. `no1`/`no2` are the non-orthogonal pair — they are the only
arrays that exercise the sloped-edge paths, so a sweep that skipped
them would leave the orientation algebra untested at scale.

The 5% samples are produced by a sampling script that reads and writes
under `DATASET_PATH`. Generation scripts are not part of this
repository — this tree holds tests.

---

## The reference corpus

The committed manifests list 40 MPW-0 designs, four MPW-18H1 designs and
4,290 photonics files across 53 sources; the default GF180MCU stages produce
204 layout files across the original and derived formats. IHP discovery,
extra variants and explicitly requested arrays vary with the input, so the
counts and sizes below were measured on one built dataset (~18 GB, five
families) — measure your own from the tree you build:

| Family | Layouts | Size | Why it is in the set |
|---|---:|---:|---|
| `ihp130` | 247 | 8.9 GB | IHP SG13G2 open tapeouts across seven drops. Holds `basilisk` — **1.7 GB of GDS**, the deepest and largest subject |
| `photonics` | 4,290 | 1.2 GB | 12.8 M polygons, 429 M edges, **71.6% of them non-Manhattan** — the case orthogonal test data never reaches |
| `gf180mcu` | 204 | 2.6 GB | 40 MPW-0 designs (`.oas` and `.gds.gz`), 4 MPW-18H1 designs, and the derived flattened and dummy-filled variants — wide standard-cell hierarchies and via arrays |
| `bench_variants` | 2 | 2.5 GB | Deliberately awkward derivations of one design |
| `arrays` | — | 2.8 GB | Stored flat columns: the source of the unit suite's tracked samples, so a measurement on them never pays a layout read |

Five subjects are the standing bench set, chosen because they differ along the axis each
kernel is sensitive to rather than merely in size: three caravels (wide, orthogonal, via
arrays), `basilisk` (deep and huge), and `ebeam_2024_05` (non-Manhattan).

---

## Whole-deck runs against KLayout: the README's chip test

The main README's speed and memory plots come from whole rule-deck runs, Davinci's deck
against KLayout 0.30.9 running the PDK's own deck, in hierarchical (deep) mode, on the
same 12 physical cores, one tool at a time. Any public IHP SG13G2 tapeout repeats it:
fetch the layouts with `download_ihp_layouts.py` ([DOWNLOAD_IHP.md](DOWNLOAD_IHP.md)),
then run the commands in the README's *Check it yourself on one public chip* block with
`L` pointing at the layout. Three designs from the September 2025 drop
(`--repo TO_Sep2025`), Davinci 1.1.0 (its release candidate) against KLayout 0.30.9, whose
time is estimated as its longest part (main or antenna deck; KLayout runs them in one
invocation) and whose peak is the larger part's:

| design | KLayout 0.30.9 (estimate) | Davinci | faster | less memory |
|---|---:|---:|---:|---:|
| `asicone_202508_notext.gds` | **201 s**, 5.7 GiB | 24 s, 1.8 GiB | 8.4× | 3.2× |
| `FMD_QNC_GbcUsb.gds` | **424 s**, 7.5 GiB | 50 s, 2.2 GiB | 8.4× | 3.4× |
| `FMD_QNC_ocdcpro_poc.gds` | **2,140 s**, 18.0 GiB | 236 s, 7.2 GiB | 9.1× | 2.5× |

<sub>**Machine:** an x86-64 virtual machine with 24 cores / 48 threads (3 × 8-core Intel Xeon,
Skylake class) and 62 GiB of RAM; every run pinned to 12 physical cores, one tool at a time.
Measured as a whole deck on a quiet machine, `FMD_QNC_ocdcpro_poc` takes KLayout 2,135 s in
one invocation and Davinci 223 s: 9.6×.</sub>

The last is the README's IHP example. Peak memory there is the whole process tree's (a
cgroup's `memory.peak`): `/usr/bin/time -v`'s *Maximum resident set size* is the largest
single process, which undercounts a run that forks workers (`--mp=12`,
`--table_jobs=12`).

---

## Getting the corpus

**`download_dataset.py` fetches the corpora and derives the GF180MCU variants.** The public IHP SG13G2 layouts
alone, without the rest of the corpus, come with `download_ihp_layouts.py`
([DOWNLOAD_IHP.md](DOWNLOAD_IHP.md)). One entry
point for every corpus, resumable, and each corpus is a stage you can
run on its own.

```bash
python3 download_dataset.py /path/to/dataset                    # the default downloads + GF180MCU derivations
python3 download_dataset.py /path/to/dataset --corpus gf180mcu
python3 build_dataset.py /path/to/dataset --stages ihp_flat,photonics_flat   # the two flat_versions trees
python3 download_dataset.py /path/to/dataset --dry-run          # say, do not do
```

**Start with `--dry-run`.** It prints every source it would contact,
with the licence each one carries, and fetches nothing. Several
photonics sources have no licence file at all — which means all rights
reserved by their authors — so that is a decision to make with the
facts in front of you rather than one this script makes for you.

Run from `testing/performance/`. The default run downloads the corpora and builds
the GF180MCU derivations; the arrays need explicit `--array` inputs (below), and
the two `flat_versions/` trees are a separate `build_dataset.py` run. Together
they build what the benchmarks address:

```
<root>/
  gf180mcu/
    mpw0/            40 MPW-0 caravels, .oas + .gds.gz    (downloaded)
    mpw18h1/          4 MPW-18H1 caravels, .gds.gz        (downloaded)
    mpw0_flat/       mpw0 flattened to a single top cell  (derived)
    mpw0_fill/       mpw0 + DRC-legal dummy fill          (derived)
    mpw0_flat_fill/  mpw0_fill flattened                  (derived)
    data_index.json  per-file download and verification record
  ihp130/
    hier/curated/    TO_<date>_gds, one per tapeout drop  (downloaded)
    flat_versions/   every hier design flattened to
                     single-cell OASIS, tree mirrored     (derived: `ihp_flat`)
  photonics/         53 public sources                    (downloaded)
    flat_versions/   the corpus flattened the same way    (derived: `photonics_flat`)
  arrays/            <name>_{x,y,sizes}.npy               (derived: --array only)
```

The two `flat_versions/` trees are built by `build_dataset.py`'s
`ihp_flat` and `photonics_flat` stages (one design per capped
subprocess, resumable), which are not in its default stage list; they
are what `klayout_read_evaluation/` audits.

| stage | source | notes |
|---|---|---|
| `gf180mcu` | the foss-eda-tools shuttle repositories | Verified against the manifest's published SHA-1; `.gz` integrity-checked. Flattened flavours need the `klayout` binary (or pip module) for `_flatten_worker.py`, fill needs the pip module, the download needs neither |
| `ihp130` | the seven IHP open tapeout drops | Queries the tree API rather than cloning; `--drops` selects. `basilisk` is in `TO_May2024` |
| `photonics` | 53 public sources | Three kinds, dispatched on the URL: 46 git repositories, shallow-cloned once and the manifest's files copied out; one plain file URL; six Zenodo records, whose layouts are lifted out of the record's published archive. Needs `git` |
| `arrays` | layouts you already have | Explicit: `--array m1=<layout>:34/0`. See below |

### Why `arrays` asks instead of guessing

The five arrays — `m1`, `m2`, `m4`, `no1`, `no2`, the layers the unit
suite's samples are cut from — are a flat projection of *some* layer of *some* design, and
**which ones produced the reference set was never recorded.** So the
stage takes them explicitly rather than inventing a provenance:

```bash
python3 download_dataset.py /path/to/dataset --corpus arrays \
    --array m1=/path/to/caravel_1800105a.oas:34/0 \
    --array m4=/path/to/caravel_1800105a.oas:46/0
```

`m1`, `m2` and `no1` are first operands; `m4` and `no2` are second. The
`no` pair is non-orthogonal and is the only input that exercises the
sloped-edge paths at scale — a sweep without them leaves the
orientation algebra untested.

### The manifests are committed, the layouts are not

`manifests/` holds the download reference — what the corpus **is**:

| file | |
|---|---|
| `manifest-gfmpw-0.csv` | MPW-0 slot, project, ID and SHA-1 |
| `manifest-gfmpw-18h1.csv` | the same for MPW-18H1 |
| `photonics.csv` | 4,290 files across 53 sources, each with its source URL and licence |

They are a few hundred kilobytes and they are the definition of the
corpus, so they are tracked. The layouts they describe are 18 GB and
stay outside the repository; the small example and regression inputs
(`examples/example.gds`, the compressed photonics fixtures under
`testing/`) are the intentional exceptions.

---

## Layout

```
performance/
  download_dataset.py     fetch every corpus and build the tree
  build_dataset.py        the GF180MCU corpus: download + derive; also
                          the ihp_flat / photonics_flat flatten stages
  _flatten_worker.py      the per-design flatten subprocess both use
  gen_mixed_fill.py       the dummy-fill derivation build_dataset calls
  download_ihp_layouts.py the IHP tapeout drops (DOWNLOAD_IHP.md)
  manifests/              committed download reference -- what the corpus IS
  klayout_read_evaluation/  KLayout's own read of the flat corpora:
    kl_read_eval.drc        one layout: layers, counts, load time
    GF/ IHP/ photonics/     the recorded results, one folder per corpus
  core/            engine primitives, measured directly
    lazy_merge/    the interaction walk (find_polygon_interactions)
                   over the five bench LAYOUTS
  breadth/         the later draws of the unit suite's random sweeps
  per_command/     command cost tests (see its own README)
    flat/          78 generated-input cost-test modules
    IHP/ GF/       documentation only
  scaling/         the scaling guards (N vs 10N, timed or counted) and
                   the wall-time bounds, one <unit module>_scaling.py per
                   unit test module, beside the guard helper
                   test_py2cpp_full_scaling.py
```

`core/` measures one engine primitive on real layouts. `breadth/` runs
the unit suite's random sweeps on more draws — a fuzz, not a benchmark.
`scaling/` holds what the unit suite measured about time and growth: the
unit suite checks answers only, and these import its helpers.
`per_command/flat/` measures each command's cost on a generated input.
The IHP and GF folders hold documentation only; no runnable
production-layout deck pairs are shipped.

### `core/lazy_merge/` reads LAYOUTS, not arrays

The walk is `Layer.find_polygon_interactions` — the map a lazy merge
reads, built by the C++ hierarchy index; the group keeps the name of the
merge it was first written for. It reads layouts rather than the stored
arrays, and the reason is not an oversight: a kernel that takes polygon
columns and has never heard of a cell is measured on flat arrays, but
the interaction walk is the opposite half — its whole cost is decided
by the shape of a hierarchy, and a flat array has none.

| | |
|---|---|
| variable | `DAVINCI_LAYOUTS` |
| default | none -- unset, the group skips and names it |
| holds | the bench subjects, as `.oas` / `.gds` |

The five subjects are the bench set, chosen for the axis this walk is
sensitive to rather than for size alone:

| subject | why it is in the set |
|---|---|
| `caravel_1800105a` `_180056c6` `_180045d6` | wide standard-cell hierarchy, orthogonal, via arrays — the lattice-band path |
| `ebeam_2024_05` | 89 K cells on one layer, ~70 edges per polygon, most of them sloped — **opt-in**, `--perf-heavy` |
| `basilisk` | the deepest and largest — **opt-in**, `--perf-heavy` |

A subject that is absent **skips**, naming the path it looked under.

The same walk is driven outside pytest by a bench script that mirrors
`dv_merge.py`'s step labels and reports peak RSS from outside the
process. The pytest cell is the check; the bench script is the
measurement you read.
