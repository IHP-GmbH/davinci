<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/logo-light.svg">
  <img alt="Davinci logo: two metal wires, a via, and a marker ring around a gap that is too narrow" src="docs/images/logo-light.svg" width="96" height="96">
</picture>

# Davinci

**Design-rule checking for IC layouts (GDSII and OASIS): rule decks in Python, a C++ engine underneath, reports that open in KLayout.**

<!-- BEGIN generated:headline -->
Davinci 1.3.1 against KLayout 0.30.9, the whole rule deck, 12 physical cores each: **5.82×** faster on IHP SG13G2 (geometric mean of 102 designs, range 1.15× to 18.3×) and **1.95×** faster on GF180MCU (geometric mean of 44 designs, range 0.85× to 2.28×); memory and the other designs under [Results](#results).
<!-- END generated:headline -->

[![CI](https://github.com/IHP-GmbH/davinci/actions/workflows/ci.yml/badge.svg)](https://github.com/IHP-GmbH/davinci/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.4.0-blue.svg)](docs/changelog.rst)
[![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)

[Results](#results) · [Install](#install) · [Quick start](#quick-start) · [Check it yourself](#check-it-yourself-one-public-chip-per-technology) · [Commands](docs/SYNTAX.md) · [Guide](docs/USAGE.md)

</div>

---

<!-- BEGIN generated:speedpic_readme -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/speed-light.svg">
  <img alt="Davinci 1.3.1 speed versus KLayout 0.30.9 per design, ranked, 12 cores each: IHP SG13G2 5.82 times faster as a geometric mean over 102 designs, range 1.15 to 18.31; GF180MCU 1.95 times faster as a geometric mean over 44 designs, range 0.85 to 2.28." src="docs/images/speed-light.svg" width="100%">
</picture>
<!-- END generated:speedpic_readme -->

## Results

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree. Times are summed over the public designs for each PDK.

<!-- BEGIN generated:summary -->
| PDK | designs | faster on | speed-up min · median · **geo. mean** · max | less memory min · median · **geo. mean** · max | KLayout 0.30.9, summed | Davinci 1.3.1, summed |
|---|---:|---:|---|---|---:|---:|
| GF180MCU | 44 | 43 of 44 | 0.85× · 2.04× · **1.95×** · 2.28× | 1.24× · 1.38× · **1.43×** · 2.21× | **9.7 h** | 5.2 h |
| IHP SG13G2 | 102 | 102 of 102 | 1.15× · 5.88× · **5.82×** · 18.3× | 1.03× · 9.95× · **9.12×** · 57.9× | **10.7 h** | 102.0 min |
<!-- END generated:summary -->

<!-- BEGIN generated:scaling -->

On 8 measured designs (50 GiB budget, alone), 12 to 24 physical cores gave 1.07×–1.73× speed-up, and 12 to 48 CPUs 1.14×–2.04×. `basilisk` and `FMD_QNC_tetrisc_top` peak at 47.9–50.3 GiB from 24 CPUs on, at the 50 GiB budget that sets how many tables are admitted at once, so more CPUs gain less there. Above 24, extra CPUs are second hardware threads. Small neighbouring differences may be run-to-run noise; the release run's 12-core rows ran with smaller budgets beside another design. [Core scaling](docs/RESULTS.md#core-scaling) has every CPU point, memory, the unequal-CPU KLayout comparison and the same-CPU budget trade.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/scaling-light.svg">
  <img alt="Wall time per design against CPUs, 50 GiB budget, alone; lower is faster." src="docs/images/scaling-light.svg" width="100%">
</picture>

<!-- END generated:scaling -->

<!-- BEGIN generated:exclusions -->
The averages hold the 146 designs run on 12 cores whose KLayout run finished. Kept out: the four largest IHP SG13G2 designs (`FMD_QNC_06_tt_ihp25a_ae4d2f9e`, `FMD_QNC_tetrisc_top`, `basilisk`, `fortalesa_chip_final`; in their own table); 1 design KLayout did not finish (`FMD_QNC_OpenTestChip_R1`; in an "at least" table); and 8 designs whose KLayout main deck was run only in KLayout's thread mode, another setup than the other designs' (`FMD_QNC_04_160GHz_LNA`, `FMD_QNC_Arlet6502`, `FMD_QNC_Cascode_160GHz_LNA`, `FMD_QNC_Lumos`, `FMD_QNC_merged_aes`, `FMD_QNC_trident_esd_teststructures`, `MissMatch__FMD_QNC_final_layout`, `asicone_202508`; in the CSV without ratios).
<!-- END generated:exclusions -->

<!-- BEGIN generated:method -->
<sub>**Method.** Davinci 1.3.1, measured on the engine commit `b9e163bc` (the release's later engine commits change docs, tests, the version and text only, plus a fix: a property-constrained check against the nets of a layer the design does not draw answers instead of stopping the run; no run measured here stopped there), the IHP SG13G2 deck at `835c7f2`, the GF180MCU deck at `89e97ce`; deep (hierarchical) mode, the whole rule deck with the antenna deck (IHP SG13G2: `--table_jobs=12 --max_memory_gb=30 --antenna`; GF180MCU: `--variant=C --offgrid --density --mp=12 --max_memory_gb=10 --antenna`), one run per design. **KLayout 0.30.9**, deep mode, one tool at a time on 12 physical cores, from earlier runs: its time is its **longest deck part** (it runs its main, antenna and, for GF180MCU, density decks as separate parts), its peak memory its largest part's. **Machine:** an x86-64 virtual machine with 24 cores / 48 threads (3 × 8-core Intel Xeon, Skylake class) and 62 GiB of RAM. Davinci ran pinned to **12 physical cores**; 158 of the 159 designs on 12 cores ran in the packed setup: two lanes at the same time on the machine's two 12-core halves (each with its own cores, sharing the memory and the disk), each lane running its designs one after another; the other one alone (`FMD_QNC_merged_aes`). The four largest IHP SG13G2 designs also ran alone on all 48 CPUs (`--thr=48 --table_jobs=24 --max_memory_gb=50`). Peak memory: the whole process tree.</sub>
<!-- END generated:method -->

**Correctness, 1.4.0.** Every rule of the IHP SG13G2 and GF180MCU decks is compared with the reference decks under
KLayout 0.30.9, marker by marker, on full chips and on the decks' test layouts; what still differs, and why, is in
**[docs/KNOWN_DIFFERENCES.md](docs/KNOWN_DIFFERENCES.md)**.

**[docs/RESULTS.md](docs/RESULTS.md)** has the designs KLayout did not finish, the four largest designs on 12 cores
and on 48 CPUs, the photonics and GPU tables, the slower or heavier cases, the report comparisons, and
the whole-deck KLayout 0.30.9 comparison as CSV.

## Install

```bash
git clone https://github.com/IHP-GmbH/davinci.git && cd davinci
./install.sh
```

It asks how to install and shows the plan first; `./install.sh --report` shows what it would do here.
**[docs/INSTALLING.md](docs/INSTALLING.md)** has the three ways, saved answers and rule decks.

## Quick start

**1. Check the example layout** — [`examples/example.gds`](examples/) breaks each of five rules once:

```bash
cd examples
python quick_start.py     # writes drc.lyrdb: one marker under each rule
```

**2. Run a foundry rule deck** (optional):

```bash
source ~/davinci/activate                          # the environment install.sh made
python3 -m pip install "davinci-drc-ihp @ git+https://github.com/IHP-GmbH/davinci_IHP_PDK@v1.4.0"
git clone -b v1.4.0 https://github.com/IHP-GmbH/davinci_IHP_PDK.git ../davinci_IHP_PDK   # its test layouts
davinci-drc-ihp --path=../davinci_IHP_PDK/testing/testcases/unit/metal1.gds --run_dir=drc_ihp
```

It exits with 1: the test layout has violations, and the report lists them. GF180MCU works the
same way (`davinci_gf180`, `davinci-drc-gf180`; the deck is available on request: [open an issue](https://github.com/IHP-GmbH/davinci/issues/new)). A deck checkout installs with `./install_pdk.sh`;
other modes and locations: **[docs/INSTALLING.md](docs/INSTALLING.md)**.

## Check it yourself: one public chip per technology

Both tools used 12 physical cores of a 24-core, 48-thread Xeon Skylake-class VM with
62 GiB RAM. Times are for the whole Davinci deck and the longest KLayout 0.30.9
deck part. Peak memory covers the process tree, taking the largest part for KLayout.

<!-- BEGIN generated:checkit -->
| technology | public layout | KLayout 0.30.9, longest deck part | Davinci 1.3.1, whole deck | faster | less memory | reports |
|---|---|---:|---:|---:|---:|---|
| GF180MCU | `caravel_1800c979` | **19.3 min** · 15.2 GiB | 9.3 min · 9.4 GiB | **2.07×** | 1.61× | differ only on known items: `MIM.3` (of 724 rules compared) |
| IHP SG13G2 | `FMD_QNC_ocdcpro_poc` | **35.7 min** · 18.0 GiB | 3.0 min · 7.1 GiB | **11.7×** | 2.55× | agree on all 629 rules compared |
<!-- END generated:checkit -->

<sub>From the runs described under [Results](#results): Davinci with the commands below, two designs at a time on
separate 12-core halves of the machine; KLayout's number is its longest deck part, one tool at a time. The KLayout
commands below run its whole deck in one go (IHP SG13G2: main and antenna in one invocation; GF180MCU: main, antenna
and density started together), which takes at least as long as its longest part.</sub>

<details>
<summary><b>The commands, to repeat each run</b></summary>

Use the measured engine (`b9e163bc`), IHP deck (`835c7f2`) and GF180MCU deck
(`89e97ce`). Install from those checkouts, with the KLayout 0.30.9 application
on `PATH` and `klayout==0.30.9` for its Python runners. Record the actual
revisions, flags and CPU topology for each run. Start each technology example
from the engine repository root.

Use `lscpu -e=CPU,SOCKET,CORE` and `taskset -pc $$` to select one allowed logical
CPU from each of 12 distinct (socket, core) pairs. The measurement VM used the
even IDs below. Set `CPU_LIST` to the verified list on your machine.

```bash
CPU_LIST=0,2,4,6,8,10,12,14,16,18,20,22  # measurement VM
# Wall time and peak memory of the process tree (systemd, cgroup v2)
peak() {
    systemd-run --user --scope --quiet bash -c '
        "$@"
        rc=$?
        group=$(cut -d: -f3- /proc/self/cgroup)
        if read -r bytes < "/sys/fs/cgroup${group}/memory.peak"; then
            echo "peak memory: $((bytes / 1048576)) MiB"
        fi
        exit "$rc"
    ' _ "$@"
}
```

**IHP SG13G2: `FMD_QNC_ocdcpro_poc`** (IHP's September 2025 open tapeout):

```bash
curl -LO https://raw.githubusercontent.com/IHP-GmbH/TO_Sep2025/main/ocdcpro_poc/design_data/gds/FMD_QNC_ocdcpro_poc.gds.zip
unzip FMD_QNC_ocdcpro_poc.gds.zip && L=$PWD/FMD_QNC_ocdcpro_poc.gds
sha256sum $L     # 5618b766d2c20bce2120f5e7e0b5a1dff080c86d52e0463be600bde354e43493

peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" davinci-drc-ihp --path=$L --run_dir=dv_ihp \
    --run_mode=deep --thr=12 --max_memory_gb=30 --table_jobs=12 --antenna

git clone https://github.com/IHP-GmbH/IHP-Open-PDK.git && git -C IHP-Open-PDK checkout 22f2a25
cd IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/tech/drc
peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" python3 run_drc.py --path=$L --run_dir=kl \
    --run_mode=deep --mp=12 --density_thr=12 --disable_extra_rules --antenna
```

**GF180MCU: `caravel_1800c979`** (`verilogboy`, the open GF180MCU shuttle MPW-0, entry 014). The GF180MCU
decks, Davinci's and the KLayout deck of this timing, are available on request: [open an issue](https://github.com/IHP-GmbH/davinci/issues/new).

Use fresh output directories. Check each tool's exit status and report before
using its timing. A Davinci foundry deck returns 1 for reported violations.
For the KLayout comparison, check the main, antenna and density reports and
their logs for a complete run of each part.

```bash
curl -L 'https://foss-eda-tools.googlesource.com/third_party/shuttle/gf180mcu/mpw-000/slot-014/+/refs/heads/main/tapeout/outputs/gds/caravel_1800c979.gds.gz?format=TEXT' \
    | base64 -d > caravel_1800c979.gds.gz && L=$PWD/caravel_1800c979.gds.gz
sha256sum $L     # 4351f4054db6309672ea25798f289147a20e412d00543d474bf803ae9a012818

peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" davinci-drc-gf180 --path=$L --run_dir=dv_gf180 \
    --run_mode=deep --thr=12 --max_memory_gb=10 --variant=C --offgrid --density --mp=12 --antenna

# the KLayout GF180MCU deck of this timing (gf180mcu_klayout at b6cb652) is available on request
cd gf180mcu_klayout/tech/drc
peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" bash -c '
  out=$(mktemp -d "$PWD/kl_gf180.XXXXXX") || exit 1
  parts=(main antenna density)
  pids=()
  for part in "${parts[@]}"; do
    case "$part" in
      main) flags=(--mp=12 --density_thr=1) ;;
      antenna) flags=(--mp=1 --density_thr=12 --antenna_only) ;;
      density) flags=(--mp=1 --density_thr=12 --density_only) ;;
    esac
    python3 run_drc.py --path="$1" --run_dir="$out/$part" --run_mode=deep --variant=C "${flags[@]}" &
    pids+=("$!")
  done
  result=0
  shopt -s nullglob
  for i in "${!parts[@]}"; do
    part=${parts[i]}
    rc=0
    wait "${pids[i]}" || rc=$?
    suffix=$part
    if [[ $part == main ]]; then suffix=full; fi
    reports=("$out/$part/"*_"$suffix".lyrdb)
    echo "$part exit $rc, reports in $out/$part"
    if (( rc != 0 )); then
      result=$rc
    elif (( ${#reports[@]} != 1 )) || [[ ! -s ${reports[0]} ]]; then
      echo "Missing or ambiguous $part report" >&2
      if (( result == 0 )); then result=1; fi
    fi
  done
  exit "$result"
' _ "$L"
```

**Photonics: the CORNERSTONE SiN 300 nm education kit** (from
[cornerstone-community](https://github.com/cornerstone-uos/cornerstone-community); see that
repository for its licence). The deck, twice: [`phot_deck.py`](examples/photonics/phot_deck.py)
for Davinci, [`phot.drc`](examples/photonics/phot.drc) for KLayout. On 12 cores this run took KLayout 0.30.9
52.2 s and Davinci 1.3.1 9.01 s. The full comparison covers 18 input-file and
layer-pair cases across 16 named designs. [Timings and rule differences](docs/RESULTS.md#photonics-and-quantum-the-photonics-deck-against-klayout)

```bash
curl -L -o SiN300nmEduKit+TyndallPackaging.gds \
    'https://raw.githubusercontent.com/cornerstone-uos/cornerstone-community/main/SiN_300nm/components/SiN300nmEduKit%2BTyndallPackaging.gds'
L=$PWD/SiN300nmEduKit+TyndallPackaging.gds
sha256sum $L     # d41a4ab72b1ffafbb4990b6e37268acadcc1812fdc707bbc5dc35b348e2fa451

peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" python examples/photonics/phot_deck.py \
    --input $L --report dv_phot.lyrdb --la 203/0 --lb 6/0 --threads 12
peak taskset -c "$CPU_LIST" /usr/bin/time -f "wall %e s" klayout -b -r examples/photonics/phot.drc \
    -rd input=$L -rd report=kl_phot.lyrdb -rd la=203/0 -rd lb=6/0 -rd threads=12
```

More designs and the corpus: [testing/performance/README.md](testing/performance/README.md).

</details>

## Usage

A rule deck is a Python script — [`examples/quick_start.py`](examples/quick_start.py):

```python
import davinci
from davinci.report import report

layout = davinci.Layout("example.gds")           # or a .oas file
rep = report("drc.lyrdb", layout, "example run")

m1 = layout.read_layer(8, 0).merged()
via = layout.read_layer(19, 0).merged()

m1.width(0.23).output("M1.1", "Min metal1 width 0.23 um")
m1.space(0.23, davinci.euclidian).output("M1.2", "Min metal1 space 0.23 um")
m1.with_bbox_max(0.0, 0.5).output("M1.4", "Min metal1 island size 0.5 um")
via.enclosed(m1, 0.06).output("V1.3", "Min metal1 enclosure of via 0.06 um")

# booleans compose like any other command: via1 with no metal1 under it
(via - m1).output("V1.1", "Via1 outside metal1")

rep.save()
```

Lengths in **µm**, areas in **µm²**. Each layer is read once per `Layout`. Open `drc.lyrdb` in
KLayout's marker browser. Next: the **[usage guide](docs/USAGE.md)** and the
**[command reference](docs/SYNTAX.md)**.

## More

<details>
<summary><b>The command surface</b></summary>

| Group | Commands |
|---|---|
| **Checks** | `width` `space` `notch` `isolated` `separation`/`sep` `overlap` `enclosing` `enclosed` `ongrid`, and `drc(width == 0.2)` for the other polarities |
| **Check options** | `euclidian` `square` `projection` `angle_limit` `projecting` `whole_edges` `shielded`/`transparent` `without_touching_corners`/`_edges` `negative` `props_eq`/`props_ne`/`props_copy`, the six-way rectangle error filter (which apply depends on the check), and `foreign` as `separation`'s partner |
| **Booleans** | `and_` `not_` `or_` `xor` `andnot` `join`, and the `&` `-` `\|` `+` operators |
| **Sizing & transforms** | `sized` (five corner modes) `smoothed` `rounded_corners` `moved` `rotated` `scaled` `transformed` `snapped` |
| **Row filters** | `with_area` `with_perimeter` `with_bbox_*` `with_holes` `with_area_ratio` `with_bbox_aspect_ratio` `with_relative_height`, each with a `without_*` complement |
| **Shape class** | `rectangles` `squares` `rectilinear` and their `non_*` complements |
| **Relational** | `interacting` `overlapping` `inside` `outside` `covering` `in_`, each with its `not_` complement; `select_` and `split_` forms of the first five; `pull_interacting` `pull_overlapping` `pull_inside` |
| **Row-set algebra** | `if_all` `if_any` `if_none` — whole shapes, not cut pieces |
| **Edges** | `to_edges` `inside_part`/`outside_part` `centers` `start_segments` `end_segments` `extended` `extended_in`/`_out` `intersections` `extent_refs` |
| **Edge pairs** | `polygons` `first_edges` `second_edges` `with_distance` `with_internal_angle` `with_length` |
| **Corners & angles** | `with_angle` (an edge filter *and* a corner filter, by receiver) `corners` |
| **Morphology** | `hulls` `holes` `extents` `middle` |
| **Labels** | `texts` `texts_not`, with `text`/`pattern`/`as_boxes`/`as_dots` |
| **Connectivity** | `connect` `connect_global` `soft_connect` `connect_implicit` `connect_explicit` `extract` `nets` `antenna_check` `evaluate_nets` |
| **Properties** | `evaluate` `selected_if` `split_if` `select_props` `map_props` `remove_props` `merged_props` |
| **Density & fill** | `with_density` `without_density` `fill` `fill_with_left` |
| **Scalars** | `area` `perimeter` `count` `hier_count` `size` `bbox` |

Not implemented, and where semantics differ: [the command reference](docs/SYNTAX.md#18-what-is-not-implemented).

</details>

<details>
<summary><b>Configuration</b></summary>

```python
import davinci

s = davinci.settings
print(s.device)                   # auto -- the default: the GPU only where measured faster
s.threads = 8                     # default None: the engine chooses
s.max_threads = 16                # a ceiling on whatever the engine chooses
s.max_memory_gb = 8               # a ceiling, not a reservation
s.on_degenerate_ring = "error"    # malformed input: "ignore", "warn" (the default) or "error"
```

| setting | values | default |
|---|---|---|
| `device` | `"cpu"` (never opens a device), `"gpu"` (asks for the GPU), `"auto"` (the GPU where measured faster; a CPU run without one) | `"auto"` |
| `gpu` | `"auto"`, `"on"`, `"off"` (opens no device library, whatever `device` says) | `"auto"` |

A setting refuses a value it does not understand. A deck run takes `device` from the runner's `--device` (`"auto"` unless given) and reads `DAVINCI_GPU` from the environment. The settings:
[the settings guide](docs/guide/settings.rst).

</details>

<details>
<summary><b>Hardware: CPU and GPU</b></summary>

Davinci 1.4.0 runs with `settings.device = "auto"` by default: on a machine with a usable OpenCL GPU the
C++ engine sends the work the GPU is measured to do faster to its OpenCL lane and keeps the rest on the CPU;
without one, it is a CPU run. `"cpu"` (`DAVINCI_DEVICE=cpu` for a script, `--device=cpu` for a deck run, or `DAVINCI_GPU=off`) keeps everything on the CPU. On a small design the
GPU's start-up can cost more than it saves.

On two IHP SG13G2 designs on one laptop, a CPU + GPU run of the whole deck was 1.19× and 1.14× as fast as a
CPU-only run (medians of 3), with identical reports:

| design (IHP SG13G2, whole deck) | CPU only | CPU + RTX 5070 | CPU only, control | speed-up vs CPU | control vs CPU | peak memory, CPU / CPU + GPU |
|---|---:|---:|---:|---:|---:|---:|
| `psoc-soc__FMD_QNC_final_layout` | 123.9 s (122.3–128.4) | 104.1 s (100.4–105.1) | 121.6 s (120.1–121.6) | **1.19×** | 1.02× | 7.66 / 8.02 GiB |
| `FMD_QNC_ocdcpro_poc` | 93.4 s (92.6–94.8) | 82.0 s (80.9–86.1) | 93.7 s (92.5–94.0) | **1.14×** | 1.00× | 6.04 / 6.11 GiB |

<sub>**Measurement machine:** Intel Core Ultra 9 275HX (24 cores, no SMT) with an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB),
used through OpenCL; each of the 9 runs per design pinned to 12 of its efficiency cores, with other work running on the laptop; 12 GiB
memory cap per run. Davinci 1.3.1's product code (`b9e163bc`; the release's later commits add the version, the docs
and a fix for a check that stopped on development builds, which neither design reaches), IHP SG13G2 deck `835c7f2`, deep mode,
the whole deck with antenna (`--run_mode=deep --thr=12 --table_jobs=12 --max_memory_gb=10 --antenna`). CPU only:
`DAVINCI_DEVICE=cpu`; CPU + GPU: `DAVINCI_DEVICE=gpu`, after one untimed calibration run
(`DAVINCI_OPENCL_RECALIBRATE=1`); a second CPU-only leg as a control. Each configuration ran three times in rotating order. The table gives the median time and range. Peak memory is the largest process-tree peak of the three runs. The reports are
byte-identical across the 9 runs of each design.</sub>

These measurements cover two IHP designs. Other devices have no published whole-deck measurements for this release.
On one more GPU run of each design the GPU answered 4 one-layer `space` checks and 52 and 76 net joins; no GPU
answer was rejected. The method and the limits: [docs/guide/hardware.rst](docs/guide/hardware.rst).

- **CPU: every command.** The C++ engine answers on the CPU with NumPy;
  `davinci.cpproute.log_summary()` logs how many calls it answered.
- **GPU: optional, through OpenCL.** With `settings.device` `"auto"` or `"gpu"`, the commands run in C++ on the
  host as on a CPU run; eligible work goes to the C++ kernels' **OpenCL** device lane:
  one-layer `space` / `isolated` checks and net extractions, where the machine's cached measurements
  predict a saving. The measured RTX 5070 run produced the same reports as the
  CPU run on both designs above. Space and nets choose among devices with exact
  answers using measured costs, including start-up. The first automatic run of a new engine
  build on a machine with an OpenCL GPU measures it once, in a child process, under a lock in
  the lane's cache folder. `DAVINCI_OPENCL_DEVICE` accepts comma-separated platform:device indices,
  `pci:0000:01:00.0` keys or name substrings such as `5070`. It defaults to
  `settings.gpu_devices`. A single matching device is forced. Choices are cached beside
  binaries in `DAVINCI_OPENCL_CACHE`; empty disables caching and recalibrates each process.
  `DAVINCI_OPENCL_RECALIBRATE=1` remeasures. Without a faster usable device, the operation
  stays on the host; `davinci._kernel.lane_choice()` reports timings and reasons.
- **The machine probe** (`davinci.machine.probe()`) reports CPUs and reachable devices.
  Ordinary helpers use `RLIMIT_AS`. Device-driver helpers use time, process-group,
  crash and output limits so drivers can reserve virtual memory.
- **The installer** detects every GPU, NPU and accelerator with its driver and run-times,
  says which of them this release computes on, and offers only the OpenCL loader, for a
  GPU with its driver; it does not install drivers.

More: [docs/guide/hardware.rst](docs/guide/hardware.rst).

</details>

<details>
<summary><b>Building from source</b></summary>

A C++20 compiler (GCC 11+ or Clang 14+), zlib and Python 3.10+:

```bash
git clone https://github.com/IHP-GmbH/davinci.git && cd davinci
./build.sh                # checks the toolchain, makes .venv, installs the deps, builds, verifies
source .venv/bin/activate
```

Or by hand, inside a virtual environment:

```bash
cd python
pip install .              # the engine, with NumPy
cd ..                      # import davinci from anywhere but python/, which holds the source tree
```

The build targets this machine's CPU; `DAVINCI_MARCH=generic` builds for any x86-64 CPU.
After changing a C++ header or a Cython file, `rm -rf build davinci/_core.cpp davinci/_kernel.cpp`
(or `./build.sh --skip-deps`). `DAVINCI_BUILD_JOBS=4` lowers the compiler count;
per-compiler memory is not measured.
GPU builds and troubleshooting: **[docs/BUILDING.md](docs/BUILDING.md)**.

</details>

<details>
<summary><b>Testing</b></summary>

```bash
pytest testing -n auto                           # local CPU correctness run
pytest testing --performance --perf-group=core   # one benchmark group (most need the corpus)
```

The suite makes its own fixture layouts; CI runs it and fails on any skip.
More: **[testing/README.md](testing/README.md)** and
**[testing/performance/README.md](testing/performance/README.md)**.

</details>

<details>
<summary><b>Repository layout</b></summary>

```text
src/
  core/                 C++ IO and hierarchy core (davinci._core); headers beside sources
  kernel/               C++ geometry kernel (davinci._kernel): booleans, sizing, edges,
                        distance checks, nets and hierarchical drivers; headers beside sources
    tests/              C++ test harnesses
  tools/                davinci-lyrdb2layout
  third_party/
    clipper2/           vendored Clipper2, local patches and BSL-1.0 licence
NOTICE                  the engine's licence notice and the third-party notice (Clipper2 2.0.1
                        with local patches 0001-0016); full texts in LICENSE
                        and src/third_party/clipper2/LICENSE
python/davinci/         the installable package
  _core.pyx  _kernel*.pyx  Cython bindings of the two C++ extensions (_kernel.pyx plus
                        its _kernel_<part>.pyx parts and included .pxi bindings)
  layer.py  layout.py     the user-facing objects
  checks.py  selects.py   checks, row filters and relational selectors
  builders.py             booleans, sizing, transforms, edge construction
  connectivity.py         nets, antenna, soft connections
  density.py              the tiled density scan
  cpproute.py  _cpp*.py   the command bodies over the C++ kernel
  writer/                 OASIS output and .lyrdb calibration
examples/               the quick start: example.gds and quick_start.py
docs/                   the Sphinx site, the Markdown guides, and the results table
testing/                the test tree (see testing/README.md)
install.sh  install_pdk.sh  build.sh   install Davinci, add a rule deck, build for development
```

</details>

## Documentation

| page | what it holds |
|---|---|
| **[Sphinx site](docs/index.rst)** | Getting started, the user guide with runnable examples, one page per command family, internals, API ([build it](docs/BUILDING.md#10-building-the-documentation)) |
| **[docs/SYNTAX.md](docs/SYNTAX.md)** | The command reference — the commands, what each answers, and its options |
| **[docs/USAGE.md](docs/USAGE.md)** | The guide — layouts, layers, reports, settings, the memory lifecycle |
| **[docs/INSTALLING.md](docs/INSTALLING.md)** | `install.sh` and `install_pdk.sh`: the three ways to install, saved answers, rule decks |
| **[docs/BUILDING.md](docs/BUILDING.md)** | Building from source, GPU builds, the docs build, troubleshooting |
| **[docs/TOOLS.md](docs/TOOLS.md)** | Command-line tools: `davinci-lyrdb2layout` and the corpus fetchers |
| **[docs/RESULTS.md](docs/RESULTS.md)** | The results against KLayout: per PDK, per design (CSV) |
| **[docs/KNOWN_DIFFERENCES.md](docs/KNOWN_DIFFERENCES.md)** | What still differs from KLayout 0.30.9, and why, with the ids the tests name |
| **[testing/README.md](testing/README.md)** | The test tree, how the tests are written, and the deck results |

## Contributing

Contributions are welcome — start with **[CONTRIBUTING.md](CONTRIBUTING.md)**. Questions and bug reports:
[GitHub Issues](https://github.com/IHP-GmbH/davinci/issues); security reports: [SECURITY.md](SECURITY.md).
Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md); to cite Davinci: [CITATION.cff](CITATION.cff).

<details>
<summary><b>The engine's rules</b></summary>

| rule | in one line |
|---|---|
| **Integer coordinates, exact decisions** | the checks decide in integer arithmetic; a float only where measured necessary, rounded once; overflow raises |
| **Python is the interface** | data and execution live in C++: no new Python loops over shapes, cells or report items |
| **Keep the hierarchy where it pays; refuse rather than guess** | the router picks hierarchy or flat per layer; a command that cannot answer refuses by name |
| **Memory is returned** | not merely freed |
| **A test asserts a property** | not a snapshot; a passing suite is not coverage |

</details>

Before opening a pull request, in the development environment:

```bash
pytest testing -n auto
flake8 python/davinci testing examples
```

## Partnership

Davinci was developed in a partnership between [IHP](https://www.ihp-microelectronics.com) and
[Mabrains](https://mabrains.com), with funding from IHP. Its authors, the Davinci Authors, are listed in
[AUTHORS.md](AUTHORS.md).

## License

**GPL-3.0-or-later** — see [LICENSE](LICENSE). The vendored Clipper2 under
`src/third_party/clipper2` is under the Boost Software License 1.0; its text is in
[`clipper2/LICENSE`](src/third_party/clipper2/LICENSE), and [NOTICE](NOTICE) lists it.
