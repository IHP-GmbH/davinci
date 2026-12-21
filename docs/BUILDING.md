# Building Davinci from source

Davinci is C++20 under two Cython extensions — `davinci._core`, the IO and hierarchy
core (`src/core/`), and `davinci._kernel`, the C++ geometry: booleans, sizing,
edges, distance checks, nets and the hierarchical drivers (`src/kernel/`, over a vendored
Clipper2) — plus one program, `davinci-lyrdb2layout`. There is no
pure-Python fallback — `import davinci` needs the compiled modules. To *use* Davinci,
`install.sh` installs a prebuilt wheel from a release bundle, or builds it for you
([INSTALLING.md](INSTALLING.md)); this page is for building it yourself, for
development. It is the short form of the Sphinx page `docs/building.rst`, which is the
fuller text.

**[Back to the README](../README.md)** · **[Usage guide](USAGE.md)** · **[Contributing](../CONTRIBUTING.md)**

---

## 1. What you need

| | Minimum | Notes |
|---|---|---|
| Python | 3.10 | Development happens on 3.14 |
| C++ compiler | GCC 11+ / Clang 14+ | C++20 with OpenMP; `<concepts>`, `<span>`, designated initialisers |
| zlib headers | any | Compressed layouts are read through zlib (Debian/Ubuntu: `zlib1g-dev`) |
| `numpy` | 1.24 | **Required at runtime** — a layer's columns are handed out as NumPy arrays when you read them |
| `Cython` | 3.0 | Build-time only |
| `setuptools` | 77 | Build-time only (the SPDX `license` string in `pyproject.toml`) |
| OpenCL loader | optional, at run time | Only for a GPU run: the C++ kernels reach the GPU through OpenCL (`libOpenCL.so.1`) |

`python/pyproject.toml` declares NumPy as the only runtime dependency.
The geometry kernels run in C++. Some Python adapters read or convert whole
columns between commands, even when the deck passes only handles. For example,
converting edge pairs to polygons checks coordinate bounds before narrowing them.

Check your toolchain before you start:

```bash
c++ --version                     # must support -std=c++20
python -c "import sys; print(sys.version)"
```

## 2. The build

### One command

```bash
git clone https://github.com/IHP-GmbH/davinci.git
cd davinci
./build.sh
```

That is the whole build. `build.sh` works in six steps, stops at the first failure and
names it, and echoes every command it runs:

1. **toolchain** — a C++20 compiler with OpenMP, zlib headers, Python 3.10+;
2. **venv** — `./.venv` is created if absent, reused if present, removed only by `--fresh`;
3. **packages** — `requirements-test.txt`, then `pip check`. This is a development
   environment; for the package alone see [below](#installing-the-package-alone);
4. **clean** — `python/build`, `python/davinci/_core.cpp` and
   `python/davinci/_kernel.cpp` go, always (§3);
5. **build** — `pip install python/ --no-build-isolation` compiles both extensions and
   `davinci-lyrdb2layout` — every translation unit, on all CPUs but one — and installs them;
6. **verify** — from a neutral directory: `davinci` imports from the venv and the tool
   is in its `bin/`.

| option | effect |
|---|---|
| `--venv DIR` | build into `DIR` instead of `./.venv`; an existing venv is reused |
| `--python EXE` | the interpreter the venv is made from (default `python3`; 3.10 or newer) |
| `--coverage` | a local coverage build (not run in CI); it uses the same venv unless `--venv` is given — see §6 |
| `--fresh` | delete the venv first; the only way the script ever removes one |
| `--skip-deps` | leave the venv's packages alone; rebuild and reinstall davinci only |
| `--test` | run the CPU correctness tests in parallel (`pytest testing -n auto`) at the end |
| `-h`, `--help` | print the options and exit |

Then activate the environment, or call its binaries by path:

```bash
source .venv/bin/activate
python -c "import davinci; print(davinci.__version__)"
command -v davinci-lyrdb2layout
davinci-lyrdb2layout --help
```

The converter's `--help` prints usage to stdout and exits with status 0. To exercise the
converter, run the report-to-layout example in section 8.

Rebuild with `./build.sh --skip-deps` when only Davinci changed.

### By hand

Everything the script does, as the commands it runs:

```bash
python3 -m venv .venv && source .venv/bin/activate

# Runtime + build + test + lint, in one file. The build tools are in
# here rather than left to pyproject because --no-build-isolation means
# pip will NOT supply them; see below.
pip install -r requirements-test.txt

cd python
rm -rf build davinci/_core.cpp davinci/_kernel.cpp    # ← ALWAYS. See §3.
pip install . --no-build-isolation
```

That also compiles `davinci-lyrdb2layout` and puts it in the environment's `bin/`, so it
is on `PATH` with the venv active. It is a separate compile, from its own source list in
`python/_toolbuild.py`; see [Tools](TOOLS.md).

### Installing the package alone

To install the package alone, without the development tools, let pip supply the build
tools itself (no `--no-build-isolation`). In a virtual environment (a system Python on
Debian or Ubuntu refuses `pip install` outright), from `python/`:

```bash
python3 -m venv ~/davinci-venv && source ~/davinci-venv/bin/activate
pip install .              # the engine, with numpy
```

### Every CPU but one

Every compile — each extension's translation units and the tool's — runs in parallel on
**all CPUs but one**. `default_jobs()` in `python/_toolbuild.py` is the one place the
number is decided: the process's own CPU count minus one, never below 1, read from the
process's affinity mask (`os.process_cpu_count` on Python 3.13+, `os.sched_getaffinity`
on Linux before that) so a container or a `taskset` builds on the CPUs it was actually
given.

**Many CPUs and little memory:** per-compiler memory is not
measured. If a compiler is killed for memory (`Killed signal terminated program
cc1plus`, or a build stops without a compiler error), reduce concurrent
compilation with `DAVINCI_BUILD_JOBS`:

```bash
DAVINCI_BUILD_JOBS=4 pip install .          # or: DAVINCI_BUILD_JOBS=4 ./build.sh
```

setuptools' own `--parallel` option could not do this: it fans out across *extensions*,
one thread per `Extension`, so with two extensions it would compile at most two sources
at once. `build_ext.build_extensions` in `setup.py` instead collects every translation
unit of both extensions and of the tool into **one** thread pool, the largest source
first, and links once the pool is done. Since 1.4.0 `davinci._kernel` is compiled from
`_kernel.pyx` and every `_kernel_<part>.pyx` beside it: each part is its own Cython
module and generated C++ unit, and all are linked into `_kernel`'s one shared object
(`davinci/_kernelparts.py` imports them; `davinci._kernel` re-exports every name).
Cython runs on every `.pyx` at once (one forked
process per module) and writes the generated C++ under `python/build/cython/`. Every
build is `-O3 -g0` with the target's `-march`: no debug information.

### For this CPU, or for any CPU

A build from source is compiled **for the CPU it runs on** (`-march=native`): both
extensions and the tool. Such a build runs only on a CPU with the same instructions, so
build **generic** for anything that leaves the machine — a wheel, a container image, a
shared install:

```bash
DAVINCI_MARCH=generic pip install .        # -march=x86-64 -mtune=generic
DAVINCI_MARCH=x86-64-v3 pip install .      # or any -march name
```

`DAVINCI_MARCH` is `native` when unset. The flag comes after any `CFLAGS` / `CXXFLAGS`,
so it decides. The reports do not depend on it: every source compiles with
`-ffp-contract=off`, so no multiply-add is fused on a CPU that has the instruction.
A build tree left by a build with other flags is rebuilt whole.

### The tuned build

`DAVINCI_TUNE=1` (`./install.sh --tune`) asks for a **tuned** build. It is off by
default -- the default build is the one the published results measured -- and becomes the default only
once measured faster with the same answers. It reads the machine and adds:

| what | flags | detected from |
|---|---|---|
| this CPU, by name | `-march=NAME -mtune=NAME` in place of `-march=native` | the compiler's own report for `native` (GCC); on a hybrid CPU "native" also carries the core the compiler happens to run on, so two compiles of one unit could differ |
| direct calls inside an extension | `-fno-semantic-interposition -fno-plt`, links `-Wl,-O1 -Wl,-Bsymbolic-functions` | -- |
| libm without errno | `-fno-math-errno` | -- (the engine reads `errno` only after `strtod` and system calls) |
| link-time optimisation | `-flto`, links `-flto=N -fuse-linker-plugin` | GCC only; N per link MEASURED on this machine: `install.sh --tune` reads its record of an earlier tuned build's LTO memory (`installer/ltomem.py`, `~/.cache/davinci/machine/lto-memory.json`) -- the whole-program steps' peak and one job's peak -- and runs as many jobs as the memory available now carries, at most every usable CPU; the machine's first tuned build runs every usable CPU and is measured. Without the installer, every usable CPU. No size or limit is assumed |

```bash
DAVINCI_TUNE=1 pip install . --no-build-isolation          # tuned, for this machine
DAVINCI_TUNE=1 DAVINCI_LTO_JOBS=0 pip install . ...         # tuned without LTO
DAVINCI_TUNE=1 DAVINCI_LTO_JOBS=4 pip install . ...         # 4 LTO jobs per link
```

What stays: `-O3 -g0`, `-ffp-contract=off` on every unit, `-fwrapv` on the distance
kernels; never `-ffast-math` or `-Ofast`. `DAVINCI_MARCH=generic` (or a name) is kept as
given. The build log names what was detected (`davinci: tuned build: ...`), and the
installer prints the LTO measurement (`lto  measured ...`); `python3 installer/ltomem.py show`
prints this machine's record.

### The requirement files

| file | holds |
|---|---|
| `python/pyproject.toml` | the package's authoritative metadata: name, version, `numpy` as the only runtime dependency, and the build-system table |
| `requirements.txt` | what the development environment runs with, as lower bounds: numpy |
| `requirements-test.txt` | the above, plus Cython/setuptools/wheel to build, pytest and its plugins, the `klayout` wheel (pinned), `gdstk`, flake8, coverage, and the documentation tools |

`numpy` is the only Python runtime dependency. Hierarchy depth, the on-demand
CSR cell graph and connected-component labelling are implemented in C++.

`--no-build-isolation` means pip will **not** supply the build tools, so
`requirements-test.txt` has to — that is why Cython, setuptools and wheel are listed
there rather than left to `pyproject.toml`'s build-system table.

> Neither extension compiles against the NumPy C API: no Cython module (`_core.pyx`,
> `_kernel.pyx` and its `_kernel_<part>.pyx` parts) `cimport`s numpy; they only `import` it, and `include_dirs` names
> the engine's headers (and Clipper2's) alone. So the extensions have no direct NumPy
> C-ABI version dependency; diagnose an import failure from its traceback and the
> installed package versions.

Verify:

```bash
cd ..                             # anywhere but python/
python -c "import davinci; print(davinci.__version__)"
```

> Run that from **outside** `python/`. Importing from inside the source directory picks
> up the source tree rather than the installed package, which hides a broken install
> until much later — the symptom is `ModuleNotFoundError: davinci._core`.

## 3. ⚠️ Always clean first

**`rm -rf build davinci/_core.cpp davinci/_kernel.cpp` before every build.** (Since
1.4.0 Cython writes its output under `build/cython/`, so `rm -rf build` alone clears it;
the two file names are for a tree built by an earlier version.) This is not superstition:

- **setuptools does not track headers.** Change a `.hpp` and it sees nothing to do, so
  the old object files are reused and your fix appears to have no effect.
- **Cython regenerates its C++ (under `build/cython/`) on *timestamp*, not on content or
  directives.** A `.pyx` edit that does not move the clock forward is silently ignored.
- **Two environments can share `python/build/`.** A tree left by a different interpreter
  or a different flag set is reused without complaint — a coverage build reusing an
  `-O3` tree measures nothing.

Each of those has cost real debugging time. The clean step costs a rebuild. `build.sh`
does it for you, before and after every build, for both generated extension sources.

## 4. Editable / development installs

`./build.sh --skip-deps` skips the dependency installation but still cleans and rebuilds
the extensions and the tool. A direct `pip install . --no-build-isolation` from `python/`
may reuse current build artifacts, which is quicker for a pure `.py` edit; clean first
after any C++ or Cython change:

```bash
./build.sh --skip-deps                       # clean rebuild, packages untouched
cd python && pip install . --no-build-isolation   # by hand; may reuse build/
```

**Never copy files into `site-packages` by hand.** A manual `cp` can leave a mixed
package — new Python beside a stale extension — and every test result after that is a
lie. Reinstall instead; it is quick.

A C++ or `.pyx` change requires the full clean ritual from §2.

## 5. GPU support

Building the package needs no GPU compiler or device. Where the machine has the CUDA
toolkit's `nvcc` and a CUDA card, the build also compiles the device lane's kernels for
that card (the CUDA routes, below); on an eligible GPU run the OpenCL runtime builds its
program or loads a matching cached binary.
The hardware guide gives the whole-deck measurements. [Hardware](guide/hardware.rst)

```python
import davinci
davinci.settings.device = "auto"       # the default; or "cpu", or "gpu"
davinci.settings.gpu = "auto"          # the default; "off" keeps every command on the host
```

By default (`device = "auto"`, `gpu = "auto"`) a run uses the machine's OpenCL GPU
and the CPU together, with the same answers either way. Every command answers on the
host, as on a CPU run, except the work the C++ kernels' OpenCL device lane takes, each
call where the machine's cached measurements give the device the call
(`settings.gpu_distance_min_edges` is an optional restriction):

- every distance check: the one-layer `space` and `isolated`, the two-layer `separation`,
  `enclosing`, `overlap` and `enclosed` (flat, and the deep `enclosed` pass), a polygon's
  own `width` and `notch`, and each of them under `props_eq` / `props_ne` between `nets`
  answers;
- a net extraction's joins, where the device path holds no more host memory than the
  host join (at the same speed a run may not hold more memory);
- the merges' box clusters and coalesced-rectangle unions, where the process already
  holds the device lane;
- `interacting` / `not_interacting` (counted or not) between two merged polygon layers
  without holes, of at least 16,384 polygons together, where the device path holds no
  more host memory than the CPU's relation: the polygon pairs that share a point are the
  net extraction's device join, counted per receiver polygon.

Every device path is exact -- the host re-derives every device row with the CPU's rules --
so the lane takes its work even where it is not faster.
The measurements are per engine build: the first run of a new build on a machine with an
OpenCL GPU measures it once, in a child process of its own (a few seconds; the run's own
processes never open the driver to measure), and every later run reads them;
`DAVINCI_OPENCL_RECALIBRATE=1` measures again. `install.sh` measures at the end of an
install and records each OpenCL device's launch facts (compute units, work-group and
local-memory limits, vector widths, NVIDIA compute capability) in `machine-profile.json`;
the lane sizes its work-groups from the device. On a machine without a usable OpenCL GPU
an `"auto"` run is a CPU run. `device = "gpu"`
(or `gpu = "on"`) asks for the device: every eligible distance check and net join goes
to it, whatever the measured costs predict; where the OpenCL lane is unavailable the run
computes on the CPU and says so once in the log — install or repair the OpenCL loader
and the GPU driver. The processes of a run share a card (a slot each, as many as the
machine has threads), its memory divided among the live holders. `device = "cpu"` or `gpu = "off"` (`DAVINCI_GPU=off`) keeps every
command on the host and opens no device library; the tests and CI name their path that
way (`off` for the CPU path, `on` for the GPU path).

**The word is `"gpu"`, and `"cuda"` is refused** — that name belongs to one vendor's
backend, and this is the API a deck writes against. Which backend reaches the GPU is the
compute route's business, below.

### The compute routes

The device lane reaches a device by one of these routes; every one answers the CPU
kernels' rows exactly:

| route | `DAVINCI_GPU_ROUTE` | what runs |
|---|---|---|
| 1 | `opencl` | the OpenCL C kernels on a GPU, built by its OpenCL driver at run time |
| 2 | `cuda` | the same kernels on a CUDA card, compiled by the build; buffers in the card's memory |
| 3 | `cuda-uvm` | the same kernels on unified memory (one address space; `DAVINCI_CUDA_UVM_FORM` picks how it is placed, below); only where the build built it, on a card that reads pageable host memory (HMM) |
| 4 | `tandem` | the CPU pipeline and the device on one distance check at once, the work split by their measured costs |
| 5 | `opencl-cpu` | the OpenCL C kernels on a CPU OpenCL device (PoCL) |
| 6 | `cpu` | the native C++ kernels alone (no device library is opened) |

Unset (or `auto`), every route the machine offers is measured once per engine build and
each operation takes the fastest exact one; a list (`DAVINCI_GPU_ROUTE=cuda,tandem`)
narrows the offer. The tandem runs only where it is named. An automatic run takes, among the
routes to one card, the one whose process holds the least host memory unless a heavier route
is at least 1.5x faster on the call (the optimization curve; the CUDA route with the data on
the card is the lightest: one library, while OpenCL loads the loader, every installed vendor's
implementation and the program's just-in-time compiler, about 0.2 GiB);
it keeps one route per card unless another saves a third more, and one process of a run holds
a card at a time, whatever route reaches it. `settings.max_gpu_memory_gb` bounds the device
memory the lane holds.

**The merges' device work** runs wherever the process already holds the device lane (no
device is opened for it), and where `DAVINCI_GPU_ROUTE` names it (these names do not
narrow the routes): `clusters` labels a merge's touching boxes on the device (from
65,536 boxes; each box gets the smallest index of its cluster, so the labels are the CPU's),
`union` unions a coalesced cluster of rectangles on its compressed grid and answers where
the CPU's union is canonical (one ring, or one ring and one hole, nothing touching at a
point), `merges` names both. Both are exact (`python -m testing.gpu_checks merges` times a
merge alone).

**The CUDA routes are compiled by the build, for this machine's cards.** Before it
compiles anything, `python/_cudabuild.py` looks for `nvcc` (`DAVINCI_NVCC`, else
`CUDA_HOME`, `CUDA_PATH`, `/usr/local/cuda`, then `PATH`) and the cards' compute
capabilities (`DAVINCI_CUDA_ARCH`, e.g. `sm_90,sm_120`, for a build on a machine without
the card; else every card `nvidia-smi` lists; else `nvcc -arch=native`). With both, the
lane's two programs — its OpenCL C source after the prelude
`src/kernel/checks/lane/cuda_prelude.cuh`, every function marked a device function — are
compiled with `--fmad=false` for each card's exact architecture, as the costliest jobs of
the build's compile pool, into `lane-cuda-<hash>.fatbin` beside the extension; the run
time loads them through the CUDA driver (`libcuda.so.1`, opened at run time). The
package's `cuda-routes.txt` records the decision, one line: built for which cards by
which `nvcc`, or why not. A compiled program is kept in `DAVINCI_CUDA_BUILD_CACHE` (else
`$XDG_CACHE_HOME/davinci/cuda-build`, else `~/.cache/davinci/cuda-build`), keyed by its
source, the compiler's version, the cards and the options, so a rebuild with unchanged
kernels does not run `nvcc`. A machine without the toolkit or a card builds without the
CUDA routes; a compiler that refuses the kernels fails the build.

**Route 3 (CUDA with unified memory, `nvidia_uvm`) is a build decision of its own**, the
record's second line: `route 3 (cuda-uvm, unified memory): built: ...` or `... not built:
<reason>`. It runs the same programs as route 2 (one fatbin per program, named by its
source, loaded by either route), so the build builds it where those programs were compiled
for a card that can run it: a child interpreter asks the CUDA driver (`libcuda.so.1`,
through ctypes; the build process never initialises CUDA) for each card's managed memory,
concurrent managed access and pageable memory access (HMM: the card reads the host's own
memory), and which of `cuMemAdvise` / `cuMemPrefetchAsync` (or their `_v2` forms) the driver
exports; when no card qualifies, the `nvidia_uvm` module's state (not loaded, or
`uvm_disable_hmm`) is named in the reason. `DAVINCI_CUDA_UVM=1` builds it without asking (a
build for another machine), `0` never. The run time checks the same facts on the machine it
runs on, binds the unified-memory entry points optionally (an older driver still runs route
2), and where route 3 is not offered says why in the lane's choice report (`cuda-uvm: not
offered: <reason>`).

Route 3 places its memory in one of these forms; the kernels and the answers are the same in
every form. Unset (or `auto`), route 3 offers `advised` and `staged` on each card, and `mapped` and
`system` too on ATS hardware (a card that reads host memory through the host's own page tables, such as
NVLink-C2C), each a device of its own that the lane measures like any route; `DAVINCI_CUDA_UVM_FORM=<form>`
offers that form alone on any card that has it (`managed`, the first form, only when named):

| form | buffers | transfers |
|---|---|---|
| `managed` | managed memory, no hints (route 3 as first built) | the lane's staged copies |
| `staged` | managed; working buffers preferred on the card and prefetched there before a copy, fill or kernel; staging halves preferred on the host, mapped for the card | the lane's staged copies |
| `advised` | managed, placed as `staged` | in place: the range the host maps is prefetched to the host first, the host writes the inputs into it and they are prefetched to the card before the kernel; outputs prefetched to the host before the host reads them in place; only the range a map took goes back to the card; no pinned halves |
| `mapped` | managed, placed; a buffer the host writes (an input) stays in host memory, mapped for the card | in place, as `advised`; the card reads the inputs over the bus where they lie (zero-copy on managed memory) |
| `system` | the host's own pageable memory (HMM zero-copy), no managed allocation | in place; the card reads and writes the host's pages |

Each form is part of the device's identity and name (`[unified memory: advised]`), so each
is calibrated on its own; `auto` takes route 3, and which form, only where the calibration
measures it the better route (exact, not a minute slower on a full chip, within the memory budget).

### The GPU checks

An answer must not depend on the device. Two checks show it on a machine with an OpenCL
GPU. They are run by hand, from the repository root with the environment's interpreter —
**CI does not run them** (its runners have no GPU):

```bash
python -m testing.gpu_checks                          # both: gpuprobe, then unitsgpu-full
python -m testing.gpu_checks gpuprobe                 # or one of them
python -m testing.gpu_checks --log-dir DIR --opencl-device 5070
python -m testing.gpu_checks unitsgpu-full --route cuda   # the whole suite on the CUDA route
python -m testing.gpu_checks routes                   # every route measured, the choice printed
python -m testing.gpu_checks distance                 # two-layer and own-polygon checks: CPU vs lane
python -m testing.gpu_checks nets                     # net-constrained checks, net extraction: CPU vs lane
python -m testing.gpu_checks profile --deck DIR --design PATH [--design-args=--mp=4] [--arms off,auto]
                                                      # a deck run per gpu switch: per-command seconds, the lane's share
```

`profile` runs the deck's `run_drc.py` on the design once per arm with `DAVINCI_COMMAND_PROFILE=1`
(every outermost routed command logs a `[CMD]` line: its seconds and the lane counters it moved)
and prints the longest commands of the last arm with every arm's calls and seconds beside them,
then each arm's totals: where a whole run's time goes, and what the device took of it.

They print what the build decided about the CUDA routes first. `--route` (`opencl`, the
default, `cuda` or `cuda-uvm`, or a device-work name such as `relations` that names that
work for the lane beside every route) names the route a `--device=gpu` run reaches the GPU by,
and `routes` (run only when named) measures every route the machine offers on the lane's
calibration workloads and prints the lane's choice report: per operation, each route's
seconds against the CPU kernels' and the one `"auto"` takes. `testing/gpu/test_routes.py`
holds each route's answers to the CPU's, row for row.

| check | what it asserts |
|---|---|
| `gpuprobe` | One test (`testing/gpu/test_device_probe.py`), alone and first: the C++ route's OpenCL lane, set up on the GPU, takes one distance check end to end — the edges uploaded, the kernels run, the rows read back — and answers it itself (no check declined, no subject handed back to the CPU, no failed read-back, no rejected answer), with exactly the CPU kernels' rows. A failed probe means the GPU is not working, and no device test runs. |
| `unitsgpu-full` | The whole suite on the GPU: `testing/unit`, `testing/tools` and `testing/gpu` with `--device=gpu -n auto`. A `--device=gpu` run sets the lane up on one GPU without the speed test a production run makes, so every distance check and net join the lane can take is answered by the GPU and held to the suite's stored answers. `testing/gpu/` adds what re-running cannot show: that the lane took the work it should and nothing else (its call counts) and that its answers equal the CPU's exactly. Every test is traced for the lane's work (`testing/_devicetrace.py`), and a device answer that fails the host's validation fails the test. |

Each check runs in its own process group under a wall-clock and a memory cap
(`--probe-cap-s`, `--probe-cap-gb`, `--suite-cap-s`, `--suite-cap-gb`; by default 180 s and
4 GiB for the probe, 3600 s and 14 GiB for the suite; the memory is the group's
proportional set size, a page the workers share counted once, or its RSS with
`--mem-mode rss`), and writes its log to `--log-dir` (a
new folder under the system temp otherwise). The summary gives `PASS`, `FAIL` or `SKIP`
for each check, with the pytest counts and the lane's totals — calls answered, checks
declined, rejected answers — and the exit status: 0 when every check passed, 1 when one
failed, 3 when one was skipped. A machine with no OpenCL GPU gets `SKIP` with the reason,
never a pass.

The GPU is `--opencl-device` (or `DAVINCI_OPENCL_DEVICE`: a PCI address, OpenCL
`platform:device` indices or part of the device's name), else the first GPU the machine
probe lists, a discrete GPU before an integrated one; a selector that names no device
fails `gpuprobe`. A GPU run starts at most four test workers, each with its own OpenCL
context. `pytest testing --device=gpu` runs the same tests without the caps or the
summary.

## 6. A local coverage build

A local coverage build (not run in CI). The native half needs instrumentation, which is
a different set of compiler flags, so keep it apart from a normal build:
`build.sh --coverage` uses the same venv unless `--venv` is given.

```bash
./build.sh --coverage --venv .venv-cov       # or, by hand, from python/:
DAVINCI_COVERAGE=1 pip install . --no-build-isolation
```

This builds `-O0 -g --coverage` with Cython line tracing; `davinci._kernel` and the
tool are built with the same flags. It is for coverage and debugging **only**: any timing
taken from it measures the instrumentation, not the engine.

## 7. Running the tests

```bash
pytest testing -n auto                             # local CPU correctness run
pytest testing/unit -q                             # correctness only, in one process
pytest testing --device=gpu                        # optional: the same tests, on a GPU
pytest testing --performance --perf-group=core     # the core benchmark group
```

CI runs the CPU correctness selection with its own worker budget, requires
zero skips and checks a minimum test count. Use `--performance` to add all
benchmarks or `--perf-group PATH` for a selected group.

The suite writes its own GDS and OASIS fixtures into a temp directory, so it runs
anywhere. Only the performance tree wants real layouts, and it *skips* — naming the path
it looked in — rather than failing when they are absent. A correctness run reports zero
skipped tests: the device-only tests are deselected rather than skipped when no device is
asked for. Counts, budgets and what each directory is for:
**[testing/README.md](../testing/README.md)**.

## 8. The command-line tool

`davinci-lyrdb2layout` turns a marker database back into a layout without holding either
in memory at once:

```
davinci-lyrdb2layout --report <x.lyrdb> --layout <original> --out <res.gds|res.oas>
                     [--format gds|oasis] [--layer-offset N] [--cell-prefix S]
                     [--jobs N] [--quiet] [--allow-empty]
```

`--format` wins; without it the suffix decides, and GDS is the default for a name that
says nothing. Every option is in [TOOLS.md](TOOLS.md).

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| A compiler is killed (`Killed signal terminated program cc1plus`) or the build stops with no compiler error | Concurrent compiles can exceed available memory; per-compiler memory is not measured | `DAVINCI_BUILD_JOBS=4 pip install .` (any count that fits the memory) |
| `error: externally-managed-environment` from `pip install .` | The system Python refuses installs (PEP 668: Debian, Ubuntu 23.04+) | Install into a virtual environment: `python3 -m venv .venv && source .venv/bin/activate` first |
| Edits have no effect | Stale `build/`, `_core.cpp` or `_kernel.cpp` | `rm -rf build davinci/_core.cpp davinci/_kernel.cpp`, rebuild — `build.sh` does this every time for both generated sources |
| `build.sh`: *the compiler cannot build a C++20 program with OpenMP and zlib* | Missing compiler, `libgomp` or zlib headers | Debian/Ubuntu: `apt install g++ zlib1g-dev` |
| `ImportError` / segfault at import | A mixed package: Python from one build beside an extension from another | Clean rebuild and reinstall; never copy files into `site-packages` |
| `ModuleNotFoundError: davinci._core` | Importing from inside `python/` | `cd` somewhere else first |
| `error: ... requires C++20` | Compiler too old | GCC 11+ / Clang 14+ |
| A `device = "gpu"` run warns *the OpenCL device lane is off (...): the C++ route computes on the host* | No OpenCL GPU, or no OpenCL loader or driver. Setting the device checks only the word | Install or repair the OpenCL loader and the GPU driver (`install.sh` offers the loader) |
| `settings.device = "cuda"` raises `ValueError` | The API's word is `"gpu"` | Use `"gpu"` |
| A command raises `NotImplementedError` on a hierarchical receiver | The native form does not support that receiver or placement | Read the named limitation; an explicit `flatten()` can help commands that support a flat receiver. Changing `flat_ratio_force_flattening` does not add a missing native form — see [SYNTAX.md](SYNTAX.md#geometry-placement-and-execution) |
| Perf numbers moving run to run | Concurrent load, cache state and available memory affect a run | Measure on a quiet machine and repeat the run |

Still stuck? Open an issue with your compiler version, `pip list`, and the full build log
— the first failing compiler error is the one that matters, not the last.

## 10. Building the documentation

The full documentation is the Sphinx site under [`docs/`](index.rst), a Read the Docs
project (`.readthedocs.yaml` at the root) that CI builds with warnings as errors whenever
its sources change (the docstrings included; an unchanged site is not rebuilt). Until the
site is hosted, build it locally. Build both extensions from the revision you
want to document. Sphinx prints the imported package version and the resolved paths of the
package and both extensions before autodoc runs. It requires the checkout's
version and both extensions in the imported package directory. If the
installation records a VCS commit in `direct_url.json`, Sphinx also checks
it against the checkout's HEAD. A wheel can omit that revision. CI verifies
the wheel digest and checkout source fingerprint before installing it.

For a deliberate preview, set `DAVINCI_DOCS_ALLOW_BUILD_MISMATCH=1` on the
Sphinx command. A mismatch then prints a warning and the site displays the
checkout's version. The package and both extensions must still import.

```bash
pip install -r requirements-test.txt          # sphinx and the theme are in the docs section
python -m sphinx -W -n -b html docs docs/_build/html
xdg-open docs/_build/html/index.html
```

The doctest builder runs doctest and testcode blocks. Unit tests separately execute or
compile ordinary Python examples. Run `sphinx-build -b doctest` from a directory
holding the fixture layouts they open (`demo.gds`, `demo.oas`, `flat.gds`, `merge.gds`).
`docs/fixtures/make_doc_fixtures.py` writes them (it needs the `klayout` wheel, which
`requirements-test.txt` installs):

```bash
mkdir -p /tmp/dvdocs && python docs/fixtures/make_doc_fixtures.py /tmp/dvdocs
cd /tmp/dvdocs && python -m sphinx -b doctest <davinci>/docs out
```

The Markdown guides beside the site (`SYNTAX.md`, `USAGE.md`, this page) are the short
form of the same material; where the two differ in detail, the RST is the fuller and the
authoritative text.
