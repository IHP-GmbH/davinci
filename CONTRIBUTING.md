# Contributing to Davinci

Thanks for wanting to help. Davinci is a geometry engine for layouts that do not fit
in memory, and most of its rules exist because breaking one of them once produced a
plausible, complete, **wrong** answer. This document says what those rules are and
why, so a reviewer never has to explain the same thing twice.

**[README](README.md)** · **[Building](docs/BUILDING.md)** · **[Usage](docs/USAGE.md)**

---

## Contents

1. [Getting set up](#1-getting-set-up)
2. [The workflow](#2-the-workflow)
3. [The four engine rules](#3-the-four-engine-rules)
4. [Coding style — Python](#4-coding-style--python)
5. [Coding style — C++](#5-coding-style--c)
6. [Writing comments and docstrings](#6-writing-comments-and-docstrings)
7. [Writing tests](#7-writing-tests)
8. [Performance work](#8-performance-work)
9. [Commits and pull requests](#9-commits-and-pull-requests)
10. [Reporting a bug](#10-reporting-a-bug)

---

## 1. Getting set up

See **[docs/BUILDING.md](docs/BUILDING.md)** for the full build. The short version:

```bash
./build.sh --test                     # venv, deps, clean build on every CPU but one, verify, the whole suite
```

Or by hand, into an environment that already has `requirements-test.txt`:

```bash
cd python
rm -rf build davinci/_core.cpp davinci/_kernel.cpp   # always
pip install . --no-build-isolation
cd .. && pytest testing -n auto
```

Before you open a PR -- the lint CI runs, and the suite. pylint is not in
`requirements-test.txt`; install the versions CI pins:

```bash
pytest testing -n auto
flake8 python/davinci testing
python -m pip install pylint==4.0.9 astroid==4.0.4
python -m pylint --errors-only -j 4 \
    --extension-pkg-allow-list=davinci._core,davinci._kernel \
    --ignored-modules=davinci._core,davinci._kernel python/davinci
```

## 2. The workflow

1. **Open an issue first** for anything beyond a typo. A geometry change usually has
   a correctness argument attached, and it is cheaper to check the argument than the
   diff.
2. **Branch from `dev`**, and open the pull request against `dev`. `dev` is where
   changes are integrated and validated; it merges into `main` once CI is green there.
3. **Make the suite green at every commit**, not only at the end of the branch.
4. **Add the test with the change**, in the same commit.
5. **Say what you measured.** "Faster" is not a claim; a number on a named subject is.

## 3. The four engine rules

These are not style preferences: each has a defect behind it.

### 3.1 Integer coordinates, exact decisions

Every coordinate is stored as an integer at the layout's database unit — `x` and `y`
follow the run's integer width (int32, or int64 for a layout that needs it),
initially chosen at open and promoted to int64 if a later coordinate requires it.
What a check **decides** — orientation, side, facing, overlap,
`distance < d` — is decided in integer arithmetic: int64 on pair-local coordinates,
and `__int128` in C++ only where an operand passes 2³¹.

A float is used only where it was measured necessary, and each use is one path, written
down at the site:

- **values that become marker coordinates** — a near part, a projected endpoint, a
  sizing offset — are computed in float64 and rounded **once** to the nearest integer,
  the same rounding KLayout performs;
- **non-orthogonal transforms** use float64 products rounded once to the run width
  (`src/kernel/port/p8/columns.cpp`); orthogonal ones move points by sign and swap
  alone, with no float;
- **ratios** — a ratio filter, a density — are float only in their final division; the
  sums under them are integers;
- a float32 **prefilter** is allowed on pair-local coordinates, with a margin and an
  exact integer re-check of every row inside it — never as the decision.

When arithmetic threatens to overflow, **do not cast defensively**. Work through the
ladder instead:

1. **Rebase.** Post-prune operands are local differences — subtract the local origin
   and the number space collapses.
2. **Transform both sides of the comparison.** `|cross| ≤ r·isqrt(len²)` instead of
   `cross² ≤ r²·len²`; a shared shift applied to both sides preserves the order
   exactly.
3. **Per-operand shift**, where exactness is preserved or the bounded error is
   acceptable *and recorded*.
4. **Wider integers** (`__int128`, or a limb comparison) for a genuine wide product.

Guards **raise**. An output coordinate that does not fit its width is an exception,
never a silent wrap, because a wrap is a wrong answer and an exception is a bug report.
The vendored Clipper2 is patched for the same reason: its segment crossings are rounded
to nearest and its areas are exact integers (`src/third_party/clipper2/patches/`).

### 3.2 Python is the interface; data and execution live in C++

New engine data and execution belong in C++. Python takes the arguments and settings,
passes handles and parameters to the C++ core, and returns handles or small scalars;
geometry becomes NumPy arrays only when a caller reads it. Do not add Python loops
over shapes, cells or report items, and do not keep NumPy geometry arrays
alive between commands. Command interfaces validate calls; geometry execution belongs
in the compiled kernels. Independent Python reference models used as test oracles
belong in the tests, not in the product.

### 3.3 Keep the hierarchy where it pays, and never guess

A design's flat projection may be orders of magnitude larger than the design. Each
command chooses, per layer, whether to answer on the stored hierarchy or on the flat
projection, and the router makes that choice from what the layer holds; a command does
not flatten behind it. An **AREF is never expanded** to answer an interaction question:
two elements interact iff `|dc·step_c + dr·step_r| ≤ span` per axis, a property of the
lattice, so the answer costs a few offsets however many elements exist.

**A new command declares its route.** `flatness.route(layer, deep=True)` says the
caller has a deep form; `flatness.prefers_deep(layer)` says this receiver should
take it. A command that cannot answer a receiver yet **refuses by name** — the
layer, the ratio and what to do instead — rather than answering approximately.

**A command's C++ body is listed.** The commands are listed in `davinci.cpproute` (their
bodies are the `_cpp*.py` modules over `davinci._kernel`), and `route_counts()` there
reports which commands a run answered. A GPU run uses the same bodies. A changed C++ body
is checked against the previous answer on the same fixtures. The bodies are described in
`docs/internals/cpp_route.rst`.

**A hierarchical answer is checked against the flat one.** Run the command on a
hierarchical fixture and on its flattened copy and compare exactly
(`testing/unit/test_deep_*.py`). Where the two legitimately differ — a half-dbu tie
that rounds in the cell's frame rather than the top's — **ask KLayout** (0.30.9, the
reference) rather than picking a side, and pin the answer.

### 3.4 Memory is returned, not merely freed

Releasing a layer (`forget()`) drops its columns and caches, and the C++ release paths ask the
allocator to hand the pages back to the OS (`malloc_trim`). Any new lifecycle path
must do the same. A free that leaves the process the same size has not helped anyone.

Intermediate data stays in RAM unless the engine spills it under `settings.temp_dir`,
and a spill file is never a result: only output is written for the user.

## 4. Coding style — Python

Enforced by a test, not by review: `testing/unit/test_code_rules.py` reads the source
with `ast` and checks

| Rule | Limit | Where |
|---|---|---|
| Lines of CODE per function | **≤ 40** | every function in `python/davinci`, nested ones included |
| Control-flow nesting depth | **≤ 4** | every function in `python/davinci` |
| NumPy-style docstring, with at least one underlined section | **every** function — four recorded exceptions (`RECORDED_EXCEPTIONS`), a list that may shrink and may not grow | `python/davinci` |
| GPL-3.0 header | within the **first 25 lines** of every file | `python/davinci` and `testing` |
| Lines per file | **≤ 3,500** | `python/davinci` and `testing` |

Counting rules, because each of them changes the number:

- **Code lines** exclude blank lines, comment-only lines and docstring lines (the
  function's own and those of functions nested in it). A 60-line function that is 30
  lines of comment passes — the rule is about how much a reader holds at once, not how
  far they scroll.
- **Depth** counts control flow only (`if` / `for` / `while` / `with` / `try` /
  `match`). The body is depth 0, so a loop containing an `if` is depth 2. A nested
  `def` restarts the count.

Beyond the test:

- **flake8**, with `E501` and `E203` extend-ignored (`.flake8` says why) — but keep lines
  near 79 columns anyway — and **pylint `--errors-only`**, both over what CI lints.
- **Imports at the top.**
- **Name things for what they are**, not for their type. `rings`, `starts`, `pairs` —
  not `arr`, `tmp`, `data`.
- **Prefer a new function to a comment explaining a block.** The 40-line limit pushes
  this way anyway, and the split usually finds the seam.

## 5. Coding style — C++

- **C++20**, headers beside sources in both trees: the IO and hierarchy core
  (`src/core/` → `davinci._core`) and the geometry kernel
  (`src/kernel/` → `davinci._kernel`, built with hidden
  visibility because the two trees share namespace names).
- **GPL-3.0 header** on every file.
- `[[nodiscard]]` on anything returning a value the caller must not drop.
- **Throw on malformed input**, do not repair it silently. A file that lies about
  itself is worth knowing about.
- **Struct-of-arrays, not array-of-structs.** A column can be handed to NumPy without
  a copy when a caller reads it; an interleaved layout cannot be.
- **Measurement in C++ is off unless asked for.** The few profiling lines the C++ code
  has print to stderr only under a development switch (`DAVINCI_HIER_DEBUG`,
  `DAVINCI_HALO_PROFILE`, `DAVINCI_LIFT_PROFILE`, ...), so a profile costs
  nothing when nobody is profiling; none of them changes an answer.
- A new or changed C++ body for a command changes every run: **check it** against the
  previous answer on the same fixtures, and **measure it**, time and memory, on a named
  subject.

## 6. Writing comments and docstrings

Every function gets a NumPy docstring: a one-line summary, `Parameters`, `Returns`,
`Raises` where it raises, and `Notes` where there is something to say.

The house style for `Notes` is worth copying, because it is what makes this codebase
navigable:

- **Say why, not what.** The code says what. The comment says why *this* way, and
  what the obvious alternative costs.
- **Name the defect.** If a line exists because something broke, say what broke and
  what it measured. "Was `multiplicity`; that reads 68,000,000 against a true
  79,999,824 because a magnified copy covers k² the area" is worth ten lines of
  prose.
- **Record the road not taken.** A rejected approach with its number saves the next
  person from re-deriving it.
- **Put the load-bearing fact in caps at the start of a paragraph** so it survives
  skimming.

Do not write comments that restate the line beneath them.

## 7. Writing tests

**A test asserts a property, not a snapshot.** Say what must be true and why it must
be true; a golden file that nobody can explain is a liability the first time it
changes.

- Name tests as sentences: `test_a_group_is_resolved_at_its_highest_member`.
- **Put the reasoning in the docstring.** What is being pinned, and what class of
  defect it catches.
- **Prefer an independent oracle** to a recomputation. The interaction walk is
  checked against a flat expansion written in plain Python that shares nothing with
  it.
- **A passing suite is not coverage.** Confirm your test actually reaches the code —
  mutate the code, watch it fail, put it back. Two functions once passed every check
  while being replaced by `raise`.
- **Beware the vacuous pass.** An equality between two empty sets passes and measures
  nothing; pin the count too.
- Unit tests build their own fixtures (or unpack the few small committed inputs) and
  need no corpus. Keep it that way.

## 8. Performance work

- **No change without a number.** Before and after, on a named subject.
- **Measure on a quiet machine.** The kernels size their memory slabs from *free
  memory*, so the same call genuinely does different work depending on what else is
  running. One timing is weather; a reproduction is a measurement.
- **One heavy job at a time.** Two benchmarks in parallel measure each other.
- **Correctness first.** A perf number from a run whose correctness checks fail is
  not a number.
- Say what you gave up. A speedup that costs memory is a trade, and the trade belongs
  in the commit message.

## 9. Commits and pull requests

**Commit messages** describe what changed and why, in the imperative:

```
resolve a group at the deepest cell that DOMINATES it

An ancestor is not enough. Resolving in cell c emits the result in c's
frame and replicates it wherever c is placed -- so a member cell also
placed OUTSIDE c has those images covered by nothing, and the merged
layer loses them silently.
```

- One logical change per commit; keep refactors out of behaviour changes.
- Reference the issue.
- **The suite must be green at every commit.**

**Pull requests** should say: what changed, why, how it was verified, and what you
measured if it touches performance. If you changed a documented behaviour, update
the doc in the same PR.

## 10. Reporting a bug

Please include:

- What you ran and what happened, with the full traceback.
- **The layout** if you can share one, or its shape if you cannot — cell count,
  polygon count, hierarchy depth, GDS or OASIS, and the coordinate width from
  `layout.coord_width`.
- Your build: compiler version, `pip list`, and whether the build was clean.
- The `DEBUG` log for the `davinci` logger — it names each phase, its sizes and its
  memory, which usually locates the problem on its own.

A reduced layout that reproduces the issue is the single most useful thing you can
attach.

---

By contributing you agree that your work is licensed under **GPL-3.0-or-later**, the
same as the project.
