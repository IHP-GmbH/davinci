Changelog
=========

Every release has a dated section below, newest first. The version a build
reports is ``davinci.__version__``; it follows PEP 440 with semantic
meaning -- MAJOR.MINOR.PATCH, where MAJOR changes when a documented command,
setting or report format changes incompatibly, MINOR when commands or
settings are added, and PATCH for fixes only. Changes made since the latest
release are listed under *Unreleased* until the next release takes them.

Unreleased
----------

**Build**

- A build from source targets the CPU it runs on (``-march=native``);
  ``DAVINCI_MARCH=generic`` (or any ``-march`` name) builds for other CPUs.
  Wheels, CI builds and the release bundle are built generic.
- Every source compiles with ``-ffp-contract=off`` (before, only the core
  extension and the distance checks did), so a native build on a CPU with
  fused multiply-add computes what a generic build computes.

**Installer**

- ``install.sh`` asks how to install, with no default: everything in a
  conda-forge environment (no root), the distribution's packages installed with
  ``sudo`` and checked, or those packages printed as commands to run first. For
  the last two it takes the newest compiler and Python the allowed package
  sources offer (enabled, official optional, or third-party repositories), on
  the apt and dnf families. ``--yes`` without ``--route`` installs as before.
- Answers can be saved (``--save-config``, or at the end of a ``--dry-run``)
  and replayed (``--yes --config FILE``).
- In a terminal ``install.sh`` proposes engine defaults and applies each one
  only when accepted: the GPU off when no GPU with a compute driver is
  found, a temporary folder on disk when ``/tmp`` is in RAM; ``--yes``
  records them only.
- The ``system`` route lists the repositories it would enable and asks
  first; when it still cannot install after enabling them, it prints what it
  changed and how to undo it.
- The ``environment`` route always takes the OpenCL loader from conda-forge,
  also as root.
- ``--report`` shows every compute device with its driver and run-times, and
  whether this release uses it; the CPU's cores, caches and quota; memory and
  storage; and what each way would install. An install writes
  ``machine-profile.json``: the facts, each setting chosen with its reason, and
  the engine's own choices on the machine.
- A system Python without ``Python.h``, or of another version than its
  development package, no longer fails a build part-way: the installer picks the
  matching packages and checks the compiler, the headers and a venv first.

**Documentation**

- Core scaling of 1.3.1 from 12 to 48 CPUs: the *Core scaling* section of
  ``docs/RESULTS.md``, with its charts, and the README, hardware and tuning
  pages.
- Davinci was developed in a partnership between IHP and Mabrains, with
  funding from IHP; the README, ``NOTICE`` and this documentation say so.
- The copyright notices name the Davinci Authors, listed in ``AUTHORS.md``:
  the companies Mabrains LLC and IHP GmbH (``CONTRIBUTORS.md`` became
  ``AUTHORS.md``).
- The photonics deck against KLayout 0.30.9 on 18 photonic and quantum
  designs: a new section of ``docs/RESULTS.md`` with the times, the peak
  memory and the rules where the two reports differ; the README's photonics
  example gives its times.
- The documentation site links to files of the repository through one
  address, ``repository_url`` in ``docs/conf.py``.
- The scaling method describes the machine by its specification only.
- Clarified command results, their ownership and evaluation, and the
  instructions for building, testing and repeating the release measurements.
- The 1.3.1 Engine entry needs a qualification. Python adapters can read
  and convert whole columns between native geometry operations, including
  coordinate bounds checks when converting edge pairs to polygons.
- The photonics timings above cover 18 input-file and layer-pair cases
  across 16 named designs. Each case has equal weight in the averages.

1.3.1 (2026-11-19)
------------------

Fixes the GPU runs of 1.3.0. A GPU run is the C++ engine with its OpenCL
lane: every command answers in C++ on the host as on a CPU run, and the
one-layer distance checks and the joins of a net extraction go to the lane
where the machine's measurements predict a saving, as in 1.3.0.

**Fixes**

- A script that uses the API without ``run_setup()`` now gets the same
  default thread pool as a deck run, sized over the CPUs the process may use
  (affinity and the cgroup CPU quota), instead of every CPU.

**GPU**

- With ``settings.device = "gpu"``, the commands that stopped with an error
  in 1.3.0 (deep edge-layer commands: ``centers``, start and end segments,
  ``extended``, edge booleans and relations, clip, the join of edge layers)
  answer on the host as on a CPU run.

**Tests**

- The two GPU checks are part of the repository's testing harness: a probe
  that the OpenCL device allocates, computes and reads back, and the whole
  suite run with ``--device=gpu``, whose device tests assert that the lane did
  the work and that its answers equal the CPU's. CI does not run them; see
  :doc:`building`.

**Removed**

- The opt-in alternatives to the default engine, their settings and
  functions, and the package's optional extra. Commands run in C++ when
  called, as they did with the default settings in 1.3.0.
- By the versioning rule at the top of this page, removing documented
  settings is a MAJOR change. This release removes only opt-in settings and
  functions that none of the rule decks maintained with the engine sets or
  calls, and it is released as 1.3.1 by the owner's decision.

**Install**

- NumPy is the package's only Python runtime dependency; SciPy is no longer
  required. ``install.sh`` and ``build.sh`` install NumPy for the engine
  alongside their build or development tools.
- The vendored Taskflow is no longer part of the source tree; ``NOTICE``
  lists Clipper2 only.

**Documentation**

- The guides, the command pages and the API reference describe the one
  engine; the install and build pages name the 1.3.1 bundle.
- The results (``README.md``, ``docs/RESULTS.md``) are Davinci 1.3.1
  against KLayout 0.30.9, from the release's own whole-chip run, in which
  every report is byte-identical to 1.3.0's; the KLayout 0.30.11 table is
  removed. The GPU section is measured on 1.3.1 and says what the GPU
  answered.

**Added**

- ``Layer.rows_with_vertices(at_least=None, exactly=None)``: the row
  positions whose ring has at least, or exactly, that many vertices, for
  :meth:`~davinci.Layer.select`.
- ``Layout.placed_points()``: the points the probe counted per cell times the
  cell's placements under the chosen top, as an exact integer, without
  reading shapes.

**Engine**

- NumPy is used only at the interfaces (array arguments and results, dtype
  checks, buffer views): the computations over rows, points, edges, cells and
  placements that 1.3.0 still did with NumPy -- column preparation, selection
  normalization, boundary edges, bent placements, piece queries, antenna
  totals, label boxes, density windows, the neighbour-profile cache -- run in
  C++. Each is compared in the tests with the NumPy code it replaces, and
  removed helpers no caller used are gone. Answers are unchanged.

**Interaction maps**

- ``find_polygon_interactions``, ``find_interaction_groups`` and
  ``merge_interaction_groups`` answer in C++ on every hierarchy 1.3.0
  answered, including magnified placements, placements off the quarter turns
  and layouts with several top cells (the top chosen at open), with 1.3.0's
  pairs and groups: the tests hold these forms to answers recorded from
  1.3.0. A nonzero halo across a magnified placement is still refused, as in
  1.3.0.

1.3.0 (2026-11-16)
------------------

Most of the commands that were still answered in Python or torch now run in
C++ on the default route; all engine C++ moves under ``src/`` and the geometry
module is renamed ``davinci._kernel``; layers under bending placements are
merged per cell in C++; merged shapes with holes are written exactly; merging
long rows of overlapping or abutting shapes no longer slows down with the
square of their size. The default execution mode remains eager; graph
execution is still experimental and off by default. Measured results against
KLayout 0.30.9 and 0.30.11, with their method: ``docs/RESULTS.md``.

**Compute routes**

- The default C++ route now answers natively the work that was still handed
  to Python or torch: the shape and edge generators; booleans, merges and
  properties; selections, filters and measures; the distance checks and DRC
  expressions; connectivity, nets and antenna totals; density and fill; the
  hierarchical (deep) machinery and its route decisions; and report
  calibration. Each keeps the whole-column form of the code it replaces.
  torch stays optional; the ``"torch"`` and ``"hier"`` compute routes are
  unchanged in what they offer.
- Whole-column math (sorts, scans, segmented sums, connected components,
  dense products) goes through one interface whose optional library
  back ends -- a sparse-graph library, a host BLAS, CLBlast -- are loaded at
  run time when present, checked bit for bit, and fall back to the built-in
  CPU code otherwise. ``[MATH]`` log lines name the back end chosen.
- The graph engine's executor can run on its own threads or on the vendored
  Taskflow pool.
- Parallel sections open a thread team only above a measured size, so small
  inputs do not pay for thread start-up.

**Correctness**

- A layer under bending placements (a rotation off the quarter turns, or a
  magnification) is merged per cell in C++, the touching and overlapping
  copies included, instead of by the tensor walk. Photonics, 108 designs,
  each design's layers merged by Davinci and by KLayout 0.30.9 in deep mode
  and compared: 60 identical, 44 within 1 dbu, 0 further apart (855 layers
  in the 104 designs compared), and 4 not compared inside the check's
  12 GiB / 1-hour limits (see *Known issues*).
- A placement chain that rotates or magnifies is applied to each point with
  one rounding, as KLayout does in deep mode, instead of a rounding at every
  level, which could move such flattened coordinates by a database unit.
- Polygon relations no longer refuse coordinates past +-2^29, and edge
  lengths are exact across the whole 32-bit span.
- Hole counts follow KLayout for keyholes cut into one ring and for holes
  that touch at a corner, on the three compute routes.
- A distance check's ``==`` / ``!=`` filter on an edge layer reads both
  edges of a symmetric pair, as the polygon form does, so its answer no
  longer depends on the order of the input edges.
- ``inside_part`` / ``outside_part`` of edges cut at the argument's drawn
  edges as well as at its merged outline, matching KLayout.
- Growing sloped shapes (``sized``) matches KLayout 0.30.9 in more cases;
  some sloped cases still differ (see *Known issues*).
- Polygon relations number their groups correctly after a row of fewer than
  three vertices.
- On the opt-in torch route, ``intersections`` no longer adds a point at a
  crossing that lies on the coincident (AND) part of the two edge sets, such
  as the corners of an outline asked against itself. Its answer equals
  KLayout 0.30.9's on the 20 cases checked (crossings, touches and overlaps
  on, at the end of and beside a coincident part). The default C++ route
  already answered this way.
- A merged shape with holes is written as one ring without rounding a
  keyhole cut onto a sloped edge. Where a polygon has an edge that is not
  horizontal, vertical or at 45 degrees, its holes are joined by cuts that
  end on a vertex, exactly on an edge, or at an end of the sloped edge they
  meet, so the written ring is the merged shape exactly (a rounded cut
  moved it by up to half a database unit times the edge's length). A
  polygon whose edges are all horizontal, vertical or at 45 degrees keeps
  the row cuts, which land on grid points; its output is unchanged. The
  writer sets no work limit; only a hierarchical distance check's context
  pass does, and a polygon past it sends that check to the flat route
  instead of to a rounded cut. The photonics comparison above was measured
  with this change in place. Polygons with only horizontal, vertical and
  45-degree edges are written as before, so IHP SG13G2 and GF180MCU reports
  are not expected to change; this was checked by comparing deck reports of
  the test corpus byte for byte with and without the change.

**Semantics**

- On copies placed with an off-quarter rotation or a magnification and lying
  apart from one another, ``extents``, ``extent_refs`` and the box, square
  and rectilinear predicates are measured in each cell's own frame, as
  KLayout does in deep mode; these forms were refused before. Corners,
  rounded corners, area, perimeter and ``middle`` use the cell's frame too.
- ``move`` / ``moved`` keep a deep layer in its cells: the vector is taken
  into each copy's cell frame, so each placed copy moves by the vector in
  the layout's frame, as the flattened layer moved the same way does.
- A ``join`` of two hierarchical reads stays hierarchical, so a boolean
  after it is answered in the cells instead of on flattened geometry.
- ``fill`` / ``fill_with_left`` on a generated clip operand (one not read
  from the layout) no longer fail.

**Reader**

- GDS placements (SREF origins, AREF origins and steps) whose placed
  coordinates leave the 32-bit range are read: the placement store widens to
  64 bits only when a placement needs it, and layouts within the range keep
  the narrow store.

**Output**

- Acute-corner markers (``with_angle`` corners) follow KLayout's edge
  direction: each pair is written outgoing-then-incoming as KLayout writes
  it (they were written reversed and swapped).
- A merged polygon can be written from a different start vertex than
  before, with the same vertices in the same cyclic order.
- ``DAVINCI_FLAT_LOG`` (on by default; ``0`` silences it): each time a
  hierarchical layer is flattened, one ``[FLAT]`` line names the layer, the
  command and the reason, with its size, time and memory.
  ``davinci.cpproute.log_summary()`` logs the counts of C++ answers,
  fallbacks and flattenings.
- The reports of the chips measured for this release are compared rule by
  rule with KLayout 0.30.9's where KLayout's report is complete, and on the
  deck parts KLayout finished for the three chips named in
  ``docs/RESULTS.md`` (one more chip, where no KLayout part finished, is
  not compared); the counts per PDK and the known differences are there.

**Performance and memory**

- Whole decks against KLayout 0.30.9 on public IHP SG13G2 and GF180MCU
  chips -- per PDK the minimum, median, geometric mean and maximum, the
  slower or heavier cases, the designs KLayout did not finish, and the four
  largest IHP SG13G2 chips on 12 cores and on 48 CPUs -- are in
  ``docs/RESULTS.md``, with the machine and the method.
- Merging long rows of overlapping or abutting shapes is no longer
  quadratic in their size: tests count the work of the merge's sweep on such
  rows (``testing/unit/test_clipper_fast_sweep.py``). No timing of this
  change against KLayout is published for 1.3.0.
- Grouping boxes before a merge uses cells about square on the layout, so a
  long thin row of disjoint pairs no longer crowds into a few cells. The
  merged output is byte-identical with and without both merge changes.

**Build and tools**

- All engine C++ is under ``src/``: ``src/core`` (``davinci._core``),
  ``src/kernel`` (the geometry module), ``src/tools``
  (``davinci-lyrdb2layout``) and ``src/third_party`` (the vendored Clipper2
  and Taskflow). ``NOTICE`` is at the repository root.
- The geometry module is ``davinci._kernel`` (for example
  ``davinci._kernel.lane_choice()``). Imports of the geometry module must use
  that name. The run mode called ``flat`` keeps its name.
- A clean rebuild removes the generated ``davinci/_kernel.cpp`` along with
  ``_core.cpp``; see ``docs/BUILDING.md``.
- The vendored Clipper2 2.0.1 carries six more local patches (0011-0016)
  that make its sweep linear on rows of shapes without changing any output
  byte; each is documented in ``src/third_party/clipper2/patches/``.

**Tests**

- A hierarchy corpus (``testing/hiercorpus/``) builds complex hierarchies --
  rotated, mirrored, magnified and arrayed placements -- and compares the
  commands' hierarchical answers with their flattened copies and with KLayout
  0.30.9 in deep mode; known differences are strict expected failures.
- Tests that checked a native command against its old Python body compare
  with KLayout 0.30.9 or with recorded answers instead; scaling tests count
  the work done rather than timing it.
- The vendored Clipper2 sweep is checked byte for byte against its upstream
  code in the same build, on random and degenerate inputs.

**Documentation**

- Guides and internals pages use the ``src/`` paths and the
  ``davinci._kernel`` name; the settings guide documents
  ``DAVINCI_FLAT_LOG``.
- The README and ``docs/RESULTS.md`` compare Davinci 1.3.0 with KLayout
  only, with a new per-design CSV (``docs/results/``) and new charts.

**Known issues**

- 44 of the 104 photonics designs compared merge within 1 dbu of KLayout
  rather than exactly (``docs/RESULTS.md``). In one of them, on one layer,
  the sliver lies where a sloped edge of one shape crosses another: it comes
  from where the core merge places that crossing, not from how the merged
  shape is written, and is the same with and without the per-cell merge of
  bent copies. A fix for that case is planned for a later release.
- Four photonics designs could not be compared with KLayout 0.30.9 inside
  the check's limits (both tools in one process, 12 GiB and 1 hour): one
  ran out of time and three out of memory.
- Sloped growth (``sized``) still differs from KLayout 0.30.9 in some cases
  of sloped edges (see *Correctness*).
- Merging a staircase of millions of overlapping boxes can use more memory
  than KLayout 0.30.9 in deep mode.
- How the run time scales with the number of cores is not re-measured for
  1.3.0, and the speed of whole photonics deck runs against KLayout is not
  measured for 1.3.0.
- The GPU (OpenCL) lane is not verified on AMD or ARM GPUs.
- With ``settings.device = "gpu"``, some commands stop with an error
  instead of answering: deep edge-layer commands (``centers``, start and
  end segments, ``extended``, edge booleans and relations, clip, the join
  of edge layers) and the opt-in torch route on the GPU. The error is
  "EdgeArray columns must be on one device" or an index device mismatch;
  no different answer was found. The test suite run on an NVIDIA RTX 5070
  gives 40,685 passed, 64 failed and 57 errors; the 121 failures and
  errors are these two exceptions (97 and 24 of them). The two whole IHP SG13G2 deck runs of the GPU measurement
  completed with reports identical to the CPU's. Workaround: run those
  commands with ``settings.device = "cpu"``. A fix is planned for a later
  release.

1.2.0 (2026-11-09)
------------------

Self-intersection checks, native rectangle filtering, more commands in C++,
measured GPU selection, and reader and keyword-selector fixes. The default
execution mode remains eager; graph execution is experimental and off by default.

**Correctness**

- ``layer.strange_polygon_check()`` checks each raw input polygon on its
  own, before any merge with other polygons. It reports both lobes of a
  figure eight and regions covered more than once by a self-overlapping
  boundary. Legal keyhole holes, zero-width spikes and same-winding lobes
  that touch only at a vertex produce no area marker. In a hierarchical
  run, each cell's own polygons are checked once and markers retain their
  cell context. All compute preferences use the same C++ implementation.
- GDS and OASIS readers retain noncollinear boundaries whose signed area
  is zero, including equal-lobe bow ties, so the new check can inspect
  them. Collinear zero-area boundaries are still discarded.
- Keyword operands to ``inside``, ``interacting``, ``not_interacting``,
  ``not_outside`` and ``outside`` work on generated C++ polygon columns.
  Their deferred polygon facts retain the correct column owner instead
  of referring to a temporary layer that has already gone away.
- Merging keeps both lobes of a self-crossing polygon. Each source polygon
  contributes once wherever its own winding is nonzero, regardless of
  sign or magnitude; separate copies count separately for ``merged(n)``.
  Sources do not cancel one another, and holes retain zero coverage.
- Unsupported arguments to ``strange_polygon_check`` receive the command's
  own refusal, consistently with the other public checks.

**Execution**

- The C++ distance-check path answers ``rect_filter`` natively, including
  hierarchical runs, while matching each marker to its original source
  polygon. Negative-distance output is handled by the native filter too.
  ``notch`` and ``isolated`` consistently refuse ``rect_filter`` on every
  route; supported device checks retain it.
- The rectangle error filter on the C++ route reduced peak memory for the
  two worst checks of a large test design from 10.65 to 1.44 GiB and from
  11.16 to 3.00 GiB, with identical reports. These are cgroup peaks
  measured on 2026-11-08, each table alone, rather than whole-run results.
- More C++-route commands keep results in native storage: density
  selections, joins and edge-angle selections. Hierarchical filters and
  sizing account for the placement frames in which each row occurs.
  Native placement and geometry helpers also serve fallback command bodies;
  unsupported net-bearing forms retain their existing implementations.
- Deep ``bbox``, ``is_empty``, ``area`` and ``perimeter`` run from the C++
  placement tree on the CPU C++ route, without importing torch for those
  reductions. Rotation matrices use the core's existing definition.
  The torch and hierarchical compute preferences retain their own bodies.
- Optional GPU work is selected from measured costs for each operation,
  with the user's device restrictions respected. Cached evidence includes
  exactness and start-up cost; absent or stale evidence keeps execution
  on the CPU. ``DAVINCI_OPENCL_RECALIBRATE=1`` requests a new measurement.
  A device starts only when predicted savings repay its measured start-up.
  Marker-production costs inform spacing choices; an operation stays on
  the CPU for the rest of a run if its device call loses to the predicted
  CPU cost.
- Device spacing results follow the CPU's traversal order. Rejected device
  answers are recomputed on the CPU and reported with a warning and a
  counter, so a fallback cannot silently hide a device-answer fault.

**Install**

- The installer offers the optional OpenCL loader used by GPU execution.
  Its report and guide describe the GPU run-times the measured path uses.
  ``install.sh`` installs Davinci; ``install_pdk.sh`` adds a rule deck.

**Documentation**

- The README puts installation, a quick start and the measured results
  first. Per-design results and known differences are in ``docs/RESULTS.md``.
  Comparison tables state the machine, run count and method, including
  designs where Davinci is slower or uses more memory. A time estimated
  from the longest separately run reference-deck part is labelled as an
  estimate, with whole-deck measurements explaining its limits.
- The usage, syntax, build and hardware guides clarify selection exports,
  merged semantics, units, integer area arithmetic, converter exit status,
  optional dependencies and experimental graph execution.
- Public project files include contribution credits, security reporting
  through repository issues, a code of conduct, citation metadata, issue
  forms and a pull-request template.

**Known issues**

- Deep and flat bounding boxes, areas and perimeters can differ under
  fractional magnification. Hierarchical reductions retain the existing
  integer arithmetic and outward box rounding; they do not promise the
  same answer as flattening and measuring the projected polygons.
- Near-exact Euclidean reach for latch-up checks remains pending the
  proposed ``sized_round`` command and the corresponding deck update.
  The existing stepped approximation does not meet the requested bound.
- GPU spacing checks are not faster on marker-heavy inputs after their
  results are put into the CPU's report order. A GPU is not a general
  whole-deck speed-up; retain the CPU path where it wins.

1.1.0 (2026-11-07)
------------------

The installer and its guide, a faster layout open, and an EXPERIMENTAL graph
execution engine that is off by default: a run without
``settings.execution = "graph"`` behaves as in 1.0.1. It includes the 1.0.1
fixes (selection export, malformed GDS short records).

**Install**

- ``install.sh``: a hardware-aware installer. It detects the machine (CPU, memory,
  OS and glibc, GPUs with their drivers, the run-time libraries a GPU run can
  use) and installs Python, torch (a CUDA build when an NVIDIA driver is
  loaded, else CPU) and the engine into ONE environment, as a normal user
  (default ``~/davinci``) or as root (``/opt/davinci``); ``install_pdk.sh`` adds
  a rule deck from a deck checkout. The optional GPU run-time (the OpenCL
  loader) is the user's choice: inside the environment,
  system-wide, or skipped. ``--report`` and ``--dry-run`` change nothing. See
  ``docs/INSTALLING.md``.

**Added (EXPERIMENTAL, opt-in; nothing changes by default)**

- A graph execution engine, reached only through its own entry points: deck
  commands are recorded into a command graph held in C++, costed from the
  layout probe, planned as a whole and run by a C++ executor with a memory
  governor, releasing every result as soon as its last consumer has run.
  It brings native node bodies for the booleans, ``join`` / ``merged``,
  ``sized``, the distance checks and ``polygons``; a machine probe that
  finds the CPU and the GPUs at run time (optional device libraries are
  used only if present); and a per-layer route selector
  (``DAVINCI_ROUTE_SELECT``, default ``constants`` = today's choice).
  Cancellation is cooperative: some native stages finish before a cancel
  takes effect.
- Whole decks can run on the graph engine: ``settings.execution = "graph"``
  records each deck command into the C++ command graph, which plans and
  runs it and owns every intermediate result. Results equal the default run
  rule by rule on the tested chips (IHP Arlet6502 and OpenTestChip_R1, GF180
  caravel_core); it is slower and uses more memory than the default today,
  which is unchanged (``"eager"``). In 1.1.0 the graph engine plans and runs
  on the CPU only.
- The graph planner keeps a memory margin: it plans to 95 % of the budget
  above the reserve (``plan_margin`` 0.05) while the memory governor keeps
  its own limits. Replayed on two recorded chip runs under a 7 GiB ceiling,
  the executed peaks then stayed at or below the plan with no cancellation,
  for at most 4 % more wall time; a 15 % margin was too tight for one of them.

**Faster**

- Opening a layout is faster: the GDS record walk does less work per record
  (measured 1-9 % off the default open on the test chips; on the 1.73 GB
  basilisk chip read through an image the walk itself takes 4.3 s instead of
  8.4 s), and an OASIS ``.oas.gz`` read through an image is inflated once.
  Reports are byte-identical to before.
- New reader building blocks, not yet used by default: the open can read a
  layout through a resident image (``map``) instead of a stream; a per-run
  choice from the free memory budget (``choose_image_mode``); per-layer read
  costs from the probe; ``DAVINCI_OPEN_PROFILE`` prints the open's phases.

**Documentation**

- A shorter README: what Davinci is, its measured lead over KLayout 0.30.9 on
  the whole-chip bench, and a quick start with two install routes -- a release
  bundle (no compiler needed) or the repositories built from source.
- ``docs/INSTALLING.md``: the installer's requirements, modes, options, what
  it decides and writes, and how to remove an install.
- The engine's name is spelled Davinci throughout; the geometry extension
  (``davinci._flatcore``) is described as the geometry core in comments,
  docstrings and error messages.

1.0.1 (2026-11-06)
------------------

A fix release for exporting a selection's coordinates from a script. Deck
reports are not affected.

**Correctness**

- On the default C++ route a selection (``interacting``, ``inside``,
  ``outside`` and the other selectors) may answer as a reference: no geometry
  is copied, its ``x`` / ``y`` / ``offsets`` are its owner's columns and its
  ``sizes`` / ``starts`` describe the selected rows, so reading the three
  together did not give the selected shapes, and in 1.0.0 ``flatten()``
  refused such a selection. ``flatten()`` now exports exactly the selected
  polygons when the selected rows are already flat -- top-cell rows and empty
  selections included -- in the top cell's frame, so
  ``sel.flatten().x / .y / .sizes`` describe the selected shapes.
- The export keeps the selected rows' properties.
- A selection of rows inside child cells is still refused with a clear
  ``TypeError``: flatten the owner first, then select again on the flat owner.
- Reading a malformed GDS file no longer reads past a record whose payload is
  empty: a ``LAYER``, ``DATATYPE``, ``WIDTH``, ``PATHTYPE``, extension or
  text-type record of length four leaves its field unchanged. Valid files
  read exactly as before.

**Documentation**

- The usage guide and the syntax reference say which columns a reference
  carries, who owns them, and how a selection's coordinates are exported.

**Tests**

- Selections of a hierarchy with placed cells, of top-cell rows and empty
  selections, exported through ``flatten()`` and ``vertices_of`` and compared
  with KLayout's answer on the flattened layers, on the C++ and the torch
  routes; properties carried through the export; the child-frame refusal.

1.0.0 (2026-11-09)
------------------

The first release of the engine: an integer-only reader and layout database,
two C++ extensions under the Python command surface, and every check answered
on the hierarchy. The command surface is documented in
:doc:`commands/index`.

**Version numbering.** Builds made before this release reported other
numbers -- ``1.1.0`` for the engine before the rebuild and ``2.0.0.devN`` for
the rebuild's development builds. Both numberings are retired: releases start
at 1.0.0, and development builds between releases are ``1.1.0.devN`` and so
on. PEP 440 sorts those old numbers above 1.0.0, so ``pip`` does not replace
such an install with this release by itself; reinstall with
``pip install --force-reinstall .`` (or uninstall the old build first).

**Highlights**

- The C++ route answers by default on every run, on the CPU and on the GPU.
  The booleans, sizing, the edge commands, the eight distance checks, the
  relational selectors, nets and antenna run in C++.
- torch is optional: ``pip install .`` installs numpy and scipy only, and the
  default rule decks run without torch.
- Answers are checked rule by rule against KLayout 0.30.9, the open-source
  reference.
- Malformed GDS and OASIS input is refused with a message, never read past,
  never a crash or a hang.

**Compatibility and upgrading**

- Python 3.10 or newer; numpy 1.24 or newer and scipy 1.10 or newer. torch
  2.1 or newer is the ``torch`` extra (``pip install .[torch]``), needed for
  the torch route, lazy execution and the command bodies that use it (a GPU
  run on the default C++ route goes through OpenCL and does not); the engine
  imports it on first use.
- :attr:`davinci.Settings.max_memory_gb` and
  :attr:`davinci.Settings.max_threads` are the run's ceilings;
  ``memory_ceiling_gb`` remains as a deprecated alias of ``max_memory_gb``.
- A layout that defines one cell (GDS structure or OASIS CELL) name twice is
  refused, naming both definitions; earlier versions read one of them
  silently.
- :meth:`davinci.Layer.is_raw` is a call, like ``is_empty()``; the pair-frame
  table is no longer exposed as a command.
- :meth:`davinci.Layer.to_edges` on an edge-pair layer returns both edges of
  every pair, first then second, pair by pair.

**Compute routes**

- :attr:`davinci.Settings.compute` selects the route: ``"cpp"`` (the default
  when neither it nor ``DAVINCI_COMPUTE`` is set), ``"torch"`` or ``"hier"``.
  A command the route does not translate runs its torch body, and a routed
  run prints which commands took which route when it exits.
- The C++ route: the booleans, ``join``, ``xor``, ``sized``, ``holes``,
  ``ongrid``, the row filters, the relational selectors (``overlapping``,
  ``covering`` and their complements included), ``squares`` /
  ``non_squares``, ``to_edges`` and the edge commands, and the eight distance
  checks, in the ``davinci._flatcore`` extension over a vendored, patched
  Clipper2.
- The hierarchical route (``compute = "hier"``): ``enclosed`` and ``-`` on
  two deep layers answered per cell and context in C++. CPU only.
- Nets on the C++ route: a flat extraction in C++ -- each layer prepared
  once, one join per declared pair, a union-find; per-component antenna
  totals by an exact sweep.
- The deep (in-cell) engine in C++ on a CPU run: the halo map, the resolve,
  the ring tidy and the lift of a deep ``&`` / ``-`` into the cells, the deep
  join, the report projection and the deep antenna rule. Cut layers are kept
  at their stored size, and a union is kept as parts until a command needs
  its polygons.
- A GPU run keeps the C++ route on the host except where the device is
  measured faster: through an OpenCL lane, the one-layer distance checks
  (``space``, ``isolated``) from
  :attr:`davinci.Settings.gpu_distance_min_edges` edges (16,384 by default)
  and the joins of net extractions from 65,536 rings
  (``DAVINCI_GPU_NETS_MIN_RINGS``), with the CPU kernels' answers. Any device
  failure, a damaged kernel cache included, leaves the check to the CPU.

**Correctness** (answers that now match KLayout 0.30.9)

- A keyhole ring whose cut lies on its hole's edge merges exactly, so every
  edge-pair check of a cell placed at 180 degrees, and a join placed at 90
  degrees or mirrored at 45, answers as the reference.
- The two-layer hierarchical pass clips a window's keyhole piece without
  keeping a straight vertex (``enclosed`` against a derived layer at 270
  degrees or mirrored at 45).
- ``xor`` answers as the flat merge does: a counter-clockwise island stays an
  island, and no slit is left where the two halves meet.
- Flat booleans put a hole whose corner lies on its outer ring on that ring;
  a self-crossing ring is filled by itself before the union; a merge
  answer's stranded holes are placed so that no reader raises.
- Polygon areas are exact for integer coordinates far from the origin.
- The per-component antenna sweep hands a self-crossing ring of more than
  four vertices to the merge.
- Deep execution reads placements correctly under every transform class:
  copies lifted through a mirror keep their winding, beveling offsets follow
  turned and mirrored placements.
- Connectivity over a hierarchy: nets are components of copies, a layer
  conducts within itself, and a net's perimeter is carried through the split
  exactly.

**Semantics**

- The engine follows merged semantics where a command operates on a region:
  builders and whole-layer measurements read merged coverage, selectors keep
  the receiver's existing rows, and distance checks require the caller's
  explicit :meth:`davinci.Layer.merged`. :meth:`davinci.Layer.raw` is the
  documented escape for commands that accept unmerged rows.
- Coordinates stay at the run's integer width in every kernel, and each
  decision that needs a float has exactly one float path.

**Reader**

- Malformed OASIS and GDS input is refused, never read past.
- OASIS labels are read as written: inline text strings beside the numbered
  text-string table, every repetition kind of a text expanded; label keys are
  taken from the OASIS index.
- Path widths and extensions are kept at 64-bit integers and bounded before
  stroking.
- No exception can leave a parallel region: a malformed record raises in
  Python instead of aborting the process.

**Output**

- Report coordinates are exact on any grid: as many decimals as one database
  unit needs.
- Antenna markers carry the reference's values -- ratio, gate and metal
  areas, the perimeter and diode forms -- as tagged properties in the report.
- Density markers carry their measurements as text values beside the window;
  ``notes=`` on :meth:`davinci.Layer.output` writes arbitrary text values;
  the report names the chosen top cell.
- ``davinci-lyrdb2layout`` reads report coordinates to the nearest database
  unit with bounded, checked digits, and refuses a value past 32 bits.

**Performance and memory** (answers unchanged)

- Flat booleans split into independent clusters and run in parallel under a
  vertex budget; heavy tasks run on at most four threads and the allocator
  is trimmed after, which bounds the peak of one large boolean.
- The hierarchical merge and the default flat merge share a vertex index.
- Relations read no partner for an empty subject and only the rows near the
  partner; a two-layer distance merges only the clusters a partner edge
  reaches.
- Net extraction holds less memory (ring batches, no box tree for layers that
  are only asked); antenna totals are carried per net.
- Region builds, sizing, split booleans and holes release the interpreter
  lock.
- The C library's heap thresholds are set when the engine is imported, so
  freed memory at the top of worker threads' heaps returns to the system
  (peaks 4-14 % lower on large deck runs). ``DAVINCI_MALLOC_TRIM_THRESHOLD``
  and ``DAVINCI_MALLOC_MMAP_THRESHOLD`` override them; ``0`` leaves them to
  the C library.
- No ``gc.collect()`` on release, open or flatten.

**Build and tools**

- ``./build.sh``: the whole build in one command -- venv, dependencies, a
  clean compile on every CPU but one, verification from a neutral directory.
- Two extensions: ``davinci._core`` (IO and hierarchy) and
  ``davinci._flatcore`` (geometry). ``davinci-lyrdb2layout`` is compiled and
  installed with the package.
- The version is written in one place, ``python/davinci/_version.py``.

**Tests**

- The whole suite runs once per compute route; nothing skips, and a floor
  refuses a shrinking suite.
- The correctness fixes are tested against stored KLayout 0.30.9 answers;
  thread-count invariance is tested at 1, 4 and 12 threads.
- The code rules are checked over the source: function length and nesting,
  a NumPy docstring on every function, the licence header, file length.

**Documentation**

- This site: the usage guide, command reference, building and tools guides,
  and an API reference generated from the engine's docstrings.
