The device path
===============

C++ reads the layout and holds the hierarchy, and the commands are answered
in C++ as well -- the geometry core in ``davinci._kernel`` (:doc:`cpp_route`).
The device is a property of the run, not a second code path:
:attr:`davinci.Settings.device` is ``"cpu"``, ``"gpu"`` or ``"auto"`` (the
default: the machine's GPU where the lane has an exact path for the call and
its measured admission gives it the call, the CPU otherwise), and the answer
must not depend on which. On a GPU run the C++ kernels use the device through
their **device lane** (OpenCL, or the CUDA driver on a card the build compiled
for), and the CPU answers everything else exactly as on a CPU run.

This page is the device half: what a contributor changing the lane must
know -- what the lane computes, how it is chosen and admitted, how memory and
threads are budgeted, the arithmetic rules, how the tests prove the device
did the work, and -- at the end -- what runs where today, measured, and why.

.. contents:: On this page
   :local:
   :depth: 1

The device word
---------------

Our word is ``"gpu"``. ``"cuda"`` is refused at
:attr:`davinci.Settings.device`, because the public vocabulary does not name
one vendor. On a GPU run the rows stay in host memory: every command answers
in C++ on the host, and the device is used only where it is measured faster.
That is decided per operation: today the distance checks of one layer against
itself (``space``, ``isolated``; ``davinci._cppgpu``), whose merged operand is
offered to the C++ kernels' **device lane**, which takes it only where the
measured run admission below predicts a saving (no size cutoff by default;
:attr:`davinci.Settings.gpu_distance_min_edges` is an optional user
restriction), and the joins of a net extraction (below).

The OpenCL lane
---------------

The lane (``src/kernel/checks/lane/lane.hpp``) is C++ and OpenCL end to
end, and vendor-neutral: its kernels are OpenCL C (``lane/kernel_source.cpp``)
built at the first device check of a process for whatever OpenCL 1.2 device
with 64-bit floating point the machine has (the binary is cached per device,
driver and source, so later processes load it instead of building it), and the OpenCL
library is opened with ``dlopen`` -- the few entry points it needs are
declared in ``lane/opencl_api.hpp`` -- so nothing links against an OpenCL SDK
and a machine without a device simply has the lane off. A CPU OpenCL device
is used only when asked for (the tests run the kernels on one, so they run
on machines without a GPU). ``positive_check_pairs`` hands the lane the
grouped edges it prepared for the CPU pipeline. On the device:

* the edge grid is built (cells at least d wide; count, scan, fill);
* one work-item per edge finds its candidates and asks the pair rules; two
  horizontal or vertical edges under the 90-degree limit and the euclidean
  metric -- most pairs of most layouts -- are decided in 64-bit integers by a
  closed form (the near part ends sqrt(d*d - h*h) beyond the other edge, and
  that root rounds exactly in integers), every other pair by the general
  rules;
* one work-item per marker finds its shields, including the verdicts of one
  polygon that depend on which part of the marker leads (settled by the CPU
  pipeline's leading-part order: the subject's scan set, the edges' lefts,
  the contour order);
* the kept rows are packed (a work-group scan, one atomic per group) and read
  back once into pinned host memory, from which they are widened straight
  into the check's result.

The device's general pair rules are a second implementation of
``checks/pair_rules.hpp``: exact 64-bit decisions inside a +-2**29 dbu
coordinate window (with 128-bit products, formed from two 64-bit limbs,
where a comparison needs them), and float64 -- with an error bound -- where
the CPU rules use long double. A decision inside its bound hands that subject
polygon back to the CPU pipeline, which answers it in the same call; so the
answer is the CPU kernels' rows as a set (``testing/unit/test_cpplane.py``,
on a CPU OpenCL device in CI and on the GPU where there is one). Two-layer
and own-polygon checks, whole-edge markers, coordinates past the window and
checks over the device budget stay with the CPU kernels, counted
(``_cppgpu.fallback_counts()``). In deep mode a ``space`` is answered by the
hierarchical context pass as many problems in one C++ call; on a GPU run the
pass hands the kernels the lane's budget and the threshold, and every
problem large enough goes to the device -- unless its cell is placed in
more than one orientation, or in one that is turned or mirrored: the device
settles the one-polygon leading-part order in the layout's own frame, while
the CPU pipeline settles it in the frame of the placement, so such a
problem stays on the host. Projection-window bounds are clamped for the
device to 1,518,500,249 dbu, longer than any edge inside the window, so a
bound past every edge (``projection_limits(0, 2**40)``) keeps the answer
the CPU gives.
Device memory per call: 20 B per edge, the grid (8 B per cell, at most about
four cells per edge, and 4 B per entry), 21 B per polygon, and 81 B per
marker slot (two per edge at first; a check that finds more runs its
candidate pass again with room for all), at most three quarters of the
device's memory; a process keeps up to 256 MiB of these buffers between
calls and releases a larger set once its answer is taken, so the processes
of one run that share the device do not each hold their largest check.
Host memory: the inputs and the rows stream through two pinned buffers of
16 MiB each way, the host narrowing or widening one half while the other is
in flight; opening the device also loads the OpenCL driver, whose memory
every process that opens the device pays.

Per-call GPU gains were not recorded for 1.3.1; :doc:`../guide/hardware`
gives whole-deck runs measured with and without the GPU, and their method.
The implementation incurs device start-up, transfers and host-side marker
ordering, so a kernel's gain alone does not establish a whole-deck gain.
Cached machine calibration predicts whether an individual operation should
use the device.

**The net extraction** (``_kernel.net_components``, behind every
``connect``, antenna and net-aware check) uses the same lane on a GPU run
where the measured run admission predicts a saving (no ring-count cutoff by
default; ``davinci._cppgpu.GPU_NETS_MIN_RINGS`` is 0, and the environment
variable ``DAVINCI_GPU_NETS_MIN_RINGS`` sets an optional minimum count, or
``none`` to keep every extraction on the host). The stack -- per ring its first vertex, vertex
count and box, and the edge bands of rings past 32 vertices -- is uploaded
once per extraction; each declared join then finds its ring pairs on the
device (a grid of the tree side's ring boxes, one work-item per query ring
for the candidates, one per candidate for the exact contact test: a second
implementation of the CPU kernel's, in 64-bit integers inside the same
+-2**29 window). Pairs whose test would walk more than 2**14 edge pairs, and
query rings whose box meets more than 4,096 grid cells, are decided by the
host with the CPU code; joins under 16,384 rings, and the unions, stay on the
host. The labels are the CPU kernel's, row for row
(``testing/unit/test_cppnetlane.py``); the net joins' own speed gain was not
measured separately for 1.3.1.

**Per-operation choice.** Space and nets own separate programs, kernels, buffers,
pinned transfer halves, mutexes and counters. Both share one loader/API table and,
when they choose the same physical device, one context and in-order queue. The nets
program includes only integer counters, grid/scan helpers and net kernels; only
space needs ``cl_khr_fp64``. The public counters sum both lanes.

The C++ chooser in ``lane/choice.cpp`` runs deterministic 262,144-edge space and
131,072-ring two-layer net workloads (and the same at one quarter of the size)
through the normal engine entry points. Each CPU/device measurement warms once and
retains the best of two timed calls at the caller's thread count. Sorted space rows
and dense net labels must match exactly, and every measured device call must
actually use the lane. The fitted costs and the device start-up feed the measured
run admission described below (no fixed margin); ``lane_choice()`` explains both
choices and every timing.

**The switches.** ``DAVINCI_OPENCL_DEVICE`` accepts comma-separated
``<platform>:<device>`` indices, ``pci:<domain>:<bus>:<dev>.<fn>`` addresses, or
case-insensitive substrings of "platform / device" names. If unset,
``settings.gpu_devices`` supplies the selector. One matching device forces every
operation it supports after exactness verification, without a speed gate;
multiple matches or AUTO also apply the measured speed gate.
No match disables the lanes with the selector in the reason.
``DAVINCI_OPENCL_ANY_DEVICE=1`` chooses the first compatible GPU/accelerator, else a
CPU OpenCL device, without the speed gate (the correctness-test path).

``DAVINCI_OPENCL_CACHE`` names the program/choice cache folder; the default is
``$XDG_CACHE_HOME/davinci/opencl``, else ``~/.cache/davinci/opencl``. Empty disables
both caches and recalibrates every process. ``DAVINCI_OPENCL_RECALIBRATE=1`` ignores
choice files and measures again. ``lane-choice-<op>-<key>.txt`` keys use FNV-1a over
the operation's program, candidate platform/name/driver/PCI identities, CPU model,
thread count, and the exact CPU affinity mask. Files record the chosen identity
(or CPU), CPU seconds and all candidate seconds and exactness verdicts. Later processes open only the winners.
A file lock serializes calibration for up to 120 seconds, then a waiting process
may measure without writing. Atomic replacement and checksums reject corrupt
records. Binary caches remain keyed per program/device/driver/build options and
are checked before the driver sees them. Keep caches in a directory only their user
can write. The OpenCL driver may also maintain its own cache.

``DAVINCI_LANE_KERNEL_FILE``, ``DAVINCI_LANE_WORK_GROUP``,
``DAVINCI_LANE_HAND_BACK``, ``DAVINCI_LANE_NET_HAND_BACK``, ``DAVINCI_LANE_FAIL_READ_BACK``,
``DAVINCI_LANE_CALIBRATION_DIVISOR`` and ``DAVINCI_NETS_LANE_TRACE`` are for tests and
development only (another kernel source, forced work-group sizes, subjects handed back to
the CPU, a simulated read-back failure, calibration workloads divided by a power of two
from 2 to 256 -- the same calibration code on a smaller input, part of the choice key so a
small-workload choice is never reused by a full one -- and per-join timing).
Every report affected by the divisor, including a cached choice, says
"calibrated on 1/<n> of the workload". Use this override only in tests: a smaller
workload can choose a different production route and verifies exactness on less input.
Leave it unset for production calibration.

**When the device fails** part-way -- an enqueue, a kernel, a read -- the
lane declines and the CPU kernels answer the whole check (or join) in the
same call; this holds also after the device has answered and only reading
its rows back fails. A GPU run whose machine has no usable OpenCL device logs
that once, with the reason, and computes on the host.

Memory and threads
------------------

:meth:`davinci.Settings.memory_headroom` returns the configured
:attr:`davinci.Settings.max_memory_gb` budget minus the run's measured
resident size, clamped at zero; it returns ``None`` without a budget or
an RSS reading. ``davinci.host.host_free_bytes`` separately reads the
remaining host/cgroup memory. Projection planning uses
``davinci.placement._memory_box_bytes``, the tightest of physical memory,
the cgroup limit and the configured budget. These queries do not enforce
a process RSS limit. The lane's own device budget is above (at most three
quarters of the device's memory).

**One OpenMP pool serves both extensions' kernels.** Both extensions load the
system OpenMP runtime, and the loader keeps that one, so sizing the pool sizes
the C++ kernels' team in both; the pool is read and set through ``_kernel``.
It is sized before the work starts (:doc:`../api/settings`):
:attr:`davinci.Settings.threads` sets it when given, and
:attr:`davinci.Settings.max_threads` caps it either way. Otherwise the pool is
two thirds of the smaller of the measured idle cores and the cores minus a
service reserve (two cores, four from 48 cores up) -- measured rather than
chosen, because every parallel operation ends on a barrier and costs what its
slowest share costs. A pool the host application already sized is adopted and
never raised (:doc:`../tuning/index`).

The CUDA routes and unified memory
----------------------------------

The CUDA routes (``src/kernel/port/runtime/cuda_lane.cpp``) answer the OpenCL
entry points the lane calls over the CUDA driver API, opened with ``dlopen``;
the kernels are the lane's OpenCL C source compiled by the package build with
``nvcc`` behind ``lane/cuda_prelude.cuh`` (``python/_cudabuild.py``), one fatbin
per program named by its source, so route 2 (``cuda``) and route 3
(``cuda-uvm``) load the SAME kernels. Only where the buffers live differs, and
how the host fills and reads them:

* **route 2**: device memory (``cuMemAlloc``); the host packs each chunk into a
  pinned half (``cuMemHostAlloc``) while the other half is copied, both ways;
* **route 3**, in memory forms, each a device of route 3's platform (one per
  card and form, its form in its name and identity) that the lane measures
  like any route -- unset, ``advised`` and ``staged``, plus ``mapped`` and
  ``system`` on ATS hardware only (the card reads host memory through the
  host's page tables: ``mapped`` and ``system`` leave buffers in host memory,
  which pays only there); ``DAVINCI_CUDA_UVM_FORM`` names one alone, on any
  card that has it: ``managed``
  (``cuMemAllocManaged``, no hints: every first touch of a page on the card is a
  fault); ``staged`` (managed, and placed: ``cuMemAdvise`` SetPreferredLocation
  the card for the working buffers, prefetched there with ``cuMemPrefetchAsync``
  on the lane's stream before a copy, fill or kernel first touches them;
  the staging halves preferred on the host with SetAccessedBy the card);
  ``advised`` (placed as ``staged``, and the transfers IN PLACE:
  ``stream_to_device`` maps the buffer -- the map prefetches the range to the
  host first, one bulk migration instead of a fault per page -- the host writes
  the inputs into it, and the unmap prefetches the range to the card before the
  kernel; ``stream_from_device`` maps for reading, which prefetches the range to
  the host first, and the host drains it in place; only the range a map took
  goes back to the card at the next use; no pinned halves. Read-mostly advice
  is not used: the host rewrites the inputs every call, and a write to a
  read-duplicated page faults to collapse the duplicates, page by page);
  ``mapped`` (as ``advised``, except that a buffer the host writes -- an input --
  is advised SetPreferredLocation the host and SetAccessedBy the card at its
  first write map and is never prefetched again: the card reads it over the bus
  where it lies, the host writes it without a fault);
  ``system`` (HMM zero-copy: the buffers are page-aligned host memory from
  ``aligned_alloc``, which the card reads and writes through the host's page
  tables; a copy or fill on them is the host's, after the queue drains; a
  release waits for the context with ``cuCtxSynchronize``).

The driver's placement calls are bound optionally, the CUDA 12.2+ forms first
(``cuMemAdvise_v2``, ``cuMemPrefetchAsync_v2``, which take a ``CUmemLocation``;
CUDA 13's headers name them without the suffix), else the older forms that
take a device ordinal; a driver with neither still opens route 2, and route 3
is then not offered. Route 3 is offered on a card when the package build
recorded it built (``cuda-routes.txt``, second line), the card has managed
memory, concurrent managed access and pageable memory access, and the driver
exports what the form needs (``unified_refusal``); otherwise
``cuda::unified_reason()`` says why, in the lane's choice report and in a
configure that names ``cuda-uvm``. The form is part of the device's identity
(``build_options``), so each form is calibrated and cached on its own, and
``"auto"`` takes route 3, and its form, only by the measured cost and the host-memory rank
(the migration rule: exact, not a minute slower on a full chip, within the
memory budget).

EXACTNESS is by construction: the kernels, their launch shapes and the
host's re-derivation are the same on every route; managed and HMM memory are
coherent (a prefetch or an advice changes where a page lives, never its
bytes), every map is blocking (the queue drains before the host touches a
buffer), and a host-side copy or fill on system memory runs after the queue
drains, so the order of the queue holds as on device memory.
``testing/gpu/test_routes.py`` holds every route and every route-3 form to the
CPU's rows on the card; ``testing/unit/test_cuda_uvm_routes.py`` holds the
build's and the run time's decisions on any machine.

The arithmetic contract
-----------------------

.. warning::

   **Coordinate storage is integer.** Every stored ``x`` and ``y`` follows
   the run's width, int32 or int64. Reviewed non-orthogonal transforms
   and marker/offset constructions use float64 and round once to the
   integer grid. When arithmetic
   threatens to overflow, do not cast defensively -- rebase to the local
   origin, transform both sides of the comparison, shift per operand with the
   error recorded, or compare limbs; only when no path exists, widen and write
   the reason at the site. Guards **raise**: ``add_guarded`` and
   ``sub_guarded`` do the arithmetic in-width and throw if the answer does
   not fit, because a silent wrap is a wrong answer and an exception is a bug
   report.

Every float use is a reviewed site, not a convenience -- the C++ sizer's
offset of a sloped edge, rounded to the grid once
(``src/kernel/bridge/sizer.cpp``), and the lane's float64 pair rules with
their error bound (above), for example; a new one needs its reason written at
the site. int64 appears in packed keys, offsets and the conceded sloped-row
cross products; a comparison that needs more forms a 128-bit product from two
64-bit limbs. The answer is **thread-invariant**: the same merge gives an
identical ring count at every pool size, and the tests compare exact integers
between the CPU kernels and the device lane.

.. warning::

   **No Python loop walks array data.** An operation states what happens to a
   whole column and NumPy or the C++ kernels run it; a ``for`` over elements
   does not announce itself, it is merely slow. A loop is either bounded by a
   count visible in the source -- a literal tuple, ``range()`` with constant
   arguments -- or carries a ``# loop-ok: <reason>`` marker naming what bounds
   the loop (``level``, ``slab``, ``fixpoint``, ``layers``, ``args``,
   ``fixed`` are the common ones); review holds a change to this, no test
   does. No reason makes an element loop acceptable.

How it is tested
----------------

**The lane against the CPU kernels.** ``testing/unit/test_cpplane.py``,
``test_cppgpu.py`` and ``test_cppnetlane.py`` compare the lane's rows and
labels with the CPU kernels' on an OpenCL device -- a CPU OpenCL device in CI,
the GPU where there is one.

**The same tests, on the device.** ``pytest --device=gpu`` sets
:attr:`davinci.Settings.device` for the run, and the same tests, fixtures and
stored KLayout answers execute with the lane on; a device-only test is
deselected, not skipped, when no device is asked for, so a CPU run reports
zero skips. ``testing/gpu/`` adds what re-running cannot show -- that the
device *did* the work and gave the CPU's answers. CI does not run the device
checks; :doc:`../building` says how to run them on a machine with a GPU.

.. note::

   Performance work needs a number: before and after, on a named subject, on
   a quiet machine, one heavy job at a time -- two benchmarks in parallel
   measure each other, because the work is sized from free memory. A
   speedup that costs memory is a trade, and the trade belongs in the commit
   message. The benchmark tree is ``testing/performance/`` (``--performance``
   to collect it) and needs the corpus of :doc:`../tools`.

.. seealso::

   :doc:`cpp_route`
      The C++ route, which a GPU run takes too.
   :doc:`../guide/settings` and :doc:`../api/settings`
      ``device``, ``threads``, ``max_threads``, ``max_memory_gb`` and the
      reasoning behind each default.
   :doc:`../building`
      GPU support is a runtime setting, not a compile option: the C++ kernels
      reach the GPU through the OpenCL loader and driver.
   :doc:`../guide/hardware`
      What the GPU does and does not speed up, measured.

Selection verification and process lifetime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single explicit device still needs exact answers for each operation. Only its
speed gate is waived; cached inexactness is retained when AUTO is later narrowed
to that device. Test mode remains deliberately uncalibrated. Every measured
space call must decide at least one subject on the device, and every measured net
join must decide a query or pair there; complete hand-back is ineligible. Failed
space row delivery removes participation credit before the CPU fallback, so
matching fallback rows cannot certify device exactness.

The effective source (including a kernel-file override) is resolved once per
operation and passed unchanged to its build and both cache keys. Choice identity
also includes effective options, platform and driver versions, the CPU model,
thread count, exact CPU affinity mask, and the loaded reference engine image's GNU
build-id, read from its in-memory program notes. Replacing an installed pathname
cannot publish old-image evidence under a new build's identity; identical
reinstalls reuse evidence. A different mask requires new CPU costs,
even at the same CPU count: performance and efficiency cores or SMT siblings need
not have equivalent timing. Without a build-id, every process measures again and
the report explains why. Cache directories are created
0700 and files 0600; other owners or group/other-writable entries disable reuse
and writes, with a reason in the choice report. The directory is pinned by an
open descriptor throughout reads, locking and atomic publication, so renaming
its pathname cannot redirect later operations. Its ancestors are trusted as the
user's own cache folder, and the filesystem must enforce Unix ownership and modes.

Fork workers from a thread that has never run an OpenMP parallel region.
Calibration runs CPU pipelines on its calling thread. In a forked child, the
lane abandons inherited driver allocations without releasing them and resets
configuration and locks. Before fork, ``dl_iterate_phdr`` inspects mapped object
names in the parent, where loader locks still have their owning threads. It matches
``libOpenCL.so*`` basenames, whoever loaded them, plus exact vendor ICD object names
recorded during lane enumeration. A mapped object is recorded as an ICD when it owns
an exported ``clIcdGetPlatformIDsKHR`` or ``clGetPlatformIDs`` symbol; no driver
function is called by the scan. The lane also retains its flag set before its own
``dlopen``, covering loading and constructors. If any of these detects a runtime,
both lanes remain off for the child's lifetime, with this reason:
"the OpenCL driver was loaded before this process was forked; a forked child
does not reopen it". Driver locks held by vanished threads cannot be repaired
externally. A child whose parent never loaded the library configures normally.
This reset does not repair an inherited OpenMP runtime.

Ordinary isolated helpers retain a hard address-space limit (``RLIMIT_AS``).
A helper that loads a device driver is bounded in time and isolated from crashes,
not in memory: a vendor driver reserves large virtual ranges (more than 12 GiB for
one GPU driver), and enumerating or calibrating a device allocates little.
The caller chooses this exception for accelerator enumeration and OpenCL device
calibration (including math routing only for OpenCL or CLBlast backends). Such a
helper applies neither ``RLIMIT_AS`` nor ``RLIMIT_DATA``. It still uses one fresh
exec'd image, ``RLIMIT_CPU``, a wall deadline that sends ``SIGKILL`` to the helper's
whole process group, crash isolation, and an output size limit.
``SharedHelperMemory`` retains ordinary helpers' address-space accounting and is
a no-op in a driver helper, where there is no memory ceiling to lower.

Measured run admission
----------------------

A run reads versioned timing evidence without loading OpenCL. Each
operation measures the CPU and each exact device at two sizes (the smaller has
one quarter of the elements). Space adds a third, marker-heavy point: the small
box grid with a 700-dbu distance and shielding disabled, producing at least four
markers per edge. The first two points retain their 50-dbu distance and shielding.
Space fits ``fixed + per_edge * edges + per_marker * markers`` by nonnegative
least squares over all three points; nets retains its two-point input-cost fit.
The fit enumerates active coefficient sets, rather than clipping an unconstrained
fit. Context plus program load time is cached separately. Device evidence is keyed by the engine
image, kernel source, workload version and device identity (including driver and
build options), without the CPU team or affinity. CPU points have a separate key
including CPU model, thread count and exact affinity mask. One explicit device
calibration can therefore supply every deck worker. Missing or stale device
evidence keeps automatic execution on CPU without loading a driver. Missing CPU
points trigger three in-process CPU calls for space (two for nets), without
warm-ups or retries. The full workloads are bounded to 262,144 and 65,536 edges
for space (the marker-heavy point also has 65,536 edges), or 131,072 and 32,768 rings for nets. CPU points are cached in-process
and in private checksummed files; ``lane_choice()`` reports the seconds spent
measuring them on that setup (zero for a cache hit). Explicit ``lane_configure`` or
``DAVINCI_OPENCL_RECALIBRATE=1`` performs calibration; it deliberately opens the
driver and is a separate preparation step.

Each physical device has a run ledger shared by space and nets. A call opens
it only when that call's positive predicted saving, or accumulated positive
savings, strictly exceeds measured start-up. Once open, calls still require a
positive predicted saving. Before space calls, marker count is estimated from the
weighted markers-per-edge ratio of previous completed calls on the same operation
(space or isolated) and layer-handle pair. CPU calls also teach this ratio. A new
pair uses the calibration's large few-marker ratio; anonymous raw-span callers
use that ratio without sharing density. Hierarchical problems share history for
the lifetime of their owning pass. The run reset clears every history.

After a device call, the engine compares its measured complete pipeline time
(including delivery, ordering and merge) with the CPU prediction made from the
prior density. Newly measured startup is excluded because payback accounts for it
separately. The recent window is one completed call: a measured device time above
predicted CPU time stops that operation family for the rest of this run, even if
later calls are larger or target other layers. No empirical size or ratio cutoff
is used; equality is break-even. ``lane_choice()`` includes the fitted coefficients
and latest predicted/measured call. Calibration and explicit test/forced setup
bypass run feedback. The workload and evidence versions invalidate old fits.
User size restrictions remain available; default edge and ring cutoffs are zero.

The canonical marker order is the CPU pipeline's traversal order. CPU-only,
complete hand-back and failed-read paths perform no additional output ordering.
Successful device deliveries retain the two original edge indices in their
48-byte rows. The host keeps candidate polygon order and, only for pools above
64 edges, aggregate pool bounds and counts; it copies no pool edges and builds no
per-edge lookup. Hollow-subject eligibility uses the CPU's subject-grid test.
The key is (subject, subject edge, first shared pool-grid cell, pool edge order);
small pools use cell zero. The first shared cell follows directly from the two
original edge boxes and the local grid bounds. Full candidate edge offsets may
contain gaps, but preserve the CPU pool's relative order after filtering.
This is precisely the CPU's nested edge/cell/item traversal with first-visit stamping.
Shielding removes rows without
reordering them. A subject counting pass sorts the leading key. Parallel stable byte radix passes
finish its segments while their marker bytes are cache-local; workers reuse compact
rank buffers and skip constant key bytes. CPU hand-back rows keep their original
order within their subjects. Together the passes order the entire delivery in
linear row work.
Each delivered pair is checked against the CPU's counting filters and pair rules,
including its exact marker bytes. This validation costs one pair-rule call per
delivered row, rather than one for every admissible candidate. Invalid indices,
subjects, keys or marker bytes reject the whole delivery, including single-row
subjects. The check recomputes on CPU and emits one WARNING through the engine
logger with the operation, device, row count and unmatched count.
``lane_counters()['rejected_answers']`` counts these faults across both lanes;
the run summary names them as engine faults to report. Calibration cannot accept
CPU recovery as proof of device exactness. Ordering and validation remain inside
the device calibration timer; device benefit must survive their cost.

With deferred setup, ``lane_ready`` means that eligible cached measurements exist;
it does not assert that a context is open. On a run that keeps every command on the
host (``settings.device = "cpu"`` or ``settings.gpu = "off"``) ``lane_ready`` sets
nothing up for any caller -- no evidence read, no measuring child -- and reports only
a lane configured explicitly in the process (a test's or a calibration's). ``lane_device`` continues to describe
CPU execution until native admission opens the device.

What runs where, and why
------------------------

The rule (1.4.0): an exact device path -- every device row or pair re-derived on
the host with the CPU's own rules, so the answer is the CPU's byte for byte --
goes into ``"auto"`` even where it is not faster, unless a full chip is slower
by a minute or more, or its memory breaks the optimization curve (at the same
speed a run may not hold more memory; more only as it gets faster). What a
whole run gains or pays is measured on five reference designs and on the per-operation calibration; a kernel's
own gain never settles the question, because device start-up, transfers and
the host's re-derivation are part of the call. Below are those
measurements' conclusions, as of 1.4.0; the ``profile`` GPU check
(:doc:`../building`) gives any deck run's per-command share.

.. list-table:: The command families on the lane
   :header-rows: 1
   :widths: 14 30 56

   * - Family
     - On the device (``"auto"``)
     - On the CPU, and why
   * - Distance checks
     - One-layer ``space`` / ``isolated``; two-layer ``separation``,
       ``enclosing``, ``overlap``, ``enclosed`` (flat, and the deep pass's
       large problems); ``width`` / ``notch``; every kind under ``props_eq`` /
       ``props_ne`` between ``nets`` answers. Every marker re-derived by the CPU pair rules.
     - ``whole_edges``, ``negative`` and edge-id answers (other row forms);
       coordinates past +-2**29; deep problems of cells placed in a turned
       or mirrored orientation (the one-polygon leading-part order is the
       placement frame's); calls under the measured crossover.
   * - Connectivity
     - The net extraction's joins (``connect``, antenna, net-aware checks)
       where the device path holds no more host memory than the host join
       (two layers live at a time against every layer's columns for the
       whole extraction); the device decides pairs, the host re-derives each.
     - Extractions whose device path would hold more memory (long chains of
       layers); the unions; the antenna's per-net areas and perimeters
       (sums at memory bandwidth).
   * - Booleans and merges
     - The merges' box-cluster labelling (min-index labels, exact by
       construction); the Manhattan union on a compressed grid where every
       edge is axis-parallel.
     - ``and`` / ``not`` / ``or`` / ``xor`` and the sizer: the sweep's
       integer exactness has no cheaper re-derivation than the sweep itself;
       the compressed-grid union showed no gain to generalize from.
   * - Relations
     - ``interacting`` / ``not_interacting`` between merged layers (counted
       or not) through the nets' join: ring pairs sharing a point, each
       re-derived and classed on the host, the polygon pairs decided by an
       outline meeting or the odd parity of a ring's first-vertex holders,
       layers with holes included (their device path holds the int32 columns
       of every vertex and the pairs' arrays,
       where the CPU's streamed relation holds 40 B per receiver edge and
       nothing per argument polygon; the whole-chip run stays under its
       base's memory with them). Where the device relation is no faster
       than the CPU's, it is still taken by the rule above. ``not_outside`` / ``outside`` / ``overlapping``
       (uncounted) between merged layers: the same join proposes the polygon
       pairs sharing a point and the CPU's area test decides only the
       receiver polygons in a pair (sharing area is sharing a point, and that
       test answers "shares" only for a polygon holding a point of the
       argument), so the rows are the CPU's. A run (named or not) takes it
       only where the join -- 8 B a vertex and about 80 B a ring of both
       layers -- holds no more host memory than the area test (about 45 B an
       argument polygon, no copy of either layer), and refuses it before
       building anything otherwise: rare on a deck's layers, so mostly
       explicit lanes (tests) take it. ``inside`` of a merged
       rectilinear receiver takes its candidates (the polygons sharing area
       with the argument) the same way; the rest of it stays the CPU's.
     - ``covering`` / counted ``overlapping`` and ``inside`` of a receiver
       with a sloped edge: their own cover and containment tests per pair (a
       device path would pair the join's candidates with them, as above); ``with_length`` and the edge
       filters: a pass at memory bandwidth, the transfer costs more than the
       check. Raw (unmerged) layers: the count semantics are per stored ring.
   * - Density, sizing, angle, grid, scale
     - Density's overlapping windows (a step a fraction of the size, as
       IHP's 800 / 400 um): cut into cells (pitch gcd(step, size)), the
       cells' twice areas scanned on the host, the windows summed from them
       on the device -- a summed-area table and four corners per window, in
       the nets' lane program (so the CUDA build compiles it too) wherever
       that lane is already open (the merges' rule, no context opened for
       it), else by an installed math router where its calibration picks a
       device (``WindowSum2D``, OpenCL only; no deck run installs one).
       Exact by construction: integer cells, sums modulo 2**64 inside a
       bound the host proves (the cells' magnitudes sum within int64).
     - The density scan itself: it integrates every edge into the windows it
       opens into (no per-tile grid), a pass over the edges at memory
       bandwidth, and its grids are small (143 windows on a 35 mm2 IHP chip;
       GF180's deck has only global ratios), so the window sum is no
       workload. Angle: edge bounds are integer cross products (exact on a
       device, a pass at memory bandwidth), corner angles and the edge
       fallback take ``atan2`` in double / long double (no exact device
       form). On-grid: an integer remainder per vertex (a pass at memory
       bandwidth). Scale: one IEEE product and a round per coordinate (a
       column pass). The sizer: double offsets, then the exact boolean
       (above).

**A whole chip.** Three things bound the device's share of a deck run with, say, four
table workers. One worker of the four holds
the card (the device lock, so that the run pays one context), so three quarters of
the work cannot reach it, and which worker asks first decides what the device
sees. A deck forks a fresh worker per table, so
each worker that takes the card pays the lane's start-up again (a small part of what a device call
costs; the rest is the call itself on the worker's few threads). The
deep route answers most checks as
cell problems far under the measured crossover,
so a few dozen calls of several hundred reach the lane. And a device call
re-derives every row on the host, so a marker-dense check keeps the CPU's marker
work and adds the device's own: it cannot gain. The run's feedback stops such a
path: it judges each device call against the CPU's cost for the same call as the
run itself measured it -- a line fitted to the run's host-answered calls of that
operation and kind (``src/kernel/checks/lane/run_learning.hpp``: seconds = fixed
+ slope x the calibration line's variable work, or the edges of a relation; used
once three calls span a factor two with a positive slope, the calibration's
prediction before that) -- learned apart for the deep pass's problems (each on
one thread inside a parallel region). The stops and the lines are shared by every
table worker of the run through one page mapped when the engine loads: a worker's
first device call is judged by what the run's earlier workers measured, and the
workers after the first loss no longer pay a start-up to lose again. A relation in a worker whose card
another process holds is declined before it builds its device columns. The migration rule keeps these paths in ``"auto"`` (a full chip is slower by
seconds, not a minute); the memory they add is the context's.

**What the routes cost.** Opening a device costs the process its context --
about 0.2 GiB of host memory on either route -- so an automatic run opens a card through its slots (one lock file
per holder, as many as the machine has processor threads, the card's room
divided among the live holders at each call) and keeps it on the route whose
process holds the least host memory unless a heavier route is 1.5x faster on
the call: the CUDA route with
the data on the card over OpenCL (the loader, every installed vendor's
implementation and the program's just-in-time compiler). The pinned staging is 2 MiB a half, 18 MiB a process for both
operations.

**For later versions.** (1) The relation path's host memory: read the vertices
through the layer's own int64 points instead of int32 column copies, and bound
the pairs' arrays by streaming the join's answer. (2) ``covering`` (and counted
``overlapping``) as device candidates plus the CPU's cover test (``not_outside``,
``outside``, ``overlapping`` and ``inside``'s area step take the join's candidates
already). (3) A run where several table workers share
one card without each paying a context (a device service process) would let the
GPU take more than one worker's share of a deck run; today one of the deck's
workers holds the card and the others answer on the CPU. (4) The deep pass's
small problems batched into one lane call, so the device's per-call cost is paid
once per pass and its per-edge cost reaches every edge. (5) Done in 1.4.0 (above): the run feedback learns the CPU's real
per-call time from the run's own host calls; it may also take the learned line
into the admission itself, the device side learned the same way, so the first
losing call is not made. (6) The ``profile`` check on the full chips, per
release, to re-rank the candidates by measured share.
