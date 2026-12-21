.. _usage-15-settings:

Settings
========

Everything that configures a run is an attribute of one object,
``davinci.settings``. This page is the whole surface: every setting, its
default and its effect. Six defaults may come from the environment, because a
deck run is a process its runner starts and the deck names none of them:
``DAVINCI_DEVICE``, ``DAVINCI_GPU_DISTANCE_MIN_EDGES``, ``DAVINCI_GPU``,
``DAVINCI_GPU_DEVICES``, ``DAVINCI_MAX_GPU_MEMORY_GB`` and ``DAVINCI_MACHINE_PROBE``;
assigning the attribute still wins (:ref:`usage-environment-variables`); a deck's auto
setup assigns ``device`` from the runner's ``--device``, so ``DAVINCI_DEVICE`` does not
reach a deck run. Set the attributes
before opening a layout; a change takes effect for the work started after it.

.. contents:: On this page
   :local:
   :depth: 1

.. testcleanup:: *

   davinci.settings.device = "auto"
   davinci.settings.threads = None
   davinci.settings.max_memory_gb = None
   davinci.settings.temp_dir = None
   davinci.settings.on_zero_width_path = "warn"

The defaults
------------

.. doctest::

   >>> s = davinci.settings
   >>> s.device, s.threads, s.max_memory_gb
   ('auto', None, None)
   >>> s.mode, s.flat_ratio_force_flattening
   ('deep', 0.9)
   >>> print(s.temp_dir, s.memory_headroom())
   None None

A deck sets what it knows better:

.. code-block:: python

   import davinci

   davinci.settings.device = "cpu"            # or "gpu"; "auto" is the default
   davinci.settings.max_threads = 16          # a ceiling, not a request
   davinci.settings.max_memory_gb = 8         # a box, never a grant
   davinci.settings.temp_dir = "/fast/scratch"

Every setting
-------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Default
     - Meaning
   * - :attr:`~davinci.Settings.device`
     - ``"auto"``, or ``DAVINCI_DEVICE``
     - ``"auto"``, ``"cpu"`` or ``"gpu"``, for the whole run. The word is
       ``"gpu"``: ``"cuda"`` is **refused**, so the public vocabulary does
       not name one vendor. A run that may use the device (``"auto"`` or
       ``"gpu"``, :attr:`~davinci.Settings.gpu` not ``"off"``) uses it only
       where the lane's cached measurements predict a saving, with the same
       answers: every command answers on the host, as on a CPU run; the
       one-layer distance checks (``space``, ``isolated``) may run on the C++
       kernels' OpenCL device lane from
       :attr:`~davinci.Settings.gpu_distance_min_edges` up, and a large net
       extraction may join its rings there (:doc:`hardware`). Without a
       reachable GPU an ``"auto"`` run is a CPU run and a ``"gpu"`` run logs
       a warning; ``"cpu"`` keeps every command on the host. The setting is
       read when a command runs, so a change takes effect on the next
       command.
   * - :attr:`~davinci.Settings.gpu_distance_min_edges`
     - ``0``
     - An optional user restriction: the smallest size -- edges of a distance
       check's merged operand -- a GPU run offers a one-layer
       check (``space``, ``isolated``) to the C++ kernels' OpenCL device lane;
       ``None`` keeps every check on the host. The answer is the same either
       way. The default, 0, sets no size cutoff: the lane's cached
       measurements decide per call whether the device saves time.
       ``DAVINCI_GPU_DISTANCE_MIN_EDGES`` (a count, or ``none``) sets it for
       a run. Where the lane cannot answer -- a two-layer check, a
       coordinate past +-2**29 dbu (every coordinate of an int64 layout), a
       check over the device budget, a machine without an OpenCL GPU -- the
       C++ kernels answer. The net extraction has its own lane and its own
       optional minimum (``DAVINCI_GPU_NETS_MIN_RINGS``); its labels are the
       same either way. Until a machine has been measured
       (``DAVINCI_OPENCL_RECALIBRATE=1`` once), a GPU run stays on the CPU.
       The lane's switches (``DAVINCI_OPENCL_*``, in the table below), the
       device choice and the recalibration are on :doc:`hardware` and
       :doc:`../internals/device_path`.
   * - :attr:`~davinci.Settings.threads`
     - ``None``
     - An explicit size for the run's thread pool -- one OpenMP pool, used by
       the C++ kernels. ``None`` lets the engine choose -- and that choice is
       shared by API commands and deck runs, using the CPUs the process may
       use; see below.
   * - :attr:`~davinci.Settings.max_threads`
     - ``None``
     - A hard ceiling on that pool, never a request: the engine may use
       fewer threads, and a pool the embedding application already sized is
       never raised to meet it. With ``threads = 12`` and ``max_threads = 8``
       the pool is 8.
   * - :attr:`~davinci.Settings.max_memory_gb`
     - ``None``
     - A memory budget for the run, in GiB: participating projection, batch
       and resident-cache plans read it. It is not a process memory limit:
       temporary allocations and other held data can exceed it.
       ``None`` sizes
       against the machine's headroom. (``memory_ceiling_gb`` is a deprecated
       alias of this setting, kept for one release.)
   * - :meth:`~davinci.Settings.memory_headroom`
     - (a query)
     - The bytes still available under ``max_memory_gb``, measured against
       the run's current footprint; ``None`` with no ceiling.
   * - :attr:`~davinci.Settings.mode`
     - ``"deep"``
     - Compatibility hierarchy-semantics setting. ``"deep"`` is the **only**
       accepted value: ``"flat"`` raises ``NotImplementedError`` and anything
       else ``ValueError``.
   * - :attr:`~davinci.Settings.gpu`, :attr:`~davinci.Settings.gpu_devices`,
       :attr:`~davinci.Settings.max_gpu_memory_gb`,
       :attr:`~davinci.Settings.machine_probe`
     - ``"auto"``, ``None``, ``None``, ``"cached"``
     - Inputs of the resource planner ``davinci.machine.resources()``: the GPU
       switch (``"auto"``, ``"on"``, ``"off"``; ``DAVINCI_GPU``), device
       selectors (``DAVINCI_GPU_DEVICES``), a positive per-device GiB ceiling (``DAVINCI_MAX_GPU_MEMORY_GB``),
       and the probe mode (``"cached"``, ``"measure"``, ``"skip"``; ``DAVINCI_MACHINE_PROBE``).
       The switch also gates GPU execution: ``"off"`` keeps every command on the host whatever
       :attr:`~davinci.Settings.device` says (the tests' CPU path), ``"on"`` asks for the GPU.
   * - :attr:`~davinci.Settings.flat_ratio_force_flattening`
     - ``0.9``
     - The router of :ref:`usage-the-flatness-ratio-and-how-a-command-routes-on-it`:
       flatness strictly above it flattens and runs flat, at or below it runs
       deep. Band ``[0.0, 1.0)``.
   * - :attr:`~davinci.Settings.temp_dir` / :meth:`~davinci.Settings.resolve_temp_dir`
     - ``None``
     - Where spill files go, created and checked for writing when assigned.
       ``None`` means the platform temp directory, which on many Linux
       installs is a RAM-backed tmpfs -- point it at real storage when a run
       is memory-bound. ``resolve_temp_dir()`` is the directory actually used.
   * - :attr:`~davinci.Settings.on_zero_width_path`
     - ``"warn"``
     - Policy for a path with no width.
   * - :attr:`~davinci.Settings.on_degenerate_ring`
     - ``"warn"``
     - Policy for a ring with fewer than three distinct points.
   * - :attr:`~davinci.Settings.on_collinear_ring`
     - ``"warn"``
     - Policy for a ring whose points all lie on one line.
   * - :attr:`~davinci.Settings.on_malformed_xy`
     - ``"warn"``
     - Policy for an XY record that is not a whole number of points.

Every setter validates, and the message names the legal values:

.. doctest::

   >>> s.device = "cuda"
   Traceback (most recent call last):
   ValueError: settings.device must be "cpu", "gpu" or "auto", got 'cuda'
   >>> s.mode = "flat"
   Traceback (most recent call last):
   NotImplementedError: settings.mode = "flat" is not supported: deep is the only mode. ...
   >>> s.threads = 0
   Traceback (most recent call last):
   ValueError: settings.threads must be a positive int, got 0
   >>> s.flat_ratio_force_flattening = 1.0
   Traceback (most recent call last):
   ValueError: settings.flat_ratio_force_flattening must be in [0.0, 1.0) ...
   >>> s.on_zero_width_path = "explode"
   Traceback (most recent call last):
   ValueError: settings.on_zero_width_path must be one of 'ignore', 'warn', 'error', got 'explode'

.. warning::

   **``mode`` and ``flat_ratio_force_flattening`` are different things.**
   ``mode`` is the run's semantics and has one legal value. The router is the
   ratio setting, and it chooses *per layer* which of two implementations
   answers the same question -- see :ref:`syntax-deep-and-flat-where-a-command-runs`.

Memory: a ceiling, and a query
------------------------------

``max_memory_gb`` is a planning budget, not an RSS limit. Projection builders
read the tightest of physical memory, the cgroup limit and this setting
(``davinci.placement._memory_box_bytes``). Participating caches and component
totals use it to bound retention or batch sizes. These checks do not account
for the process's complete live allocation, so a command can exceed the
budget.

The host's available-memory reading is ``davinci.host.host_free_bytes``:
available physical pages, tightened by the remaining cgroup allowance.
It is distinct from the configured projection budget and from the RSS query
below. There is no run-wide slab watchdog.

:meth:`~davinci.Settings.memory_headroom` is a **query**, not a setting: the
bytes still available under the ceiling, measured against the run's current
footprint, so two calls during a run give two different and equally correct
answers. With no ceiling it answers ``None``:

.. doctest::

   >>> s.max_memory_gb = 8
   >>> s.memory_headroom() > 0
   True
   >>> s.max_memory_gb = None
   >>> print(s.memory_headroom())
   None
   >>> s.max_memory_gb = -1
   Traceback (most recent call last):
   ValueError: settings.max_memory_gb must be positive or None, got -1

The heap's thresholds
---------------------

One process-wide choice is made when the engine is imported, not through
``davinci.settings``: two thresholds of the C library's heap are fixed. The
**trim threshold** (4 MiB): free memory at the top of a heap beyond it goes back
to the operating system as soon as a block is freed. Left to itself, glibc
raises it as large blocks come and go (up to 64 MiB) and never returns the top
of a worker thread's heap on request, so memory a threaded pass had freed stayed
resident in every worker's heap. The **mmap threshold** (32 MiB): a block this
large or larger is a mapping of its own. Fixing the trim threshold alone also
stops glibc raising its mmap threshold, which then stays at 128 KiB and makes
every larger block a fresh mapping, which was measured slower on deck runs, so
it is fixed at the size glibc's own adjustment reaches. The effect of the two
thresholds on peak memory and time was measured when they were chosen and was
not re-measured since.

``DAVINCI_MALLOC_TRIM_THRESHOLD`` and ``DAVINCI_MALLOC_MMAP_THRESHOLD`` override
them before the import: a byte count, or ``0`` to leave that threshold to the C
library (both ``0``: the C library's own behaviour). What import applied is
``davinci._core.MALLOC_THRESHOLDS``, ``(trim, mmap)`` in bytes.

The malformed-input policies
----------------------------

The four ``on_*`` settings say what the reader does with a finding rather than
letting it guess. Each takes ``"warn"`` (the default: one warning per layer per
kind, with the count), ``"ignore"`` or ``"error"`` (the read raises, on the
first layer that finds one), so a file that lies about itself fails loudly
instead of producing a plausible wrong answer. **The policy does not change
the geometry**: what the reader keeps or drops it goes on keeping or dropping;
the policy decides only whether you hear about it.

.. doctest::

   >>> s.on_zero_width_path = "error"
   >>> s.on_zero_width_path
   'error'
   >>> s.on_zero_width_path = "warn"

.. _usage-threads-and-why-the-default-leaves-cores-idle:

``threads``, and why the engine's rule leaves cores idle
--------------------------------------------------------

The run has one thread pool: one OpenMP runtime serves the C++ kernels. Every
parallel operation splits across
the pool and ends on a barrier, so it costs what its **slowest share** costs.
Sized to every core, there is always a slow share, and the program pays for it
once per operation. The answer does not depend on the pool size; the time
does. The engine's rule is two thirds of the cores, a point chosen from
measurements of a large merge when the rule was set; the thread-count timings
were not re-measured since, so measure on your own machine before you
size the pool for speed. Two thirds **of what**:

- usable CPUs are the process affinity count, limited by the cgroup v2 CPU
  quota rounded up;
- a service reserve leaves two usable CPUs free, or four from 48;
- two ``/proc/stat`` readings 0.2 seconds apart give an idle fraction,
  scaled to usable CPUs and rounded down to at least one;
- with ``u = min(max(1, usable - reserve), idle)``, the automatic team is
  ``max(1, u - u // 3)``.

C++ caches the idle observation once per process and recalculates the budget
when usable CPUs change. A host application's original OpenMP team differing
from usable CPUs is adopted and never raised. Explicit ``threads`` wins;
``max_threads`` caps either choice. API commands and deck runs use this same
context. :func:`davinci.host.resolve_threads` reads the result;
:func:`davinci.run_setup` reports it, including ``machine_cores`` and
``usable_cores``, and logs it once at INFO.

.. code-block:: python

   import davinci

   decision = davinci.run_setup()   # sizes the pool by the rule above
   print(decision["threads"], decision["machine_cores"])

Set it yourself when you know better:

.. doctest::

   >>> s.threads = 8      # an explicit count
   >>> s.threads
   8
   >>> s.threads = None   # back to the engine's own choice

If your application has already sized the pool to something other than the
usable CPU count, Davinci adopts that and leaves it alone (unless
``threads`` or ``max_threads`` is set). It reads the size from the engine's own
OpenMP runtime.

.. note::

   ``max_threads`` and ``max_memory_gb`` are the settings a deck
   runner's auto setup sets from the run's plan
   (``davinci.machine.plan_run``) and shares across the tables it runs
   at once (``device`` it sets from the runner's ``--device``, ``"auto"``
   unless given); a ``--max_threads`` or ``--max_memory_gb`` given to the runner
   is named in its ``[PLAN]`` line, not used. :doc:`../tuning/index` is the
   page on bounding a run on a machine.

.. _usage-environment-variables:

Environment variables
---------------------

Configuration is ``davinci.settings``. Only the first six variables below are
a supported interface: they are the defaults of settings, read when the package
is imported, so a deck run can change them without a deck edit; assigning the
setting still wins (a deck's auto setup assigns ``device`` from the runner's
``--device``). The other variables the engine reads (found by searching
the 1.3.1 source for ``DAVINCI_``) are listed too. Davinci 1.4.0 also reads
device-lane and test knobs not described here: ``DAVINCI_GPU_ROUTE``,
``DAVINCI_CUDA_UVM_FORM``, ``DAVINCI_DENSITY_WINDOWS_HOST``,
``DAVINCI_LANE_DENSITY_MIN_CELLS``, ``DAVINCI_LANE_MERGE_MIN_BOXES``,
``DAVINCI_LANE_TANDEM_SHARE``, ``DAVINCI_LANE_UNION_HOST`` and
``DAVINCI_LANE_UNION_MIN_BOXES``. The GPU lane switches decide where a GPU run's lane computes and where
it caches, not the answer. The diagnostics write to stderr and change no
answer, except ``DAVINCI_NATIVE_STRICT=1``,
which makes a guarded call raise; the implementation-study switches have no
supported use and change how an answer is computed, not what it is; the
test-only and internal ones are not for a run.

.. list-table::
   :header-rows: 1

   * - Variable
     - Kind
     - Read in
     - Effect
   * - ``DAVINCI_DEVICE``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``device``: ``auto`` (unset), ``cpu`` or ``gpu``.
   * - ``DAVINCI_GPU_DISTANCE_MIN_EDGES``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``gpu_distance_min_edges``: a count, or ``none``.
   * - ``DAVINCI_GPU``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``gpu``: ``auto``, ``on`` or ``off``.
   * - ``DAVINCI_GPU_DEVICES``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``gpu_devices``.
   * - ``DAVINCI_MAX_GPU_MEMORY_GB``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``max_gpu_memory_gb``: a positive number of GiB (a job's share of a shared GPU).
   * - ``DAVINCI_MACHINE_PROBE``
     - supported
     - ``python/davinci/settings.py``
     - Default of ``machine_probe``: ``cached``, ``measure`` or ``skip``.
   * - ``DAVINCI_GPU_NETS_MIN_RINGS``
     - GPU lane
     - ``python/davinci/_cppgpu.py``
     - On a GPU run, the smallest net extraction (in rings) offered to the
       nets lane: a count, or ``none`` to keep every extraction on the host.
   * - ``DAVINCI_OPENCL_DEVICE``
     - GPU lane
     - ``src/kernel/checks/lane/driver.cpp``
     - Which OpenCL device(s) the lane may use: comma-separated
       platform:device indices, PCI keys, or case-insensitive name
       substrings; defaults to ``settings.gpu_devices`` when unset.
   * - ``DAVINCI_OPENCL_ANY_DEVICE``
     - GPU lane
     - ``src/kernel/checks/lane/driver.cpp``, ``python/davinci/_cppgpu.py``
     - ``1`` lets the lane use a CPU OpenCL device too (to check a deck with
       the lane's answers on a machine without a GPU).
   * - ``DAVINCI_OPENCL_CACHE``
     - GPU lane
     - ``src/kernel/checks/lane/driver.cpp``
     - Where the built kernels and the measured choices are cached; by
       default ``$XDG_CACHE_HOME/davinci/opencl``, else
       ``~/.cache/davinci/opencl``; ``""`` turns the cache off.
   * - ``DAVINCI_OPENCL_RECALIBRATE``
     - GPU lane
     - ``src/kernel/checks/lane/choice.cpp``, ``python/davinci/_cppgpu.py``
     - ``1`` remeasures the per-operation device choices (see
       :doc:`hardware`).
   * - ``DAVINCI_MACHINE_CACHE``
     - machine probe
     - ``src/kernel/machine/profile.cpp``
     - Where ``davinci.machine`` caches the machine profile (empty: no
       cache); by default ``$XDG_CACHE_HOME/davinci/machine``, else
       ``~/.cache/davinci/machine``.
   * - ``DAVINCI_MALLOC_TRIM_THRESHOLD``, ``DAVINCI_MALLOC_MMAP_THRESHOLD``
     - heap
     - ``python/davinci/_core.pyx``
     - The C library heap's two thresholds, read at import (see
       `The heap's thresholds`_).
   * - ``DAVINCI_COMMAND_PROFILE``
     - diagnostic (default off)
     - once at import
     - ``1`` makes every outermost routed command emit a ``[CMD]`` line through
       the native run logger: its name, wall seconds, the growth of the
       device lane's counters during it (calls, markers, net joins, relation
       calls, merge clusters), the process's resident MiB before and after it
       and its resident high-water mark after it, with the process id, so a
       deck run's output -- its table workers included -- carries a
       per-command time and memory profile. ``python -m testing.gpu_checks
       profile`` runs a deck with it and aggregates the lines. Off, nothing is
       timed.
   * - ``DAVINCI_FLAT_LOG``
     - diagnostic (default on)
     - once at import
     - ``0`` silences flatten build diagnostics. Otherwise each actual C++
       region build or cached host ratio projection emits a ``[FLAT]`` line
       through the native run logger to stderr, with layer, triggering command,
       reason, stored rows, layout cells, flat polygons and vertices, estimated
       retained region bytes, build wall seconds, resident MiB before/after and
       process id; a deep command's resolve that copied rows into their
       groups' frames emits one too, with the halo, the contact pairs and the
       lattice rows it grouped on after the memory. Cache hits emit nothing. Region bytes use the route's
       estimate (16 bytes per vertex plus 64 per polygon); host bytes count
       the projection's coordinate and size columns. ``davinci.cpproute.log_summary()``
       logs ``[ROUTE]`` counts for C++ answers, hand-backs and refusals, plus
       flatten event totals for this process, on demand.
   * - ``DAVINCI_HIER_DEBUG``
     - diagnostic
     - ``src/kernel/hier/two_layer.cpp``, ``src/kernel/hier/merge_audit.cpp``
     - Hierarchical driver and merge-audit trace.
   * - ``DAVINCI_HALO_PROFILE``
     - diagnostic
     - ``src/kernel/hier/halo_map.cpp``
     - Halo-map timings.
   * - ``DAVINCI_LIFT_PROFILE``
     - diagnostic
     - ``src/kernel/hier/lift_clip.cpp``
     - Deep-boolean lift timings.
   * - ``DAVINCI_CLIP_PROF``
     - diagnostic
     - ``src/kernel/operations/edge_polygon_set_clip_operation.cpp``
     - Edge-clip timings.
   * - ``DAVINCI_MEM_DEBUG``
     - diagnostic
     - ``src/kernel/geometry/polygon_merger.cpp``, ``src/kernel/geometry/polygon_healer.cpp``
     - Merge and heal memory trace.
   * - ``DAVINCI_MEM_PROBE``
     - diagnostic
     - ``src/kernel/common/mem_probe.hpp``
     - A memory trace at stage boundaries, in a release build.
   * - ``DAVINCI_DISTANCE_ENGINE_DEBUG``
     - diagnostic
     - ``src/kernel/checks/distance_checks.cpp``
     - Distance-kernel trace.
   * - ``DAVINCI_DISTANCE_ENGINE_DEBUG_MIN_EDGES``
     - diagnostic
     - ``src/kernel/checks/distance_checks.cpp``
     - Keeps that trace quiet for checks below this many edges.
   * - ``DAVINCI_SEPARATION_DEBUG``
     - diagnostic
     - ``src/kernel/api/polygon_set.cpp``
     - Separation-check phase timings.
   * - ``DAVINCI_DEBUG``
     - diagnostic
     - ``src/kernel/api/polygon_set.cpp``
     - The same timings, under the general name.
   * - ``DAVINCI_COMPONENT_UNION_PROFILE``
     - diagnostic
     - ``src/kernel/geometry/boolean_engine.cpp``
     - Component-union timings.
   * - ``DAVINCI_OPEN_PROFILE``
     - diagnostic
     - ``src/core/hierarchy/layout_database_probe.cpp``
     - One ``[open-profile]`` line per layout open, with its phase times.
   * - ``DAVINCI_NETS_LANE_TRACE``
     - diagnostic
     - ``src/kernel/checks/lane/driver.cpp``,
       ``src/kernel/connectivity/net_components.cpp``
     - One line per net join on the device lane.
   * - ``DAVINCI_NATIVE_STRICT``
     - diagnostic
     - ``python/davinci/_native_guard.py``
     - ``1`` raises when a command reaches Python execution outside the
       allowed modules; ``count`` only records such calls. Off by default.
   * - ``DAVINCI_ROUTE_SELECT``
     - implementation study
     - ``python/davinci/_cpphier_route.py``
     - How a gated read chooses between the hierarchical and the flat C++
       answer: ``constants`` (the default), ``probe``,
       ``probe_neighbour_checks``, ``force_flat``, ``force_hier`` or
       ``fuzz:<integer>``.
   * - ``DAVINCI_LIFT_EXACT``
     - implementation study
     - ``src/kernel/hier/lift_clip.cpp``
     - Every lifted piece through the exact boolean, to compare it with the
       slab sweep.
   * - ``DAVINCI_LIFT_BIG``
     - implementation study
     - ``src/kernel/hier/lift_clip.cpp``
     - The lift's large-piece bound, in vertices.
   * - ``DAVINCI_LIFT_TILE``
     - implementation study
     - ``src/kernel/hier/lift_clip.cpp``
     - The lift's tile size, in intruder vertices.
   * - ``DAVINCI_BOOLEAN_TILE_DENSITY``
     - implementation study
     - ``src/kernel/geometry/boolean_engine.cpp``
     - The flat boolean's target items per tile.
   * - ``DAVINCI_CONSUMING_UNION``
     - implementation study
     - ``src/kernel/geometry/boolean_engine.cpp``
     - ``0`` or ``false`` switches the consuming union off.
   * - ``DAVINCI_LANE_CALIBRATION_DIVISOR``, ``DAVINCI_LANE_HAND_BACK``,
       ``DAVINCI_LANE_NET_HAND_BACK``, ``DAVINCI_LANE_FAIL_READ_BACK``,
       ``DAVINCI_LANE_WORK_GROUP``, ``DAVINCI_LANE_KERNEL_FILE``,
       ``DAVINCI_LANE_RUN_COSTS``
     - tests only
     - ``src/kernel/checks/lane/``
     - Switches the test suite uses to exercise the device lane (smaller
       calibration workloads, forced hand-backs and failures, a fixed work
       group, a kernel source file, fixed cost lines for an automatic run's
       CPU/GPU split, per route with ``space/<route>=...``). Not for a run.
   * - ``DAVINCI_MACHINE_TASK``
     - internal
     - ``src/kernel/machine/isolated_call.hpp``
     - Set by the engine for the child process of an isolated machine
       probe; never set it by hand.
   * - ``SOURCE_DATE_EPOCH``
     - reproducible output
     - ``src/core/io/gds_writer.cpp``
     - The timestamp the GDS writer stamps, instead of the clock.
   * - ``DAVINCI_COVERAGE``
     - build time
     - ``python/setup.py``
     - ``DAVINCI_COVERAGE=1`` selects a local coverage build of the
       extensions (not run in CI); not read at run time.

``DAVINCI_DEBUG`` is also a compile-time define, and ``DAVINCI_DBG``,
``DAVINCI_DBGF``, ``DAVINCI_DEBUG_ENABLED``, ``DAVINCI_EDGE_BOOL_SORT`` and
``DAVINCI_EDGE_INTERSECTIONS_SORT`` are preprocessor macros, not environment
variables.

.. seealso::

   :doc:`../commands/settings`
      The compact table.
   :doc:`../api/settings`
      :class:`davinci.Settings`, every property with the engine's own notes.
   :doc:`../tuning/index`
      Thread and memory ceilings for a run, a regression and a machine.
   :doc:`../internals/cpp_route`
      What the C++ route answers.
   KLayout
      KLayout's knob is ``threads`` (``DRC#threads``) and its tiling family
      (``tiles``, ``tile_size``, ``tile_borders``); Davinci adds the device
      axis and the memory ceiling and has no tiling mode --
      participating native operations plan their own batches and caches.
