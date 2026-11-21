.. _tuning:

Run setup and tuning
====================

This chapter is about the two resources a run consumes -- threads and memory
-- and how to bound them: the engine's own settings, the ceilings the PDK deck
runners take on their command lines and how they divide them among worker
processes, and the headroom a run must leave for the machine it shares.

.. contents:: On this page
   :local:
   :depth: 2

.. testsetup:: *

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)

.. testcleanup:: *

   davinci.settings.max_memory_gb = None

The knobs today
---------------

The settings that bound a run and say where it runs, all on
:data:`davinci.settings`. Two of them take their defaults from the
environment (``DAVINCI_DEVICE``, ``DAVINCI_GPU_DISTANCE_MIN_EDGES``); an
assignment wins. :doc:`../guide/settings` lists every setting and the environment
variables in full.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - setting
     - what it does
   * - :attr:`~davinci.Settings.threads`
     - How many threads the run's one OpenMP pool holds -- it serves the C++
       kernels. ``None`` (the default) leaves the choice to the engine:
       C++ sizes the default from the usable CPU budget for API commands
       and deck runs alike; :func:`davinci.run_setup` reports it. The
       default leaves a service reserve and a third of the idle budget
       free; see below. An explicit number is honoured up to ``max_threads``.
   * - :attr:`~davinci.Settings.max_threads`
     - A ceiling on the pool, or ``None`` (the default). Never a request:
       the engine may use fewer, and a pool the host application sized is
       never raised to meet it.
   * - :attr:`~davinci.Settings.max_memory_gb`
     - A memory planning budget in GiB, or ``None`` (the default) to
       size against the machine's headroom. Participating projection,
       cache and batch planners read it; temporary allocations and
       other held data can exceed it.
   * - :attr:`~davinci.Settings.device`
     - ``"cpu"`` (the default), ``"gpu"`` or ``"auto"`` (the CPU today).
       The word is ``"gpu"``; the backend's own name is refused. Where the
       work runs, not how much of the machine it may take.
   * - :attr:`~davinci.Settings.gpu_distance_min_edges`
     - On a GPU run, the merged operand size in edges from
       which a one-layer distance check (``space``, ``isolated``) runs on the
       C++ kernels' OpenCL device lane, where the cached measurements predict
       a saving against the same machine's cores; 0 (no size cutoff) by
       default. ``None`` keeps every check on the host.
   * - :attr:`~davinci.Settings.temp_dir`
     - Where spill files go when a pass is written out; defaults to the
       system temporary directory.

.. BEGIN generated:scaling

More CPUs and a larger memory budget
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On 8 measured designs (50 GiB budget, alone), 12 to 24 physical cores gave 1.07×–1.73× speed-up, and 12 to 48 CPUs 1.14×–2.04×. `basilisk` and `FMD_QNC_tetrisc_top` peak at 47.9–50.3 GiB from 24 CPUs on, at the 50 GiB budget that sets how many tables are admitted at once, so more CPUs gain less there.
Above 24 CPUs, extra CPUs are second hardware threads. Small neighbouring
differences may be run-to-run noise. The 12-CPU baseline is from the same
50 GiB, alone run.
`Core scaling <https://github.com/mabrains/davinci/blob/main/docs/RESULTS.md#core-scaling>`__ has wall time, peak memory, CPU-seconds,
the unequal-CPU KLayout comparison and the same-CPU memory-budget trade.

The budget comparison changes both the memory budget and machine sharing;
it does not isolate either cause. Compare the wall time and peak memory together.

``caravel_180056c6``: the release run took 1172.2 s at 9.55 GiB peak; KLayout took 995.9 s at 17.73 GiB peak (0.85× KLayout time / Davinci wall, so Davinci was slower). At the same 12 CPUs with 50 GiB alone, Davinci took 519.8 s (2.26× release / alone wall) at 27.53 GiB peak (2.88× alone / release peak); KLayout time / Davinci wall became 1.92×, and KLayout peak / Davinci peak 0.64× (Davinci uses more memory).

.. END generated:scaling

The defaults, as a fresh process reports them:

.. doctest::

   >>> s = davinci.settings
   >>> s.device, s.threads, s.max_memory_gb
   ('cpu', None, None)
   >>> s.memory_headroom()   # None: no ceiling is set

Threads: the default leaves a third of the idle budget free
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every parallel operation splits its work across the pool and ends on a
barrier, so it costs what its **slowest share** costs. Sized to every core
there is always a slow share -- another process, a service, an interrupt --
and the run pays for it once per operation. So the pool
:func:`davinci.run_setup` sizes is not every core.

.. note::

   **Small work runs better on few threads; large work on many.** Most
   operations of a rule deck run on a small testcase have small inputs, and
   splitting a small kernel many ways costs more in coordination than the
   kernel costs to run; a boolean across a whole chip is the opposite case.
   There is a crossover between the two, and the engine does not yet know
   where a given run sits. The trade-off was measured on earlier builds of the
   engine and is **not measured for 1.3.1**.

   Two practical consequences. A deck runner that runs many small testcases
   at once is better served by a few threads per worker process, which is why
   the PDK runners divide the run's thread ceiling among their workers. And a
   single large run on a quiet machine should keep the default. Sizing the
   pool from the *work* rather than from the machine is not built.

With ``threads = None``, C++ chooses the same default for API commands
and deck runs. Usable CPUs are the process's affinity count, limited by the
cgroup v2 CPU quota rounded up. The service reserve is two CPUs, or four
from 48 usable CPUs. The idle count comes from two ``/proc/stat`` samples
0.2 seconds apart, scaled to usable CPUs and rounded down to at least one.
Let ``u`` be the smaller of that idle count and ``max(1, usable - reserve)``;
the default is ``max(1, u - u // 3)``.

The idle observation is cached once per process; the budget is recalculated
when usable CPUs change. If the host application's original OpenMP team
differs from the usable count, its team is adopted and never raised.
Explicit ``threads`` wins over the default, and ``max_threads`` caps either
answer. :func:`davinci.host.resolve_threads` reads this compiled decision;
:func:`davinci.run_setup` reports it, including ``machine_cores`` and
``usable_cores``. Settings reach C++ before each native command.

.. code-block:: python

   davinci.settings.threads = 8      # an explicit count, honoured as written
   davinci.settings.threads = None   # back to the engine's choice

.. warning::

   The pool is process-wide and is set once. Set ``threads`` before the first
   command of the run, not between rules: the OpenMP pool is torn down and
   rebuilt on every change.

Memory: a ceiling tightens, and it is a query too
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The engine sizes its single-pass work -- the slabs of the interaction search,
the batches of the merge -- from the memory it believes is available, which
it reads from the kernel. On a machine you share, or under a job scheduler,
what is free at the start is not what the run may take. Set
:attr:`~davinci.Settings.max_memory_gb` and every such decision budgets
against the ceiling instead; :meth:`~davinci.Settings.memory_headroom` reports
the bytes still available under it, measured against the run's current
footprint:

.. doctest::

   >>> davinci.settings.max_memory_gb = 6
   >>> headroom = davinci.settings.memory_headroom()
   >>> isinstance(headroom, int) and 0 < headroom <= 6 * 2**30
   True
   >>> davinci.settings.max_memory_gb = None
   >>> davinci.settings.memory_headroom() is None
   True

.. note::

   The budget does not enforce an RSS limit. Participating native
   operations can refuse a projected allocation that exceeds their budget,
   while other allocations and retained data can grow past it. On a machine
   without swap, the operating system can kill a run that outgrows memory.

The deck runners' ceilings
--------------------------

The PDK deck runners (``run_drc.py`` of the IHP SG13G2 and GF180MCU decks)
take the ceilings on the command line and hand them to the engine before any
rule runs. The ceilings are the same flags in both; how the
tables are spread over worker processes differs:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - flag
     - meaning
   * - ``--max_threads N`` (aliases ``--thr``, ``--density_thr``), both runners
     - The engine thread ceiling of the run. It sets
       :attr:`~davinci.Settings.threads` when given (one thread at least);
       when omitted the engine decides as above. With several workers it is
       split between them.
   * - ``--max_memory_gb G``, both runners
     - The memory ceiling of the run. It sets
       :attr:`~davinci.Settings.max_memory_gb` when given (1.5 GiB at least);
       when omitted the engine decides.
   * - ``--table_jobs N``, the IHP SG13G2 runner
     - How many rule tables run at once, each in a worker forked **after** the
       layout is read and the shared layers are derived, so the read and the
       shared derivations are paid once. The thread ceiling is split between
       the workers and the run's memory is kept under ``--max_memory_gb``.
       The default, 1, runs the tables one after another in one process.
       This runner has no ``--mp``.
   * - ``--small_run_points P``, the IHP SG13G2 runner
     - With ``--table_jobs`` above 1: a design of at most ``P`` placed points
       (every cell's points as the reader's probe counts them at open, times
       the copies the top cell places) runs its tables one after another in
       one process instead of forking workers, with the same report; ``0``
       always forks. The default is the deck's ``SMALL_RUN_PLACED_POINTS``
       (100,000 in ``ihp_sg13g2.py``).
   * - ``--mp N`` (alias ``--m``), the GF180MCU runner
     - How many tables run at once. The full deck runs its tables in workers
       forked after one layout read and the shared setup; named tables
       (``--table``) run as children of their own. **Supplied ceilings are
       divided by the children actually running**, with floors of
       **1 thread** and **1.5 GiB** per child; the floors, and a command that
       grows past its share, can take the whole run past what was asked
       for. Its default is the machine's headroom budget below (22 on a
       24-thread machine, 44 on 48 threads, otherwise the core count minus
       one twelfth).

.. code-block:: bash

   # IHP SG13G2: four tables at once, a budget of 20 threads and 18 GiB in all
   python3 run_drc.py --path=design.gds --table_jobs=4 --max_threads=20 --max_memory_gb=18

   # GF180MCU: the same budget over 4 workers of 5 threads / 4.5 GiB
   python3 run_drc.py --path=design.gds --mp=4 --max_threads=20 --max_memory_gb=18

   # one table in one process, everything the engine decides
   python3 run_drc.py --path=design.gds --table=metal1

The aim of the division is that **the sum of the concurrent peaks stays
under the budget**: a harness that starts *N* processes with *T* threads each
is *N x T* threads to the machine, and *N* peaks of memory at once. Sizing the
per-process ceiling from the run's total and the worker count is an admission
budget, not an enforced limit: the memory the parent holds, the per-child
floors and a command's own growth are not bounded by the division. The
floors keep a large worker count from starving each child of the minimum it
needs to open a layout at all.

Leaving headroom for the machine
--------------------------------

A run, a regression, a benchmark, or any set of them running at once, may use
at most the machine's capacity **minus a reserve** for the services that were
already running when it was idle -- the desktop session, editors, a CI runner,
the kernel's own page cache. The reserve is a floor measured per machine, not
a formula; two common shapes, for example:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - machine
     - hardware
     - reserve (never used by the run)
     - budget for all jobs together
   * - a workstation with a desktop session
     - 24 threads, 31 GB, a swap file
     - 2 threads, 4 GB
     - **22 threads, 20 GB peak**
   * - a shared compute host with a CI runner, no swap
     - 48 threads, 63 GB
     - 4 threads, 6 GB
     - **44 threads, 52 GB peak**

Three things make the numbers mean something:

- **The budget is for the sum of concurrent jobs**, not per job. Three
  regressions at 16 workers each are 48 processes.
- **Swap is not headroom.** Swap keeps the machine alive; a run that pages is
  no longer a measurement. On a machine without swap an over-budget job is a
  hard out-of-memory kill.
- **Measure occupancy, not the load average**, when deciding how much to take:
  two ``/proc/stat`` samples 0.2 s apart say what is busy now; the one-minute
  load average lags by a minute.

The ``--mp`` default of the GF180MCU runner is this budget's thread
count, and ``--max_threads`` / ``--max_memory_gb`` are how a run states its
share of it in every runner.

The run setup, and how to inspect it
------------------------------------

Davinci chooses one resource setup for a run and writes it to the logger once,
at INFO. :func:`davinci.run_setup` returns the same decision as a plain
dictionary: the resolved device and thread count, the two ceilings,
``machine_cores``, ``usable_cores``, the measured ``idle_cores`` and the
``reserve_cores`` left
for the machine's own services.

.. code-block:: python

   import davinci

   davinci.settings.max_threads = 2
   davinci.settings.max_memory_gb = 2

   print(davinci.run_setup())

.. autofunction:: davinci.run_setup
   :no-index:

Ceilings, and what they mean
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``max_threads`` is a hard ceiling on the thread pool; the engine may use
fewer threads. ``max_memory_gb`` is a planning budget for participating
planners, and temporary allocations and other held data can exceed it.
Set them before opening a layout.

:attr:`~davinci.Settings.threads` stays the explicit override and is capped by
``max_threads`` -- ``threads = 12`` with ``max_threads = 8`` gives an
eight-thread pool. A pool an embedding application has already sized is adopted
as it is and never raised.

:attr:`~davinci.Settings.device` keeps ``"cpu"`` as its default and accepts an
opt-in ``"auto"``, which resolves to the cpu and says so in the log. It never
moves a run to the GPU merely because a
GPU exists.

The pool rule
^^^^^^^^^^^^^

Without an explicit pool, C++ uses the usable CPUs (process affinity,
limited by the cgroup CPU quota) and the idle-budget formula above for
API commands and deck runs alike. The idle observation is cached once
per process; the budget is recalculated when usable CPUs change. The
service reserve is two CPUs, or four from 48 usable CPUs. An original
host OpenMP team that differs from the usable count is adopted and
never raised; ``max_threads`` caps the result. One pool serves the
C++ kernels, and the engine sizes it through its own extension.

Memory enforcement
^^^^^^^^^^^^^^^^^^

``max_memory_gb`` is read by participating projection, cache and batch
planners. ``davinci.placement._memory_box_bytes`` tightens the physical and
cgroup limits by this configured budget; ``davinci.host.host_free_bytes``
separately reads the remaining host/cgroup memory. The budget does not impose
a process RSS limit and there is no run-wide slab watchdog.

A projection that exceeds its allocation budget can be refused before it
is built. Retention limits release cached regions for later rebuilding.
An edge command needing another in-memory cache can raise ``OSError`` when
the open-cache allowance is exhausted (``src/kernel/io/memory_cache.cpp``).
That allowance is based on the file-descriptor limit, not on measured RSS.
Temporary allocations and data held outside these planners can exceed
``max_memory_gb``; leave room for them when sizing a run.

Answers do not depend on the pool size: the unit suite compares results across
thread counts (``testing/unit/test_thread_invariance.py``).

.. seealso::

   :doc:`../guide/settings` for every setting and the reasoning behind its
   default; :doc:`../api/settings` for the exact signatures. KLayout's DRC
   engine has one knob here -- ``threads`` -- and no memory ceiling; davinci
   keeps the thread knob and adds the ceiling and the device.
