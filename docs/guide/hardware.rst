Hardware: CPU and GPU
=====================

**The CPU does the work. A GPU is optional: by default the operations below go to the GPU,
each call where that machine's own measurements give the device the call.** Everything
else runs on the CPU exactly as on a CPU run, and the answers are the same either way.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - run
     - settings
     - what computes where
   * - default
     - ``device="auto"``, ``gpu="auto"``
     - the C++ route on the CPU, except the operations below, which go to the **OpenCL
       device lane** (a CPU run on a machine without a usable GPU)
   * - CPU
     - ``device="cpu"`` or ``gpu="off"``
     - every command on the CPU, in C++ (with NumPy); no device library is opened
   * - GPU
     - ``device="gpu"`` or ``gpu="on"``
     - as the default, and a warning once when no GPU is usable

Threads and the memory ceiling are settings of their own:
:attr:`~davinci.Settings.threads`, :attr:`~davinci.Settings.max_threads`,
:attr:`~davinci.Settings.max_memory_gb` (:doc:`settings`). The scaling measurements below vary both threads and table workers.

.. BEGIN generated:scaling

On 8 measured designs (50 GiB budget, alone), 12 to 24 physical cores gave 1.07×–1.73× speed-up, and 12 to 48 CPUs 1.14×–2.04×. `basilisk` and `FMD_QNC_tetrisc_top` peak at 47.9–50.3 GiB from 24 CPUs on, at the 50 GiB budget that sets how many tables are admitted at once, so more CPUs gain less there.
Above 24 CPUs, extra CPUs are second hardware threads. Small neighbouring
differences may be run-to-run noise. The 12-CPU baseline is from the same
50 GiB, alone run.
:repo:`Core scaling <docs/RESULTS.md#core-scaling>` has wall time, peak memory, CPU-seconds,
the unequal-CPU KLayout comparison and the same-CPU memory-budget trade.

.. END generated:scaling

What the GPU does and does not speed up
---------------------------------------

On a default or GPU run, these operations may run on the GPU:

- every **distance check**: one-layer ``space`` and ``isolated``, two-layer ``separation``,
  ``overlap``, ``enclosing``, ``enclosed`` (flat, and the deep ``enclosed`` pass), a polygon's
  own ``width`` and ``notch``, and each under ``props_eq`` / ``props_ne`` between ``nets`` answers;
- the joins of a **net extraction** (:class:`~davinci.Connectivity` nets, which the antenna
  check builds on) where the device path holds no more host memory than the host join;
- the **merges'** box clusters and coalesced-rectangle unions, where the process holds the device;
- ``interacting`` / ``not_interacting`` between two merged layers without holes, of 16,384
  polygons or more: the net extraction's device join, every pair re-derived on the host.

Everything else stays on the CPU, on a GPU run as on a CPU run:

- a distance check with ``whole_edges``, a ``negative`` one, or one returning edge ids;
- booleans, sizing, other selections (``interacting`` too, on a raw layer),
  edges, density, fill, the antenna check's per-net areas and perimeters, and layout I/O;
- a check with a coordinate past ±2\ :sup:`29` database units (every check of a run
  whose coordinates are stored in 64 bits);
- a check larger than the device's memory budget, and every call on a machine without a
  usable OpenCL device.

Every device path is exact, so the lane takes its work wherever the machine's measurements
give the device the call, even where it is not faster.

How a GPU call is checked. The lane answers each polygon it can decide exactly and hands the
rest back to the CPU code in the same call; the host re-derives every device row's marker
with the CPU pair rules (and checks its nets under a net constraint), so a GPU call returns
the CPU's rows, compared byte for byte in ``testing/unit/test_cpplane*.py``, ``test_cppgpu.py``
and ``test_cppnetlane.py``. A device answer that fails validation is recomputed on the CPU and
counted as ``rejected_answers`` in ``davinci._kernel.lane_counters()``: an engine fault, logged.

Which GPUs. The lane is plain OpenCL 1.2, opened at run time (``libOpenCL.so.1``); it needs
no particular vendor. The distance check needs 64-bit floating point (``cl_khr_fp64``). Net
joins use integer arithmetic only. The 1.3.1 measurements below used an RTX 5070 Laptop GPU.

Measured on a laptop
--------------------

Whole IHP SG13G2 deck runs on one laptop, with and without its GPU:

.. list-table::
   :header-rows: 1

   * - design
     - CPU only
     - CPU + RTX 5070
     - CPU only, control
     - CPU + GPU speed-up
     - control vs CPU only
     - peak memory, CPU / CPU + GPU
   * - ``psoc-soc__FMD_QNC_final_layout``
     - 123.9 s (122.3-128.4)
     - 104.1 s (100.4-105.1)
     - 121.6 s (120.1-121.6)
     - 1.19x
     - 1.02x
     - 7.66 / 8.02 GiB
   * - ``FMD_QNC_ocdcpro_poc``
     - 93.4 s (92.6-94.8)
     - 82.0 s (80.9-86.1)
     - 93.7 s (92.5-94.0)
     - 1.14x
     - 1.00x
     - 6.04 / 6.11 GiB

*Method.* One laptop: Intel Core Ultra 9 275HX (24 cores, no SMT) with an NVIDIA GeForce
RTX 5070 Laptop GPU (8 GB) used through OpenCL; each run pinned to 12 of its efficiency cores, with
other work running on the laptop, under a 12 GiB memory cap. Davinci 1.3.1's product code
(``b9e163bc``; the release's later commits add the version, the docs and a fix for a check
that stopped on development builds, which neither design reaches) and the IHP SG13G2 deck
1.3.1, deep mode, the whole deck with antenna
(``run_drc.py --run_mode=deep --thr=12 --table_jobs=12 --max_memory_gb=10 --antenna``).
Three legs: CPU only (``DAVINCI_DEVICE=cpu``), CPU + GPU (``DAVINCI_DEVICE=gpu``), and a
second CPU-only leg as a control. One untimed calibration run per design
(``DAVINCI_OPENCL_RECALIBRATE=1``). Each configuration then ran three times in
rotating order. The table gives the median time and range. Peak memory is
the largest whole-process-tree sum of PSS over the three runs. Reports were byte-identical (md5) across
all nine runs of each design.

What this shows, and what it does not:

- On these two designs the CPU + GPU run took 0.84-0.88 of the CPU-only time
  (1.19x and 1.14x), with identical reports; the CPU-only control stayed within 2 % of the
  CPU-only leg. Peak memory was 5 % and 1 % higher with the GPU (in the table's order).
- What the GPU answered, from the engine's own counters
  (``davinci._kernel.lane_counters()`` and ``davinci._cppgpu.device_counts()``, read in
  every process of one more GPU run of each design): 4 one-layer ``space`` checks and 52
  net joins on ``psoc-soc__FMD_QNC_final_layout``, 4 ``space`` checks and 76 net joins on
  ``FMD_QNC_ocdcpro_poc``. What the GPU could not decide exactly went back to the CPU in
  the same call; no answer was rejected and no read-back failed.
- These GPU timings cover two IHP designs. Other devices have no published
  whole-deck measurements for this release.
- The whole-chip KLayout comparison used 12 physical cores on a 24-core,
  48-thread Xeon Skylake-class VM with 62 GiB RAM. The four largest designs
  also ran in Davinci on all 48 CPUs. See :repo:`docs/RESULTS.md`.

Running on the GPU
------------------

**Step 1 -- the machine is measured once.** A GPU run uses the device only after it has measured
the device against the CPU on this machine. The first run that may use the device (``"auto"`` or
``"gpu"``) on a machine with no measurements for this engine build measures them once, in a child
process, and caches them; a measurement that leaves no evidence is not retried for that build. To
measure again (a new driver, another thread count), run once with ``DAVINCI_OPENCL_RECALIBRATE=1``:

.. code-block:: bash

   DAVINCI_OPENCL_RECALIBRATE=1 python3 run_drc.py --path=chip.gds --device=gpu

It times fixed workloads at two sizes, plus a marker-heavy ``space`` workload, on each
eligible device and on the C++ CPU path at the run's thread count, checks that the rows
are equal, measures the device's start-up (context and program load), and caches all of
it. Run it with the thread count and CPU pinning your real runs use: a different thread
count or affinity mask is a different cache entry.

**Step 2 -- run with the GPU.** In a script, set the device before the commands:

.. code-block:: python

   import davinci
   import davinci._cppgpu

   davinci.settings.device = "gpu"

   layout = davinci.Layout("demo.gds")
   metal1 = layout.read_layer(8, 0)
   gaps = metal1.space(0.25)

   print(davinci._cppgpu.device_counts())    # calls the GPU answered, per command
   print(davinci._cppgpu.fallback_counts())  # calls asked of the GPU that the CPU answered

A rule deck names no device: a deck run takes it from the runner's ``--device``
(``"auto"`` unless given), which the deck's auto setup sets as the engine's device and,
through ``DAVINCI_DEVICE``, in every process the runner starts (a ``DAVINCI_DEVICE``
already in the environment is overridden):

.. code-block:: bash

   python3 run_drc.py --path=chip.gds --device=gpu

With measurements cached, a GPU run reads them without loading a driver, and opens the
device only when it pays: at the first call whose predicted saving -- or the running
total of the predicted savings so far -- exceeds the measured start-up. After that a call
goes to the device only when its own predicted saving is positive, and an operation whose
device call took longer than its predicted CPU time stays on the CPU for the rest of the
run. A short run whose GPU work cannot repay the start-up never opens the device, so a
GPU run of a small design runs as a CPU run does.

**Step 3 -- see what happened.** The choice, its reasons and the measured times are
logged once per run, and can be read at any time:

.. code-block:: python

   import davinci._kernel

   print(davinci._kernel.lane_choice())     # per operation: device or CPU, and why
   print(davinci._kernel.lane_counters())   # calls, declined, rejected_answers, ...

``davinci.cpproute.log_summary()`` logs, on the ``[ROUTE]`` lines, how many calls the C++
route answered, how many fell back, and how many hierarchical layers were flattened (it
works on a CPU run too):

.. code-block:: python

   import davinci
   import davinci.cpproute

   layout = davinci.Layout("demo.gds")
   layout.read_layer(8, 0).space(0.25)
   davinci.cpproute.log_summary()

Choosing the OpenCL device
--------------------------

By default every eligible GPU or accelerator is measured, separately for the distance
check and for the net joins, and each operation takes its winner. To restrict the
candidates, name them in ``DAVINCI_OPENCL_DEVICE`` -- comma-separated platform:device
indices (``0:0``), PCI addresses (``pci:0000:01:00.0``) or case-insensitive parts of the
platform or device name (for example, ``5070``):

.. code-block:: bash

   DAVINCI_OPENCL_DEVICE=nvidia python3 run_drc.py --path=chip.gds --device=gpu

or, from Python, :attr:`~davinci.Settings.gpu_devices` (read when that environment
variable is unset), which also takes an index from the machine probe's listing:

.. code-block:: python

   import davinci

   davinci.settings.device = "gpu"
   davinci.settings.gpu_devices = ("5070",)

Exactly one matching device forces each verified-exact operation onto it without the
speed test; several matches are measured independently for each operation; no match
turns the lane off and logs the selector. ``DAVINCI_OPENCL_ANY_DEVICE=1`` takes the first
compatible GPU or accelerator, else a CPU OpenCL device, without the speed test -- it is
for checking the lane's answers, not for speed.

**Recalibrate** after a driver update, a new GPU, or a change of thread count or CPU
pinning (the last two are new cache entries anyway): run once more with
``DAVINCI_OPENCL_RECALIBRATE=1``. The measurements are cached beside the built programs
in ``DAVINCI_OPENCL_CACHE`` (default ``$XDG_CACHE_HOME/davinci/opencl``, else
``~/.cache/davinci/opencl``); setting ``DAVINCI_OPENCL_CACHE`` to the empty string turns
both caches off, so every process measures again. A lock serializes writers for up to
120 seconds; a process that times out measures on its own without writing.
``DAVINCI_LANE_CALIBRATION_DIVISOR`` is for tests only: it calibrates on a fraction of
the workload, may choose differently from a full calibration, and every report it
affects says "calibrated on 1/<n> of the workload". Leave it unset.

Optional limits: :attr:`~davinci.Settings.gpu_distance_min_edges`
(``DAVINCI_GPU_DISTANCE_MIN_EDGES``) and ``DAVINCI_GPU_NETS_MIN_RINGS`` set a minimum
size below which the operation stays on the CPU; the default ``0`` leaves the decision
to the measurements, and ``none`` keeps the operation on the CPU.

The machine probe
-----------------

``davinci.machine.probe()`` reports the CPUs this process may use, its memory (within
any cgroup limit) and every accelerator the installed device APIs can reach;
``davinci.machine.resources()`` turns that into the run's budget, shaped by
:attr:`~davinci.Settings.max_threads`, :attr:`~davinci.Settings.max_memory_gb`,
:attr:`~davinci.Settings.gpu`, :attr:`~davinci.Settings.gpu_devices` and
:attr:`~davinci.Settings.max_gpu_memory_gb`. Device libraries are opened at run time; a
missing one is recorded, not an error.

.. code-block:: python

   import davinci
   import davinci.machine

   profile = davinci.machine.probe()
   print(profile.log_line)                    # the run log's [MACHINE] line
   for device in profile.devices:
       print(device["kind"], device["name"])
   budget = davinci.machine.resources(profile)
   print(budget.threads, budget.plan_bytes, budget.gpu_on)

The probe's stable part (devices and a short calibration) is cached per machine in
``DAVINCI_MACHINE_CACHE`` (empty: no cache), else ``$XDG_CACHE_HOME/davinci/machine``,
else ``~/.cache/davinci/machine``; :attr:`~davinci.Settings.machine_probe` (``cached``,
``measure`` or ``skip``) controls it. :attr:`~davinci.Settings.gpu` ``"off"`` probes
without opening any device library. The GPU run above makes its own measured choices
through the OpenCL lane.

**A new engine build is measured on its own.** The lane's measurements belong to one
engine build, so the first ``"auto"`` (or ``"gpu"``) run of a new build on a machine with
an OpenCL GPU measures it once, in a child process (the run's own processes never open
the driver to measure, so table workers forked later keep a working lane), under a lock
in the lane's cache folder; every later run reads the result. ``install.sh`` does this at
the end of an install, and records each OpenCL device's launch facts (compute units, the
largest work-group, local memory, preferred and native int/long vector widths, and on
NVIDIA the compute capability and warp size) in ``machine-profile.json``, with each CUDA
device's compute capability, launch limits and unified memory (``pageable_memory_access``:
its kernels read pageable host memory, HMM; ``managed_memory``,
``concurrent_managed_access``); the same facts are in
``davinci.machine.probe().accelerators``. The lane sizes its work-groups from the
device: a multiple of the kernel's preferred size, and its one-group scan as wide as
the device and its local memory allow; its kernels are scalar, which is the native
form where the device reports vector widths of 1 (NVIDIA and AMD GPUs).

**The card's slots.** Opening a device costs a process its OpenCL context, 100-200 MiB
of host memory, so a run uses each device through a fixed number of slots, as many as the
machine has processor threads (``DAVINCI_LANE_DEVICE_SLOTS`` fixes the count): an
automatic run's process opens the device only while it holds one of its slots (a lock
file in the lane's cache folder, the holder's pid inside), keeps the slot until it exits,
and the card's memory share is divided among the live holders at each call, so a deck
run's table workers all use the card and together stay within its share. A process that
finds every slot held answers on the CPU, with the same answers, and asks again at its
next call.

Helpers that load a device driver (accelerator enumeration, OpenCL calibration) run in
a separate process with a CPU time limit, a wall deadline that kills the helper's whole
process group, crash isolation and an output size limit, but no address-space or data
limit: device drivers can reserve virtual address space beyond their physical
allocations. Driver virtual-memory use is not measured.
Other helpers run under an address-space ceiling
(``RLIMIT_AS``).

The GPU operations in this release are the distance checks, net joins and merge pieces
described above.

The installer
-------------

``install.sh`` lists every GPU, NPU and accelerator on the PCI bus with the driver bound
to each and the run-times present, and says which of them this release computes on. It
offers the OpenCL loader only for a GPU with its driver -- inside the environment or
from the package manager, as the install route decides -- and installs no driver.
``docs/INSTALLING.md`` in the repository has the details. It also records what the
build decided about the CUDA routes (below), from the package's ``cuda-routes.txt``.

The compute routes
------------------

The device lane reaches a device by one of four device routes, and every one answers
the CPU kernels' rows exactly:

=====  ================  =============================================================
route  name              what runs
=====  ================  =============================================================
1      ``opencl``        the OpenCL C kernels on a GPU, built by its driver at run time
2      ``cuda``          the same kernels on a CUDA card, compiled by the package build
                         for the card's exact architecture; buffers in its memory
3      ``cuda-uvm``      the same kernels on unified memory, one address space for
                         host and card (placed per ``DAVINCI_CUDA_UVM_FORM``, below);
                         only where the build built it, on a card that reads
                         pageable host memory (HMM)
4      ``tandem``        the CPU pipeline and the device on one distance check at
                         once, the subjects split by the two measured costs
5      ``opencl-cpu``    the OpenCL C kernels on a CPU OpenCL device (PoCL)
6      ``cpu``           the native C++ kernels alone
=====  ================  =============================================================

``"auto"`` measures every route the machine offers, once per engine build, and each
operation takes the fastest exact one; ``DAVINCI_GPU_ROUTE`` (a list of the names
above) narrows the offer, and the tandem runs only where it is named, since no whole run
has yet measured it faster. The merges' two pieces -- ``clusters`` (a merge's touching
boxes labelled on the device, from 65,536 boxes) and ``union`` (a coalesced cluster of
rectangles unioned on its compressed grid, answered where the CPU's union is canonical)
-- run wherever the process already holds the device lane; ``DAVINCI_GPU_ROUTE`` naming
them (``merges`` for both) runs them as well. Their answers are the CPU's.

An automatic run holds a card through the route whose process needs the least host memory
(OpenCL loads the loader, every vendor's implementation and a just-in-time compiler, about
0.2 GiB) unless a heavier route is at least 1.5x faster, and keeps one route per card for both
operations unless another saves a third more. ``python -m testing.gpu_checks routes`` measures
the routes, and route 3's forms with ``--uvm-forms``, on your machine.

The build compiles the CUDA routes' kernels for the cards it finds before it compiles
anything else (``nvcc`` and the cards' compute capabilities; ``DAVINCI_NVCC`` and
``DAVINCI_CUDA_ARCH`` override them), and a machine without the toolkit or a card builds
without them. The lane's device memory is bounded by
:attr:`~davinci.Settings.max_gpu_memory_gb` and by three quarters of the card's memory.

Route 3 (unified memory, the ``nvidia_uvm`` driver) is built where a card has managed
memory with concurrent access and reads pageable host memory (HMM), and the driver exports
the placement calls (``cuMemAdvise``, ``cuMemPrefetchAsync``); the package's
``cuda-routes.txt`` says so on its second line, or why not (``DAVINCI_CUDA_UVM=1`` builds it
for another machine, ``0`` never). It runs the same kernels as route 2 with its memory
placed in one of these forms, the answers the same in each; unset, ``advised``, ``staged``,
``mapped`` and ``system`` are each offered as a device of their own and measured, and
``DAVINCI_CUDA_UVM_FORM`` names one form alone (``managed`` only when named):

============  ===============================================================================
form          what it does
============  ===============================================================================
``managed``   managed memory, no hints, the lane's staged copies (route 3 as first built)
``staged``    managed memory placed: working buffers preferred on the card and prefetched
              there before use, staging halves on the host mapped for the card; staged copies
``advised``   placed, and the transfers in place: the range the host maps comes to the
              host first, the host writes a check's inputs into it and they are prefetched to
              the card before the kernel; the outputs prefetched back before the host reads
              them; no pinned staging
``mapped``    as ``advised``, except that the inputs stay in host memory, mapped for the
              card, which reads them over the bus where they lie (zero-copy on managed memory)
``system``    HMM zero-copy: the buffers are the host's own pageable memory, which the card
              reads and writes through the host's page tables; no managed memory, no copy
============  ===============================================================================

Each form is measured (and cached) as a device of its own, and ``"auto"`` takes route 3,
and which form, only where it measures the better route. A card without HMM (a laptop GPU, typically) never
gets route 3; the lane's choice report says why (``cuda-uvm: not offered: ...``).

The run plan
------------

``davinci.machine.plan_run(tables)`` plans a rule-deck run from the same probe and budget:
as many rule tables at once as the threads the process may use (its CPU affinity, within
a cgroup's CPU quota), never more than ``tables`` (``0``: no limit) nor more than the
budget's memory holds at 256 MiB a table, and at least one; the run's threads, which a
deck's table scheduler shares among the tables; the memory budget the tables' measured
admission keeps their peaks under (the memory the process may still use, within a cgroup
limit, less the reserve: never an out-of-memory stop); the GPU, held by one table worker
at a time; and any NPU, reported only. Its ``line`` is the run log's ``[PLAN]`` line.

.. code-block:: python

   import davinci.machine

   plan = davinci.machine.plan_run(40)
   print(plan["line"])                        # the run log's [PLAN] line
   print(plan["tables"], plan["threads"], plan["memory_bytes"])

Each rule deck's runner calls it in its **auto setup**, the deck's default (``--auto``),
which no switch turns off: the plan decides the tables at once, their threads and memory
and the engine's device setting (the runner's
``--device``, ``"auto"`` unless given), and a ``--table_jobs``, ``--mp``,
``--max_threads`` or ``--max_memory_gb`` given to the runner is accepted and named in the
``[PLAN]`` line as overridden, not used. A run is bounded by bounding its process: its
CPU affinity and a cgroup's CPU quota and memory limit, which the plan reads.
