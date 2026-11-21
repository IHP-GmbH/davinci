Hardware: CPU and GPU
=====================

**The CPU does the work. A GPU is optional: on a GPU run, two operations go to the GPU,
and only where that machine's own measurements predict a saving.** Everything else
runs on the CPU exactly as on a CPU run.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - run
     - settings
     - what computes where
   * - default
     - ``device="cpu"``
     - every command on the CPU, in C++ (with NumPy)
   * - GPU
     - ``device="gpu"``
     - the C++ route on the CPU, except the two operations below, which may go to the
       **OpenCL device lane**
   * - ``"auto"``
     - ``device="auto"``
     - stays on the CPU in 1.3.1

Threads and the memory ceiling are settings of their own:
:attr:`~davinci.Settings.threads`, :attr:`~davinci.Settings.max_threads`,
:attr:`~davinci.Settings.max_memory_gb` (:doc:`settings`). The scaling measurements below vary both threads and table workers.

.. BEGIN generated:scaling

On 8 measured designs (50 GiB budget, alone), 12 to 24 physical cores gave 1.07×–1.73× speed-up, and 12 to 48 CPUs 1.14×–2.04×. `basilisk` and `FMD_QNC_tetrisc_top` peak at 47.9–50.3 GiB from 24 CPUs on, at the 50 GiB budget that sets how many tables are admitted at once, so more CPUs gain less there.
Above 24 CPUs, extra CPUs are second hardware threads. Small neighbouring
differences may be run-to-run noise. The 12-CPU baseline is from the same
50 GiB, alone run.
`Core scaling <https://github.com/mabrains/davinci/blob/main/docs/RESULTS.md#core-scaling>`__ has wall time, peak memory, CPU-seconds,
the unequal-CPU KLayout comparison and the same-CPU memory-budget trade.

.. END generated:scaling

What the GPU does and does not speed up
---------------------------------------

On a GPU run (``device="gpu"``), these two operations may run on the GPU:

- a **one-layer** ``space`` or ``isolated`` check (one layer against itself);
- the joins of a **net extraction** (:class:`~davinci.Connectivity` nets, which the
  antenna check builds on); the union of the joined rings stays on the CPU.

Everything else stays on the CPU, on a GPU run as on a CPU run:

- ``width`` and ``notch`` (checks inside one polygon);
- the two-layer checks: ``separation``, ``overlap``, ``enclosing``, ``enclosed``;
- a ``space`` or ``isolated`` with ``whole_edges``;
- booleans, merges, sizing, selections, edges, density, fill and reading or writing a
  layout;
- a check with a coordinate past ±2\ :sup:`29` database units (every check of a run
  whose coordinates are stored in 64 bits);
- a check larger than the device's memory budget, and every call on a machine without a
  usable OpenCL device.

The two GPU operations are a part of a deck run, not the whole of it: a deck that spends
little of its time in one-layer spacing and net extraction gains little from a GPU.

How a GPU call is checked. The lane answers each polygon it can decide exactly and hands
the rest back to the CPU code in the same call, so a GPU call returns the CPU's rows. The
suite compares the lane's rows with the CPU kernels' rows on an OpenCL device
(``testing/unit/test_cpplane.py``, ``test_cppgpu.py``, ``test_cppnetlane.py``). A device
answer that fails validation is recomputed on the CPU and counted as
``rejected_answers`` in ``davinci._kernel.lane_counters()``; a nonzero count is an
engine fault and is logged as a warning.

Which GPUs. The lane is plain OpenCL 1.2, opened at run time (``libOpenCL.so.1``); it
needs no particular vendor. The distance check needs 64-bit floating point
(``cl_khr_fp64``); the net joins use integer arithmetic only. The 1.3.1 measurements
below used an NVIDIA RTX 5070 Laptop GPU; the calibration also timed the laptop's Intel
integrated GPU, which was not measured as the chosen device. **The lane has not been
verified on AMD or ARM GPUs.**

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
(``DAVINCI_OPENCL_RECALIBRATE=1``), then three rounds in rotated order. Times are the
median of three runs with the range in brackets; peak memory is the whole process tree's
(sum of PSS), the largest of the three runs. The reports were byte-identical (md5) across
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
- This is one laptop and two designs. Other designs, the GF180MCU deck, photonics layouts
  and other GPUs were not measured; AMD and ARM GPUs are not verified.
- The whole-chip comparisons with KLayout (``docs/RESULTS.md``) ran on a server without a
  GPU and do not use it.

Running on the GPU
------------------

**Step 1 -- measure the machine once.** A GPU run uses the device only after it has
measured the device against the CPU on this machine. Until those measurements exist for
the machine, its CPUs, thread count, CPU affinity and driver, a GPU run stays on the CPU
and loads no device driver. One run with ``DAVINCI_OPENCL_RECALIBRATE=1`` measures and
caches them:

.. code-block:: bash

   DAVINCI_DEVICE=gpu DAVINCI_OPENCL_RECALIBRATE=1 python3 run_drc.py --path=chip.gds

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

A rule deck names no device, so a deck run takes it from the environment; the runner's
table workers inherit it:

.. code-block:: bash

   DAVINCI_DEVICE=gpu python3 run_drc.py --path=chip.gds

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
platform or device name (``5070``, ``intel``, ``nvidia``):

.. code-block:: bash

   DAVINCI_DEVICE=gpu DAVINCI_OPENCL_DEVICE=nvidia python3 run_drc.py --path=chip.gds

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

Helpers that load a device driver (accelerator enumeration, OpenCL calibration) run in
a separate process with a CPU time limit, a wall deadline that kills the helper's whole
process group, crash isolation and an output size limit, but no address-space or data
limit: device drivers can reserve virtual address space beyond their physical
allocations. Driver virtual-memory use was not measured for 1.3.1.
Other helpers run under an address-space ceiling
(``RLIMIT_AS``).

An NPU
------

Detected by the machine probe and by the installer, and not used for computing in 1.3.1:
an NPU runs low-precision tensor graphs, and the engine's exact integer kernels have no
NPU form.

Not in 1.3.1
------------

- A CPU, a GPU and an NPU computing together on one run.
- Any NPU computation.
- GPU work other than the one-layer distance check and the net joins.

The installer
-------------

``install.sh`` detects the GPUs on the PCI bus and the driver bound to each, and offers
the OpenCL loader: inside the environment, system-wide, or skipped. It installs no
driver. ``docs/INSTALLING.md`` in the repository has the details.
