.. _syntax-17-settings:

Settings
========

Every setting is an attribute of :data:`davinci.settings`, one
:class:`~davinci.Settings` object per process. Six defaults may come from the
environment -- ``DAVINCI_DEVICE``, ``DAVINCI_GPU_DISTANCE_MIN_EDGES``,
``DAVINCI_GPU``, ``DAVINCI_GPU_DEVICES``, ``DAVINCI_MAX_GPU_MEMORY_GB`` and
``DAVINCI_MACHINE_PROBE`` -- and an assignment still wins. ``DAVINCI_FLAT_LOG``
is not a setting but a log switch, read once at import: on by default, it
writes ``[FLAT]`` lines for instrumented region and cached host-view builds
(the layer, command, reason, size, time and memory); ``0`` silences them.
Direct polygon ``flatten()`` calls and property-row projections do not emit
these events.
This page is the short reference table and what each setting refuses;
:doc:`/guide/settings` is the full page (every default, its effect and the
environment, :ref:`usage-environment-variables`), and :doc:`/tuning/index`
covers the thread and memory ceilings a run is given.

.. contents:: On this page
   :local:
   :depth: 1

.. testsetup:: *

   layout = davinci.Layout("demo.gds")

.. testcleanup:: *

   davinci.settings.threads = None
   davinci.settings.max_memory_gb = None
   davinci.settings.device = "auto"

The settings
------------

.. code-block:: python

   davinci.settings.device = "gpu"
   davinci.settings.threads = 16
   davinci.settings.max_memory_gb = 40

.. list-table::
   :header-rows: 1

   * - setting
     - controls
   * - :attr:`~davinci.Settings.device`
     - Run device -- ``"auto"`` (the default: the OpenCL GPU where it is
       measured faster, the CPU everywhere else, the same answers), ``"cpu"``
       (every command on the host) or ``"gpu"`` (asks for the device).
       ``DAVINCI_DEVICE`` sets the default.
   * - :attr:`~davinci.Settings.gpu_distance_min_edges`
     - On a run that may use the device, the merged operand size in edges
       from which a one-layer distance check (``space``, ``isolated``) runs on
       the C++ kernels' OpenCL device lane, where the cached measurements
       predict a saving; 0 (no size cutoff) by default, ``None`` never.
   * - :attr:`~davinci.Settings.threads`
     - The pool size; ``None`` (the default) lets the engine choose. One OpenMP
       pool serves the C++ kernels.
   * - :attr:`~davinci.Settings.max_threads`
     - A hard ceiling on the pool, or ``None``.
   * - :attr:`~davinci.Settings.max_memory_gb`
     - A memory budget in GiB for participating projection, batch and cache
       plans (not a process memory limit: temporary allocations and other
       held data can exceed it), or
       ``None`` (the default) for machine headroom.
   * - :attr:`~davinci.Settings.temp_dir`
     - Directory for the engine's intermediate spill files;
       :meth:`~davinci.Settings.resolve_temp_dir` names the one in use.
   * - :attr:`~davinci.Settings.mode`
     - Compatibility hierarchy-semantics setting. ``"deep"`` is the only value;
       ``"flat"`` raises ``NotImplementedError``, anything else ``ValueError``.
   * - :attr:`~davinci.Settings.gpu`, :attr:`~davinci.Settings.gpu_devices`,
       :attr:`~davinci.Settings.max_gpu_memory_gb`,
       :attr:`~davinci.Settings.machine_probe`
     - Inputs of the machine budget ``davinci.machine.resources()``: GPU
       policy ``"auto"`` (default), ``"on"`` or ``"off"``; device selectors or
       ``None`` (the OpenCL lane also reads them when ``DAVINCI_OPENCL_DEVICE``
       is unset); a positive per-device GiB ceiling or ``None``; machine probe
       ``"cached"`` (default), ``"measure"`` or ``"skip"``. The switch also
       gates GPU execution: ``"off"`` opens no device library and keeps every
       command on the host whatever :attr:`~davinci.Settings.device` says;
       ``"on"`` asks for the GPU.
   * - :attr:`~davinci.Settings.flat_ratio_force_flattening`
     - The materialisation threshold of the command bodies that decide on it
       (not every C++ command): flatness strictly above it flattens
       and runs the flat kernel, at or below it runs the deep form. Default
       ``0.9``, band ``[0.0, 1.0)``.
   * - :attr:`~davinci.Settings.on_zero_width_path`,
       :attr:`~davinci.Settings.on_degenerate_ring`,
       :attr:`~davinci.Settings.on_collinear_ring`,
       :attr:`~davinci.Settings.on_malformed_xy`
     - What the reader does with a malformed record: ``"warn"`` (the default),
       ``"ignore"`` or ``"error"``.

:meth:`~davinci.Settings.memory_headroom` is a **query**, not a setting: the
bytes still available under the ceiling, or ``None`` when no ceiling is set.
:attr:`~davinci.Settings.memory_ceiling_gb` is a deprecated alias of
:attr:`~davinci.Settings.max_memory_gb`, kept without a warning so existing
decks stay quiet: reading it reads the ceiling, assigning it assigns
``max_memory_gb``. New code uses ``max_memory_gb``.

Defaults and validation
-----------------------

The defaults, and what an assignment refuses:

.. doctest::

   >>> s = davinci.settings
   >>> s.device, s.threads, s.max_memory_gb, s.mode
   ('auto', None, None, 'deep')
   >>> s.flat_ratio_force_flattening, s.on_zero_width_path
   (0.9, 'warn')
   >>> s.memory_headroom()                       # no ceiling: nothing to measure against
   >>> s.threads = 8                             # an explicit count
   >>> s.threads
   8
   >>> s.threads = None                          # back to the engine's own choice
   >>> s.max_memory_gb = 8
   >>> s.memory_headroom() > 0                   # bytes left under 8 GiB, measured now
   True
   >>> s.max_memory_gb = None
   >>> s.device = "cuda"
   Traceback (most recent call last):
   ValueError: settings.device must be "cpu", "gpu" or "auto", got 'cuda'
   >>> s.mode = "flat"
   Traceback (most recent call last):
   NotImplementedError: settings.mode = "flat" is not supported: deep is the only mode. ...
   >>> s.max_memory_gb = -1
   Traceback (most recent call last):
   ValueError: settings.max_memory_gb must be positive or None, got -1
   >>> s.flat_ratio_force_flattening = 1.0
   Traceback (most recent call last):
   ValueError: settings.flat_ratio_force_flattening must be in [0.0, 1.0) ...
   >>> s.on_zero_width_path = "maybe"
   Traceback (most recent call last):
   ValueError: settings.on_zero_width_path must be one of 'ignore', 'warn', 'error', got 'maybe'

.. note::

   **The word is ``"gpu"``.** ``"cuda"`` is one vendor's name, and this is
   the API a deck writes against, so it is refused.

.. note::

   **``mode`` and ``flat_ratio_force_flattening`` are different things.**
   ``mode`` is the run's semantics and has one legal value; the router is the
   ratio setting, and it chooses per layer which of two implementations
   answers the same question. See :doc:`deep_and_flat`.

Malformed-input policy
----------------------

Four settings say what the reader does with a
finding rather than letting it guess. Each takes ``"warn"`` (the default:
the finding is logged and the read goes on), ``"ignore"`` or ``"error"``;
with ``"error"`` a file that lies about itself stops the read instead of
producing a plausible wrong answer.

Threads: the default
--------------------

``threads`` defaults to ``None``. C++ chooses the same default for API
commands and deck runs, sized over process affinity and the cgroup CPU
quota, with a service reserve and an idle-budget allowance.
:func:`davinci.run_setup` reports that decision; calling it does not
select a different default. :attr:`~davinci.Settings.max_threads` caps
both explicit and default teams. A pool the host application already
sized is adopted rather than raised. The
reasoning is in :ref:`the guide <usage-threads-and-why-the-default-leaves-cores-idle>`;
the ceilings a deck runner passes (``--max_threads``, ``--max_memory_gb``) are
in :doc:`/tuning/index`.

.. seealso::

   KLayout DRC: ``DRC#threads`` and ``DRC#deep`` / ``DRC#flat``. Davinci's
   ``threads`` is the same knob; the device axis and the memory ceiling have
   no reference counterpart, and the deep/flat choice is made per layer by the
   engine rather than declared for the run.

   :doc:`/guide/settings` -- every default explained; :doc:`/tuning/index` --
   ceilings and machine budgets; :doc:`/api/settings` -- the
   :class:`~davinci.Settings` class with each property's notes.
