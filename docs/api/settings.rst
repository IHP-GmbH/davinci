.. _api-settings:

Settings
========

One :class:`davinci.Settings` object per process, reachable as
``davinci.settings``. Assign to its attributes. Six environment variables set
defaults only, and an assignment still wins: ``DAVINCI_DEVICE``
(:attr:`~davinci.Settings.device`), ``DAVINCI_GPU``
(:attr:`~davinci.Settings.gpu`), ``DAVINCI_GPU_DEVICES``
(:attr:`~davinci.Settings.gpu_devices`), ``DAVINCI_MAX_GPU_MEMORY_GB``
(:attr:`~davinci.Settings.max_gpu_memory_gb`), ``DAVINCI_GPU_DISTANCE_MIN_EDGES``
(:attr:`~davinci.Settings.gpu_distance_min_edges`) and
``DAVINCI_MACHINE_PROBE`` (:attr:`~davinci.Settings.machine_probe`). The
device lane and its cache also have runtime environment controls.
:doc:`../guide/settings` lists these separately from logging, profiling and
implementation-study switches. See :doc:`../tuning/index` for the thread
and memory ceilings.

.. autodata:: davinci.settings
   :no-value:

.. autoclass:: davinci.Settings
   :members:

.. autofunction:: davinci.apply_settings

.. autofunction:: davinci.run_setup

How the thread pool is sized
----------------------------

Unset ``threads`` uses the same C++ decision for API commands and decks,
sized over process affinity and the cgroup CPU quota. Explicit ``threads``
wins; ``max_threads`` caps both explicit and default teams. The setup report
includes ``usable_cores`` alongside the machine's count. See
:doc:`../tuning/index` for the reserve and idle-budget formula.

.. autofunction:: davinci.host.resolve_threads
