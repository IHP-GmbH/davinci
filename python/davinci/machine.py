# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""What this machine can compute with, and what a run may use of it.

THE PROBE (:func:`probe`). One record of the machine, built in C++
(``src/kernel/machine/machine_profile.hpp``) with the interpreter lock
released:

* the LIVE part, read on every call: the CPUs this process may run on
  (its affinity mask within any cgroup cpu quota), physical cores, SIMD
  level, caches, NUMA nodes; host memory -- total, available, and the
  tightest cgroup allowance on the process's path;
* the STABLE part, cached per machine under a hardware fingerprint: every
  accelerator each installed API enumerates (OpenCL, Level Zero, CUDA,
  Vulkan, OpenVINO -- each library opened at run time, a missing one
  recorded and skipped, never an error), grouped into physical devices
  (one GPU reached by three APIs is one device), and a short calibration
  (memory bandwidth and the engine's kernel shapes on the CPU; transfers,
  launch cost and exact 64-bit integer arithmetic on each OpenCL device).

A cached call costs a few milliseconds; a measuring one a few seconds,
most of it the device drivers' own start-up. The cache lives in
``$DAVINCI_MACHINE_CACHE`` (empty: no cache), else
``$XDG_CACHE_HOME/davinci/machine``, else ``~/.cache/davinci/machine``.

THE BUDGET (:func:`resources`). AUTO takes everything the process may
use; IMPOSE caps each resource by a switch -- ``settings.max_threads``,
``settings.max_memory_gb``, ``settings.gpu``, ``settings.gpu_devices``,
``settings.max_gpu_memory_gb`` -- and never plans past a cgroup limit
(a cap above it is lowered to it, with a warning). ``settings.gpu``
``"auto"`` turns the accelerators on whenever a usable one exists;
``"off"`` probes without opening any device library.

THE RUN PLAN (:func:`plan_run`): what a deck run takes from the budget --
the rule tables at once, the threads they share, the memory their admission
keeps their measured peaks under, and the GPU -- with the run log's
``[PLAN]`` line.

THE RUN LOG (:func:`log_lines`): ``[MACHINE]`` (the profile), ``[RES]
discovered`` and ``[RES] used`` (the budget).

THE DECK SWITCHES (:func:`add_resource_arguments`,
:func:`apply_resource_arguments`): one switch set for every rule deck's
runner.
"""

from davinci import _kernel
from davinci.settings import GPU_SWITCHES, settings

#: The switches :func:`add_resource_arguments` adds, with their help text.
RESOURCE_SWITCHES = {
    "--max_threads": "the most CPU threads the run uses (default: every "
                     "thread this process may use)",
    "--max_memory_gb": "the most host memory the run holds, in GiB "
                       "(default: what this process may still take, "
                       "within its cgroup)",
    "--gpu": "auto (default: on when a usable accelerator exists), on or "
             "off (no device library is opened)",
    "--gpu_devices": "the accelerators the run may use, comma-separated: "
                     "an index in the [RES] listing, a device key, an API "
                     "view or a part of the name",
    "--max_gpu_memory_gb": "the most memory the run holds on each "
                           "accelerator, in GiB",
    "--machine_probe": "cached (default), measure (measure the machine "
                       "again) or skip (no calibration, no cache)",
}


class MachineProfile(_kernel._ProfileOwner):
    """The machine probe's record (read-only).

    Attributes
    ----------
    data : dict
        The whole record, as ``src/kernel/machine/machine_profile.hpp``
        writes it: ``cpu``, ``memory``, ``sysfs_devices``, ``apis``,
        ``accelerators``, ``devices``, ``cpu_calibration``,
        ``device_calibrations``, plus where it came from (``source``,
        ``probe_seconds``, ``cache_path``, ``cache_note``).
    json : str
        The same record as JSON text (what :func:`resources` reads).
    log_line : str
        The run log's ``[MACHINE]`` line.
    """

    __slots__ = ()

    def __init__(self, text, line):
        """Wrap the probe's JSON text and log line.

        Parameters
        ----------
        text : str
            The profile as JSON.
        line : str
            Its ``[MACHINE]`` line.
        """
        self._import_record(text, line)

    @property
    def threads(self):
        """Return the recorded threads.

        Returns
        -------
        int
            CPU threads this process may use.
        """
        return self._threads()

    @property
    def usable_bytes(self):
        """Return the recorded usable bytes.

        Returns
        -------
        int
            Host memory this process may hold, in bytes.
        """
        return self._usable_bytes()

    @property
    def devices(self):
        """Return the recorded devices.

        Returns
        -------
        list of dict
            Physical devices with keys, kinds, names, memory and API
            views; the host is first when reached by an API.
        """
        return self._section("devices")

    @property
    def accelerators(self):
        """Return the recorded accelerators.

        Returns
        -------
        list of dict
            Every API's view of every device.
        """
        return self._section("accelerators")

    @property
    def apis(self):
        """Return the recorded API states.

        Returns
        -------
        list of dict
            State and reason for each API: ok, absent, failed or skipped.
        """
        return self._section("apis")

    def __repr__(self):
        """Describe the machine probe record.

        Returns
        -------
        str
            Profile representation containing its log line.
        """
        return f"MachineProfile({self.log_line!r})"


class ResourceBudget(_kernel._BudgetOwner):
    """What a run plans with (read-only).

    Attributes
    ----------
    data : dict
        ``mode`` (auto or impose), ``threads``, ``host_bytes`` (C),
        ``reserve_bytes`` (R), ``plan_bytes`` (C - R, the plan's
        ceiling), ``gpu_on``, ``gpu_reason``, ``devices`` (each with
        ``usable``, ``reason``, ``route``, ``budget_bytes``,
        ``shares_host_memory``, ``calibration``) and ``warnings``.
    log_lines : str
        The run log's ``[RES]`` lines.
    """

    __slots__ = ()

    def __init__(self, text, lines):
        """Wrap the budget's JSON text and log lines.

        Parameters
        ----------
        text : str
            The budget as JSON.
        lines : str
            Its resource log lines.
        """
        self._import_record(text, lines)

    @property
    def threads(self):
        """Return the budget threads.

        Returns
        -------
        int
            CPU pool size.
        """
        return self._threads()

    @property
    def plan_bytes(self):
        """Return the budget plan bytes.

        Returns
        -------
        int
            Ceiling the plan's live peak must stay under, in bytes.
        """
        return self._plan_bytes()

    @property
    def gpu_on(self):
        """Return whether accelerators are enabled in the budget.

        Returns
        -------
        bool
            Whether any accelerator is planned on.
        """
        return self._gpu_on()

    @property
    def usable_devices(self):
        """Return the budget usable devices.

        Returns
        -------
        list of dict
            Accelerators the plan may place work on.
        """
        return self._usable_devices()

    @property
    def warnings(self):
        """Return the budget warnings.

        Returns
        -------
        list of str
            Switches lowered to the machine and requested devices that are missing.
        """
        return self._section("warnings")

    def __repr__(self):
        """Describe the resource budget.

        Returns
        -------
        str
            Budget representation containing the resource usage log line.
        """
        return f"ResourceBudget({self.log_lines.splitlines()[1]!r})"


def probe(*, accelerators=None, calibrate=True, cache_mode=None,
          cache_dir="", refresh=False, **testing):
    """The machine's profile, probed once per process and option set.

    Parameters
    ----------
    accelerators : bool or None
        Enumerate accelerators; None (the default) unless
        ``settings.gpu`` is ``"off"``.
    calibrate : bool
        Measure the calibration when the cache has none.
    cache_mode : str or None
        ``"cached"``, ``"measure"`` or ``"skip"``; None takes
        ``settings.machine_probe``.
    cache_dir : str
        The cache directory; ``""`` for the default.
    refresh : bool
        Probe again even when this process already holds a profile for
        these options (the live part is always re-read on a repeated call).
    **testing
        Passed to the binding as they are: ``calibrate_cpu_devices``,
        ``disabled_apis``, ``library_overrides``, ``fs_root``,
        ``affinity_override``, ``calibration_bytes``.

    Returns
    -------
    MachineProfile
        The profile.
    """
    from davinci._version import __version__

    if accelerators is None:
        accelerators = settings.gpu != "off"
    if cache_mode is None:
        cache_mode = settings.machine_probe
    key = (bool(accelerators), bool(calibrate), cache_mode, cache_dir,
           tuple(sorted((k, repr(v)) for k, v in testing.items())))
    return _kernel._owned_probe(MachineProfile, key, accelerators, calibrate, cache_mode,
                                cache_dir, __version__, refresh, testing)


def resources(profile=None, *, max_threads=None, max_memory_gb=None,
              gpu=None, gpu_devices=None, max_gpu_memory_gb=None):
    """The resource budget of a run.

    Parameters
    ----------
    profile : MachineProfile or None
        The machine; None probes it (:func:`probe`).
    max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb
        The run's switches; each None takes its ``settings`` value
        (``settings.max_threads``, ...). An unset switch leaves that
        resource on auto.

    Returns
    -------
    ResourceBudget
        The budget.
    """
    profile, switches = _run_switches(profile, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
    return _kernel._owned_budget(ResourceBudget, _kernel._profile_argument(profile, MachineProfile), **switches)


def _run_switches(profile, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb):
    """The machine and the run's switches, each None taken from ``settings``.

    Parameters
    ----------
    profile, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb
        As :func:`resources` takes them.

    Returns
    -------
    tuple
        ``(profile, switches)``: the profile (probed when None) and the
        switches as the native planners take them.

    Raises
    ------
    ValueError
        For a gpu switch other than "auto", "on" or "off".
    """
    if gpu is None:
        gpu = settings.gpu
    gpu = str(gpu).strip().lower()
    if gpu not in GPU_SWITCHES:
        raise ValueError(f'gpu must be "auto", "on" or "off", got {gpu!r}')
    if profile is None:
        profile = probe(accelerators=gpu != "off")
    if max_threads is None:
        max_threads = settings.max_threads
    if max_memory_gb is None:
        max_memory_gb = settings.max_memory_gb
    if gpu_devices is None:
        devices = settings.gpu_devices
    elif isinstance(gpu_devices, str):
        devices = tuple(p.strip() for p in gpu_devices.split(",") if p.strip())
    else:
        devices = tuple(str(p).strip() for p in gpu_devices if str(p).strip())
    if max_gpu_memory_gb is None:
        max_gpu_memory_gb = settings.max_gpu_memory_gb
    return profile, {"max_threads": max_threads or 0, "max_memory_gb": max_memory_gb or 0.0, "gpu": gpu,
                     "gpu_devices": devices or (), "max_gpu_memory_gb": max_gpu_memory_gb or 0.0}


def plan_run(tables=0, profile=None, *, max_threads=None, max_memory_gb=None,
             gpu=None, gpu_devices=None, max_gpu_memory_gb=None):
    """The plan a deck run takes from this machine: tables at once, threads, memory, the GPU.

    Parameters
    ----------
    tables : int, optional
        The run's rule tables; 0 (the default) plans as many as the
        threads.
    profile, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb
        As :func:`resources` takes them: the plan is read from the run's
        resource budget (``machine::plan_run``).

    Returns
    -------
    dict
        ``tables`` (rule tables run at once: as many as the usable
        threads, never more than asked nor than the memory holds at 256
        MiB each), ``threads`` (the run's usable threads, the ceiling a
        deck's table scheduler shares out among the running tables),
        ``threads_per_table`` (an even share), ``memory_bytes`` (the budget the
        tables' admission keeps their measured peaks under: never an
        OOM), ``gpu``, ``gpu_route``, ``gpu_bytes``,
        ``gpu_compute_units``, ``gpu_processes`` (table workers that may
        hold the GPU at once: every table, its memory shared), ``npus`` (reported; no compute path takes
        them) and ``line`` (the run log's ``[PLAN]`` line).
    """
    profile, switches = _run_switches(profile, max_threads, max_memory_gb, gpu, gpu_devices, max_gpu_memory_gb)
    return _kernel._owned_run_plan(_kernel._profile_argument(profile, MachineProfile), int(tables), **switches)


def log_lines(profile=None, budget=None):
    """The run log's machine lines: ``[MACHINE]`` and the two ``[RES]``.

    Parameters
    ----------
    profile : MachineProfile or None
        The machine; None probes it.
    budget : ResourceBudget or None
        The budget; None computes it from ``settings``.

    Returns
    -------
    str
        Three or more lines (a ``[RES] warning:`` line per warning).
    """
    if profile is None:
        profile = probe()
    if budget is None:
        budget = resources(profile)
    return profile.log_line + "\n" + budget.log_lines


def bundled_blas():
    """The BLAS libraries this Python installation already carries.

    numpy's (and scipy's) wheels ship an OpenBLAS (64-bit integer
    interface, every x86 / Arm kernel selected at run time) beside the
    package; the engine's math router opens it with dlopen, so a tuned
    BLAS costs no build or packaging dependency.

    Returns
    -------
    list of str
        Paths, numpy's first; empty when neither ships one (a distribution
        build linked to the system's BLAS).
    """
    import glob
    import importlib.util
    import os

    found = []
    for package in ("numpy", "scipy"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.origin:
            continue
        folder = os.path.join(os.path.dirname(os.path.dirname(spec.origin)), package + ".libs")
        found.extend(sorted(glob.glob(os.path.join(folder, "libscipy_openblas*.so*"))))
    return found


def math_router(profile=None, *, calibrate=True, scale=1.0):
    """The run's math router (``src/kernel/machine/math.hpp``).

    The budget is the one :func:`resources` gives for the current
    ``settings`` (the router computes it again in C++ from the same
    switches).

    Parameters
    ----------
    profile : MachineProfile or None
        The machine; None probes it.
    calibrate : bool
        Measure every (backend, operation) form and verify it against the
        CPU backend (a second or two with a GPU).
    scale : float
        The calibration sizes x this.

    Returns
    -------
    davinci._kernel.MathRouter
        The router: ``costs()``, ``forms()`` and every operation.
    """

    gpu = settings.gpu
    if profile is None:
        profile = probe(accelerators=gpu != "off")
    budget = resources(profile)
    cache_path = _kernel._owned_router_cache(profile, MachineProfile, settings, gpu, scale, budget)
    return _kernel._owned_router(
        _kernel._profile_argument(profile, MachineProfile), settings.max_threads or 0,
        settings.max_memory_gb or 0.0, gpu, settings.gpu_devices or (),
        settings.max_gpu_memory_gb or 0.0, calibrate, scale, cache_path,
        bundled_blas() + ["libopenblas.so.0", "libopenblas.so", "libblis.so.4", "libblas.so.3"])


def file_read_rate(path, nbytes=32 << 20):
    """Page-cache residency and a quick sequential-read rate of a file.

    Parameters
    ----------
    path : str or os.PathLike
        The file (a layout).
    nbytes : int
        How much to read from the file's middle.

    Returns
    -------
    dict
        ``file_bytes``, ``resident_fraction`` (of the whole file),
        ``cached`` (the measured range was already in memory, so nothing
        was read and the rate is 0), ``bytes_read``, ``mb_per_s``,
        ``seconds``.
    """

    return _kernel.machine_file_read(path, nbytes)


def add_resource_arguments(parser):
    """Add the one resource switch set to a rule deck runner's parser.

    The switches are those of :data:`RESOURCE_SWITCHES`; one the parser
    already defines (a deck's own ``--max_threads``) is left as it is.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The runner's parser.
    """
    have = set(getattr(parser, "_option_string_actions", {}))
    options = {
        "--max_threads": {"type": int},
        "--max_memory_gb": {"type": float},
        "--max_gpu_memory_gb": {"type": float},
        "--gpu": {"choices": ("auto", "on", "off")},
        "--machine_probe": {"choices": ("cached", "measure", "skip")},
    }
    for switch, text in RESOURCE_SWITCHES.items():
        if switch in have:
            continue
        parser.add_argument(switch, default=None, help=text,
                            **options.get(switch, {}))


def apply_resource_arguments(args):
    """Copy a runner's parsed resource switches into ``settings``.

    Only the switches given are copied; the others keep their settings
    (and so their environment) values.

    Parameters
    ----------
    args : argparse.Namespace
        The runner's parsed arguments.
    """
    given = vars(args)
    for name in ("max_threads", "max_memory_gb", "gpu", "gpu_devices",
                 "max_gpu_memory_gb", "machine_probe"):
        value = given.get(name)
        if value is not None:
            setattr(settings, name, value)
